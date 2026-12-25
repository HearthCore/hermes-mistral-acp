"""Exclusive, short-lived leases for stateless native Vibe ACP requests."""
import atexit
from collections import OrderedDict, deque
from contextlib import contextmanager, suppress
from itertools import count
import json
import logging
import os
from queue import Empty, Full, Queue
from select import select
from threading import BoundedSemaphore, Lock, Thread, Timer
from time import monotonic

_INIT = {"protocolVersion": 1, "clientCapabilities": {},
         "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"}}
_EOF = object()
_OVERFLOW = object()
PROXY_QUEUE_EVENTS = 64
PROXY_QUEUE_BYTES = 8 * 1024 * 1024
PROXY_LINE_CHARS = 4 * 1024 * 1024
log = logging.getLogger('agent.vibe_acp')


def log_ready(kind, started):
    log.info('Vibe ACP worker %s; ready in %.3fs (host pid=%d)', kind, monotonic() - started, os.getpid())


class Worker:
    def __init__(self, owner):
        self.owner = owner
        self.proc = owner._spawn()
        self.proxy = "--hermes-proxy-mode" in getattr(owner, "_acp_args", ())
        self.inbox = Queue(maxsize=PROXY_QUEUE_EVENTS if self.proxy else 0)
        self._inbox_lock = Lock()
        self._inbox_bytes = 0
        self._overflow = False
        self.stderr = deque(maxlen=16)
        self.ids = count(1)
        self.session = None
        self.idle_timer = None
        self.fd = self.proc.stdin.fileno()
        os.set_blocking(self.fd, False)
        # Proxy errors are deliberately not buffered (may carry private upstream details).
        self.errors = Thread(target=self._discard_errors if self.proxy else self._pump,
                             args=(self.proc.stderr,) if self.proxy else (self.proc.stderr, self.stderr.append), daemon=True)
        self.errors.start()
        Thread(target=self._read, daemon=True).start()

    @staticmethod
    def _discard_errors(pipe):
        with pipe:
            while pipe.read(4096):
                pass

    @staticmethod
    def _pump(pipe, sink):
        with pipe:
            for line in pipe:
                sink(line.rstrip())

    def _proxy_fail(self):
        with self._inbox_lock:
            if self._overflow:
                return
            self._overflow = True
            while True:
                try:
                    self.inbox.get_nowait()
                except Empty:
                    break
            self._inbox_bytes = 0
            self.inbox.put_nowait(_OVERFLOW)
        self.abort()

    def _proxy_enqueue(self, line):
        size = len(line.encode("utf-8")) if isinstance(line, str) else 0
        with self._inbox_lock:
            if self._overflow or self._inbox_bytes + size > PROXY_QUEUE_BYTES:
                return False
            try:
                self.inbox.put_nowait(line)
            except Full:
                return False
            self._inbox_bytes += size
            return True

    def _read(self):
        if not self.proxy:
            try:
                self._pump(self.proc.stdout, self.inbox.put)
            finally:
                self.inbox.put(_EOF)
            return
        try:
            with self.proc.stdout as pipe:
                while line := pipe.readline(PROXY_LINE_CHARS + 1):
                    if len(line) > PROXY_LINE_CHARS or not self._proxy_enqueue(line.rstrip()):
                        self._proxy_fail()
                        return
        finally:
            if not self._overflow and not self._proxy_enqueue(_EOF):
                self._proxy_fail()

    def abort(self):
        with suppress(OSError):
            self.proc.terminate()

    def close(self):
        self.owner._release_process(self.proc)
        self.proc.stdin.close()

    def _failed(self):
        if getattr(self, "proxy", False):
            return RuntimeError("Proxy ACP worker failed")
        self.errors.join(timeout=0.2)
        text = '\n'.join(self.stderr)
        return RuntimeError(self.owner.early_exit_error(text) or
                            f'{self.owner.label} worker exited: {text or self.proc.poll()}')

    def _write(self, data, deadline):
        payload = memoryview((json.dumps(data) + '\n').encode())
        while payload:
            remaining = deadline - monotonic()
            if remaining <= 0 or not select([], [self.fd], [], remaining)[1]:
                raise TimeoutError('Timed out writing to Vibe ACP')
            try:
                sent = os.write(self.fd, payload)
            except BlockingIOError:
                continue
            except BrokenPipeError as exc:
                raise self._failed() from exc
            payload = payload[sent:]

    def request(self, method, params, *, deadline, text_parts=None, stall_seconds=None):
        request_id = next(self.ids)
        progress_deadline = monotonic() + stall_seconds if stall_seconds else deadline
        self._write(dict(jsonrpc='2.0', id=request_id, method=method, params=params),
                    min(deadline, progress_deadline))
        while (remaining := min(deadline, progress_deadline) - monotonic()) > 0:
            try:
                line = self.inbox.get(timeout=remaining)
            except Empty:
                break
            if getattr(self, "proxy", False) and isinstance(line, str):
                with self._inbox_lock:
                    self._inbox_bytes = max(0, self._inbox_bytes - len(line.encode("utf-8")))
            if line is _OVERFLOW:
                raise RuntimeError("Proxy ACP response exceeded a bounded output limit")
            if line is _EOF:
                raise self._failed()
            msg = json.loads(line)
            notification = msg.get('method')
            if notification:
                if 'id' in msg:
                    self._write(dict(jsonrpc='2.0', id=msg['id'], error={
                        'code': -32601, 'message': 'Only Hermes may execute tools or access files',
                    }), min(deadline, progress_deadline))
                elif notification == 'session/update':
                    envelope = msg.get('params') or {}
                    update = envelope.get('update') or {}
                    kind = update.get('sessionUpdate')
                    text = (update.get('content') or {}).get('text')
                    if (envelope.get('sessionId') == params.get('sessionId') and isinstance(text, str)
                            and text and kind in ('agent_message_chunk', 'agent_thought_chunk')):
                        if stall_seconds:
                            progress_deadline = monotonic() + stall_seconds
                        if kind == 'agent_message_chunk' and text_parts is not None:
                            text_parts.append(text)
                continue
            if msg.get('id') == request_id:
                if 'error' in msg:
                    raise RuntimeError(self.owner._request_error(method, msg['error']))
                return msg.get('result')
        if progress_deadline < deadline:
            raise TimeoutError(f'Vibe ACP sent no completion progress for {stall_seconds:g}s')
        raise TimeoutError(f'Timed out waiting for Vibe ACP {method}')


class Pool:
    def __init__(self, *, limit=4, idle_seconds=3600):
        self.idle = OrderedDict()
        self.lock = Lock()
        self.active = BoundedSemaphore(limit)
        self.limit = limit
        self.idle_seconds = idle_seconds

    def _expire(self, key, worker, timer):
        with self.lock:
            if self.idle.get(key) is not worker or worker.idle_timer is not timer:
                return
            self.idle.pop(key)
        worker.close()

    def _stash(self, key, worker):
        previous = []
        with self.lock:
            if key in self.idle:
                previous.append(self.idle.pop(key))
            if len(self.idle) >= self.limit:
                previous.append(self.idle.popitem(last=False)[1])
            timer = Timer(self.idle_seconds, lambda: self._expire(key, worker, timer))
            timer.daemon = True
            worker.idle_timer = timer
            self.idle[key] = worker
            timer.start()
        for stale in previous:
            stale.idle_timer.cancel()
            stale.close()

    @contextmanager
    def lease(self, key, create, deadline, stream):
        if not self.active.acquire(timeout=max(0, deadline - monotonic())):
            raise TimeoutError('All Vibe ACP workers are busy')
        worker = None
        good = False
        started = monotonic()
        try:
            with self.lock:
                worker = self.idle.pop(key, None)
                if worker is not None:
                    worker.idle_timer.cancel()
            if worker is not None and worker.proc.poll() is not None:
                worker.close()
                worker = None
            reused = worker is not None
            if worker is None:
                worker = create()
            if stream is not None:
                stream.attach(worker.abort)
            # Fresh ACP session per lease: the process stays warm (no re-import, no
            # re-spawn) but no conversation state carries between turns, so the
            # prompt prefix stays byte-identical and server-side caching still hits.
            worker.request('initialize', _INIT, deadline=deadline)
            worker.session = worker.request('session/new', {
                'cwd': worker.owner._acp_cwd, 'mcpServers': [],
            }, deadline=deadline)
            if not (worker.session or {}).get('sessionId'):
                raise RuntimeError('Vibe ACP did not return a session ID')
            log_ready('reused' if reused else 'started', started)
            yield worker
            good = True
        finally:
            try:
                if worker is not None:
                    # Detach atomically before another request can borrow the child.
                    if stream is not None:
                        good = stream.detach() and good
                    if good and not getattr(worker, "_overflow", False) and worker.proc.poll() is None:
                        self._stash(key, worker)
                    else:
                        worker.close()
            finally:
                self.active.release()

    def close(self):
        with self.lock:
            workers = list(self.idle.values())
            self.idle.clear()
        for worker in workers:
            worker.idle_timer.cancel()
            worker.close()


POOL = Pool()
atexit.register(POOL.close)
