"""Incremental Vibe ACP deltas, with the final reply parsed by Hermes."""
from contextlib import suppress
from contextvars import copy_context
from queue import Empty, Full, Queue
from threading import Lock, Thread
from types import SimpleNamespace as NS

_END = object()


class LiveStream:
    def __init__(self, run, model, *, structured=False, bounded=False):
        self._structured = structured
        self._bounded = bounded
        self._queue = Queue(maxsize=4 if bounded else 0)
        self._lock = Lock()
        self._closed = False
        self._cancel = None
        self._model = model
        self._emitted = []
        self._space = ""
        self._hold = False
        context = copy_context()
        Thread(target=context.run, args=(self._produce, run), name="vibe-acp-stream", daemon=True).start()

    def _send(self, item):
        with self._lock:
            if not self._closed:
                try:
                    self._queue.put_nowait(item)
                except Full:
                    # Proxy emits at most two final chunks + END. Fail closed if its contract breaks.
                    self._drain()
                    self._queue.put_nowait(RuntimeError("Proxy completion output queue exceeded"))
                    self._queue.put_nowait(_END)

    def _produce(self, run):
        try:
            chunks = run(self)
            choice = chunks[0].choices[0]
            content = choice.delta.content or ""
            sent = "".join(self._emitted)
            if not content.startswith(sent):
                raise RuntimeError("Vibe ACP final text did not match streamed text")
            choice.delta.content = content[len(sent):] or None
            for chunk in chunks:
                self._send(chunk)
        except Exception as exc:
            self._send(exc)
        finally:
            with self._lock:
                self._cancel = None
            self._send(_END)

    def text(self, text):
        if self._bounded:
            return  # no partial payload before the complete raw identity proof
        # The shared ACP bridge recognizes both XML-wrapped and bare JSON
        # tool calls. Buffer from the first possible opener; the bridge will
        # remove tool markup and emit a structured call in the final chunk.
        if self._structured:
            self._emit_text(text)
            return
        if self._hold:
            return
        opening = min((i for i in (text.find("<"), text.find("{")) if i >= 0), default=-1)
        if opening >= 0:
            self._hold = True
            text = text[:opening]
        text = self._space + text if self._emitted else text.lstrip()
        visible = text.rstrip()
        self._space = text[len(visible):]
        self._emit_text(visible)

    def _emit_text(self, visible):
        if visible:
            self._emitted.append(visible)
            self._send(NS(model=self._model, usage=None, choices=[NS(
                index=0, delta=NS(content=visible), finish_reason=None,
            )]))

    def attach(self, cancel):
        with self._lock:
            if not self._closed:
                self._cancel = cancel
                return
        self._abort(cancel)

    def detach(self):
        """Release the cancellation callback before returning a leased process."""
        with self._lock:
            self._cancel = None
            return not self._closed

    @staticmethod
    def _abort(cancel):
        if cancel is not None:
            with suppress(OSError):
                cancel()

    def _drain(self):
        while True:
            try:
                self._queue.get_nowait()
            except Empty:
                return

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            cancel, self._cancel = self._cancel, None
            if self._bounded:
                self._drain()
            self._queue.put_nowait(_END)
        self._abort(cancel)

    def __iter__(self):
        return self

    def __next__(self):
        with self._lock:
            if self._closed:
                raise StopIteration
        item = self._queue.get()
        with self._lock:
            if self._closed:
                raise StopIteration
        if item is _END:
            self.close()
            raise StopIteration
        if isinstance(item, Exception):
            self.close()
            raise item
        return item


class StreamText(list):
    """A text sink with the same append contract as Hermes' ACP list."""

    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def append(self, text):
        super().append(text)
        self.stream.text(text)
