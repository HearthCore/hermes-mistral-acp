"""Mistral's live model catalog, shared by the Vibe child (writer) and Hermes (reader).

The child fetches `GET /v1/models` with Vibe's own sign-in, keeps the chat models that can
call tools, and caches them here. Hermes reads the cache (no credentials) for the picker and
context windows. Pure stdlib: it runs in both Python environments.
"""
import hashlib
import json
import math
import stat
import os
from pathlib import Path
import tempfile
import time
import urllib.request

TTL_SECONDS = 600.0
PROFILE_ENV = "MISTRAL_ACP_CATALOG_PROFILE"
MAX_PROOF_BYTES = 1024 * 1024
EXCLUDED_CAPABILITIES = ("audio", "ocr", "embedding", "moderation", "classification")


def cache_path():
    root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(root) / "hermes-mistral-acp" / "models.json"


def select_chat_models(raw):
    """Tool-calling chat models from a `/v1/models` payload, one canonical id per underlying model.

    The API lists every alias (`*-latest`, dated ids) as its own row. Rows sharing a `name`
    are one model: keep the id equal to that name, else the shortest id.
    """
    groups = {}
    for item in raw if isinstance(raw, list) else []:
        caps = item.get("capabilities") or {}
        if (not isinstance(item.get("id"), str) or item.get("deprecation")
                or not caps.get("completion_chat") or not caps.get("function_calling")
                or any(caps.get(name) for name in EXCLUDED_CAPABILITIES)):
            continue
        groups.setdefault(item.get("name") or item["id"], []).append(item)
    models = []
    for name, rows in groups.items():
        row = next((r for r in rows if r["id"] == name), None) or min(rows, key=lambda r: (len(r["id"]), r["id"]))
        caps = row["capabilities"]
        context = row.get("max_context_length")
        models.append({
            "id": row["id"], "label": name,
            "context": context if isinstance(context, int) and context > 0 else None,
            "vision": bool(caps.get("vision")), "reasoning": bool(caps.get("reasoning")),
        })
    return sorted(models, key=lambda m: m["id"])


def read_cache(max_age=None):
    """Cached models, or None when absent, unreadable, or older than `max_age` seconds."""
    try:
        data = json.loads(cache_path().read_text())
        models, fetched = data["models"], float(data["fetched_at"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(models, list) or (max_age is not None and time.time() - fetched > max_age):
        return None
    return models


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def refresh(api_base, api_key, timeout=5.0, *, proof_env=None, proof_generation=None, force=False):
    """Models for `api_base`: the fresh cache, else a live fetch (cached), else a stale cache, else None."""
    if not force and (fresh := read_cache(TTL_SECONDS)) is not None:
        return fresh
    if api_key:
        try:
            request = urllib.request.Request(api_base.rstrip("/") + "/models", headers={
                "Authorization": f"Bearer {api_key}", "Accept": "application/json",
                "User-Agent": "hermes-mistral-acp"})
            # The explicit proxy refresh never follows redirects with the Vibe credential.
            open_request = urllib.request.build_opener(_NoRedirect()).open if force else urllib.request.urlopen
            with open_request(request, timeout=timeout) as response:
                models = select_chat_models(json.load(response).get("data"))
                exact_response = response.geturl() == request.full_url and response.status == 200
            if models:
                if not force:
                    _write_cache(models)
                if proof_env is not None and exact_response:
                    wrote = _write_proxy_catalog(proof_env, models, generation=proof_generation)
                    if force and not wrote:
                        _invalidate_proxy_catalog(proof_env)
                        return None
                if not force or (proof_env is not None and exact_response):
                    return models
        except (OSError, ValueError, AttributeError):
            pass
    if force and proof_env is not None:
        _invalidate_proxy_catalog(proof_env)
    return None if force else read_cache()


def _write_cache(models):
    path = cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
            json.dump({"fetched_at": time.time(), "models": models}, tmp)
        os.replace(tmp.name, path)
    except OSError:
        pass


def _effective_vibe_home(env):
    """Match the pinned launcher's private-venv rule and Vibe's default ~/.vibe."""
    home = env.get("HOME")
    if not home or not Path(home).is_absolute():
        return None
    data = Path(env.get("XDG_DATA_HOME") or Path(home) / ".local/share")
    private = Path(env.get("HERMES_MISTRAL_ACP_VIBE_DIR") or data / "hermes-mistral-acp/vibe")
    vibe = env.get("VIBE_HOME")
    if not vibe and os.access(private / "bin/python", os.X_OK) and (private / "home").is_dir():
        vibe = private / "home"
    vibe = Path(vibe or Path(home) / ".vibe")
    if not vibe.is_absolute():
        return None
    try:
        return vibe.resolve(strict=True)
    except (OSError, RuntimeError):
        return None


def account_generation(env):
    """Opaque local generation from pinned Vibe's native GLOBAL_ENV_FILE metadata only.

    Never open/read/hash credential content. The child strips inherited MISTRAL_API_KEY
    and Vibe 2.24.5's native load_dotenv_values reads VIBE_HOME/.env, with explicit env
    taking precedence. A regular, owner-only file (or owner-owned symlink to one) is
    the one credential source this proxy can prove; FIFO/keyring-only/unknown fail closed.
    """
    vibe = _effective_vibe_home(env)
    if vibe is None:
        return None
    try:
        path = vibe / ".env"
        link = path.lstat()
        target = path.resolve(strict=True)
        info = target.stat()
        if (link.st_uid != os.getuid() or info.st_uid != os.getuid()
                or not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077
                or not (stat.S_ISREG(link.st_mode) or stat.S_ISLNK(link.st_mode))):
            return None
        def stamp(value):
            return [value.st_dev, value.st_ino, value.st_size, value.st_mode,
                    value.st_mtime_ns, value.st_ctime_ns, value.st_uid]
        identity = json.dumps([str(vibe), str(target), stamp(link), stamp(info)], separators=(",", ":"))
        return hashlib.sha256(identity.encode()).hexdigest()
    except (OSError, RuntimeError):
        return None


def proxy_catalog_path(env):
    """Private evidence keyed by exact local profile and effective launcher Vibe home."""
    profile = env.get(PROFILE_ENV)
    home = env.get("HOME")
    vibe = _effective_vibe_home(env)
    if not profile or not home or vibe is None or not Path(profile).is_absolute():
        return None
    cache = Path(env.get("XDG_CACHE_HOME") or Path(home) / ".cache")
    if not cache.is_absolute():
        return None
    try:
        binding = json.dumps([str(Path(profile).resolve()), str(vibe)], separators=(",", ":"))
    except (OSError, RuntimeError):
        return None
    identity = hashlib.sha256(binding.encode()).hexdigest()
    return cache / "hermes-mistral-acp" / "proxy-evidence" / (identity + ".json")

def _private_dir(path):
    info = path.lstat()
    return (stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
            and not info.st_mode & 0o077 and path.resolve() == path)


def read_proxy_catalog(env):
    """Recent, scoped, successful authenticated catalog observation; no network or stale fallback."""
    path = proxy_catalog_path(env)
    generation = account_generation(env)
    if path is None or generation is None:
        return None
    try:
        if not _private_dir(path.parent):
            return None
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "r") as source:
            info = os.fstat(source.fileno())
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o077 or info.st_size > MAX_PROOF_BYTES):
                return None
            record = json.loads(source.read(MAX_PROOF_BYTES + 1))
        age = time.time() - record["fetched_at"]
        models = record["models"]
        if (record.get("generation") != generation or account_generation(env) != generation
                or not math.isfinite(age) or not 0 <= age <= TTL_SECONDS or not isinstance(models, list)):
            return None
        if not models or any(not isinstance(m, dict) or not isinstance(m.get("id"), str)
                             or not m["id"] or type(m.get("vision")) is not bool for m in models):
            return None
        if len({m["id"] for m in models}) != len(models):
            return None
        return models
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None


def _write_proxy_catalog(env, models, *, generation=None):
    """Write only from a new successful Vibe-authenticated catalog fetch, never stale cache data."""
    path = proxy_catalog_path(env)
    if path is None or generation is None or account_generation(env) != generation:
        return
    temp = None
    try:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        if not _private_dir(path.parent):
            return
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
            temp = out.name
            json.dump({"fetched_at": time.time(), "generation": generation, "models": models}, out, allow_nan=False)
        if account_generation(env) != generation:
            return
        os.replace(temp, path)
        temp = None
        return True
    except (OSError, ValueError, TypeError, RuntimeError):
        pass
    finally:
        if temp is not None:
            try:
                os.unlink(temp)
            except OSError:
                pass


def _invalidate_proxy_catalog(env):
    path = proxy_catalog_path(env)
    if path is not None:
        try:
            if _private_dir(path.parent):
                path.unlink(missing_ok=True)
        except (OSError, RuntimeError):
            pass
