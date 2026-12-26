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


def _stamp(value):
    return [value.st_dev, value.st_ino, value.st_size, value.st_mode,
            value.st_mtime_ns, value.st_ctime_ns, value.st_uid]


def _private_shared_target(env, vibe, path, link):
    """Only the documented private-venv home -> same HOME/.vibe/.env link."""
    home = Path(env["HOME"])
    data = Path(env.get("XDG_DATA_HOME") or home / ".local/share")
    private = Path(env.get("HERMES_MISTRAL_ACP_VIBE_DIR") or data / "hermes-mistral-acp/vibe")
    if (vibe != private / "home" or home.resolve(strict=True) != home
            or (env.get("VIBE_HOME") and Path(env["VIBE_HOME"]) != vibe)):
        return None
    target = home / ".vibe" / ".env"
    if os.readlink(path) != str(target) or target.resolve(strict=True) != target:
        return None
    # The supported deployment has an owned, non-writable-to-others chain,
    # and both credential-containing directories must be private real dirs.
    for directory in (vibe, target.parent):
        relative = directory.relative_to(home)
        current = home
        for part in (None, *relative.parts):
            if part is not None:
                current /= part
            info = current.lstat()
            if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid()
                    or info.st_mode & 0o022):
                return None
        if directory.lstat().st_mode & 0o077:
            return None
    if _stamp(path.lstat()) != _stamp(link):
        return None
    return target


def _credential_snapshot(env):
    """Open the canonical regular file only; caller owns the returned descriptor."""
    vibe = _effective_vibe_home(env)
    if vibe is None:
        return None
    fd = None
    try:
        path = vibe / ".env"
        link = path.lstat()
        if link.st_uid != os.getuid():
            return None
        if stat.S_ISLNK(link.st_mode):
            target = _private_shared_target(env, vibe, path, link)
            if target is None:
                return None
        elif stat.S_ISREG(link.st_mode):
            target = path
        else:
            return None
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        info = os.fstat(fd)
        if (info.st_uid != os.getuid() or not stat.S_ISREG(info.st_mode)
                or info.st_mode & 0o077
                or (stat.S_ISLNK(link.st_mode) and (stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1))
                or _stamp(target.lstat()) != _stamp(info)
                or _stamp(path.lstat()) != _stamp(link)):
            return None
        # Verify the exact documented link again after opening the target.
        if stat.S_ISLNK(link.st_mode) and _private_shared_target(env, vibe, path, link) != target:
            return None
        identity = json.dumps(["native-static-v2", str(vibe), str(target), _stamp(link), _stamp(info)], separators=(",", ":"))
        generation = hashlib.sha256(identity.encode()).hexdigest()
        result = (generation, fd, _stamp(info))
        fd = None
        return result
    except (OSError, RuntimeError, ValueError, KeyError):
        return None
    finally:
        if fd is not None:
            os.close(fd)


def account_generation(env):
    """Opaque generation from pinned Vibe's native source metadata, not content."""
    result = _credential_snapshot(env)
    if result is None:
        return None
    generation, fd, _ = result
    os.close(fd)
    return generation


def native_static_key_matches(env, parser, generation, key_name):
    """Child-only eligibility check using Vibe's own dotenv parser, no token export.

    Native load_dotenv_values remains the credential authority. Compare its
    process value to the static parse of a race-checked, read-only descriptor.
    Never hash, cache, print, or return credential values.
    """
    snapshot = _credential_snapshot(env)
    if snapshot is None:
        return False
    current, fd, stamp = snapshot
    try:
        if current != generation or os.fstat(fd).st_size > MAX_PROOF_BYTES:
            return False
        with os.fdopen(os.dup(fd), "r", encoding="utf-8") as source:
            values = parser(stream=source, interpolate=False)
        if not isinstance(values, dict):
            return False
        if any(isinstance(value, str) and "${" in value for value in values.values()):
            return False  # dynamic expansion is not a proven static source
        key = values.get(key_name)
        return bool(isinstance(key, str) and key and key == env.get(key_name)
                    and _stamp(os.fstat(fd)) == stamp and account_generation(env) == generation)
    except (OSError, RuntimeError, ValueError, TypeError):
        return False
    finally:
        os.close(fd)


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
