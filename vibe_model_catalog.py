"""Mistral's live model catalog, shared by the Vibe child (writer) and Hermes (reader).

The child fetches `GET /v1/models` with Vibe's own sign-in, keeps the chat models that can
call tools, and caches them here. Hermes reads the cache (no credentials) for the picker and
context windows. Pure stdlib: it runs in both Python environments.
"""
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.request

TTL_SECONDS = 600.0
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


def refresh(api_base, api_key, timeout=5.0):
    """Models for `api_base`: the fresh cache, else a live fetch (cached), else a stale cache, else None."""
    if (fresh := read_cache(TTL_SECONDS)) is not None:
        return fresh
    if api_key:
        try:
            request = urllib.request.Request(api_base.rstrip("/") + "/models", headers={
                "Authorization": f"Bearer {api_key}", "Accept": "application/json",
                "User-Agent": "hermes-mistral-acp"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                models = select_chat_models(json.load(response).get("data"))
            if models:
                _write_cache(models)
                return models
        except (OSError, ValueError, AttributeError):
            pass
    return read_cache()


def _write_cache(models):
    path = cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
            json.dump({"fetched_at": time.time(), "models": models}, tmp)
        os.replace(tmp.name, path)
    except OSError:
        pass
