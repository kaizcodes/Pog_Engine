"""Client for a hosted, OpenAI-compatible /chat/completions endpoint.

The API key comes from POG_API_KEY or from the Windows Credential Manager. It is
never written to a file, and no ApiError message ever holds it.
"""

import ctypes
import hashlib
import json
import os
import re
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass
from urllib.parse import urlsplit

import requests

KEY_ENV = "POG_API_KEY"
JUDGE_KEY_ENV = "POG_JUDGE_API_KEY"
USAGE = {"requests": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "cost": 0.0,
         "blocked": 0, "reused_replies": 0}

_OPENAI_HOST = "api.openai.com"
_OPENROUTER_HOST = "openrouter.ai"
_ANTHROPIC_HOST = "api.anthropic.com"
_LOOPBACK_HOSTS = ("localhost", "127.0.0.1", "::1")
_NETLOC = re.compile(r"(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9._-]+)(:[0-9]*)?")

_MAX_ATTEMPTS = 4
_RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
_MAX_RETRY_AFTER = 60
_BLOCK_CODES = frozenset({"content_filter", "content_policy_violation"})
_REASONING_ALLOWANCE = 8000
_MAX_PROVIDER_MESSAGE = 300
_PROBE_TIMEOUT = 15

_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168


class ApiError(Exception):
    """Fatal; str(exc) is safe to print and never holds the key."""


@dataclass
class Reply:
    text: str
    finish_reason: str
    blocked: bool


# --- URL ---------------------------------------------------------------------

def validate_base_url(base_url, name="API_BASE_URL"):
    """Return the normalised base URL without a trailing slash, or raise ApiError.

    The messages never quote the URL: a key pasted into it must not be echoed.
    """
    text = base_url.strip() if isinstance(base_url, str) else ""
    if not text:
        raise ApiError(f"{name} is empty; set it to something like https://api.openai.com/v1")
    invalid = f"{name} is not a valid URL; set it to something like https://api.openai.com/v1"
    # URL parsers disagree about backslashes and unprintable characters.
    if "\\" in text or any(not "!" <= char <= "~" for char in text):
        raise ApiError(invalid)
    if "?" in text or "#" in text:
        raise ApiError("API_BASE_URL must not contain a query or fragment; remove everything from ? or #")
    try:
        parts = urlsplit(text)
        host = parts.hostname
        parts.port  # raises ValueError for a bad port
    except ValueError:
        parts = host = None
    if parts is None or parts.scheme not in ("http", "https") or not host:
        raise ApiError(invalid)
    if "@" in parts.netloc:
        raise ApiError("API_BASE_URL must not contain a user name or password; save the key separately")
    if not _NETLOC.fullmatch(parts.netloc):
        raise ApiError(invalid)
    if parts.scheme == "http" and host not in _LOOPBACK_HOSTS:
        raise ApiError(f"{name} must use https (http is allowed only for localhost, 127.0.0.1 and ::1)")
    return f"{parts.scheme}://{parts.netloc.lower().rstrip(':')}{parts.path.rstrip('/')}"


def host_of(base_url):
    """Return the host of the URL, with the port if the URL has one."""
    return urlsplit(validate_base_url(base_url)).netloc


def _hostname(base_url):
    return urlsplit(validate_base_url(base_url)).hostname


def is_decisions_endpoint(base_url):
    """True when the address is an OpenRouter Decisions API endpoint."""
    try:
        return validate_base_url(base_url).endswith("/decisions")
    except ApiError:
        return False


# --- Key ---------------------------------------------------------------------

class _CREDENTIALW(ctypes.Structure):
    _fields_ = [
        ("Flags", wintypes.DWORD),
        ("Type", wintypes.DWORD),
        ("TargetName", wintypes.LPWSTR),
        ("Comment", wintypes.LPWSTR),
        ("LastWritten", wintypes.FILETIME),
        ("CredentialBlobSize", wintypes.DWORD),
        ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
        ("Persist", wintypes.DWORD),
        ("AttributeCount", wintypes.DWORD),
        ("Attributes", ctypes.c_void_p),
        ("TargetAlias", wintypes.LPWSTR),
        ("UserName", wintypes.LPWSTR),
    ]


def _advapi32():
    """Return advapi32 with the credential functions declared, or None off Windows."""
    if sys.platform != "win32":
        return None
    try:
        lib = ctypes.WinDLL("advapi32", use_last_error=True)
        lib.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIALW), wintypes.DWORD]
        lib.CredWriteW.restype = wintypes.BOOL
        lib.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                  ctypes.POINTER(ctypes.POINTER(_CREDENTIALW))]
        lib.CredReadW.restype = wintypes.BOOL
        lib.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        lib.CredDeleteW.restype = wintypes.BOOL
        lib.CredFree.argtypes = [ctypes.c_void_p]
        lib.CredFree.restype = None
    except (OSError, AttributeError):
        return None
    return lib


def _target(base_url):
    return f"PogEngine/{host_of(base_url)}"


def _clean_key(key):
    key = key.strip() if isinstance(key, str) else ""
    if not key or any(not "!" <= char <= "~" for char in key):
        raise ApiError("The API key must be printable ASCII without spaces; enter or save it again")
    return key


def load_key(base_url, env=KEY_ENV):
    """Return the key from the environment variable, else the stored one for this host, else None."""
    from_env = os.environ.get(env, "").strip()
    if from_env:
        return _clean_key(from_env)
    target = _target(base_url)
    lib = _advapi32()
    if lib is None:
        return None
    pointer = ctypes.POINTER(_CREDENTIALW)()
    if not lib.CredReadW(target, _CRED_TYPE_GENERIC, 0, ctypes.byref(pointer)):
        return None
    try:
        credential = pointer.contents
        blob = ctypes.string_at(credential.CredentialBlob, credential.CredentialBlobSize)
    finally:
        lib.CredFree(pointer)
    if not blob:
        return None
    # errors="replace": a UnicodeDecodeError would carry the blob; _clean_key rejects the result.
    return _clean_key(blob.decode("utf-8", errors="replace"))


def save_key(base_url, key):
    """Store the key in Windows Credential Manager for this host."""
    target = _target(base_url)
    blob = _clean_key(key).encode("ascii")
    lib = _advapi32()
    if lib is None:
        raise ApiError(f"Saving a key needs Windows Credential Manager; set {KEY_ENV} instead")
    buffer = (ctypes.c_ubyte * len(blob)).from_buffer_copy(blob)
    credential = _CREDENTIALW(
        Type=_CRED_TYPE_GENERIC,
        TargetName=target,
        CredentialBlobSize=len(blob),
        CredentialBlob=ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)),
        Persist=_CRED_PERSIST_LOCAL_MACHINE,
        UserName="PogEngine",
    )
    if not lib.CredWriteW(ctypes.byref(credential), 0):
        raise ApiError(f"Windows could not save the key (error {ctypes.get_last_error()}); "
                       f"set {KEY_ENV} instead")


def delete_key(base_url):
    """Remove the stored key for this host; no error if there is none."""
    target = _target(base_url)
    lib = _advapi32()
    if lib is None:
        return
    if not lib.CredDeleteW(target, _CRED_TYPE_GENERIC, 0):
        error = ctypes.get_last_error()
        if error != _ERROR_NOT_FOUND:
            raise ApiError(f"Windows could not remove the saved key (error {error})")


# --- Requests ----------------------------------------------------------------

class _Bearer(requests.auth.AuthBase):
    """Adds the Authorization header inside the request call.

    Passing it as `auth` also stops requests replacing the header from a netrc file.
    """

    def __init__(self, key):
        self._key = key

    def __call__(self, request):
        request.headers["Authorization"] = "Bearer " + self._key
        return request


class _AnthropicKey(_Bearer):
    """Claude's chat address takes a Bearer key, but its model list does not."""

    def __call__(self, request):
        request.headers["x-api-key"] = self._key
        request.headers["anthropic-version"] = "2023-06-01"
        return request


def _proxies(url):
    # http is loopback only; a proxy would carry the key off this PC in clear text.
    return {"http": None, "all": None} if url.startswith("http://") else None


def _has_cache_controls(model):
    """GPT-5.6 and later bill cache writes at 1.25x and let a request choose what to cache."""
    match = re.search(r"\bgpt-(\d+)(?:\.(\d+))?", model)
    return bool(match) and (int(match[1]), int(match[2] or 0)) >= (5, 6)


def _cached_messages(host, model, shared, instructions):
    """One user message: text that several calls share first, then what differs.

    Providers reuse a prompt only from its start, so the shared part must lead.
    """
    marker = None
    if host in (_OPENAI_HOST, _OPENROUTER_HOST) and _has_cache_controls(model):
        marker = {"prompt_cache_breakpoint": {"mode": "explicit"}}
    elif host == _OPENROUTER_HOST and model.startswith("anthropic/"):
        marker = {"cache_control": {"type": "ephemeral"}}
    if marker is None:  # plain text: cached automatically where the host supports it
        return [{"role": "user", "content": f"{shared}\n\n{instructions}"}]
    return [{"role": "user", "content": [{"type": "text", "text": shared, **marker},
                                         {"type": "text", "text": instructions}]}]


def _build_body(base_url, model, messages, max_tokens, effort="none", shared=None, flex=False):
    """Return the request body for this host. Pure: sends nothing."""
    host = _hostname(base_url)
    if shared:
        messages = _cached_messages(host, model, shared, messages[-1]["content"])
    effort = effort or "none"
    reasoning = effort != "none"
    limit = max_tokens + _REASONING_ALLOWANCE if reasoning else max_tokens
    body = {"model": model, "messages": messages, "stream": False}
    if host == _OPENAI_HOST:
        body.update(max_completion_tokens=limit, reasoning_effort=effort, store=False)
    elif host == _OPENROUTER_HOST:
        body.update(max_tokens=limit, reasoning={"effort": effort},
                    provider={"data_collection": "deny"})
    elif host == _ANTHROPIC_HOST:
        # Current Claude models think by default, whatever the effort says, and
        # refuse a request that sets the temperature.
        body["max_tokens"] = max_tokens + _REASONING_ALLOWANCE
        return body
    else:
        body["max_tokens"] = limit
        # Always sent, also for "none": without it a reasoning model on a
        # generic host keeps thinking by default and spends max_tokens before
        # it writes any answer (empty content with finish_reason "length").
        body["reasoning_effort"] = effort
    if not reasoning:
        body["temperature"] = 0
    if host in (_OPENAI_HOST, _OPENROUTER_HOST) and _has_cache_controls(model):
        # Cache only the marked text; by default every prompt pays the write price.
        body["prompt_cache_options"] = {"mode": "explicit"}
    if flex and host == _OPENAI_HOST:
        body["service_tier"] = "flex"
    return body


def _json_of(response):
    try:
        return response.json()
    except Exception:
        return None


def _error_of(data):
    """Return the provider's `error` as a dict, or None."""
    if isinstance(data, list):
        data = next((item for item in data if isinstance(item, dict) and item.get("error")), None)
    if not isinstance(data, dict):
        return None
    error = data.get("error")
    if not error:
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            error = choices[0].get("error")
    if not error:
        return None
    return error if isinstance(error, dict) else {"message": error}


def _provider_message(data, error, key):
    """The provider's message, on one line, key redacted, cut to length."""
    if error is not None:
        message = error.get("message")
    elif isinstance(data, dict):
        message = data.get("message") or data.get("detail")
    else:
        message = None
    if not isinstance(message, str):
        return ""
    message = "".join(char for char in " ".join(message.split()) if char.isprintable())
    # Redact before cutting, so a key that straddles the limit cannot leak in part.
    return message.replace(key, "[key redacted]")[:_MAX_PROVIDER_MESSAGE]


def _status_of(code):
    """An HTTP status given as an error code (int or digit string), else None."""
    try:
        status = int(str(code))
    except ValueError:
        return None
    return status if 100 <= status <= 599 else None


def _fatal_message(status, detail, key_env=KEY_ENV):
    if status == 401:
        return f"API key rejected (HTTP 401); save a new key or check {key_env}"
    if status == 402:
        return "The API account is out of credit (HTTP 402)"
    if status == 404:
        return "Model or URL not found (HTTP 404); check API_MODEL and API_BASE_URL"
    head = "The API reply held an error" if status is None else f"API request failed (HTTP {status})"
    return f"{head}: {detail}" if detail else head


def _parse_reply(data):
    """Return a Reply from a 200 body, or None when the body is unreadable."""
    choices = data.get("choices") if isinstance(data, dict) else None
    if not (isinstance(choices, list) and choices and isinstance(choices[0], dict)):
        return None
    reason = choices[0].get("finish_reason")
    reason = reason if isinstance(reason, str) else ""
    message = choices[0].get("message")
    if reason == "content_filter" or (isinstance(message, dict) and message.get("refusal")):
        return Reply("", reason, True)
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if content is None:
        content = ""
    elif isinstance(content, list):
        content = "".join(
            part["text"] for part in content
            if isinstance(part, dict) and part.get("type") in (None, "text", "output_text")
            and isinstance(part.get("text"), str)
        )
    if not isinstance(content, str):
        return None
    return Reply(content, reason, False)


def _add_usage(data):
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return
    # Decisions API replies report input_tokens/output_tokens; chat completions
    # use prompt_tokens/completion_tokens. Fold both into the same totals.
    prompt = usage.get("prompt_tokens")
    if prompt is None:
        prompt = usage.get("input_tokens")
    completion = usage.get("completion_tokens")
    if completion is None:
        completion = usage.get("output_tokens")
    for name, value in (("prompt_tokens", prompt), ("completion_tokens", completion), ("cost", usage.get("cost"))):
        if type(value) in (int, float) and 0 <= value < 1e15:
            USAGE[name] += value
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        details = usage.get("input_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if type(cached) is int and 0 <= cached < 1e15:
        USAGE["cached_tokens"] += cached


def _retry_delay(retry_after, attempt):
    try:
        seconds = float(retry_after)
    except (TypeError, ValueError):
        seconds = -1.0
    if seconds >= 0:  # False for NaN too
        return min(seconds, _MAX_RETRY_AFTER)
    return 2 ** attempt


def _post(url, body, key, timeout):
    """Send one POST. Return (response, None, False) or (None, exception name, retryable).

    The exception itself is dropped here: it can hold the request and its headers.
    """
    try:
        response = requests.post(url, json=body, auth=_Bearer(key), timeout=timeout,
                                 allow_redirects=False, proxies=_proxies(url))
    except (requests.ConnectionError, requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ContentDecodingError) as exc:
        return None, type(exc).__name__, True
    except Exception as exc:
        return None, type(exc).__name__, False
    return response, None, False


def _saved_reply_path(replies_dir, base, body):
    # service_tier changes the price, not the question.
    question = {name: value for name, value in body.items() if name != "service_tier"}
    text = json.dumps([base, question], sort_keys=True)
    return os.path.join(replies_dir, hashlib.sha256(text.encode("utf-8")).hexdigest()[:32] + ".json")


def _load_saved_reply(path):
    try:
        with open(path, encoding="utf-8") as file:
            saved = json.load(file)
        return Reply(saved["text"], saved["finish_reason"], False)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_reply(path, reply):
    """Best effort: failing to save only means paying again next time."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as file:
            json.dump({"text": reply.text, "finish_reason": reply.finish_reason}, file)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def _load_saved_answers(path):
    try:
        with open(path, encoding="utf-8") as file:
            saved = json.load(file)
        answers = saved["answers"]
        return answers if isinstance(answers, dict) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_answers(path, answers):
    """Best effort: failing to save only means asking again next time."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as file:
            json.dump({"answers": answers}, file)
        os.replace(path + ".tmp", path)
    except OSError:
        pass


def chat(base_url, model, messages, max_tokens, *, effort="none", timeout=600,
         max_requests=300, sleep=time.sleep, shared=None, flex=False,
         replies_dir=None, reuse=True, key_env=KEY_ENV):
    """Send one chat completion and return a Reply; raise ApiError when it cannot.

    shared: long text that several calls have in common. It goes in front of the
    last message, where providers can reuse it at a lower price.
    replies_dir: finished replies are saved here (never the prompt or the key), and
    the same question is answered from there without a request if reuse is true.
    key_env: environment variable tried before the stored key for this host.
    """
    base = validate_base_url(base_url)
    key = load_key(base, key_env)
    if not key:
        raise ApiError(f"No API key for {host_of(base)}; save one in the settings window or set {key_env}")
    url = base + "/chat/completions"
    body = _build_body(base, model, messages, max_tokens, effort, shared, flex)
    saved_path = _saved_reply_path(replies_dir, base, body) if replies_dir else None
    if saved_path and reuse:
        saved = _load_saved_reply(saved_path)
        if saved:
            USAGE["reused_replies"] += 1
            return saved

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if USAGE["requests"] >= max_requests:
            raise ApiError(f"Request limit of {max_requests} reached; raise API_MAX_REQUESTS "
                           "if this run really needs more")
        USAGE["requests"] += 1
        response, failure, retry = _post(url, body, key, timeout)
        retry_after = None
        if response is None:
            if not retry:
                raise ApiError(f"API request could not be sent ({failure})") from None
        else:
            status = response.status_code
            if 300 <= status < 400:
                raise ApiError(f"The server answered HTTP {status} with a redirect, which is not "
                               "followed; check API_BASE_URL")
            data = _json_of(response)
            _add_usage(data)
            error = _error_of(data)
            words = set()
            if error is not None:
                words = {word for word in (error.get("code"), error.get("type")) if isinstance(word, str)}
            reply = None
            if words & _BLOCK_CODES:
                reply = Reply("", "content_filter", True)
            elif status == 200 and error is None:
                reply = _parse_reply(data)

            if reply is not None:
                if reply.blocked:
                    USAGE["blocked"] += 1
                    return Reply("", reply.finish_reason.replace(key, "[key redacted]"), True)
                if not reply.text.strip() and reply.finish_reason == "length":
                    raise ApiError("The model used its whole output budget before answering; set "
                                   "API_REASONING_EFFORT to none or pick another model")
                reply = Reply(reply.text.replace(key, "[key redacted]"),
                              reply.finish_reason.replace(key, "[key redacted]"), False)
                if saved_path and reply.text.strip() and reply.finish_reason != "length":
                    _save_reply(saved_path, reply)
                return reply

            if status == 200 and error is None:
                failure = "unreadable reply"
            else:
                if status == 200:
                    status = _status_of(error.get("code"))
                detail = _provider_message(data, error, key)
                if "flex_unavailable" in words and body.pop("service_tier", None):
                    continue  # not billed; ask again at the normal price
                if "insufficient_quota" in words:
                    raise ApiError("The API account is out of quota (insufficient_quota); "
                                   "check its billing")
                if status not in _RETRY_STATUSES:
                    raise ApiError(_fatal_message(status, detail, key_env))
                failure = f"HTTP {status}: {detail}" if detail else f"HTTP {status}"
                retry_after = response.headers.get("Retry-After")

        if attempt < _MAX_ATTEMPTS:
            sleep(_retry_delay(retry_after, attempt))

    raise ApiError(f"API request failed after {_MAX_ATTEMPTS} attempts ({failure})") from None


def decide(base_url, model, state, questions, *, timeout=600, max_requests=300,
           sleep=time.sleep, replies_dir=None, reuse=True, key_env=KEY_ENV):
    """Send one OpenRouter Decisions API request and return its `answers` dict.

    The endpoint may be given either as the full .../decisions address or as
    its .../v1 base. Raises ApiError when the provider cannot answer; the
    error never includes the key. Same usage counters and reply cache as
    chat().
    """
    base = validate_base_url(base_url)
    if not base.endswith("/decisions"):
        base += "/decisions"
    if not isinstance(model, str) or not model.strip():
        raise ApiError("Set JUDGE_API_MODEL to a model name")
    if not isinstance(state, str) or not isinstance(questions, dict) or not questions:
        raise ApiError("The Decisions API request needs state text and a questions map")
    key = load_key(base, key_env)
    if not key:
        raise ApiError(f"No API key for {host_of(base)}; save one in the settings window or set {key_env}")
    body = {"model": model.strip(), "state": state, "questions": questions}
    saved_path = _saved_reply_path(replies_dir, base, body) if replies_dir else None
    if saved_path and reuse:
        saved = _load_saved_answers(saved_path)
        if saved is not None:
            USAGE["reused_replies"] += 1
            return saved

    for attempt in range(1, _MAX_ATTEMPTS + 1):
        if USAGE["requests"] >= max_requests:
            raise ApiError(f"Request limit of {max_requests} reached; raise API_MAX_REQUESTS "
                           "if this run really needs more")
        USAGE["requests"] += 1
        response, failure, retry = _post(base, body, key, timeout)
        retry_after = None
        if response is None:
            if not retry:
                raise ApiError(f"API request could not be sent ({failure})") from None
        else:
            status = response.status_code
            if 300 <= status < 400:
                raise ApiError(f"The server answered HTTP {status} with a redirect, which is not "
                               "followed; check JUDGE_API_BASE_URL")
            data = _json_of(response)
            _add_usage(data)
            error = _error_of(data)
            answers = data.get("answers") if isinstance(data, dict) else None
            if status == 200 and error is None and isinstance(answers, dict):
                if saved_path and answers:
                    _save_answers(saved_path, answers)
                return answers
            if status == 200 and error is None:
                failure = "unreadable reply"
            else:
                if status == 200:
                    status = _status_of(error.get("code"))
                detail = _provider_message(data, error, key)
                if status not in _RETRY_STATUSES:
                    raise ApiError(_fatal_message(status, detail, key_env))
                failure = f"HTTP {status}: {detail}" if detail else f"HTTP {status}"
                retry_after = response.headers.get("Retry-After")
        if attempt < _MAX_ATTEMPTS:
            sleep(_retry_delay(retry_after, attempt))

    raise ApiError(f"API request failed after {_MAX_ATTEMPTS} attempts ({failure})") from None


def readiness_problem(base_url, model, probe=True, key_env=KEY_ENV, url_name="API_BASE_URL", model_name="API_MODEL"):
    """Return None when ready, else a one-line fix. Makes free requests only."""
    try:
        base = validate_base_url(base_url, url_name)
        if not isinstance(model, str) or not model.strip():
            return f"Set {model_name} to a model name"
        key = load_key(base, key_env)
    except ApiError as exc:
        return str(exc)
    if not key:
        return f"No API key for {host_of(base)}; save one in the settings window or set {key_env}"
    openrouter = _hostname(base) == _OPENROUTER_HOST
    if openrouter and "/" not in model:
        return f"OpenRouter model names look like vendor/model; change {model_name}"
    if not probe:
        return None
    if openrouter:
        # OpenRouter's model list is public, so only /key tests the key there.
        # A Decisions endpoint is /v1/decisions; /key lives on the /v1 base.
        root = base[:-len("/decisions")] if base.endswith("/decisions") else base
        url = root + "/key"
    elif base.endswith("/decisions"):
        return None  # no cheap GET probe for a non-OpenRouter decisions endpoint
    else:
        url = base + "/models"
    try:
        auth = _AnthropicKey(key) if _hostname(base) == _ANTHROPIC_HOST else _Bearer(key)
        status = requests.get(url, auth=auth, timeout=_PROBE_TIMEOUT,
                              allow_redirects=False, proxies=_proxies(url)).status_code
    except Exception:
        return None
    # Not 403: a key limited to chat requests may not be allowed to list models.
    if status == 401:
        return f"API key rejected (HTTP 401); save a new key or check {key_env}"
    return None
