"""Checks and rates clips with a hosted decision model: TypeSafe Jev or Nace Drex.

Both take typed questions over the same POST /systemone request and answer with
probabilities instead of text. They can judge clips but cannot find them, so
discovery stays on the LLM backend. Keys are stored the way llm_api stores them.
"""

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import llm_api
from llm_api import ApiError


@dataclass(frozen=True)
class Service:
    name: str
    base_url: str
    key_env: str
    model_setting: str


SERVICES = {
    "jev": Service("TypeSafe Jev", "https://api.typesafe.ai/v1", "TYPESAFE_API_KEY", "JEV_MODEL"),
    "nace": Service("Nace Drex", "https://console.nace.ai/v1", "NACE_API_KEY", "NACE_MODEL"),
}

# (requests per minute, requests at once). Nace allows 120/8 on the free tier and
# 1200/16 on the paid one (console.nace.ai/docs/drex/reference/limits); staying a
# little below means a request is never refused. TypeSafe publishes no numbers,
# so only the count at once is limited there.
_NACE_LIMITS = {"free": (115, 8), "paid": (1150, 16)}
_JEV_LIMITS = (float("inf"), 8)

# The default pool of 150 clips is then 30 requests, so the free tier never has to
# wait. One clip per request was no more accurate, and Drex Max refused requests
# with 25 clips.
CLIPS_PER_REQUEST = 5

_MAX_ATTEMPTS = 4
_TIMEOUT = 60

# Weight in the rating, question. Short yes/no questions ranked real clips better
# than one "how good is this clip" scale.
_SUPPORT = "Does the transcript support what the title and reason claim happened?"
_QUESTIONS = {
    "support": (0.10, _SUPPORT),
    "alone": (0.25, "Can a viewer who does not know the streamer or the game understand this moment "
                    "from the transcript alone?"),
    "hook": (0.25, "Does something surprising, funny, tense or emotional clearly happen in the transcript?"),
    "quote": (0.20, "Does the transcript contain a line that is funny, memorable or quotable?"),
    "emotion": (0.20, "Does the speaker show strong emotion such as shock, laughter, anger, excitement "
                      "or embarrassment?"),
    "empty": (-0.30, "Is the transcript mostly singing, one repeated phrase, or talk with no clear point?"),
}


@dataclass(frozen=True)
class Verdict:
    support: float  # 0-1: how likely the transcript backs the title and reason
    rating: float   # -0.3 to 1: how good a standalone clip it is


class _Pace:
    """Holds requests back so the account's rate limit is never reached."""

    def __init__(self, per_minute, at_once, clock=time.monotonic, sleep=time.sleep):
        self._per_minute = per_minute
        self._slots = threading.Semaphore(at_once)
        self._starts = deque()
        self._lock = threading.Lock()
        self._clock, self._sleep = clock, sleep

    def __enter__(self):
        self._slots.acquire()
        while True:
            with self._lock:
                now = self._clock()
                while self._starts and now - self._starts[0] >= 60:
                    self._starts.popleft()
                if len(self._starts) < self._per_minute:
                    self._starts.append(now)
                    return self
                wait = max(0.01, 60 - (now - self._starts[0]))
            self._sleep(wait)

    def __exit__(self, *_exc):
        self._slots.release()


# One per service and plan for the whole process, so that the check at the start
# and the stages after it share the same minute.
_paces = {}


def _pace_for(service_id, plan):
    limits = _JEV_LIMITS if service_id == "jev" else _NACE_LIMITS.get(plan, _NACE_LIMITS["free"])
    return _paces.setdefault((service_id, limits), _Pace(*limits))


def _request_body(model, clips):
    return {
        "model": model,
        "state": {f"clip {number}": clip for number, clip in enumerate(clips, start=1)},
        "questions": {
            f"{name}_{number}": {"type": "noul", "instructions": f"About clip {number} only: {question}"}
            for number in range(1, len(clips) + 1)
            for name, (_weight, question) in _QUESTIONS.items()
        },
    }


def _parse_verdicts(data, count):
    """One Verdict per clip, or None when the reply lacks an answer."""
    try:
        verdicts = []
        for number in range(1, count + 1):
            answers = {name: float(data["answers"][f"{name}_{number}"]["noul"]) for name in _QUESTIONS}
            if not all(0 <= value <= 1 for value in answers.values()):
                return None
            rating = sum(weight * answers[name] for name, (weight, _question) in _QUESTIONS.items())
            verdicts.append(Verdict(answers["support"], rating))
        return verdicts
    except (KeyError, TypeError, ValueError):
        return None


def _refusal(service, model, status, detail):
    if status == 401:
        return f"{service.name} rejected the API key; save a new one or check {service.key_env}"
    if status == 402:
        return f"The {service.name} account is out of credit"
    message = f"{service.name} refused the request (HTTP {status}, model {model!r}, setting {service.model_setting})"
    return f"{message}: {detail}" if detail else message


def _ask(service, key, model, clips, pace, sleep):
    """Send one request. Return (verdicts, model that answered, input tokens)."""
    body = _request_body(model, clips)
    failure = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        with pace:
            response, failure, retry = llm_api._post(service.base_url + "/systemone", body, key, _TIMEOUT)
        retry_after = None
        if response is None:
            if not retry:
                raise ApiError(f"The request to {service.name} could not be sent ({failure})")
        else:
            status, data = response.status_code, llm_api._json_of(response)
            verdicts = _parse_verdicts(data, len(clips)) if status == 200 else None
            if verdicts:
                tokens = (data.get("usage") or {}).get("input_tokens")
                return verdicts, str(data.get("model") or model), tokens if type(tokens) is int else 0
            if status != 200 and status not in llm_api._RETRY_STATUSES:
                detail = llm_api._provider_message(data, llm_api._error_of(data), key)
                raise ApiError(_refusal(service, model, status, detail))
            failure = "unreadable reply" if status == 200 else f"HTTP {status}"
            retry_after = response.headers.get("retry-after")
        if attempt < _MAX_ATTEMPTS:
            sleep(llm_api._retry_delay(retry_after, attempt))
    raise ApiError(f"No usable reply from {service.name} after {_MAX_ATTEMPTS} tries ({failure})")


def judge_clips(service_id, model, clips, plan="free", sleep=time.sleep):
    """Rate clips, each a dict with title, reason and transcript.

    Return (verdicts in the same order, summary line); raise ApiError if any
    request finally fails, so a stage is never saved half judged.
    """
    service = SERVICES[service_id]
    key = llm_api.load_key(service.base_url, service.key_env)
    if not key:
        raise ApiError(f"No API key for {service.name}; save one in the settings window or set {service.key_env}")
    pace = _pace_for(service_id, plan)
    groups = [clips[start:start + CLIPS_PER_REQUEST] for start in range(0, len(clips), CLIPS_PER_REQUEST)]
    started = time.monotonic()
    pool = ThreadPoolExecutor(max_workers=16)  # the pace decides how many really run
    try:
        replies = list(pool.map(lambda group: _ask(service, key, model, group, pace, sleep), groups))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    verdicts = [verdict for reply in replies for verdict in reply[0]]
    models = ", ".join(sorted({reply[1] for reply in replies})) or model
    tokens = sum(reply[2] for reply in replies)
    return verdicts, (f"{service.name} ({models}) judged {len(clips)} clip(s): {len(groups)} request(s), "
                      f"{tokens} input tokens, {time.monotonic() - started:.1f}s")


def readiness_problem(service_id, model, plan="free"):
    """Judge one sample clip, so a bad key or model name shows before the long steps.

    Costs about 250 input tokens. Return the problem as text, or None.
    """
    sample = {"title": "Jump scare", "reason": "Screams at a sudden noise", "transcript": "oh my god, what was that"}
    try:
        judge_clips(service_id, model, [sample], plan)
    except ApiError as exc:
        return str(exc)
    return None
