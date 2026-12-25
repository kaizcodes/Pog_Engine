"""Tests for llm_api. Network use is limited to a scripted fake on 127.0.0.1."""

import json
import os
import sys
import tempfile
import threading
import traceback
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import requests

import llm_api

KEY = "sk-test-SECRET-0123456789abcdef"
MESSAGES = [{"role": "user", "content": "hello"}]
DROP = "drop"    # close the connection without answering
STALL = "stall"  # answer nothing until the test ends


def completion(content="ok", finish_reason="stop", usage=None, **message):
    body = {"choices": [{"message": {"role": "assistant", "content": content, **message},
                         "finish_reason": finish_reason}]}
    if usage is not None:
        body["usage"] = usage
    return body


def error_body(message="boom", code=None, kind=None):
    return {"error": {"message": message, "code": code, "type": kind}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        self._answer()

    def do_POST(self):
        self._answer()

    def _answer(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        server = self.server
        server.seen.append({"method": self.command, "path": self.path,
                            "auth": self.headers.get("Authorization"),
                            "body": json.loads(raw) if raw else None})
        step = server.script.pop(0) if server.script else (418, "script exhausted", {})
        if step == STALL:
            server.release.wait(10)
        if step in (DROP, STALL):
            self.close_connection = True
            return
        status, body, headers = step
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(status)
        headers = {"Content-Length": str(len(data)), **headers}
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True


def reset_usage():
    llm_api.USAGE.update(requests=0, prompt_tokens=0, cached_tokens=0, completion_tokens=0,
                         cost=0.0, blocked=0, reused_replies=0)


class Base(unittest.TestCase):
    def setUp(self):
        reset_usage()
        self.addCleanup(reset_usage)
        env = mock.patch.dict(os.environ, {llm_api.KEY_ENV: KEY})
        env.start()
        self.addCleanup(env.stop)


class ServerCase(Base):
    def setUp(self):
        super().setUp()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.script, self.server.seen = [], []
        self.server.release = threading.Event()
        thread = threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.release.set)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.waits = []

    def script(self, *steps):
        """Each step is DROP, STALL, or (status, body[, headers])."""
        self.server.script[:] = [s if isinstance(s, str) else (*s, {})[:3] for s in steps]

    def chat(self, **kwargs):
        kwargs.setdefault("sleep", self.waits.append)
        kwargs.setdefault("timeout", 5)
        return llm_api.chat(self.url, "some-model", MESSAGES, 100, **kwargs)

    def chat_error(self, **kwargs):
        with self.assertRaises(llm_api.ApiError) as caught:
            self.chat(**kwargs)
        self.assert_no_key(caught.exception)
        return str(caught.exception)

    def assert_no_key(self, exc):
        shown = str(exc) + repr(exc) + "".join(traceback.format_exception(exc))
        self.assertNotIn(KEY, shown)
        self.assertNotIn("SECRET", shown)
        self.assertIsNone(exc.__context__)


class UrlTests(unittest.TestCase):
    def test_accepted_and_normalised(self):
        for given, wanted in [
            ("https://api.openai.com/v1/", "https://api.openai.com/v1"),
            ("  HTTPS://API.OpenAI.com/v1  ", "https://api.openai.com/v1"),
            ("https://openrouter.ai/api/v1//", "https://openrouter.ai/api/v1"),
            ("http://localhost:1234/v1", "http://localhost:1234/v1"),
            ("http://127.0.0.1/v1", "http://127.0.0.1/v1"),
            ("http://[::1]:8080/v1", "http://[::1]:8080/v1"),
            ("https://example.com:", "https://example.com"),
        ]:
            with self.subTest(given=given):
                self.assertEqual(llm_api.validate_base_url(given), wanted)

    def test_rejected_without_echoing(self):
        for url in [
            "", "   ", None, "api.openai.com/v1", "ftp://example.com", "https://",
            "http://api.openai.com/v1", "http://localhost.evil.test", "http://127.0.0.1.evil.test",
            "http://0.0.0.0:1234", "http://192.168.1.5/v1",
            f"https://user:{KEY}@example.com/v1", f"https://{KEY}@example.com",
            f"https://example.com/v1?key={KEY}", "https://example.com/v1?",
            f"https://example.com/v1#{KEY}", f"https://evil.test\\@api.openai.com/{KEY}",
            "https://example.com:notaport", "https://example.com:99999",
            "https://[::1/v1", "https://[::1]evil/v1", "https://exa mple.com", "https://ex%41mple.com",
            f"{KEY}",
        ]:
            with self.subTest(url=url):
                with self.assertRaises(llm_api.ApiError) as caught:
                    llm_api.validate_base_url(url)
                self.assertNotIn(KEY, str(caught.exception))

    def test_host_of(self):
        self.assertEqual(llm_api.host_of("https://api.openai.com/v1"), "api.openai.com")
        self.assertEqual(llm_api.host_of("http://localhost:1234/v1"), "localhost:1234")
        self.assertEqual(llm_api.host_of("http://[::1]:8080"), "[::1]:8080")

    def test_decisions_endpoint_detection(self):
        self.assertTrue(llm_api.is_decisions_endpoint("https://openrouter.ai/api/v1/decisions/"))
        self.assertFalse(llm_api.is_decisions_endpoint("https://openrouter.ai/api/v1"))
        self.assertFalse(llm_api.is_decisions_endpoint("not a url"))


class BodyTests(unittest.TestCase):
    def body(self, url, effort="none"):
        return llm_api._build_body(url, "m", MESSAGES, 100, effort)

    common = {"model": "m", "messages": MESSAGES, "stream": False}

    def test_openai(self):
        url = "https://api.openai.com/v1"
        self.assertEqual(self.body(url), {
            **self.common, "max_completion_tokens": 100, "reasoning_effort": "none",
            "store": False, "temperature": 0})
        self.assertEqual(self.body(url, "low"), {
            **self.common, "max_completion_tokens": 8100, "reasoning_effort": "low", "store": False})

    def test_openrouter(self):
        url = "https://openrouter.ai/api/v1"
        deny = {"data_collection": "deny"}
        self.assertEqual(self.body(url), {
            **self.common, "max_tokens": 100, "reasoning": {"effort": "none"},
            "provider": deny, "temperature": 0})
        self.assertEqual(self.body(url, "high"), {
            **self.common, "max_tokens": 8100, "reasoning": {"effort": "high"}, "provider": deny})

    def test_claude_gets_no_temperature_and_room_to_think(self):
        # Current Claude models refuse a temperature, and think whatever the effort says.
        for effort in ("none", "high"):
            self.assertEqual(self.body("https://api.anthropic.com/v1", effort), {**self.common, "max_tokens": 8100})

    def test_other_hosts_and_look_alikes(self):
        for url in [
            "http://localhost:1234/v1",
            "https://api.openai.com.evil.test/v1",
            "https://evil-api.openai.com/v1",
            "https://notopenrouter.ai/api/v1",
            "https://openrouter.ai.evil.test/api/v1",
            "https://evil.test/openrouter.ai/api.openai.com",
            "https://api.anthropic.com.evil.test/v1",
        ]:
            with self.subTest(url=url):
                self.assertEqual(self.body(url), {**self.common, "max_tokens": 100, "temperature": 0})
                self.assertEqual(self.body(url, "medium"), {
                    **self.common, "max_tokens": 8100, "reasoning_effort": "medium"})


class DecisionsTests(ServerCase):
    questions = {"is_clip": {"type": "noul", "instructions": "The state is a clip."}}

    def decide(self, **kwargs):
        kwargs.setdefault("sleep", self.waits.append)
        kwargs.setdefault("timeout", 5)
        return llm_api.decide(self.url + "/decisions", "perplexity/pplx-decider-v1.3:free",
                              "a transcript", self.questions, **kwargs)

    def test_posts_the_decisions_shape_and_returns_answers(self):
        self.script((200, {"answers": {"is_clip": {"type": "noul", "noul": 0.9}},
                           "usage": {"input_tokens": 12, "output_tokens": 0, "cost": 0.001}}))
        self.assertEqual(self.decide(), {"is_clip": {"type": "noul", "noul": 0.9}})
        self.assertEqual(self.server.seen, [{
            "method": "POST", "path": "/v1/decisions", "auth": f"Bearer {KEY}",
            "body": {"model": "perplexity/pplx-decider-v1.3:free", "state": "a transcript",
                     "questions": self.questions}}])
        self.assertEqual(llm_api.USAGE["requests"], 1)
        self.assertEqual(llm_api.USAGE["prompt_tokens"], 12)
        self.assertEqual(llm_api.USAGE["cost"], 0.001)

    def test_saved_answers_are_reused(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(folder, ignore_errors=True))
        self.script((200, {"answers": {"is_clip": {"type": "noul", "noul": 0.7}}}))
        first = self.decide(replies_dir=folder)
        self.assertEqual(self.decide(replies_dir=folder), first)
        self.assertEqual(len(self.server.seen), 1)
        self.assertEqual(llm_api.USAGE["reused_replies"], 1)

    def test_errors_do_not_echo_the_key(self):
        self.script((400, error_body(f"bad request with {KEY}", code=400)))
        with self.assertRaises(llm_api.ApiError) as caught:
            self.decide()
        self.assert_no_key(caught.exception)
        self.assertIn("HTTP 400", str(caught.exception))


class SharedTextTests(unittest.TestCase):
    """Text several calls have in common must lead, or no provider can reuse it."""

    def body(self, url, model, **kwargs):
        messages = [{"role": "user", "content": "QUESTION"}]
        return llm_api._build_body(url, model, messages, 100, shared="TRANSCRIPT", **kwargs)

    def test_openai_marks_the_shared_text_and_caches_nothing_else(self):
        for url, model in [("https://api.openai.com/v1", "gpt-6-luna"),
                           ("https://openrouter.ai/api/v1", "openai/gpt-6.1-terra")]:
            with self.subTest(url=url):
                body = self.body(url, model)
                self.assertEqual(body["messages"], [{"role": "user", "content": [
                    {"type": "text", "text": "TRANSCRIPT", "prompt_cache_breakpoint": {"mode": "explicit"}},
                    {"type": "text", "text": "QUESTION"}]}])
                self.assertEqual(body["prompt_cache_options"], {"mode": "explicit"})

    def test_one_off_prompts_do_not_pay_the_cache_write_price(self):
        body = llm_api._build_body("https://api.openai.com/v1", "gpt-6-luna", MESSAGES, 100)
        self.assertEqual(body["prompt_cache_options"], {"mode": "explicit"})
        self.assertNotIn("prompt_cache_breakpoint", str(body["messages"]))

    def test_claude_on_openrouter(self):
        content = self.body("https://openrouter.ai/api/v1", "anthropic/claude-haiku-5.5")["messages"][0]["content"]
        self.assertEqual(content[0]["cache_control"], {"type": "ephemeral"})

    def test_models_and_hosts_without_cache_controls_get_plain_text(self):
        for url, model in [("https://api.openai.com/v1", "gpt-5.5"), ("https://api.openai.com/v1", "gpt-4.1-mini"),
                           ("https://openrouter.ai/api/v1", "qwen/qwen3.5-9b"),
                           ("https://api.deepseek.com", "gpt-6-luna")]:
            with self.subTest(model=model):
                body = self.body(url, model)
                self.assertEqual(body["messages"], [{"role": "user", "content": "TRANSCRIPT\n\nQUESTION"}])
                self.assertNotIn("prompt_cache_options", body)

    def test_flex_is_sent_to_openai_only(self):
        self.assertEqual(self.body("https://api.openai.com/v1", "gpt-6-luna", flex=True)["service_tier"], "flex")
        self.assertNotIn("service_tier", self.body("https://openrouter.ai/api/v1", "openai/gpt-6-luna", flex=True))


class SavedReplyTests(ServerCase):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = os.path.join(folder.name, "api_replies")

    def files(self):
        return os.listdir(self.folder) if os.path.isdir(self.folder) else []

    def test_the_same_question_is_paid_for_once(self):
        self.script((200, completion("answer")))
        first = self.chat(replies_dir=self.folder)
        self.assertEqual(self.chat(replies_dir=self.folder), first)
        self.assertEqual(len(self.server.seen), 1)
        self.assertEqual((llm_api.USAGE["requests"], llm_api.USAGE["reused_replies"]), (1, 1))

    def test_a_different_question_is_asked(self):
        self.script((200, completion("one")), (200, completion("two")))
        self.assertEqual(self.chat(replies_dir=self.folder).text, "one")
        self.assertEqual(self.chat(replies_dir=self.folder, effort="low").text, "two")

    def test_forced_run_asks_again_and_updates_the_saved_reply(self):
        self.script((200, completion("old")), (200, completion("new")))
        self.chat(replies_dir=self.folder)
        self.assertEqual(self.chat(replies_dir=self.folder, reuse=False).text, "new")
        self.assertEqual(self.chat(replies_dir=self.folder).text, "new")

    def test_blocked_empty_and_cut_off_replies_are_not_saved(self):
        self.script((200, completion("x", "content_filter")), (200, completion("")),
                    (200, completion("half an ans", "length")))
        for _ in range(3):
            self.chat(replies_dir=self.folder)
        self.assertEqual(self.files(), [])

    def test_saved_file_holds_neither_key_nor_prompt(self):
        self.script((200, completion(f"echo {KEY}")))
        self.chat(replies_dir=self.folder)
        [name] = self.files()
        with open(os.path.join(self.folder, name), encoding="utf-8") as handle:
            text = handle.read()
        self.assertNotIn(KEY, text)
        self.assertNotIn(MESSAGES[-1]["content"], text)

    def test_damaged_file_means_asking_again(self):
        self.script((200, completion("a")), (200, completion("b")))
        self.chat(replies_dir=self.folder)
        [name] = self.files()
        with open(os.path.join(self.folder, name), "w", encoding="utf-8") as handle:
            handle.write("{broken")
        self.assertEqual(self.chat(replies_dir=self.folder).text, "b")


class RequestTests(ServerCase):
    def test_no_room_in_flex_falls_back_to_the_normal_price(self):
        real = llm_api._build_body
        with mock.patch.object(llm_api, "_build_body",
                               lambda *a, **k: {**real(*a, **k), "service_tier": "flex"}):
            self.script((429, error_body("busy", code="flex_unavailable")), (200, completion("ok")))
            self.assertEqual(self.chat().text, "ok")
        self.assertEqual([seen["body"].get("service_tier") for seen in self.server.seen], ["flex", None])
        self.assertEqual(self.waits, [])

    def test_success(self):
        self.script((200, completion("hi there", usage={
            "prompt_tokens": 11, "completion_tokens": 3, "cost": 0.25})))
        self.assertEqual(self.chat(), llm_api.Reply("hi there", "stop", False))
        self.assertEqual(self.server.seen, [{
            "method": "POST", "path": "/v1/chat/completions", "auth": f"Bearer {KEY}",
            "body": {"model": "some-model", "messages": MESSAGES, "stream": False,
                     "max_tokens": 100, "temperature": 0}}])
        self.assertEqual(llm_api.USAGE, {"requests": 1, "prompt_tokens": 11,
                                         "cached_tokens": 0, "completion_tokens": 3,
                                         "cost": 0.25, "blocked": 0, "reused_replies": 0})

    def test_usage_adds_up_and_ignores_junk(self):
        self.script(
            (200, completion(usage={"prompt_tokens": 5, "completion_tokens": 2, "cost": 0.5,
                                    "prompt_tokens_details": {"cached_tokens": 4}})),
            (200, completion(usage={"prompt_tokens": "9", "completion_tokens": None})),
            (200, completion(usage="none")),
            (200, completion(usage={"prompt_tokens": 1, "completion_tokens": 1})),
        )
        for _ in range(4):
            self.chat()
        self.assertEqual(llm_api.USAGE, {"requests": 4, "prompt_tokens": 6,
                                         "cached_tokens": 4, "completion_tokens": 3,
                                         "cost": 0.5, "blocked": 0, "reused_replies": 0})

    def test_list_content(self):
        parts = [{"type": "text", "text": "one "}, {"type": "thinking", "text": "hidden"},
                 {"type": "image_url"}, {"type": "text", "text": "two"}]
        self.script((200, completion(parts)))
        self.assertEqual(self.chat().text, "one two")

    def test_netrc_does_not_replace_the_key(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "netrc")
            with open(path, "w") as handle:
                handle.write("machine 127.0.0.1 login someone password other\n")
            os.environ["NETRC"] = path
            self.script((200, completion()))
            self.chat()
        self.assertEqual(self.server.seen[0]["auth"], f"Bearer {KEY}")

    def test_environment_proxy_is_not_used_for_loopback(self):
        for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            os.environ[name] = "http://127.0.0.1:9"
        os.environ.pop("NO_PROXY", None)
        os.environ.pop("no_proxy", None)
        self.script((200, completion()))
        self.assertEqual(self.chat().text, "ok")

    def test_key_echoed_in_a_reply_is_redacted(self):
        self.script((200, completion(f"you sent {KEY}", finish_reason=KEY)))
        reply = self.chat()
        self.assertNotIn(KEY, repr(reply))

    def test_missing_key_sends_nothing(self):
        del os.environ[llm_api.KEY_ENV]
        with mock.patch.object(llm_api, "_advapi32", return_value=None):
            self.assertIn("No API key", self.chat_error())
        self.assertEqual(self.server.seen, [])

    def test_invalid_env_key_sends_nothing(self):
        os.environ[llm_api.KEY_ENV] = "SECRET with spaces"
        self.assertIn("printable ASCII", self.chat_error())
        self.assertEqual(self.server.seen, [])


class RetryTests(ServerCase):
    def test_each_retryable_status_then_success(self):
        for status in (408, 409, 425, 429, 500, 502, 503, 504, 529):
            with self.subTest(status=status):
                self.server.seen.clear()
                self.waits.clear()
                self.script((status, error_body()), (200, completion()))
                self.assertEqual(self.chat().text, "ok")
                self.assertEqual(len(self.server.seen), 2)
                self.assertEqual(self.waits, [2])

    def test_connection_drop_and_unreadable_bodies_then_success(self):
        for step in [DROP, (200, "<html>nope</html>"), (200, ""), (200, [1, 2]), (200, {}),
                     (200, {"choices": []}), (200, {"choices": [{"message": "text"}]}),
                     (200, completion(content=7)),
                     (200, "short", {"Content-Length": "500"})]:
            with self.subTest(step=step):
                self.server.seen.clear()
                self.script(step, (200, completion()))
                self.assertEqual(self.chat().text, "ok")
                self.assertEqual(len(self.server.seen), 2)

    def test_timeout_then_success(self):
        self.script(STALL, (200, completion()))
        self.assertEqual(self.chat(timeout=0.3).text, "ok")
        self.assertEqual(llm_api.USAGE["requests"], 2)

    def test_gives_up_after_four_attempts(self):
        self.script(*[(503, error_body("overloaded"))] * 5)
        message = self.chat_error()
        self.assertIn("after 4 attempts", message)
        self.assertIn("503", message)
        self.assertEqual(len(self.server.seen), 4)
        self.assertEqual(self.waits, [2, 4, 8])

    def test_gives_up_on_connection_errors(self):
        self.script(*[DROP] * 5)
        self.assertIn("ConnectionError", self.chat_error())
        self.assertEqual(len(self.server.seen), 4)

    def test_retry_after(self):
        for header, wait in [("7", 7), ("0", 0), ("3600", 60), ("inf", 60),
                             ("-5", 2), ("nan", 2), ("Wed, 21 Oct 2015 07:28:00 GMT", 2)]:
            with self.subTest(header=header):
                self.waits.clear()
                self.script((429, error_body(), {"Retry-After": header}), (200, completion()))
                self.chat()
                self.assertEqual(self.waits, [wait])


class FatalTests(ServerCase):
    def once(self, *step):
        self.server.seen.clear()
        self.waits.clear()
        self.script(step, (200, completion()))
        message = self.chat_error()
        self.assertEqual(len(self.server.seen), 1)
        self.assertEqual(self.waits, [])
        return message

    def test_401_does_not_quote_the_body(self):
        message = self.once(401, error_body(f"bad key {KEY} PROVIDERTEXT"))
        self.assertIn("key rejected", message)
        self.assertNotIn("PROVIDERTEXT", message)

    def test_402_404(self):
        self.assertIn("out of credit", self.once(402, error_body()))
        self.assertIn("Model or URL not found", self.once(404, "<html>404</html>"))

    def test_insufficient_quota(self):
        for body in (error_body(code="insufficient_quota"), error_body(kind="insufficient_quota")):
            with self.subTest(body=body):
                self.assertIn("quota", self.once(429, body))

    def test_other_statuses_carry_the_provider_message(self):
        for status in (201, 400, 403, 422, 501):
            with self.subTest(status=status):
                message = self.once(status, error_body("field x is wrong"))
                self.assertIn(str(status), message)
                self.assertIn("field x is wrong", message)

    def test_odd_error_bodies(self):
        for body in ["<html><body>Bad gateway</body></html>", "", "null", "3", [], ["a"],
                     {}, {"detail": "nope"}, {"message": "nope"}, {"message": {"a": 1}},
                     {"error": "plain string"}, {"error": {"message": ["x"], "code": ["y"]}},
                     {"error": 5}, [{"error": {"message": "listed", "code": 400}}]]:
            with self.subTest(body=body):
                self.assertIn("400", self.once(400, body))

    def test_message_is_cut_and_redacted(self):
        message = self.once(400, error_body("x" * 1000))
        self.assertEqual(message.count("x"), 300)
        for text in (f"header was Bearer {KEY}", "y" * 290 + KEY,
                     KEY[:8] + "\x00" + KEY[8:], f"{KEY} and {KEY}"):
            with self.subTest(text=text):
                message = self.once(400, error_body(text))
                self.assertNotIn(KEY[:8], message)
        self.assertIn("[key redacted]", self.once(400, {"error": f"got {KEY}"}))

    def test_redirect_is_not_followed(self):
        for status in (301, 302, 307, 308):
            with self.subTest(status=status):
                message = self.once(status, "", {"Location": self.url + "/elsewhere"})
                self.assertIn("redirect", message)

    def test_request_exceptions_are_replaced(self):
        for kind in (requests.exceptions.InvalidHeader, requests.exceptions.InvalidURL,
                     requests.RequestException, ValueError, requests.ConnectionError,
                     requests.Timeout):
            with self.subTest(kind=kind.__name__):
                reset_usage()
                leak = kind(f"Invalid header value b'Bearer {KEY}'")
                with mock.patch.object(llm_api.requests, "post", side_effect=leak):
                    message = self.chat_error()
                self.assertIn(kind.__name__, message)


class ErrorInside200Tests(ServerCase):
    def test_retryable_code(self):
        for body in (error_body(code=502), error_body(code="429"),
                     {"choices": [{"finish_reason": "error", "error": {"code": 503},
                                   "message": {"content": "partial"}}]}):
            with self.subTest(body=body):
                self.server.seen.clear()
                self.script((200, body), (200, completion()))
                self.assertEqual(self.chat().text, "ok")
                self.assertEqual(len(self.server.seen), 2)

    def test_fatal_code(self):
        for code, wanted in [(401, "key rejected"), (402, "out of credit"),
                             (404, "not found"), (400, "400"),
                             ("insufficient_quota", "quota"), ("weird", "boom"), (None, "boom")]:
            with self.subTest(code=code):
                self.server.seen.clear()
                self.script((200, error_body(code=code)), (200, completion()))
                self.assertIn(wanted, self.chat_error())
                self.assertEqual(len(self.server.seen), 1)


class BlockedTests(ServerCase):
    def test_every_form_is_returned_and_counted_once(self):
        steps = [
            (200, completion(None, refusal="I cannot help with that")),
            (200, completion("half an ans", finish_reason="content_filter")),
            (200, {"choices": [{"finish_reason": "content_filter"}]}),
            (400, error_body(code="content_filter")),
            (400, error_body(code="content_policy_violation")),
            (403, error_body(kind="content_policy_violation")),
            (500, error_body(code="content_filter")),
            (200, error_body(code="content_filter")),
        ]
        for count, step in enumerate(steps, 1):
            with self.subTest(step=step):
                self.server.seen.clear()
                self.script(step, (200, completion()))
                reply = self.chat()
                self.assertEqual((reply.text, reply.blocked), ("", True))
                self.assertEqual(len(self.server.seen), 1)
                self.assertEqual(llm_api.USAGE["blocked"], count)
        self.assertEqual(self.waits, [])


class EmptyTests(ServerCase):
    def test_empty_with_length_is_an_error(self):
        for content in ("", "  \n", None, []):
            with self.subTest(content=content):
                self.server.seen.clear()
                self.script((200, completion(content, "length", usage={"completion_tokens": 100})))
                message = self.chat_error()
                self.assertIn("output budget", message)
                self.assertIn("API_REASONING_EFFORT", message)
                self.assertEqual(len(self.server.seen), 1)
        self.assertEqual(llm_api.USAGE["completion_tokens"], 400)

    def test_other_empty_or_cut_replies_are_returned(self):
        self.script((200, completion("", "stop")), (200, completion("part", "length")))
        self.assertEqual(self.chat(), llm_api.Reply("", "stop", False))
        self.assertEqual(self.chat(), llm_api.Reply("part", "length", False))


class CapTests(ServerCase):
    def test_retries_count_toward_the_cap(self):
        self.script(*[(500, error_body())] * 5)
        self.assertIn("Request limit of 2", self.chat_error(max_requests=2))
        self.assertEqual(len(self.server.seen), 2)
        self.assertEqual(llm_api.USAGE["requests"], 2)

    def test_nothing_is_sent_at_the_cap(self):
        llm_api.USAGE["requests"] = 300
        self.assertIn("Request limit of 300", self.chat_error())
        self.assertEqual(self.server.seen, [])
        self.assertEqual(llm_api.USAGE["requests"], 300)


class ReadinessTests(ServerCase):
    def ready(self, url=None, model="some-model", **kwargs):
        return llm_api.readiness_problem(url or self.url, model, **kwargs)

    def test_problems_found_without_requests(self):
        self.assertIn("https", self.ready("http://example.com/v1"))
        self.assertIn("API_MODEL", self.ready(model="  "))
        self.assertIn("vendor/model", self.ready("https://openrouter.ai/api/v1", probe=False))
        self.assertIsNone(self.ready("https://openrouter.ai/api/v1", "a/b", probe=False))
        os.environ[llm_api.KEY_ENV] = "SECRET bad"
        self.assertNotIn("SECRET", self.ready())
        del os.environ[llm_api.KEY_ENV]
        with mock.patch.object(llm_api, "_advapi32", return_value=None):
            self.assertIn("No API key", self.ready())
        self.assertEqual(self.server.seen, [])

    def test_probe_false_sends_nothing(self):
        self.assertIsNone(self.ready(probe=False))
        self.assertEqual(self.server.seen, [])

    def test_only_401_is_a_problem(self):
        self.script((401, error_body(f"no {KEY}")))
        problem = self.ready()
        self.assertIn("rejected", problem)
        self.assertNotIn(KEY, problem)
        # 403: a key limited to chat requests may not be allowed to list models.
        for step in [(200, {}), (402, {}), (403, {}), (404, ""), (429, {}), (500, ""), DROP,
                     (302, "", {"Location": self.url + "/elsewhere"})]:
            with self.subTest(step=step):
                self.server.seen.clear()
                self.script(step)
                self.assertIsNone(self.ready())
                self.assertEqual(len(self.server.seen), 1)
                self.assertEqual(self.server.seen[0]["method"], "GET")
                self.assertEqual(self.server.seen[0]["path"], "/v1/models")
                self.assertEqual(self.server.seen[0]["auth"], f"Bearer {KEY}")
        self.assertEqual(llm_api.USAGE["requests"], 0)

    def test_probe_urls(self):
        for base, model, wanted in [
            ("https://openrouter.ai/api/v1", "a/b", "https://openrouter.ai/api/v1/key"),
            ("https://api.openai.com/v1", "m", "https://api.openai.com/v1/models"),
            ("https://openrouter.ai.evil.test/v1", "m", "https://openrouter.ai.evil.test/v1/models"),
        ]:
            with self.subTest(base=base):
                with mock.patch.object(llm_api.requests, "get") as get:
                    get.return_value.status_code = 200
                    self.assertIsNone(self.ready(base, model))
                self.assertEqual(get.call_args.args, (wanted,))
                self.assertIs(get.call_args.kwargs["allow_redirects"], False)


    def test_claude_key_check_uses_the_header_its_model_list_wants(self):
        for base, wanted in (("https://api.anthropic.com/v1", {"x-api-key": KEY, "anthropic-version": "2023-06-01"}),
                             ("https://api.openai.com/v1", {"Authorization": f"Bearer {KEY}"})):
            with mock.patch.object(llm_api.requests, "get") as get:
                get.return_value.status_code = 200
                self.assertIsNone(self.ready(base, "m"))
            request = mock.Mock(headers={})
            get.call_args.kwargs["auth"](request)
            self.assertEqual(request.headers, wanted)


class KeyTests(Base):
    URL = "https://pog-test.invalid/v1"

    def test_env_key_wins_and_is_stripped(self):
        os.environ[llm_api.KEY_ENV] = f"  {KEY}\n"
        with mock.patch.object(llm_api, "_advapi32") as advapi32:
            self.assertEqual(llm_api.load_key(self.URL), KEY)
        advapi32.assert_not_called()

    def test_bad_keys_are_not_echoed(self):
        with mock.patch.object(llm_api, "_advapi32") as advapi32:
            for key in ("", "   ", "SECRET key", "SECRET\tkey", "SECRET\x00", "SECRET-é", None):
                with self.subTest(key=key):
                    with self.assertRaises(llm_api.ApiError) as caught:
                        llm_api.save_key(self.URL, key)
                    self.assertNotIn("SECRET", str(caught.exception))
        advapi32.assert_not_called()

    def test_without_credential_manager(self):
        del os.environ[llm_api.KEY_ENV]
        with mock.patch.object(llm_api, "_advapi32", return_value=None):
            self.assertIsNone(llm_api.load_key(self.URL))
            self.assertIsNone(llm_api.delete_key(self.URL))
            with self.assertRaises(llm_api.ApiError) as caught:
                llm_api.save_key(self.URL, KEY)
        self.assertNotIn(KEY, str(caught.exception))

    def test_failed_calls(self):
        del os.environ[llm_api.KEY_ENV]
        with mock.patch.object(llm_api, "_advapi32") as advapi32, \
                mock.patch.object(llm_api.ctypes, "get_last_error", create=True) as last_error:
            lib = advapi32.return_value
            lib.CredReadW.return_value = lib.CredWriteW.return_value = 0
            lib.CredDeleteW.return_value = 0
            last_error.return_value = 5
            self.assertIsNone(llm_api.load_key(self.URL))
            with self.assertRaises(llm_api.ApiError) as caught:
                llm_api.save_key(self.URL, KEY)
            self.assertNotIn(KEY, str(caught.exception))
            with self.assertRaises(llm_api.ApiError):
                llm_api.delete_key(self.URL)
            last_error.return_value = 1168  # ERROR_NOT_FOUND
            llm_api.delete_key(self.URL)

    @unittest.skipUnless(sys.platform == "win32", "Windows Credential Manager only")
    def test_round_trip(self):
        del os.environ[llm_api.KEY_ENV]
        # A port unique to this process keeps concurrent runs apart.
        url = f"https://pog-test.invalid:{os.getpid() % 60000 + 1}/v1"
        self.addCleanup(llm_api.delete_key, url)
        llm_api.delete_key(url)
        self.assertIsNone(llm_api.load_key(url))
        llm_api.save_key(url, f" {KEY} ")
        self.assertEqual(llm_api.load_key(url), KEY)
        llm_api.save_key(url, KEY + "-2")
        self.assertEqual(llm_api.load_key(url), KEY + "-2")
        llm_api.delete_key(url)
        self.assertIsNone(llm_api.load_key(url))
        llm_api.delete_key(url)


if __name__ == "__main__":
    unittest.main()
