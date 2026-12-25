"""Jev / Nace clip judging: requests, pacing, the two stages and the picker rows.

No network, no window and no real key store is used.
Run: python -m unittest discover -s tests -p test_judge_service.py
"""
import contextlib
import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import analyze_highlights_emotion as analyzer  # noqa: E402
import configure_models  # noqa: E402
import judge_service  # noqa: E402
import llm_api  # noqa: E402

KEY = "nace_sk_secret"
CLIP = {"title": "t", "reason": "r", "transcript": "words"}


class FakeResponse:
    def __init__(self, status, data, headers=None):
        self.status_code, self._data, self.headers = status, data, headers or {}

    def json(self):
        return self._data


def answer(body, support=0.9, others=0.5):
    """A reply in the shape both services document."""
    answers = {
        name: {"type": "noul", "noul": support if name.startswith("support") else others, "confidence": 0.9}
        for name in body["questions"]
    }
    return FakeResponse(200, {"model": "drex-max-v2", "answers": answers, "usage": {"input_tokens": 100}})


class ServiceCase(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.replies = []  # used first; after that every request is answered
        self.lock = threading.Lock()

        def post(url, json, auth, **_kwargs):
            with self.lock:
                self.sent.append((url, json, auth._key))
                reply = self.replies.pop(0) if self.replies else None
            return reply or answer(json)

        env = {k: v for k, v in os.environ.items() if k not in ("POG_API_KEY", "TYPESAFE_API_KEY", "NACE_API_KEY")}
        for patcher in (
            mock.patch.object(llm_api.requests, "post", post),
            mock.patch.object(llm_api, "_advapi32", lambda: None),
            mock.patch.dict(os.environ, {**env, "NACE_API_KEY": KEY}, clear=True),
            mock.patch.dict(judge_service._paces, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)


class RequestTest(ServiceCase):
    def test_clips_share_requests_and_keep_their_order(self):
        def post(url, json, auth, **_kwargs):
            reply = answer(json)
            for number, clip in enumerate(json["state"].values(), start=1):
                reply._data["answers"][f"support_{number}"]["noul"] = int(clip["title"]) / 100
            self.sent.append(json)
            return reply

        clips = [{**CLIP, "title": str(n)} for n in range(12)]
        with mock.patch.object(llm_api.requests, "post", post):
            verdicts, summary = judge_service.judge_clips("nace", "drex-latest", clips)
        self.assertEqual([v.support for v in verdicts], [n / 100 for n in range(12)])
        self.assertEqual(sorted(len(body["state"]) for body in self.sent), [2, 5, 5])
        self.assertIn("drex-max-v2", summary)  # the version behind the alias

    def test_each_service_gets_its_own_address_and_key(self):
        os.environ.update(POG_API_KEY="sk-openai", TYPESAFE_API_KEY="ts-key")
        judge_service.judge_clips("nace", "drex-latest", [CLIP])
        judge_service.judge_clips("jev", "jev-1.16.0", [CLIP])
        self.assertEqual([(url, key, body["model"]) for url, body, key in self.sent], [
            ("https://console.nace.ai/v1/systemone", KEY, "drex-latest"),
            ("https://api.typesafe.ai/v1/systemone", "ts-key", "jev-1.16.0"),
        ])

    def test_the_hosted_llm_key_is_never_sent_to_a_judge(self):
        del os.environ["NACE_API_KEY"]
        os.environ["POG_API_KEY"] = "sk-openai"
        with self.assertRaisesRegex(llm_api.ApiError, "NACE_API_KEY"):
            judge_service.judge_clips("nace", "drex-latest", [CLIP])
        self.assertEqual(self.sent, [])

    def test_busy_and_unreadable_replies_are_retried(self):
        waits = []
        self.replies = [FakeResponse(429, {}, {"retry-after": "7"}), FakeResponse(200, {"answers": {}})]
        verdicts, _summary = judge_service.judge_clips("nace", "drex-latest", [CLIP], sleep=waits.append)
        self.assertEqual((len(verdicts), len(self.sent), waits[0]), (1, 3, 7))

    def test_final_errors_say_what_to_fix_and_hide_the_key(self):
        unknown = {"error": {"type": "invalid_request_error", "message": f'unknown model "x" {KEY}'}}
        for status, data, expected in ((401, {}, "NACE_API_KEY"), (402, {}, "credit"), (422, unknown, "NACE_MODEL")):
            with self.subTest(status=status):
                self.sent.clear()
                self.replies = [FakeResponse(status, data)]
                problem = judge_service.readiness_problem("nace", "x")
                self.assertIn(expected, problem)
                self.assertNotIn(KEY, problem)
                self.assertEqual(len(self.sent), 1)


class PaceTest(unittest.TestCase):
    def test_no_minute_ever_holds_more_than_the_plan_allows(self):
        for plan, (per_minute, at_once) in judge_service._NACE_LIMITS.items():
            now, starts = [0.0], []
            pace = judge_service._Pace(per_minute, at_once, clock=lambda: now[0],
                                       sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
            for _ in range(per_minute * 3):
                with pace:
                    starts.append(now[0])
                now[0] += 0.05
            for start in starts:
                self.assertLessEqual(sum(start <= other < start + 60 for other in starts), per_minute)
            self.assertLessEqual((per_minute, at_once), {"free": (120, 8), "paid": (1200, 16)}[plan])

    def test_a_full_default_pool_fits_in_one_free_minute(self):
        requests_needed = -(-150 // judge_service.CLIPS_PER_REQUEST)
        self.assertLess(requests_needed, judge_service._NACE_LIMITS["free"][0])

    def test_unknown_plan_uses_the_free_limits(self):
        with mock.patch.dict(judge_service._paces, clear=True):
            self.assertIs(judge_service._pace_for("nace", "???"), judge_service._pace_for("nace", "free"))
            self.assertIsNot(judge_service._pace_for("nace", "paid"), judge_service._pace_for("nace", "free"))


class StageTest(ServiceCase):
    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        os.makedirs(analyzer.step_subdir(self.folder, 5))
        for patcher in (
            mock.patch.object(analyzer, "JUDGE_SERVICE", "nace"),
            mock.patch.object(analyzer, "JUDGE_SERVICE_MODEL", "drex-latest"),
            mock.patch.object(analyzer, "TOP_N", 3),
            mock.patch.object(analyzer, "build_transcript_blocks_by_part", lambda _folder: {}),
            mock.patch.object(analyzer, "ensure_ollama_model_ready", side_effect=AssertionError("local judge loaded")),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        analyzer.save_checkpoint(self.folder, analyzer.STAGE_CHECKPOINT_NAMES["emotion"], [
            {"Timestamp": f"00:0{n}:00", "Title": f"clip {n}", "Reason": "r", "Score": 5, "SourcePart": "p"}
            for n in range(7)
        ])

    def post(self, _url, json, auth, **_kwargs):
        """Clip 0 is unsupported; the higher the number, the better the clip."""
        reply = answer(json)
        self.sent.append(json)
        for number, clip in enumerate(json["state"].values(), start=1):
            rank = int(clip["title"].split()[1])
            reply._data["answers"][f"support_{number}"]["noul"] = 0.9 if rank else 0.1
            reply._data["answers"][f"hook_{number}"]["noul"] = rank / 10
        return reply

    def run_stage(self, stage):
        with mock.patch.object(llm_api.requests, "post", self.post), contextlib.redirect_stdout(io.StringIO()):
            getattr(analyzer, f"run_stage_{stage}")(self.folder)
        return analyzer.load_checkpoint(self.folder, analyzer.STAGE_CHECKPOINT_NAMES[stage])

    def test_verify_drops_unsupported_and_judge_ranks_without_asking_again(self):
        self.assertEqual([h["Title"] for h in self.run_stage("verify")], [f"clip {n}" for n in range(1, 7)])
        asked = len(self.sent)
        final = self.run_stage("judge")
        self.assertEqual([h["Title"] for h in final], ["clip 6", "clip 5", "clip 4"])
        self.assertEqual(len(self.sent), asked)
        for highlight in final:
            self.assertEqual(highlight["Score"], highlight["JudgeScore"])
            self.assertIn(highlight["Score"], range(1, 11))

    def test_one_clip_per_timestamp_and_the_better_one_stays(self):
        clips = [{"Timestamp": stamp, "Title": title, "Score": 5, "ServiceRating": rating}
                 for stamp, title, rating in (("00:01:00", "weak", 0.2), ("00:01:00 ", "strong", 0.8),
                                              ("00:02:00", "other", 0.5))]
        self.assertEqual([h["Title"] for h in analyzer.rank_by_service(clips, 2)], ["strong", "other"])

    def test_another_model_is_asked_again(self):
        self.run_stage("verify")
        asked = len(self.sent)
        with mock.patch.object(analyzer, "JUDGE_SERVICE_MODEL", "drex-max-v2"):
            self.run_stage("judge")
        self.assertGreater(len(self.sent), asked)

    def test_a_failed_request_saves_no_checkpoint(self):
        with mock.patch.object(self, "post", lambda *a, **k: FakeResponse(402, {})), self.assertRaises(SystemExit):
            self.run_stage("verify")
        self.assertIsNone(analyzer.load_checkpoint(self.folder, analyzer.STAGE_CHECKPOINT_NAMES["verify"]))


class PickerTest(unittest.TestCase):
    def test_each_local_backend_shows_only_its_own_rows(self):
        self.assertEqual(configure_models.picker_rows("ollama", "llm"),
                         {"LLM_BACKEND", "MODEL", "JUDGE_SERVICE", "JUDGE_MODEL", "JUDGE_BACKEND", "SCAN"})
        self.assertEqual(configure_models.picker_rows("llamacpp", "llm"),
                         {"LLM_BACKEND", "JUDGE_SERVICE", "JUDGE_BACKEND", *configure_models.LLAMA_KEYS})

    def test_rows_go_find_then_rank_with_the_connection_before_the_model(self):
        order = [param["key"] for param in configure_models.cfg.EDITABLE_PARAMS if param["stage"] == "LLM backend"]
        for first, second in (("LLM_BACKEND", "API_BASE_URL"), ("API_BASE_URL", "API_MODEL"),
                              ("LLAMA_SERVER_URL", "LLAMA_DISCOVERY_MODEL_PATH"),
                              ("LLAMA_DISCOVERY_MODEL_PATH", "JUDGE_SERVICE"), ("API_MODEL", "JUDGE_SERVICE"),
                              ("JUDGE_SERVICE", "NACE_PLAN"), ("NACE_PLAN", "NACE_MODEL")):
            self.assertLess(order.index(first), order.index(second), (first, second))

    def test_hosted_choices_bring_their_key_row(self):
        self.assertEqual(configure_models.picker_rows("api", "llm"),
                         {"LLM_BACKEND", "API_MODEL", "JUDGE_SERVICE", "JUDGE_BACKEND",
                          "API_JUDGE_MODEL", "API_BASE_URL", "API_KEY"})
        self.assertEqual(configure_models.picker_rows("ollama", "nace"),
                         {"LLM_BACKEND", "MODEL", "JUDGE_SERVICE", "NACE_MODEL", "SCAN", "SERVICE_KEY", "NACE_PLAN"})

    def test_judge_api_override_shows_its_rows_and_hides_the_same_backend_judge(self):
        self.assertEqual(configure_models.picker_rows("ollama", "llm", "api"),
                         {"LLM_BACKEND", "MODEL", "JUDGE_SERVICE", "JUDGE_BACKEND", "SCAN",
                          "JUDGE_API_BASE_URL", "JUDGE_API_MODEL", "JUDGE_API_KEY"})
        self.assertEqual(configure_models.picker_rows("api", "llm", "api"),
                         {"LLM_BACKEND", "API_MODEL", "JUDGE_SERVICE", "JUDGE_BACKEND", "API_BASE_URL", "API_KEY",
                          "JUDGE_API_BASE_URL", "JUDGE_API_MODEL", "JUDGE_API_KEY"})
        self.assertEqual(configure_models.picker_rows("ollama", "nace", "api"),
                         {"LLM_BACKEND", "MODEL", "JUDGE_SERVICE", "NACE_MODEL", "SCAN",
                          "SERVICE_KEY", "NACE_PLAN"})

    def test_there_is_always_one_judge_model(self):
        judge_rows = {"JUDGE_MODEL", "API_JUDGE_MODEL", "LLAMA_JUDGE_MODEL_PATH",
                      "JUDGE_API_MODEL", "JEV_MODEL", "NACE_MODEL"}
        for backend in ("ollama", "llamacpp", "api"):
            for service in ("llm", "jev", "nace"):
                self.assertEqual(len(configure_models.picker_rows(backend, service) & judge_rows), 1)

    def dark(self, backend, service="llm", api_key=True, service_key=True, address="https://api.openai.com/v1"):
        return configure_models.dark_rows(backend, service, api_key, service_key, address)

    def test_nothing_is_dark_when_everything_is_set(self):
        for backend in ("ollama", "llamacpp", "api"):
            for service in ("llm", "jev", "nace"):
                self.assertEqual(self.dark(backend, service), {})

    def test_model_boxes_open_once_the_key_is_saved(self):
        self.assertIn("LLM API key", self.dark("api", api_key=False)["API_MODEL"])
        self.assertIn("Nace API key", self.dark("ollama", "nace", service_key=False)["NACE_MODEL"])
        self.assertFalse({"API_MODEL", "NACE_MODEL"} & set(self.dark("api", "nace")))

    def test_options_a_provider_lacks_go_dark(self):
        self.assertEqual(set(self.dark("api", address="https://api.anthropic.com/v1")), {"API_REASONING_EFFORT", "API_FLEX"})
        self.assertIn("API_FLEX", self.dark("api", address="https://openrouter.ai/api/v1"))

    def test_judge_api_model_needs_its_own_key(self):
        dark = configure_models.dark_rows("ollama", "llm", True, True, judge_backend="api",
                                          judge_api_key=False, judge_address="https://api.perplexity.ai")
        self.assertIn("Judge API key", dark["JUDGE_API_MODEL"])
        self.assertEqual(configure_models.dark_rows("ollama", "llm", True, True, judge_backend="api",
                                                    judge_api_key=True, judge_address="https://api.perplexity.ai"), {})

    def test_every_row_is_a_setting_or_a_known_extra(self):
        keys = {param["key"] for param in configure_models.cfg.EDITABLE_PARAMS} | {
            "SCAN", "API_KEY", "SERVICE_KEY", "JUDGE_API_KEY"}
        for backend in ("ollama", "llamacpp", "api"):
            for service in ("llm", "jev", "nace"):
                self.assertLessEqual(configure_models.picker_rows(backend, service), keys)
                self.assertLessEqual(set(self.dark(backend, service, False, False)), keys)


class BackendProblemTest(unittest.TestCase):
    """The status next to the backend: what is still missing."""

    def problem(self, api_key=True, installed=("a:1", "b:latest"), **values):
        form = {"LLM_BACKEND": "ollama", "JUDGE_SERVICE": "llm", "MODEL": "a:1", "JUDGE_MODEL": "b",
                "API_BASE_URL": "https://example.test/v1", "API_MODEL": "m", **values}
        return configure_models.backend_problem(form, api_key, installed)

    def test_ollama(self):
        self.assertIsNone(self.problem())
        self.assertIsNone(self.problem(installed=None))  # not scanned yet
        self.assertIn("No Ollama models", self.problem(installed=[]))
        self.assertIn("c:7", self.problem(JUDGE_MODEL="c:7"))
        self.assertIsNone(self.problem(JUDGE_MODEL="c:7", JUDGE_SERVICE="nace"))

    def test_hosted_api(self):
        self.assertIsNone(self.problem(LLM_BACKEND="api"))
        self.assertEqual(self.problem(LLM_BACKEND="api", api_key=False, API_MODEL=""), "Save the LLM API key")
        self.assertIn("API_MODEL", self.problem(LLM_BACKEND="api", API_MODEL=""))
        self.assertIn("https", self.problem(LLM_BACKEND="api", API_BASE_URL="http://example.test", api_key=False))

    def test_llama_cpp(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "model.gguf"
            model.write_bytes(b"x")
            self.assertIn("Choose a GGUF", self.problem(LLM_BACKEND="llamacpp"))
            self.assertIsNone(self.problem(LLM_BACKEND="llamacpp", LLAMA_MODEL_PATH=f'"{model}"'))
            self.assertIn("gone.gguf", self.problem(
                LLM_BACKEND="llamacpp", LLAMA_MODEL_PATH=str(model), LLAMA_JUDGE_MODEL_PATH="C:\\x\\gone.gguf"))

    def test_judge_api_provider_needs_no_local_judge_model(self):
        values = {"JUDGE_BACKEND": "api", "JUDGE_API_BASE_URL": "https://api.perplexity.ai",
                  "JUDGE_API_MODEL": "sonar-pro"}
        self.assertIsNone(self.problem(JUDGE_MODEL="c:7", **values))
        self.assertIn("JUDGE_API_MODEL", self.problem(JUDGE_MODEL="c:7", **{
            "JUDGE_BACKEND": "api", "JUDGE_API_BASE_URL": "https://api.perplexity.ai", "JUDGE_API_MODEL": ""}))
        with tempfile.TemporaryDirectory() as folder:
            model = Path(folder) / "model.gguf"
            model.write_bytes(b"x")
            self.assertIsNone(self.problem(LLM_BACKEND="llamacpp", LLAMA_MODEL_PATH=str(model), **values))
            self.assertIn("JUDGE_API_MODEL", self.problem(
                LLM_BACKEND="llamacpp", LLAMA_MODEL_PATH=str(model),
                JUDGE_BACKEND="api", JUDGE_API_BASE_URL="https://api.perplexity.ai", JUDGE_API_MODEL=""))

    def test_a_pasted_windows_path_survives_saving(self):
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "saved_config.py"
            copy.write_bytes(Path(configure_models.cfg.__file__).read_bytes())
            path = configure_models.clean_path('"C:\\Users\\me\\new\\model.gguf" ')
            saved, _message = configure_models.cfg.apply_config_values({"LLAMA_MODEL_PATH": path}, str(copy))
            self.assertTrue(saved)
            settings = {"__file__": str(copy), "__name__": "saved_config"}
            exec(compile(copy.read_text(encoding="utf-8"), str(copy), "exec"), settings)
            self.assertEqual(settings["LLAMA_MODEL_PATH"], "C:/Users/me/new/model.gguf")


if __name__ == "__main__":
    unittest.main()
