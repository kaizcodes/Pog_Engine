"""Tests for the analyzer's hosted-API arm. No network and no real VOD.

Run from the repo root:  python -m unittest tests.test_analyzer_api
"""
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TESTS_DIR.parent))

import analyze_highlights_emotion as analyzer
import llm_api

TRANSCRIPT = "".join(
    f"[00:{minute:02d}:00]\nno way that just happened, what a clutch play number {minute}\n\n"
    for minute in range(1, 9)
)
CANDIDATES = [
    {"Timestamp": f"00:{n:02d}:00", "Score": 9 - n % 5, "Title": f"Clutch play number {n}",
     "Reason": "loud reaction"}
    for n in range(1, 9)
]


def good_reply(messages):
    """Answer whichever of the three prompts the analyzer sent."""
    system = messages[0]["content"]
    if "PASS" in system or "PASS" in messages[-1]["content"]:
        text = "\n".join(f"{n} PASS" for n in range(1, 30))
    elif "<transcript>" in messages[-1]["content"]:
        text = "00:01:00,8,Insane clutch comeback,loud reaction to the play"
    else:
        text = "\n".join(
            f"{n},8,00:{n:02d}:00,Clutch play number {n}" for n in range(1, 9)
        )
    return llm_api.Reply(text, "stop", False)


class FakeChat:
    """Stands in for llm_api.chat and counts usage the way it does."""

    def __init__(self, replies=good_reply):
        self.replies = replies
        self.calls = []

    def __call__(self, base_url, model, messages, max_tokens, **kwargs):
        self.calls.append((base_url, model, messages, max_tokens, kwargs))
        llm_api.USAGE["requests"] += 1
        llm_api.USAGE["prompt_tokens"] += 100
        llm_api.USAGE["completion_tokens"] += 10
        llm_api.USAGE["cost"] += 0.001
        if kwargs.get("shared"):  # sent as one message, shared text first
            messages = [{"role": "user", "content": kwargs["shared"] + messages[-1]["content"]}]
        return self.replies(messages)


def patch_analyzer(backend="api", **extra):
    values = dict(
        LLM_BACKEND=backend, MODEL="test-model", JUDGE_MODEL="test-judge",
        API_BASE_URL="https://api.example.test/v1", API_REASONING_EFFORT="none",
        API_MAX_REQUESTS=300, AUDIO_SCAN_ENABLED=False, EMOTION_ENABLED=False,
        EXPORT_PREVIEW_CLIPS=False, _API_EMPTY_REPLIES=0, _API_HAS_ANSWERED=False,
        _API_REPLIES_DIR=None, _API_REUSE_REPLIES=True, API_FLEX=False,
    )
    values.update(extra)
    return mock.patch.multiple(analyzer, **values)


def make_stream_folder(root, stage=None):
    """A minimal VOD folder; `stage` gets the checkpoint it needs as input."""
    for step in (4, 5):
        os.makedirs(analyzer.step_subdir(root, step), exist_ok=True)
    part = analyzer.step_subdir(root, 4) / "transcript_part1.txt"
    part.write_text(TRANSCRIPT, encoding="utf-8")
    if stage in ("verify", "judge"):
        needed = {"verify": "emotion", "judge": "verify"}[stage]
        analyzer.save_checkpoint(root, analyzer.STAGE_CHECKPOINT_NAMES[needed], CANDIDATES)


def has_checkpoint(folder, stage):
    return analyzer.checkpoint_exists(folder, analyzer.STAGE_CHECKPOINT_NAMES[stage])


def run_failing_stage(folder, stage):
    """Child process body: run main() for one stage with a failing paid call."""
    failure = llm_api.ApiError("key rejected")
    with patch_analyzer(), \
            mock.patch.object(llm_api, "chat", side_effect=failure), \
            mock.patch.object(llm_api, "readiness_problem", return_value=None), \
            mock.patch.object(analyzer.requests, "post", side_effect=AssertionError("network")), \
            mock.patch.object(analyzer.requests, "get", side_effect=AssertionError("network")), \
            mock.patch.object(sys, "argv", ["analyzer", folder, "--stage", stage]):
        sys.exit(analyzer.main())


class AnalyzerTestCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = temp.name
        self.out = io.StringIO()
        # Every test starts from zero usage and leaves the real counters alone.
        for patcher in (
            mock.patch.dict(llm_api.USAGE, dict.fromkeys(llm_api.USAGE, 0)),
            mock.patch.dict(analyzer._API_USAGE_RECORDED,
                            dict.fromkeys(analyzer.API_USAGE_KEYS, 0)),
            mock.patch.dict(analyzer.CALL_STATS, {"ollama_calls": 0, "ollama_seconds": 0.0,
                                                  "ollama_retries": 0}),
            mock.patch.object(analyzer, "SCRIPT_DIR", Path(self.folder)),
            contextlib.redirect_stdout(self.out),
        ):
            patcher.__enter__()
            self.addCleanup(patcher.__exit__, None, None, None)
        self.post = self.patch(analyzer.requests, "post", side_effect=AssertionError("network"))
        self.get = self.patch(analyzer.requests, "get", side_effect=AssertionError("network"))

    def patch(self, target, name, **kwargs):
        patcher = mock.patch.object(target, name, **kwargs)
        value = patcher.start()
        self.addCleanup(patcher.stop)
        return value

    def use(self, backend="api", **extra):
        patcher = patch_analyzer(backend, **extra)
        patcher.start()
        self.addCleanup(patcher.stop)

    def chat(self, replies=good_reply):
        return self.patch(llm_api, "chat", new=FakeChat(replies))

    def assert_no_local_server_contact(self):
        # Call sites catch Exception, so a raising mock alone would be hidden.
        self.post.assert_not_called()
        self.get.assert_not_called()


class FailClosedTests(AnalyzerTestCase):
    def test_api_error_exits_the_process_with_code_1_and_saves_no_checkpoint(self):
        for stage in ("discovery", "verify", "judge"):
            with self.subTest(stage=stage):
                folder = os.path.join(self.folder, stage)
                make_stream_folder(folder, stage)
                child = subprocess.run(
                    [sys.executable, "-B", "-c",
                     "import sys, test_analyzer_api as t; t.run_failing_stage(*sys.argv[1:])",
                     folder, stage],
                    cwd=TESTS_DIR, capture_output=True, text=True, timeout=120,
                )
                self.assertEqual(child.returncode, 1, child.stdout + child.stderr)
                errors = [line for line in child.stdout.splitlines() if "[ERROR]" in line]
                self.assertEqual(len(errors), 1, child.stdout)
                self.assertIn("key rejected", errors[0])
                self.assertNotIn("Traceback", child.stderr)
                self.assertFalse(has_checkpoint(folder, stage))
                log = analyzer.step_subdir(folder, 5) / f"log_{stage}.txt"
                self.assertIn("key rejected", log.read_text(encoding="utf-8"))

    def test_stage_log_restores_stdout_on_system_exit(self):
        self.use()
        make_stream_folder(self.folder)
        self.patch(llm_api, "chat", side_effect=llm_api.ApiError("out of credit"))
        with self.assertRaises(SystemExit) as raised:
            analyzer.run_stage_discovery(self.folder)
        self.assertEqual(raised.exception.code, 1)
        self.assertIs(sys.stdout, self.out)

    def ask(self):
        payload = {"model": "test-model", "messages": [{"role": "user", "content": "hi"}],
                   "options": {"num_predict": 50}}
        return analyzer.ollama_generate(payload, timeout=1).json()["message"]["content"]

    def test_three_empty_replies_in_a_row_stop(self):
        self.use()
        self.chat(lambda messages: llm_api.Reply("<think>hmm</think>  ", "stop", False))
        self.assertEqual(self.ask(), "")
        self.assertEqual(self.ask(), "")
        with self.assertRaises(SystemExit) as raised:
            self.ask()
        self.assertEqual(raised.exception.code, 1)
        self.assertEqual(self.out.getvalue().count("[ERROR]"), 1)

    def test_quiet_parts_do_not_stop_a_model_that_has_answered(self):
        self.use()
        replies = iter([llm_api.Reply("fine", "stop", False)] + [llm_api.Reply("", "stop", False)] * 6)
        self.chat(lambda messages: next(replies))
        self.assertEqual([self.ask() for _ in range(7)], ["fine"] + [""] * 6)

    def test_blocked_replies_stop_even_after_a_good_one(self):
        self.use()
        blocked = llm_api.Reply("", "content_filter", True)
        replies = iter([llm_api.Reply("fine", "stop", False), blocked, blocked, blocked])
        self.chat(lambda messages: next(replies))
        for _ in range(3):
            self.ask()
        with self.assertRaises(SystemExit):
            self.ask()

    def test_one_blocked_reply_does_not_stop_and_a_good_one_resets(self):
        self.use()
        blocked = llm_api.Reply("", "content_filter", True)
        good = llm_api.Reply("<think>x</think>\nfine", "stop", False)
        replies = iter([blocked, good, blocked, blocked, good, blocked])
        self.chat(lambda messages: next(replies))
        self.assertEqual([self.ask() for _ in range(6)], ["", "fine", "", "", "fine", ""])
        self.assertIn("blocked reply", self.out.getvalue())
        self.assertNotIn("[ERROR]", self.out.getvalue())

    def test_a_stage_of_empty_replies_saves_no_checkpoint(self):
        self.use()
        make_stream_folder(self.folder)
        self.chat(lambda messages: llm_api.Reply("", "stop", False))
        with self.assertRaises(SystemExit):
            analyzer.run_stage_discovery(self.folder)
        self.assertFalse(has_checkpoint(self.folder, "discovery"))


class ApiArmTests(AnalyzerTestCase):
    def test_discovery_passes_share_the_transcript(self):
        self.use()
        make_stream_folder(self.folder)
        fake = self.chat()
        analyzer.run_stage_discovery(self.folder)
        shared = [call[4]["shared"] for call in fake.calls]
        self.assertEqual(len(shared), 3)
        self.assertEqual(len(set(shared)), 1)
        self.assertTrue(shared[0].startswith("<transcript>"))
        questions = [call[2] for call in fake.calls]
        self.assertEqual([q[0]["content"] for q in questions], [p[0] for p in analyzer.PROMPTS])

    def test_replies_are_saved_with_the_vod_and_forced_stages_ask_again(self):
        make_stream_folder(self.folder)
        self.patch(llm_api, "readiness_problem", return_value=None)
        for argv, reuse in ((["a", self.folder], True), (["a", self.folder, "--stage", "discovery"], False)):
            with self.subTest(argv=argv[2:]):
                self.use()
                fake = self.chat()
                self.patch(sys, "argv", new=argv)
                analyzer.main()
                folder = os.path.join(analyzer.step_subdir(os.path.abspath(self.folder), 5), "api_replies")
                self.assertEqual({(call[4]["replies_dir"], call[4]["reuse"]) for call in fake.calls}, {(folder, reuse)})

    def test_call_passes_the_settings_to_llm_api(self):
        self.use(API_REASONING_EFFORT="low", API_MAX_REQUESTS=7)
        fake = self.chat()
        messages = [{"role": "user", "content": "hi"}]
        analyzer.ollama_generate(
            {"model": "m", "messages": messages, "options": {"num_predict": 42}}, timeout=1)
        self.assertEqual(fake.calls, [("https://api.example.test/v1", "m", messages, 42,
                                       {"effort": "low", "max_requests": 7, "shared": None, "flex": False,
                                        "timeout": 600, "replies_dir": None, "reuse": True})])
        self.assertEqual(analyzer.CALL_STATS["ollama_calls"], 1)

    def test_judge_role_uses_separate_provider_and_key(self):
        self.use(JUDGE_BACKEND="api", JUDGE_MODEL="judge-x",
                 JUDGE_API_BASE_URL="https://judge.example.test/v1", JUDGE_API_MODEL="judge-x")
        fake = self.chat()
        payload = {"model": "local-model", "messages": [{"role": "user", "content": "hi"}],
                   "options": {"num_predict": 42}}
        analyzer.ollama_generate(payload, timeout=1, role="judge")
        analyzer.ollama_generate(payload, timeout=1)
        self.assertEqual(fake.calls[0][:2], ("https://judge.example.test/v1", "judge-x"))
        self.assertEqual(fake.calls[0][4]["key_env"], "POG_JUDGE_API_KEY")
        self.assertEqual(fake.calls[1][:2], ("https://api.example.test/v1", "local-model"))
        self.assertNotIn("key_env", fake.calls[1][4])

    def test_judge_api_is_checked_on_its_own_address(self):
        self.use(JUDGE_BACKEND="api", JUDGE_MODEL="judge-x",
                 JUDGE_API_BASE_URL="https://judge.example.test/v1", JUDGE_API_MODEL="judge-x")
        ready = self.patch(llm_api, "readiness_problem", return_value=None)
        self.assertTrue(analyzer.require_ollama_ready("http://localhost:11434/api/generate"))
        self.assertEqual(ready.call_args_list, [mock.call("https://api.example.test/v1", "test-model")])
        self.assertTrue(analyzer._require_judge_api_ready())
        self.assertEqual(ready.call_args_list[1], mock.call(
            "https://judge.example.test/v1", "judge-x", key_env="POG_JUDGE_API_KEY",
            url_name="JUDGE_API_BASE_URL", model_name="JUDGE_API_MODEL"))

    def test_full_run_never_contacts_a_local_server(self):
        self.use()
        make_stream_folder(self.folder)
        fake = self.chat()
        ready = self.patch(llm_api, "readiness_problem", return_value=None)
        self.patch(sys, "argv", new=["analyzer", self.folder])

        self.assertEqual(analyzer.main(), 0)

        # Three discovery passes, one verify batch, one judge call.
        self.assertEqual([call[1] for call in fake.calls], ["test-model"] * 3 + ["test-judge"] * 2)
        self.assert_no_local_server_contact()
        self.assertEqual(ready.call_args_list, [
            mock.call("https://api.example.test/v1", "test-model"),
            mock.call("https://api.example.test/v1", "test-judge", probe=False),
        ])
        output = self.out.getvalue()
        self.assertEqual(output.count("Transcript text will be sent to api.example.test "
                                      "(discovery model: test-model, judge model: test-judge)."), 1)
        self.assertEqual(output.count("Hosted API usage:"), len(analyzer.STAGE_ORDER))
        self.assertIn(f"{len(fake.calls)} hosted API call(s)", output)
        self.assertNotIn("Ollama", output)

        # Each request is folded into the totals exactly once, and the counter
        # llm_api uses for its request cap is left alone.
        self.assertEqual(llm_api.USAGE["requests"], len(fake.calls))
        folder5 = analyzer.step_subdir(self.folder, 5)
        for name in ("pipeline_stats.json", analyzer.RUN_INFO_FILENAME):
            with self.subTest(file=name):
                text = (folder5 / name).read_text(encoding="utf-8")
                data = json.loads(text)
                self.assertEqual(data["llm_backend"], "api")
                self.assertEqual(data["api_requests"], len(fake.calls))
                self.assertEqual(data["api_prompt_tokens"], 100 * len(fake.calls))
                self.assertEqual(data["api_completion_tokens"], 10 * len(fake.calls))
                self.assertAlmostEqual(data["api_cost"], 0.001 * len(fake.calls))
                self.assertNotIn("api.example.test", text)
        history = Path(self.folder) / analyzer.RUN_HISTORY_FILENAME
        header = history.read_text(encoding="utf-8").splitlines()[0]
        self.assertNotIn("api_", header)
        self.assertNotIn("llm_backend", header)

    def test_model_management_arms_do_nothing_local(self):
        self.use()
        self.assertTrue(analyzer.ollama_model_loaded("m", "http://localhost:11434"))
        analyzer.ensure_ollama_model_ready("m", "http://localhost:11434", "judge")
        analyzer.unload_ollama_model("m")
        analyzer.unload_all_ollama_models()
        self.assert_no_local_server_contact()

    def test_not_ready_stops_before_a_forced_stage_deletes_checkpoints(self):
        self.use()
        make_stream_folder(self.folder, "judge")
        self.patch(llm_api, "readiness_problem", return_value="No API key saved")
        self.patch(sys, "argv", new=["analyzer", self.folder, "--stage", "verify"])
        self.assertEqual(analyzer.main(), 1)
        self.assertTrue(has_checkpoint(self.folder, "verify"))
        self.assertIn("No API key saved", self.out.getvalue())
        self.assert_no_local_server_contact()

    def test_discovery_failure_names_the_hosted_api(self):
        self.use()
        make_stream_folder(self.folder)
        self.patch(llm_api, "chat", side_effect=ValueError("odd"))
        with self.assertRaises(SystemExit):
            analyzer.run_stage_discovery(self.folder)
        self.assertIn("while calling the hosted API", self.out.getvalue())
        self.assertNotIn("Ollama", self.out.getvalue())

    def test_older_stats_file_without_the_new_keys(self):
        self.use()
        make_stream_folder(self.folder)
        analyzer.save_pipeline_stats(self.folder, {
            "ollama_calls": 5, "ollama_seconds": 1.0, "ollama_retries": 0,
            "audio_scan_candidates_found": 0, "audio_scan_candidates_kept": 0,
            "stage_seconds": {},
        })
        self.assertEqual(analyzer.write_run_info(self.folder, [])["api_requests"], 0)
        llm_api.USAGE["requests"] += 2
        analyzer.record_stage_stats(self.folder, "verify", 1.0)
        llm_api.USAGE["requests"] += 3
        analyzer.record_stage_stats(self.folder, "judge", 1.0)
        stats = analyzer.load_pipeline_stats(self.folder)
        self.assertEqual((stats["api_requests"], stats["ollama_calls"]), (5, 5))


class JudgeLoopTests(AnalyzerTestCase):
    """The model ranks every row it is given, ignoring "top N only"."""

    def judge(self, pool_size, batch_size):
        self.use("ollama")
        self.patch(analyzer, "JUDGE_BATCH_SIZE", new=batch_size)
        calls = []

        def every_row(payload, *args, **kwargs):
            calls.append(payload)
            if len(calls) > 100:
                # Not an Exception: run_judge_tournament would swallow that.
                raise KeyboardInterrupt("judge loop did not end")
            stamps = re.findall(r"Timestamp=(\S+)", payload["messages"][-1]["content"])
            rows = "\n".join(f"{n},5,{stamp},t" for n, stamp in enumerate(stamps, start=1))
            return mock.Mock(json=lambda: {"message": {"content": rows}})

        self.patch(analyzer, "ollama_generate", side_effect=every_row)
        return analyzer.run_judge_tournament(self.pool(pool_size), "top {keep_n}", 3)

    @staticmethod
    def pool(size):
        return [{"Timestamp": f"00:{n:02d}:00", "Score": 5, "Title": f"Moment {n}", "Reason": "r"}
                for n in range(size)]

    def test_ends_when_the_model_returns_every_row(self):
        self.assertEqual(len(self.judge(20, 4)), 3)

    def test_ends_when_batch_size_is_1(self):
        self.assertEqual(len(self.judge(5, 1)), 3)


class DecisionsJudgeTests(AnalyzerTestCase):
    """The judge API address ending in /decisions switches verify/judge to it."""

    def use_decisions(self, **extra):
        self.use("api", JUDGE_BACKEND="api", JUDGE_MODEL="judge-x",
                 JUDGE_API_BASE_URL="https://openrouter.ai/api/v1/decisions",
                 JUDGE_API_MODEL="perplexity/pplx-decider-v1.3:free", **extra)

    def test_verify_uses_noul_probabilities(self):
        self.use_decisions()
        calls = []

        def decide(url, model, state, questions, **kwargs):
            calls.append((url, model, state, questions, kwargs))
            return {"item_1": {"type": "noul", "noul": 0.91},
                    "item_2": {"type": "noul", "noul": 0.08}}

        self.patch(llm_api, "decide", side_effect=decide)
        highlights = [
            {"Timestamp": "00:01:00", "Title": "clutch", "Reason": "wins alone"},
            {"Timestamp": "00:02:00", "Title": "made up", "Reason": "not in transcript"},
        ]
        verified, total, parsed = analyzer.verify_candidates(
            highlights, {}, analyzer.VERIFY_PROMPT_HEADER, self.folder)
        self.assertEqual(verified, highlights[:1])
        self.assertEqual((total, parsed), (2, 2))
        url, model, state, questions, kwargs = calls[0]
        self.assertEqual(url, "https://openrouter.ai/api/v1/decisions")
        self.assertEqual(model, "perplexity/pplx-decider-v1.3:free")
        self.assertEqual(questions["item_1"]["type"], "noul")
        self.assertIn("clutch", state)
        self.assertIn("clutch", questions["item_1"]["instructions"])
        self.assertEqual(kwargs["key_env"], "POG_JUDGE_API_KEY")
        self.assertEqual(analyzer.CALL_STATS["ollama_calls"], 1)

    def test_judge_uses_score_answers(self):
        self.use_decisions()
        calls = []

        def decide(url, model, state, questions, **kwargs):
            calls.append((url, model, state, questions, kwargs))
            return {"item_1": {"type": "score", "score": 7.4},
                    "item_2": {"type": "score", "score": 2.0},
                    "item_3": {"type": "score", "score": 0.0}}

        self.patch(llm_api, "decide", side_effect=decide)
        pool = [
            {"Timestamp": "00:01:00", "Score": 5, "Title": "one", "Reason": "r1"},
            {"Timestamp": "00:02:00", "Score": 9, "Title": "two", "Reason": "r2"},
            {"Timestamp": "00:03:00", "Score": 7, "Title": "three", "Reason": "r3"},
        ]
        ranked = analyzer.run_judge_batch(pool, 2, "top {keep_n}", None)
        self.assertEqual([h["Title"] for h in ranked], ["one", "two"])
        self.assertEqual([h["JudgeScore"] for h in ranked], [8, 3])
        url, model, state, questions, kwargs = calls[0]
        self.assertEqual(url, "https://openrouter.ai/api/v1/decisions")
        self.assertEqual(model, "perplexity/pplx-decider-v1.3:free")
        self.assertEqual(questions["item_1"]["type"], "score")
        self.assertEqual(len(questions["item_1"]["criteria"]), 10)
        self.assertIn("TranscriptSnippet", state)
        self.assertIn("ItemNumber=1", questions["item_1"]["instructions"])
        self.assertEqual(kwargs["key_env"], "POG_JUDGE_API_KEY")

    def test_decisions_api_error_stops_without_falling_back(self):
        self.use_decisions()
        self.patch(llm_api, "decide", side_effect=llm_api.ApiError("model unavailable"))
        with self.assertRaises(SystemExit) as raised:
            analyzer.verify_candidates(CANDIDATES[:1], {}, analyzer.VERIFY_PROMPT_HEADER, self.folder)
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("Decisions API call failed: model unavailable", self.out.getvalue())
        self.assert_no_local_server_contact()


class MissingClientTests(AnalyzerTestCase):
    """An older updater installs the new analyzer without llm_api.py."""

    def run_without_llm_api(self, backend, code, *args):
        install = Path(self.folder) / "install"
        install.mkdir(exist_ok=True)
        for source in TESTS_DIR.parent.glob("*.py"):
            if source.name != "llm_api.py":
                shutil.copy(source, install)
        env = {k: v for k, v in os.environ.items() if k not in ("LLM_BACKEND", "PYTHONPATH")}
        if backend:
            env["LLM_BACKEND"] = backend
        return subprocess.run([sys.executable, "-B", "-c", code, *args], cwd=install, env=env,
                              capture_output=True, text=True, timeout=120)

    def test_local_backends_import_and_record_stats(self):
        code = "\n".join((
            "import sys, analyze_highlights_emotion as a",
            "folder = sys.argv[1]",
            "a.record_stage_stats(folder, 'verify', 1.0)",
            "a.write_run_info(folder, [])",
            "assert 'llm_api' not in sys.modules",
        ))
        for backend in (None, "llamacpp"):
            for older, expected in (({}, 0), ({"api_requests": 7}, 7)):
                with self.subTest(backend=backend, older=older):
                    make_stream_folder(self.folder)
                    analyzer.save_pipeline_stats(self.folder, {
                        "ollama_calls": 0, "ollama_seconds": 0.0, "ollama_retries": 0,
                        "audio_scan_candidates_found": 0, "audio_scan_candidates_kept": 0,
                        "stage_seconds": {}, **older,
                    })
                    child = self.run_without_llm_api(backend, code, self.folder)
                    self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
                    info = analyzer.step_subdir(self.folder, 5) / analyzer.RUN_INFO_FILENAME
                    for data in (analyzer.load_pipeline_stats(self.folder),
                                 json.loads(info.read_text(encoding="utf-8"))):
                        self.assertEqual(data["api_requests"], expected)
                        self.assertEqual(data["api_cost"], 0)

    def test_api_backend_says_the_file_is_missing_before_deleting_anything(self):
        code = "import sys, analyze_highlights_emotion as a; sys.exit(a.main())"
        for stage in ("verify", "export"):
            with self.subTest(stage=stage):
                folder = os.path.join(self.folder, stage)
                make_stream_folder(folder, "judge")
                analyzer.save_checkpoint(folder, analyzer.STAGE_CHECKPOINT_NAMES["judge"], CANDIDATES)
                markers = Path(folder) / "top10_markers.edl"
                markers.write_text("x", encoding="utf-8")
                child = self.run_without_llm_api("api", code, folder, "--stage", stage)
                self.assertEqual(child.returncode, 1, child.stdout + child.stderr)
                errors = [line for line in child.stdout.splitlines() if "[ERROR]" in line]
                self.assertEqual(len(errors), 1, child.stdout)
                self.assertIn("llm_api.py is missing", errors[0])
                self.assertNotIn("Traceback", child.stderr)
                self.assertTrue(has_checkpoint(folder, "verify"))
                self.assertTrue(has_checkpoint(folder, "judge"))
                self.assertTrue(markers.exists())


class OllamaArmTests(AnalyzerTestCase):
    def test_posts_the_same_payload_object_to_the_same_url(self):
        self.use("ollama")
        self.post.side_effect = None
        chat = self.patch(llm_api, "chat")
        payload = {"model": "m", "messages": [], "think": False, "options": {"num_predict": 1}}
        for url, expected in (("http://host/api/chat", "http://host/api/chat"),
                              (None, analyzer.OLLAMA_URL)):
            with self.subTest(url=url):
                self.post.reset_mock()
                response = analyzer.ollama_generate(payload, timeout=12, url=url)
                self.post.assert_called_once_with(expected, json=payload, timeout=12)
                self.assertIs(self.post.call_args.kwargs["json"], payload)
                self.assertIs(response, self.post.return_value)
        chat.assert_not_called()


if __name__ == "__main__":
    unittest.main()
