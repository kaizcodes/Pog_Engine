"""Hosted-API settings: active_models, the config writer and the form checks.

No window is opened, no network is used and no real key store is touched.
Run: python -m unittest discover -s tests -p test_settings_api.py
"""
from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import configure_models  # noqa: E402
import pipeline_config as cfg  # noqa: E402

API_SETTINGS = {
    "JUDGE_BACKEND": "HIGHLIGHT_JUDGE_BACKEND",
    "JUDGE_API_BASE_URL": "HIGHLIGHT_JUDGE_API_BASE_URL",
    "JUDGE_API_MODEL": "HIGHLIGHT_JUDGE_API_MODEL",
    "API_BASE_URL": "HIGHLIGHT_API_BASE_URL",
    "API_MODEL": "HIGHLIGHT_API_MODEL",
    "API_JUDGE_MODEL": "HIGHLIGHT_API_JUDGE_MODEL",
    "API_REASONING_EFFORT": "HIGHLIGHT_API_REASONING_EFFORT",
    "API_MAX_REQUESTS": "HIGHLIGHT_API_MAX_REQUESTS",
}


def _clean_env(**overrides) -> dict:
    """The current environment minus every variable these tests depend on."""
    drop = {"LLM_BACKEND", "HIGHLIGHT_MODEL", "HIGHLIGHT_JUDGE_MODEL", "POG_API_KEY", "POG_JUDGE_API_KEY",
            *API_SETTINGS.values()}
    env = {name: value for name, value in os.environ.items() if name.upper() not in drop}
    env.update(overrides)
    return env


class ApiError(Exception):
    pass


def _stub_llm_api(**attributes) -> types.ModuleType:
    """Stand-in for llm_api with the interface the settings code calls."""
    module = types.ModuleType("llm_api")
    module.KEY_ENV = "POG_API_KEY"
    module.ApiError = ApiError

    def validate_base_url(base_url, name="API_BASE_URL"):
        if not base_url.startswith("https://"):
            raise ApiError(f"{name} must use https")
        return base_url.rstrip("/")

    module.validate_base_url = validate_base_url
    module.host_of = lambda base_url: base_url.split("/")[2]
    module.__dict__.update(attributes)
    return module


class ReloadedConfig(unittest.TestCase):
    def reload(self, **env):
        patcher = mock.patch.dict(os.environ, _clean_env(**env), clear=True)
        patcher.start()
        self.addCleanup(importlib.reload, cfg)  # runs after the env is restored
        self.addCleanup(patcher.stop)
        importlib.reload(cfg)


class ActiveModelsTest(ReloadedConfig):
    local = {"HIGHLIGHT_MODEL": "local-a", "HIGHLIGHT_JUDGE_MODEL": "local-b"}
    hosted = {"HIGHLIGHT_API_MODEL": "hosted-a", "HIGHLIGHT_API_JUDGE_MODEL": "hosted-b"}

    def test_default_backend_is_ollama(self):
        self.reload()
        self.assertEqual(cfg.LLM_BACKEND, "ollama")
        self.assertEqual(cfg.active_models(), (cfg.MODEL, cfg.JUDGE_MODEL))

    def test_local_backends_use_the_local_pair(self):
        for backend in ("ollama", "llamacpp"):
            with self.subTest(backend=backend):
                self.reload(LLM_BACKEND=backend, **self.local, **self.hosted)
                self.assertEqual(cfg.active_models(), ("local-a", "local-b"))

    def test_api_uses_the_api_pair(self):
        self.reload(LLM_BACKEND=" API ", **self.local, **self.hosted)
        self.assertEqual(cfg.active_models(), ("hosted-a", "hosted-b"))

    def test_api_empty_judge_means_same_model(self):
        self.reload(LLM_BACKEND="api", HIGHLIGHT_API_MODEL="hosted-a")
        self.assertEqual(cfg.active_models(), ("hosted-a", "hosted-a"))

    def test_reasoning_effort_is_normalised(self):
        for raw, expected in (("  LOW ", "low"), ("None", "none"), ("  ", "none")):
            with self.subTest(raw=raw):
                self.reload(HIGHLIGHT_API_REASONING_EFFORT=raw)
                self.assertEqual(cfg.API_REASONING_EFFORT, expected)

    def test_separate_judge_api_replaces_only_the_judge(self):
        for backend in ("ollama", "llamacpp", "api"):
            with self.subTest(backend=backend):
                self.reload(LLM_BACKEND=backend, HIGHLIGHT_MODEL="local-a", HIGHLIGHT_JUDGE_MODEL="local-b",
                            HIGHLIGHT_API_MODEL="hosted-a", HIGHLIGHT_API_JUDGE_MODEL="hosted-b",
                            HIGHLIGHT_JUDGE_BACKEND=" API ", HIGHLIGHT_JUDGE_API_MODEL="judge-x")
                discovery = "hosted-a" if backend == "api" else "local-a"
                self.assertEqual(cfg.active_models(), (discovery, "judge-x"))
                self.assertTrue(cfg.judge_uses_api())

    def test_clip_judge_service_ignores_judge_api(self):
        self.reload(HIGHLIGHT_JUDGE_BACKEND="api", HIGHLIGHT_JUDGE_SERVICE="nace",
                    HIGHLIGHT_JUDGE_API_MODEL="judge-x")
        self.assertFalse(cfg.judge_uses_api())


class ReadinessTest(ReloadedConfig):
    def setUp(self):
        self.calls = []
        self.problems = {}

        def readiness_problem(base_url, model, probe=True):
            self.calls.append((model, probe))
            return self.problems.get(model)

        patcher = mock.patch.dict(sys.modules, {"llm_api": _stub_llm_api(readiness_problem=readiness_problem)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.reload(LLM_BACKEND="api", HIGHLIGHT_API_MODEL="a", HIGHLIGHT_API_JUDGE_MODEL="b")

    def test_ready_checks_both_models_and_probes_once(self):
        self.assertTrue(cfg.llm_is_reachable("https://example.test/v1"))
        self.assertEqual(self.calls, [("a", True), ("b", False)])

    def test_message_carries_the_specific_fix(self):
        self.problems["b"] = "No API key: save one in the settings window."
        self.assertFalse(cfg.llm_is_reachable("https://example.test/v1"))
        self.assertIn(self.problems["b"], cfg.llm_not_ready_message("https://example.test/v1"))


class ConfigWriterTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.target = self.folder / "pipeline_config.py"
        shutil.copyfile(REPO / "pipeline_config.py", self.target)

    def imported_settings(self) -> dict:
        names = ["LLM_BACKEND", *API_SETTINGS]
        code = f"import json, pipeline_config as c; print(json.dumps({{n: getattr(c, n) for n in {names!r}}}))"
        result = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=self.folder, env=_clean_env(), capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def write(self, values: dict) -> None:
        ok, message = cfg.apply_config_values(values, str(self.target))
        self.assertTrue(ok, message)
        self.assertNotIn("Skipped", message)

    def test_each_new_setting_is_rewritten(self):
        new_values = {
            "JUDGE_BACKEND": "api",
            "JUDGE_API_BASE_URL": "https://api.perplexity.ai",
            "JUDGE_API_MODEL": "sonar-pro",
            "API_BASE_URL": "https://openrouter.ai/api/v1",
            "API_MODEL": "vendor/model-x",
            "API_JUDGE_MODEL": "vendor/model-y",
            "API_REASONING_EFFORT": "low",
            "API_MAX_REQUESTS": 42,
        }
        for key, value in new_values.items():
            with self.subTest(key=key):
                self.write({key: value})
                self.assertEqual(self.imported_settings()[key], value)
        settings = self.imported_settings()
        self.assertEqual({key: settings[key] for key in new_values}, new_values)

    def test_backend_can_be_saved_as_api(self):
        self.write({"LLM_BACKEND": "api"})
        self.assertEqual(self.imported_settings()["LLM_BACKEND"], "api")

    def test_empty_judge_model_still_reads_as_empty(self):
        self.write({"API_JUDGE_MODEL": "temporary"})
        self.write({"API_JUDGE_MODEL": ""})
        self.assertEqual(self.imported_settings()["API_JUDGE_MODEL"], "")


class NoKeySettingTest(unittest.TestCase):
    def test_no_editable_row_names_a_key(self):
        secret = re.compile(r"(^|_)(API_?KEY|KEY|SECRET|TOKEN|PASSWORD)(_|$)", re.IGNORECASE)
        for param in cfg.EDITABLE_PARAMS:
            for name in (param["key"], param["env"]):
                self.assertIsNone(secret.search(name), name)

    def test_api_rows_sit_in_the_box_or_the_options(self):
        rows = {param["key"]: param for param in cfg.EDITABLE_PARAMS}
        for key, env in API_SETTINGS.items():
            self.assertEqual(rows[key]["env"], env)
            box = {"JUDGE_BACKEND": "LLM backend", "JUDGE_API_BASE_URL": "LLM backend",
                   "JUDGE_API_MODEL": "LLM backend", "API_BASE_URL": "LLM backend",
                   "API_MODEL": "LLM backend", "API_JUDGE_MODEL": "LLM backend"}
            self.assertEqual(rows[key]["stage"], box.get(key, "Hosted API options"))


class FormTest(unittest.TestCase):
    def setUp(self):
        self.stored = {}
        stub = _stub_llm_api(
            load_key=lambda url, env: os.environ.get(env) or self.stored.get(url),
            save_key=self.stored.__setitem__,
            delete_key=lambda url: self.stored.pop(url, None),
        )
        for patcher in (
            mock.patch.dict(sys.modules, {"llm_api": stub}),
            mock.patch.dict(os.environ, _clean_env(), clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def form(self, **changes) -> dict:
        return {
            "LLM_BACKEND": "api", "API_BASE_URL": "https://example.test/v1",
            "API_MODEL": "m", "API_JUDGE_MODEL": "", "API_REASONING_EFFORT": "none",
            "JUDGE_SERVICE": "llm", "JUDGE_BACKEND": "same", "JUDGE_API_BASE_URL": "", "JUDGE_API_MODEL": "",
            **changes,
        }

    def test_valid_api_form_with_empty_judge(self):
        self.assertEqual(configure_models.api_field_problems(self.form()), [])

    def test_api_needs_a_model_and_a_good_url(self):
        problems = configure_models.api_field_problems(self.form(API_MODEL="", API_BASE_URL="http://example.test"))
        self.assertEqual(problems, ["API_MODEL: enter a model name", "API_BASE_URL must use https"])

    def test_local_backend_does_not_require_api_fields(self):
        form = self.form(LLM_BACKEND="ollama", API_MODEL="", API_BASE_URL="")
        self.assertEqual(configure_models.api_field_problems(form), [])

    def test_judge_api_override_requires_its_own_model_and_address(self):
        form = self.form(LLM_BACKEND="ollama", JUDGE_BACKEND="api", JUDGE_API_BASE_URL="", JUDGE_API_MODEL="")
        self.assertEqual(configure_models.api_field_problems(form),
                         ["JUDGE_API_MODEL: enter a model name", "JUDGE_API_BASE_URL must use https"])
        good = self.form(LLM_BACKEND="ollama", JUDGE_BACKEND="api",
                         JUDGE_API_BASE_URL="https://api.perplexity.ai", JUDGE_API_MODEL="sonar-pro")
        self.assertEqual(configure_models.api_field_problems(good), [])

    def test_clip_judge_service_does_not_need_judge_api_fields(self):
        form = self.form(LLM_BACKEND="ollama", JUDGE_SERVICE="nace", JUDGE_BACKEND="api",
                         JUDGE_API_BASE_URL="", JUDGE_API_MODEL="")
        self.assertEqual(configure_models.api_field_problems(form), [])

    def test_unescapable_characters_are_rejected_for_every_backend(self):
        for bad in ('a"b', "a'b", "a\\b", "a(b", "a)b", "a b", "a\n", "a\x00"):
            for backend in ("api", "ollama"):
                with self.subTest(bad=bad, backend=backend):
                    form = self.form(LLM_BACKEND=backend, API_JUDGE_MODEL=bad)
                    self.assertEqual(len(configure_models.api_field_problems(form)), 1)

    def test_key_actions_report_the_host_and_never_the_key(self):
        url, key = "https://example.test/v1", "sk-secret-value"
        messages = [configure_models.api_key_status(url)]
        messages.append(configure_models.save_api_key(url, key)[1])
        self.assertEqual(self.stored, {url: key})
        messages.append(configure_models.api_key_status(url))
        os.environ["POG_API_KEY"] = key
        messages.append(configure_models.api_key_status(url))
        self.assertIn("POG_API_KEY", messages[-1])
        messages.append(configure_models.remove_api_key(url)[1])
        self.assertEqual(self.stored, {})
        for message in messages:
            self.assertIn("example.test", message)
            self.assertNotIn(key, message)

    def test_blank_key_and_bad_url_save_nothing(self):
        self.assertFalse(configure_models.save_api_key("https://example.test/v1", "  ")[0])
        self.assertFalse(configure_models.save_api_key("http://example.test", "sk-x")[0])
        self.assertEqual(self.stored, {})


if __name__ == "__main__":
    unittest.main()
