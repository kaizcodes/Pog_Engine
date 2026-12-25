"""Tk GUI for choosing Ollama models and pipeline defaults.

The form reads its fields and presets from pipeline_config.py. Saving updates
the defaults in that file; it does not install packages or run the installer.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

# Allow direct launch from any working directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline_config as cfg  # noqa: E402


def _current_values() -> dict:
    return {param["key"]: getattr(cfg, param["key"], None) for param in cfg.EDITABLE_PARAMS}


def _apply_role_tuning(role: str, model: str, set_state_value, log) -> None:
    tuning = cfg.tuning_for_role(model, role)
    if not tuning:
        return
    for key, value in tuning.items():
        set_state_value(key, value)
    log(f"Applied {role} tuning for {model}: " + ", ".join(f"{k}={v}" for k, v in tuning.items()))


# --- Hosted API --------------------------------------------------------------
# Window-free so tests can call these. llm_api is imported inside each one so
# the configurator still opens for local backends if llm_api.py is missing.
# The API key is never a setting: it goes only to llm_api's key store.
_API_TEXT_KEYS = ("API_BASE_URL", "API_MODEL", "API_JUDGE_MODEL", "JUDGE_API_BASE_URL", "JUDGE_API_MODEL",
                  "API_REASONING_EFFORT", "JEV_MODEL", "NACE_MODEL", "LLAMA_SERVER_URL")
_LLM_API_MISSING = "llm_api.py is missing - update or reinstall Pog_Engine."


def judge_api_active(values: dict) -> bool:
    """True when verify/judge are set to the separate judge API provider."""
    service = str(values.get("JUDGE_SERVICE", "llm") or "llm").strip().lower()
    return str(values.get("JUDGE_BACKEND", "same") or "same").strip().lower() == "api" and service not in JUDGE_NAMES


def api_field_problems(values: dict) -> list[str]:
    """Reasons the form's API fields cannot be saved (empty list = fine)."""
    problems: list[str] = []
    for key in _API_TEXT_KEYS:
        # The config writer puts these between quotes without escaping them.
        text = str(values.get(key) or "")
        if any(ch in "\"'\\()" or ch.isspace() or not ch.isprintable() for ch in text):
            problems.append(f"{key}: remove quotes, backslashes, parentheses, spaces and control characters")
    backend = str(values.get("LLM_BACKEND", "") or "").strip().lower()
    judge_api = judge_api_active(values)
    if backend != "api" and not judge_api:
        return problems
    if backend == "api" and not str(values.get("API_MODEL") or "").strip():
        problems.append("API_MODEL: enter a model name")
    if judge_api and not str(values.get("JUDGE_API_MODEL") or "").strip():
        problems.append("JUDGE_API_MODEL: enter a model name")
    try:
        import llm_api
    except ImportError:
        return problems + [_LLM_API_MISSING]
    if backend == "api":
        try:
            llm_api.validate_base_url(str(values.get("API_BASE_URL") or ""))
        except llm_api.ApiError as exc:
            problems.append(str(exc))  # llm_api's text already names the setting
    if judge_api:
        try:
            llm_api.validate_base_url(str(values.get("JUDGE_API_BASE_URL") or ""), "JUDGE_API_BASE_URL")
        except llm_api.ApiError as exc:
            problems.append(str(exc))
    return problems


def service_api(service: str) -> tuple[str, str]:
    """(address, key environment variable) of a clip judge service."""
    from judge_service import SERVICES
    return SERVICES[service].base_url, SERVICES[service].key_env


def has_api_key(base_url: str, env: str | None = None) -> bool:
    try:
        import llm_api
        return bool(llm_api.load_key(llm_api.validate_base_url(base_url), env or llm_api.KEY_ENV))
    except Exception:  # bad address, bad key or missing file: api_key_status() says which
        return False


JUDGE_NAMES = {"jev": "Jev", "nace": "Nace"}
PICKER_GROUPS = {"LLM_BACKEND": "Find clips", "JUDGE_SERVICE": "Rank clips"}  # first row -> heading


def picker_rows(backend: str, service: str, judge_backend: str = "same") -> set[str]:
    """The rows the box at the top shows for the current choices."""
    rows = {"LLM_BACKEND", "JUDGE_SERVICE"}
    judge_api = service not in JUDGE_NAMES and str(judge_backend).strip().lower() == "api"
    if service not in JUDGE_NAMES:
        rows.add("JUDGE_BACKEND")
    if backend == "api":
        rows |= {"API_MODEL", "API_BASE_URL", "API_KEY"}
        if not judge_api:
            rows.add("API_JUDGE_MODEL")
    elif backend == "llamacpp":
        rows.update(LLAMA_KEYS)
        if judge_api:
            rows -= {"LLAMA_JUDGE_MODEL_PATH"}
    else:
        rows |= {"MODEL", "JUDGE_MODEL", "SCAN"}
        if judge_api:
            rows -= {"JUDGE_MODEL"}
    if judge_api:
        rows |= {"JUDGE_API_BASE_URL", "JUDGE_API_MODEL", "JUDGE_API_KEY"}
    if service in JUDGE_NAMES:
        rows -= {"JUDGE_MODEL", "API_JUDGE_MODEL", "LLAMA_JUDGE_MODEL_PATH", "JUDGE_BACKEND",
                 "JUDGE_API_BASE_URL", "JUDGE_API_MODEL", "JUDGE_API_KEY"}
        rows |= {f"{service.upper()}_MODEL", "SERVICE_KEY"}
        if service == "nace":
            rows.add("NACE_PLAN")
    return rows


LLAMA_KEYS = ("LLAMA_DISCOVERY_MODEL_PATH", "LLAMA_JUDGE_MODEL_PATH", "LLAMA_MODEL_PATH",
              "LLAMA_SERVER_URL", "LLAMA_CONTEXT_SIZE")
API_OPTION_KEYS = ("API_REASONING_EFFORT", "API_MAX_REQUESTS", "API_FLEX")


def dark_rows(backend: str, service: str, api_key: bool, service_key: bool, address: str = "",
              judge_backend: str = "same", judge_api_key: bool = True, judge_address: str = "") -> dict[str, str]:
    """The visible rows that cannot be used right now, each with the reason to show."""
    dark = {}
    judge_api = service not in JUDGE_NAMES and str(judge_backend).strip().lower() == "api"
    if backend == "api":
        if not api_key:
            names = ["API_MODEL"] + ([] if judge_api else ["API_JUDGE_MODEL"])
            dark.update(dict.fromkeys(names, "Save the LLM API key above to choose a model."))
        addresses = [address] + ([judge_address] if judge_api else [])
        if all("//api.anthropic.com" in item for item in addresses):
            dark["API_REASONING_EFFORT"] = "Not used with Claude, which decides itself how much to think."
        if not any("//api.openai.com" in item for item in addresses):
            dark["API_FLEX"] = "Only OpenAI has this."
    if service in JUDGE_NAMES and not service_key:
        dark[f"{service.upper()}_MODEL"] = f"Save the {JUDGE_NAMES[service]} API key above to choose a model."
    if judge_api and not judge_api_key:
        dark["JUDGE_API_MODEL"] = "Save the Judge API key above to choose a model."
    return dark


def clean_path(text: str) -> str:
    """A path that is safe to save: Explorer's "Copy as path" adds quotes, and the
    config writer does not escape backslashes. Windows accepts forward slashes."""
    return str(text or "").strip().strip('"').strip().replace("\\", "/")


def backend_problem(values: dict, api_key: bool, installed: list[str] | None, judge_api_key: bool = True) -> str | None:
    """What still stops the chosen LLM backend from running, or None.

    installed: the Ollama models found, None while that is unknown.
    """
    def value(key: str) -> str:
        return str(values.get(key) or "").strip()

    backend = value("LLM_BACKEND")
    service = value("JUDGE_SERVICE") or "llm"
    needs_judge = service not in JUDGE_NAMES
    judge_api = judge_api_active(values)

    def judge_api_problems(problems: list[str]) -> list[str]:
        if judge_api and not judge_api_key:
            problems = [problem for problem in problems if not problem.startswith("JUDGE_API_MODEL")]
            problems.append("Save the Judge API key")
        return problems

    if backend == "api":
        problems = api_field_problems(values)
        if not api_key:
            problems = [problem for problem in problems if not problem.startswith("API_MODEL")]
            problems.append("Save the LLM API key")
        problems = judge_api_problems(problems)
        return problems[0] if problems else None
    if backend == "llamacpp":
        discovery, judge, both = (clean_path(value(key)) for key in LLAMA_KEYS[:3])
        local_judge = needs_judge and not judge_api
        needed = [discovery or both] + ([judge or discovery or both] if local_judge else [])
        for path in needed:
            if not path:
                return "Choose a GGUF file"
            if not Path(path).is_file():
                return f"File not found: {path.rsplit('/', 1)[-1]}"
        if judge_api:
            problems = judge_api_problems(api_field_problems(values))
            return problems[0] if problems else None
        return None
    if judge_api:
        problems = judge_api_problems(api_field_problems(values))
        if problems:
            return problems[0]
    if installed is None:
        return None
    if not installed:
        return "No Ollama models found"
    local_judge = needs_judge and not judge_api
    for name in [value("MODEL")] + ([value("JUDGE_MODEL")] if local_judge else []):
        if name not in installed and f"{name}:latest" not in installed:
            return f"{name or 'A model'} is not installed in Ollama"
    return None


def judge_problem(service: str, service_key: bool) -> str | None:
    return f"Save the {JUDGE_NAMES[service]} API key" if service in JUDGE_NAMES and not service_key else None


def judge_api_problem(values: dict, judge_api_key: bool) -> str | None:
    if not judge_api_active(values):
        return None
    problems = [problem for problem in api_field_problems(values) if problem.startswith("JUDGE_")]
    if not judge_api_key:
        problems = [problem for problem in problems if not problem.startswith("JUDGE_API_MODEL")]
        problems.append("Save the Judge API key")
    return problems[0] if problems else None


def check_hosted_llm(values: dict) -> str | None:
    """Send each hosted model one tiny question. Return the problem, or None."""
    import llm_api
    models = [values["API_MODEL"]]
    service = values.get("JUDGE_SERVICE", "llm")
    if not judge_api_active(values) and service not in JUDGE_NAMES and values.get("API_JUDGE_MODEL"):
        models.append(values["API_JUDGE_MODEL"])
    for model in dict.fromkeys(models):
        try:
            llm_api.chat(values["API_BASE_URL"], model, [{"role": "user", "content": "Reply with OK."}], 50,
                         effort=values["API_REASONING_EFFORT"] or "none", timeout=60)
        except llm_api.ApiError as exc:
            return str(exc)
    return None


def check_judge_api(values: dict) -> str | None:
    """Send the separate judge provider one tiny question. Return the problem, or None."""
    import llm_api
    url = values["JUDGE_API_BASE_URL"]
    key_env = getattr(llm_api, "JUDGE_KEY_ENV", cfg.JUDGE_API_KEY_ENV)
    try:
        is_decisions = getattr(llm_api, "is_decisions_endpoint", lambda u: str(u).rstrip("/").endswith("/decisions"))
        if is_decisions(url):
            llm_api.decide(url, values["JUDGE_API_MODEL"], "The sky is blue.",
                           {"is_blue": {"type": "noul", "instructions": "The state says the sky is blue."}},
                           timeout=60, key_env=key_env)
        else:
            llm_api.chat(url, values["JUDGE_API_MODEL"],
                         [{"role": "user", "content": "Reply with OK."}], 50,
                         effort=values.get("API_REASONING_EFFORT") or "none", timeout=60,
                         key_env=key_env)
    except llm_api.ApiError as exc:
        return str(exc)
    return None


def check_judge(values: dict) -> str | None:
    import judge_service
    service = values["JUDGE_SERVICE"]
    return judge_service.readiness_problem(service, values[f"{service.upper()}_MODEL"], values["NACE_PLAN"])


def api_key_status(base_url: str, env: str | None = None) -> str:
    """Whether a key exists for this URL's host and where from; never the key."""
    try:
        import llm_api
    except ImportError:
        return _LLM_API_MISSING
    try:
        url = llm_api.validate_base_url(base_url)
        host = llm_api.host_of(url)
        env = env or llm_api.KEY_ENV
        if not llm_api.load_key(url, env):
            return f"No key for {host} yet. Paste it and click Save key to choose a model."
    except llm_api.ApiError as exc:
        return str(exc)
    if os.environ.get(env, "").strip():
        return f"Key for {host} comes from the {env} environment variable."
    return f"Key saved for {host}."


def save_api_key(base_url: str, key: str) -> tuple[bool, str]:
    if not key.strip():
        return False, "Paste a key first."
    try:
        import llm_api
    except ImportError:
        return False, _LLM_API_MISSING
    try:
        url = llm_api.validate_base_url(base_url)
        llm_api.save_key(url, key)
        return True, f"API key saved for {llm_api.host_of(url)}."
    except llm_api.ApiError as exc:
        return False, str(exc)


def remove_api_key(base_url: str) -> tuple[bool, str]:
    try:
        import llm_api
    except ImportError:
        return False, _LLM_API_MISSING
    try:
        url = llm_api.validate_base_url(base_url)
        llm_api.delete_key(url)
        return True, f"Removed any stored API key for {llm_api.host_of(url)}."
    except llm_api.ApiError as exc:
        return False, str(exc)


DARK_TEXT = "#5a5a5a"
LABEL_WIDTH = 48


def run_gui() -> int:
    import threading
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Pog_Engine - Configure Pog Engine")
    root.geometry("1080x820")
    root.configure(bg="#121212")
    root.minsize(880, 620)

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background="#121212", foreground="#f2f2f2", fieldbackground="#1e1e1e")
    style.configure("TFrame", background="#121212")
    style.configure("TLabelframe", background="#121212", foreground="#f2f2f2")
    style.configure("TLabelframe.Label", background="#121212", foreground="#f2f2f2", font=("Segoe UI", 10, "bold"))
    style.configure("TLabel", background="#121212", foreground="#f2f2f2")
    style.configure("TButton", background="#242424", foreground="#f2f2f2", bordercolor="#3a3a3a")
    style.map("TButton", background=[("disabled", "#161616"), ("active", "#333333")],
              foreground=[("disabled", DARK_TEXT)], bordercolor=[("disabled", "#2a2a2a")],
              lightcolor=[("disabled", "#2a2a2a")], darkcolor=[("disabled", "#2a2a2a")])
    style.configure("TEntry", fieldbackground="#1e1e1e", foreground="#f2f2f2")
    style.configure("TCombobox", fieldbackground="#1e1e1e", foreground="#f2f2f2", background="#1e1e1e")
    # Rows the current choices ignore are disabled and dark.
    for name in ("TEntry", "TCombobox"):
        style.map(name, fieldbackground=[("disabled", "#161616"), ("readonly", "#1e1e1e")],
                  foreground=[("disabled", DARK_TEXT), ("readonly", "#f2f2f2")],
                  bordercolor=[("disabled", "#2a2a2a")], lightcolor=[("disabled", "#2a2a2a")],
                  darkcolor=[("disabled", "#2a2a2a")], arrowcolor=[("disabled", DARK_TEXT)])
    style.map("TCheckbutton", indicatorbackground=[("disabled", "#161616")])
    style.configure("Accent.TButton", background="#2a6a4a", foreground="#f2f2f2", bordercolor="#3a8a5a")
    style.map("Accent.TButton", background=[("active", "#357a55")])

    var_state: dict[str, tk.Variable] = {}
    phrase_editors: dict[str, tk.Text] = {}
    installed_models: list[str] = []
    scanned = False
    help_labels: list = []
    config_path = Path(cfg.__file__).resolve()
    last_discovery_model = str(getattr(cfg, "MODEL", "") or "").strip()
    last_judge_model = str(getattr(cfg, "JUDGE_MODEL", "") or "").strip()

    def phrase_text(value) -> str:
        if isinstance(value, (list, tuple)):
            return "\n".join(str(item) for item in value)
        return "" if value is None else str(value)

    def make_var(param: dict, value) -> tk.Variable:
        kind = param["kind"]
        if kind == "bool":
            variable = tk.BooleanVar(value=bool(value))
        elif kind == "int":
            try:
                value = int(value) if value not in (None, "") else 0
            except (TypeError, ValueError):
                value = 0
            variable = tk.IntVar(value=value)
        elif kind == "float":
            try:
                value = float(value) if value not in (None, "") else 0.0
            except (TypeError, ValueError):
                value = 0.0
            variable = tk.DoubleVar(value=value)
        elif kind == "phrases":
            variable = tk.StringVar(value=phrase_text(value))
        else:
            variable = tk.StringVar(value="" if value is None else str(value))
        return variable

    def init_state_from(values: dict) -> None:
        for param in cfg.EDITABLE_PARAMS:
            key = param["key"]
            if param["kind"] == "phrases" and key in phrase_editors:
                editor = phrase_editors[key]
                editor.delete("1.0", "end")
                editor.insert("1.0", phrase_text(values.get(key)))
                continue

            value_var = make_var(param, values.get(key))
            if key in var_state:
                var_state[key].set(value_var.get())
            else:
                var_state[key] = value_var

    def collect_state() -> dict:
        values: dict = {}
        for param in cfg.EDITABLE_PARAMS:
            key = param["key"]
            if param["kind"] == "phrases":
                values[key] = phrase_editors[key].get("1.0", "end-1c")
                continue
            variable = var_state[key]
            if param["kind"] == "bool":
                values[key] = bool(variable.get())
            elif param["kind"] == "int":
                raw = str(variable.get()).strip()
                values[key] = int(raw) if raw else 0
            elif param["kind"] == "float":
                raw = str(variable.get()).strip()
                values[key] = float(raw) if raw else 0.0
            else:
                values[key] = variable.get()
        return values

    init_state_from(_current_values())

    top = ttk.Frame(root, padding=(12, 12, 12, 6))
    top.pack(fill="x")
    ttk.Label(top, text="Configure Pog Engine", font=("Segoe UI", 16, "bold")).pack(anchor="w")
    ttk.Label(
        top,
        text=("Choose the LLM backend and models. Switching a model auto-fills role-optimal values for that role; review then save. "
              "Changes go directly to pipeline_config.py."),
    ).pack(anchor="w", pady=(2, 8))
    general_params = [param for param in cfg.EDITABLE_PARAMS if param["stage"] == "General"]
    if general_params:
        general_frame = ttk.LabelFrame(top, text="Pipeline behavior", padding=(8, 4))
        general_frame.pack(fill="x", pady=(0, 6))
        general_frame.columnconfigure(1, weight=1)
        for row_index, param in enumerate(general_params):
            ttk.Label(general_frame, text=param["label"], anchor="w").grid(
                row=row_index * 2, column=0, sticky="w", padx=(0, 8), pady=(2, 0)
            )
            if param["kind"] == "bool":
                widget = ttk.Checkbutton(general_frame, variable=var_state[param["key"]])
            else:
                widget = ttk.Entry(general_frame, textvariable=var_state[param["key"]], width=14)
            widget.grid(row=row_index * 2, column=1, sticky="w", pady=(2, 0))
            _gen_help = ttk.Label(
                general_frame,
                text=param["help"],
                foreground="#8a8a8a",
                wraplength=900,
                justify="left",
                anchor="w",
            )
            _gen_help.grid(row=row_index * 2 + 1, column=0, columnspan=2, sticky="ew", pady=(0, 4))
            help_labels.append((general_frame, _gen_help))

    def refresh_models() -> None:
        nonlocal installed_models, scanned
        names, warning = cfg.list_ollama_models()
        scanned = True
        if warning:
            models_status_var.set(warning)
        else:
            installed_models = names
            count = len(installed_models)
            models_status_var.set(
                f"{count} model(s) detected by `ollama list`."
                if count
                else "No models found. Pull one with `ollama pull <name>`."
            )
            for key in ("MODEL", "JUDGE_MODEL"):
                for combo in model_combos.get(key, []):
                    combo.configure(values=installed_models)
        refresh_boxes()
        root.update_idletasks()
        _warn_memory_fit("discovery", str(var_state["MODEL"].get()).strip())
        _warn_memory_fit("judge", str(var_state["JUDGE_MODEL"].get()).strip())

    models_status_var = tk.StringVar(value="Click 'Scan models' to detect installed Ollama models.")

    model_combos: dict[str, list[ttk.Combobox]] = {}
    boxes: dict[str, ttk.LabelFrame] = {}
    picker_frames: dict[str, ttk.Frame] = {}
    row_widgets: dict[str, list] = {}  # every widget of a setting, to darken it
    static_help: dict[str, tuple[ttk.Label, str]] = {}  # replaced by the reason while a row is dark
    help_vars: dict[str, tuple[tk.StringVar, dict]] = {}  # help that follows the choice
    status_labels: dict[str, ttk.Label] = {}
    tests: dict[str, tuple] = {}  # LLM_BACKEND or JUDGE_SERVICE -> (the values tested, the problem found)
    for stage in ("LLM backend",):
        boxes[stage] = ttk.LabelFrame(top, text=stage, padding=(10, 4))
        boxes[stage].pack(fill="x", pady=(0, 6))
        boxes[stage].columnconfigure(0, weight=1)

    def add_picker_frame(row_id: str, stage: str) -> ttk.Frame:
        frame = ttk.Frame(boxes[stage])
        frame.grid(row=boxes[stage].grid_size()[1], column=0, sticky="ew", pady=1)
        frame.columnconfigure(1, weight=1)
        picker_frames[row_id] = frame
        return frame

    def add_picker_help(frame: ttk.Frame, **text) -> ttk.Label:
        label = ttk.Label(frame, foreground="#8a8a8a", justify="left", anchor="w", wraplength=900, **text)
        label.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(1, 0))
        help_labels.append((frame, label))
        return label

    def form_text(key: str) -> str:
        return str(var_state[key].get()).strip()

    def form_values() -> dict:
        # Numbers are left out: reading an emptied number box raises an error.
        keys = [param["key"] for param in cfg.EDITABLE_PARAMS if param["stage"] in boxes and param["kind"] != "int"]
        return {key: form_text(key) for key in keys} | {"API_REASONING_EFFORT": form_text("API_REASONING_EFFORT")}

    def current_service_api() -> tuple[str, str]:
        service = form_text("JUDGE_SERVICE")
        return service_api(service if service in JUDGE_NAMES else "nace")

    def tested_values(choice: str) -> tuple:
        keys = {"LLM_BACKEND": ("API_BASE_URL", "API_MODEL", "API_JUDGE_MODEL", "JUDGE_SERVICE"),
                "JUDGE_SERVICE": ("JUDGE_SERVICE", "JEV_MODEL", "NACE_MODEL"),
                "JUDGE_BACKEND": ("JUDGE_SERVICE", "JUDGE_BACKEND", "JUDGE_API_BASE_URL", "JUDGE_API_MODEL")}[choice]
        return tuple(form_text(key) for key in keys)

    def add_key_row(row_id: str, choice: str, get_name, get_api, check) -> None:
        """The key never enters var_state, so Save cannot write it to disk.

        choice is the dropdown this key belongs to: LLM_BACKEND or JUDGE_SERVICE.
        get_api returns (address, environment variable) of the service in use;
        check(values) tries the service out and returns the problem or None.
        """
        frame = add_picker_frame(row_id, "LLM backend")
        name_label = ttk.Label(frame, width=LABEL_WIDTH, anchor="w")
        name_label.grid(row=0, column=0, sticky="w", padx=(0, 8))
        controls = ttk.Frame(frame)
        controls.grid(row=0, column=1, sticky="ew")
        key_entry = ttk.Entry(controls, show="*")
        key_entry.pack(side="left", fill="x", expand=True)
        key_status_var = tk.StringVar()
        add_picker_help(frame, textvariable=key_status_var)

        def refresh_key() -> None:
            name_label.configure(text=f"{get_name()} API key")
            key_status_var.set(api_key_status(*get_api()))

        key_refreshers.append(refresh_key)

        def report(ok: bool, message: str) -> None:
            log(f"[{'OK' if ok else '!'}] {message}")
            status_var.set(message)
            tests.pop(choice, None)
            refresh_boxes()
            if not ok:
                messagebox.showerror("Pog_Engine", message, parent=root)

        def do_save_key(_event=None) -> None:
            ok, message = save_api_key(get_api()[0], key_entry.get())
            if ok:
                key_entry.delete(0, "end")
            report(ok, message)

        def do_test() -> None:
            """Runs in a thread, because a slow provider would freeze the window."""
            tested, values, result = tested_values(choice), form_values(), []

            def work() -> None:
                try:
                    result.append(check(values))
                except Exception as exc:
                    result.append(f"The test failed ({type(exc).__name__})")

            def poll() -> None:
                if not result:
                    root.after(100, poll)
                    return
                tests[choice] = (tested, result[0])
                test_button.state(["!disabled"])
                log(f"[{'!' if result[0] else 'OK'}] {get_name()} test: {result[0] or 'it answered'}")
                refresh_boxes()

            test_button.state(["disabled"])
            status_labels[choice].configure(text="\u25cf Testing...", foreground="#8a8a8a")
            threading.Thread(target=work, daemon=True).start()
            poll()

        key_entry.bind("<Return>", do_save_key)
        ttk.Button(controls, text="Save key", command=do_save_key).pack(side="left", padx=(6, 0))
        ttk.Button(
            controls, text="Remove key", command=lambda: report(*remove_api_key(get_api()[0]))
        ).pack(side="left", padx=(6, 0))
        test_button = ttk.Button(controls, text="Test", command=do_test)
        test_button.pack(side="left", padx=(6, 0))
        test_buttons[choice] = test_button

    grown = 0  # height added to the window for extra picker rows

    def fit_window() -> None:
        """Make room for extra picker rows, so the list below keeps its height."""
        nonlocal grown
        root.update_idletasks()
        if root.state() != "normal":
            return
        height, screen = root.winfo_height() - grown, root.winfo_screenheight() - 90
        used = sum(box.winfo_reqheight() + 6 for box in boxes.values() if box.winfo_manager())
        grown = max(0, min(used - 183, screen - height))  # 183: the model rows the window was sized for
        top_edge = max(0, min(root.winfo_y(), screen - height - grown))
        root.geometry(f"{root.winfo_width()}x{height + grown}+{root.winfo_x()}+{top_edge}")

    key_refreshers: list = []
    test_buttons: dict[str, ttk.Button] = {}
    hosted_options: list = []  # the section of the list that only the api backend needs
    shown_rows: set[str] = set()

    open_problems: dict[str, str | None] = {}  # LLM_BACKEND or JUDGE_SERVICE -> what is still missing

    def show_status(choice: str, problem: str | None, hosted: bool, key_saved: bool) -> None:
        tested, result = tests.get(choice, (None, None))
        text, color = "Ready", "#5fcf8f"
        if hosted and tested == tested_values(choice) and not problem:
            problem, text = result, "Works"
        elif hosted:
            text, color = "Key saved. Click Test to try it", "#c8c8c8"
        elif choice in ("JUDGE_SERVICE", "JUDGE_BACKEND"):
            text = ""  # the backend's own status covers its judge model
        elif form_text("LLM_BACKEND") == "ollama" and not scanned:
            text, color = "Checking Ollama...", "#c8c8c8"
        open_problems[choice] = problem
        test_buttons[choice].state(["!disabled" if key_saved else "disabled"])
        status_labels[choice].configure(
            text=f"\u25cf {problem or text}" if problem or text else "", foreground="#e0a84a" if problem else color
        )

    def set_used(key: str, used: bool) -> None:
        for widget in row_widgets.get(key, []):
            if isinstance(widget, ttk.Label):
                is_help = any(widget is label for _section, label in help_labels)
                widget.configure(foreground=("#8a8a8a" if is_help else "#f2f2f2") if used else DARK_TEXT)
            else:
                widget.state(["!disabled" if used else "disabled"])

    def refresh_boxes(*_args) -> None:
        """Show, darken and explain the rows for the current choices."""
        nonlocal shown_rows
        for refresh in key_refreshers:
            refresh()
        backend, service = form_text("LLM_BACKEND"), form_text("JUDGE_SERVICE")
        judge_backend = form_text("JUDGE_BACKEND")
        for key, (variable, texts) in help_vars.items():
            variable.set(texts.get(form_text(key), ""))
        api_key = backend == "api" and has_api_key(form_text("API_BASE_URL"))
        service_key = service in JUDGE_NAMES and has_api_key(*service_api(service))
        judge_api = judge_api_active({"JUDGE_SERVICE": service, "JUDGE_BACKEND": judge_backend})
        judge_api_key = judge_api and has_api_key(form_text("JUDGE_API_BASE_URL"), cfg.JUDGE_API_KEY_ENV)
        shown = picker_rows(backend, service, judge_backend)
        for row_id, frame in picker_frames.items():
            frame.grid() if row_id in shown else frame.grid_remove()
        dark = dark_rows(backend, service, api_key, service_key, form_text("API_BASE_URL"),
                         judge_backend, judge_api_key, form_text("JUDGE_API_BASE_URL"))
        for key in row_widgets:
            set_used(key, key not in dark)
        for key, (label, text) in static_help.items():
            label.configure(text=dark.get(key) or text)
        if hosted_options:
            hosted_options[0].grid() if backend == "api" or judge_api else hosted_options[0].grid_remove()
        show_status("LLM_BACKEND",
                    backend_problem(form_values(), api_key, installed_models if scanned else None, judge_api_key),
                    backend == "api", api_key)
        show_status("JUDGE_SERVICE", judge_problem(service, service_key), service in JUDGE_NAMES, service_key)
        show_status("JUDGE_BACKEND", judge_api_problem(form_values(), judge_api_key), judge_api, judge_api_key)
        if shown != shown_rows and root.winfo_viewable():
            fit_window()
        shown_rows = shown

    def browse_gguf(key: str) -> None:
        path = filedialog.askopenfilename(
            parent=root, title="Choose a GGUF model", filetypes=[("GGUF models", "*.gguf"), ("All files", "*.*")]
        )
        if path:
            var_state[key].set(path)

    def suggest_model(models: dict[str, str]) -> None:
        """Another provider spells its models differently; a name the user typed stays."""
        if form_text("API_MODEL") in ("", *models.values()):
            var_state["API_MODEL"].set(models[form_text("API_BASE_URL")])

    def add_help(parent, param: dict) -> ttk.Label:
        """The grey line under a setting; a dict of texts follows the setting's value."""
        if isinstance(param["help"], dict):
            help_vars[param["key"]] = (tk.StringVar(), param["help"])
            return add_picker_help(parent, textvariable=help_vars[param["key"]][0])
        static_help[param["key"]] = (add_picker_help(parent, text=param["help"]), param["help"])
        return static_help[param["key"]][0]

    for param in [param for param in cfg.EDITABLE_PARAMS if param["stage"] in boxes]:
        key, kind, stage = param["key"], param["kind"], param["stage"]
        if key in PICKER_GROUPS:
            ttk.Label(boxes[stage], text=PICKER_GROUPS[key], font=("Segoe UI", 9, "bold")).grid(
                row=boxes[stage].grid_size()[1], column=0, sticky="w", pady=(0 if key == "LLM_BACKEND" else 8, 2)
            )
        row_frame = add_picker_frame(key, stage)
        name_label = ttk.Label(row_frame, text=param["label"], width=LABEL_WIDTH, anchor="w")
        name_label.grid(row=0, column=0, sticky="w", padx=(0, 8))
        if kind == "model":
            widget = ttk.Combobox(row_frame, textvariable=var_state[key], values=installed_models)
            model_combos.setdefault(key, []).append(widget)
        elif kind == "choice":
            widget = ttk.Combobox(
                row_frame, textvariable=var_state[key], values=param["choices"], state="readonly", width=14
            )
        elif kind == "path":
            widget = ttk.Frame(row_frame)
            ttk.Entry(widget, textvariable=var_state[key]).pack(side="left", fill="x", expand=True)
            ttk.Button(widget, text="Browse", command=lambda key=key: browse_gguf(key)).pack(side="left", padx=(6, 0))
        elif kind == "int":
            widget = ttk.Entry(row_frame, textvariable=var_state[key], width=14)
        elif "suggestions" in param:
            widget = ttk.Combobox(row_frame, textvariable=var_state[key], values=list(param["suggestions"]))
            widget.bind("<<ComboboxSelected>>", lambda _event, models=param["suggestions"]: suggest_model(models))
        else:
            widget = ttk.Entry(row_frame, textvariable=var_state[key])
        widget.grid(row=0, column=1, sticky="w" if kind in ("choice", "int") else "ew")
        if isinstance(widget, ttk.Combobox):
            # The wheel would silently change the choice under the pointer.
            widget.bind("<MouseWheel>", lambda _event: "break")
        if key in ("LLM_BACKEND", "JUDGE_SERVICE", "JUDGE_BACKEND"):
            status_labels[key] = ttk.Label(row_frame, anchor="w")
            status_labels[key].grid(row=0, column=1, sticky="ew", padx=(130, 0))
            widget.lift()
        row_widgets[key] = [name_label, widget, add_help(row_frame, param)]
        if key == "LLM_BACKEND":
            scan_row = add_picker_frame("SCAN", stage)
            scan_button = ttk.Button(scan_row, text="Scan models", command=refresh_models)
            scan_button.pack(side="left")
            scan_label = ttk.Label(scan_row, textvariable=models_status_var, width=80, anchor="w")
            scan_label.pack(side="left", padx=10)
            row_widgets["SCAN"] = [scan_button, scan_label]
        elif key == "API_BASE_URL":
            add_key_row("API_KEY", "LLM_BACKEND", lambda: "LLM",
                        lambda: (form_text("API_BASE_URL"), None), check_hosted_llm)
        elif key == "JUDGE_SERVICE":
            add_key_row("SERVICE_KEY", "JUDGE_SERVICE", lambda: JUDGE_NAMES.get(form_text("JUDGE_SERVICE"), "Judge"),
                        current_service_api, check_judge)
        elif key == "JUDGE_API_BASE_URL":
            add_key_row("JUDGE_API_KEY", "JUDGE_BACKEND", lambda: "Judge",
                        lambda: (form_text("JUDGE_API_BASE_URL"), cfg.JUDGE_API_KEY_ENV), check_judge_api)

    def set_state_value(key: str, value) -> None:
        editor = phrase_editors.get(key)
        if editor is not None:
            editor.delete("1.0", "end")
            editor.insert("1.0", phrase_text(value))
        else:
            var_state[key].set(value)

    def _log_early(message: str) -> None:
        try:
            log_box.configure(state="normal")
            log_box.insert("end", message.rstrip("\n") + "\n")
            log_box.see("end")
            log_box.configure(state="disabled")
        except Exception:
            pass

    def _warn_memory_fit(role: str, model: str) -> None:
        """Pre-flight a selected model against free RAM+VRAM so an undersized
        pick surfaces here instead of as a mid-run load failure. Silent when
        the size is unknown (Ollama down, model not pulled) or the backend
        isn't Ollama - the analyzer's stage pre-flight re-checks with live
        numbers at load time."""
        if not model or str(var_state["LLM_BACKEND"].get()).strip().lower() != "ollama":
            return
        fit = cfg.model_memory_fit(model)
        if fit is None:
            return
        weights_gb, required_gb, ram_gb, vram_gb = fit
        available_gb = ram_gb + vram_gb
        if available_gb >= required_gb:
            return
        _log_early(
            f"[!] Memory: {model} ({role}) needs ~{required_gb:.1f} GB free "
            f"({weights_gb:.1f} GB weights + KV/compute headroom) but only {available_gb:.1f} GB "
            f"is free right now ({ram_gb:.1f} GB RAM + {vram_gb:.1f} GB VRAM). Close RAM/VRAM-heavy "
            f"apps (browser, Discord) before running, or pick a smaller model."
        )

    def on_discovery_model_selected(_event=None) -> None:
        nonlocal last_discovery_model
        model = str(var_state["MODEL"].get()).strip()
        if model == last_discovery_model:
            return
        last_discovery_model = model
        if not model:
            return
        _apply_role_tuning("discovery", model, set_state_value, _log_early)
        _warn_memory_fit("discovery", model)

    def on_judge_model_selected(_event=None) -> None:
        nonlocal last_judge_model
        model = str(var_state["JUDGE_MODEL"].get()).strip()
        if model == last_judge_model:
            return
        last_judge_model = model
        if not model:
            return
        _apply_role_tuning("judge", model, set_state_value, _log_early)
        _warn_memory_fit("judge", model)

    # Bottom-anchored chrome is packed FIRST so Tk reserves its space from
    # the window's bottom edge; the scrolling parameter list then expands
    # into whatever remains. Packing these after an expanding widget let the
    # scroller and log push the Save bar off-screen unless the window was
    # maximized.
    status_var = tk.StringVar(value="Ready.")
    ttk.Label(root, textvariable=status_var, anchor="w").pack(fill="x", side="bottom")
    save_bar = ttk.Frame(root, padding=(12, 4, 12, 0))
    save_bar.pack(fill="x", side="bottom")

    bottom = ttk.Frame(root, padding=(12, 6, 12, 12))
    bottom.pack(fill="both", side="bottom")
    ttk.Label(bottom, text="Log").pack(anchor="w")
    log_box = tk.Text(
        bottom,
        height=6,
        wrap="word",
        state="disabled",
        bg="#0f0f0f",
        fg="#f2f2f2",
        insertbackground="#f2f2f2",
    )
    log_box.pack(fill="both", expand=True)

    middle_container = ttk.Frame(root, padding=(12, 4, 12, 4))
    middle_container.pack(fill="both", expand=True)
    canvas = tk.Canvas(middle_container, bg="#121212", highlightthickness=0)
    scrollbar = ttk.Scrollbar(middle_container, orient="vertical", command=canvas.yview)
    params_frame = ttk.Frame(canvas)
    params_frame.bind("<Configure>", lambda event: canvas.configure(
        scrollregion=canvas.bbox("all")
    ))
    window_id = canvas.create_window((0, 0), window=params_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)

    def stretch_canvas(_event=None) -> None:
        canvas.itemconfigure(window_id, width=canvas.winfo_width())

    canvas.bind("<Configure>", stretch_canvas)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    by_stage: dict[str, list[dict]] = {}
    for param in cfg.EDITABLE_PARAMS:
        by_stage.setdefault(param["stage"], []).append(param)

    section_row = 0
    for stage, params in by_stage.items():
        if stage == "General" or stage in boxes:
            continue  # shown once, in the fixed part above this list
        section = ttk.LabelFrame(params_frame, text=stage, padding=(10, 6))
        section.grid(row=section_row, column=0, sticky="ew", pady=(0, 8))
        section.columnconfigure(1, weight=1)
        section_row += 1
        if stage == "Hosted API options":
            hosted_options.append(section)

        for row_index, param in enumerate(params):
            row = row_index * 2
            name_label = ttk.Label(section, text=param["label"], anchor="w")
            name_label.grid(row=row, column=0, sticky="ew", padx=(0, 8), pady=(2, 0))
            kind = param["kind"]
            if kind == "bool":
                widget = ttk.Checkbutton(section, variable=var_state[param["key"]])
            elif kind == "phrases":
                widget = tk.Text(
                    section,
                    height=8,
                    width=58,
                    wrap="word",
                    bg="#1e1e1e",
                    fg="#f2f2f2",
                    insertbackground="#f2f2f2",
                    relief="flat",
                )
                widget.insert("1.0", var_state[param["key"]].get())
                phrase_editors[param["key"]] = widget
            else:
                # Addresses, paths and model names need room; numbers do not.
                widget = ttk.Entry(section, textvariable=var_state[param["key"]], width=40 if kind == "text" else 14)
            widget.grid(
                row=row,
                column=1,
                sticky="ew" if kind == "phrases" else "w",
                pady=(2, 0),
            )
            help_label = ttk.Label(section, text=param["help"], foreground="#8a8a8a", wraplength=720, justify="left", anchor="w")
            help_label.grid(
                row=row + 1, column=0, columnspan=2, sticky="ew", pady=(0, 4)
            )
            help_labels.append((section, help_label))
            if stage == "Hosted API options":
                row_widgets[param["key"]] = [name_label, help_label, widget]
                static_help[param["key"]] = (help_label, param["help"])

    refresh_boxes()
    for param in cfg.EDITABLE_PARAMS:
        if param["stage"] in boxes:
            var_state[param["key"]].trace_add("write", refresh_boxes)

    # Fixed wraplength=720 clips help text when windowed; track each section
    # width so help re-wraps on resize instead of running off-screen. One
    # binding per section (not per row); initial pass runs after layout.
    def _rewrap_help(_event=None) -> None:
        for _section, _label in help_labels:
            try:
                _label.configure(wraplength=max(200, _section.winfo_width() - 32))
            except Exception:
                pass
    _seen_sections = set()
    for _section, _label in help_labels:
        _sid = str(_section)
        if _sid not in _seen_sections:
            _seen_sections.add(_sid)
            _section.bind("<Configure>", lambda _e: _rewrap_help(), add="+")
    root.after(100, _rewrap_help)
    root.after(200, fit_window)

    def log(message: str) -> None:
        log_box.configure(state="normal")
        log_box.insert("end", message.rstrip("\n") + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")

    for combo in model_combos.get("MODEL", []):
        combo.bind("<<ComboboxSelected>>", on_discovery_model_selected, add="+")
    for combo in model_combos.get("JUDGE_MODEL", []):
        combo.bind("<<ComboboxSelected>>", on_judge_model_selected, add="+")



    ttk.Label(save_bar, text="Target:").pack(side="left")
    ttk.Label(
        save_bar,
        text=str(config_path),
        foreground="#8a8a8a",
    ).pack(side="left", padx=(4, 12))

    def do_save() -> None:
        for param in cfg.EDITABLE_PARAMS:
            if param["kind"] == "path":
                var_state[param["key"]].set(clean_path(var_state[param["key"]].get()))
        values = collect_state()
        problems: list[str] = []
        for param in cfg.EDITABLE_PARAMS:
            key = param["key"]
            kind = param["kind"]
            if kind in ("int", "float"):
                try:
                    if kind == "int":
                        int(values[key])
                    else:
                        float(values[key])
                except (TypeError, ValueError):
                    problems.append(f"{key}: {values[key]!r} is not a valid {kind}")
            elif kind == "choice" and values[key] not in param["choices"]:
                problems.append(f"{key}: choose {' or '.join(param['choices'])}")
            elif kind == "model" and not values[key]:
                problems.append(f"{key}: choose a model")
        problems.extend(api_field_problems(values))

        if problems:
            for problem in problems:
                log(f"[!] {problem}")
            messagebox.showerror(
                "Pog_Engine",
                "Fix these values before saving:\n\n" + "\n".join(problems),
                parent=root,
            )
            return

        ok, message = cfg.apply_config_values(values, str(config_path))
        if ok:
            log(f"[OK] {message}")
            status_var.set(f"Saved: {message}")
            missing = [problem for problem in open_problems.values() if problem]
            messagebox.showinfo(
                "Pog_Engine",
                "Saved. The next pipeline run will use these defaults."
                + ("\n\nStill needed before Step 5 can run:\n" + "\n".join(missing) if missing else ""),
                parent=root,
            )
        else:
            log(f"[!] {message}")
            status_var.set(f"Save failed: {message}")
            messagebox.showerror("Pog_Engine", f"Save failed:\n{message}", parent=root)

    def do_revert() -> None:
        nonlocal last_discovery_model, last_judge_model
        importlib.reload(cfg)
        init_state_from(_current_values())
        last_discovery_model = str(getattr(cfg, "MODEL", "") or "").strip()
        last_judge_model = str(getattr(cfg, "JUDGE_MODEL", "") or "").strip()
        log("Reverted to the values currently in pipeline_config.py.")

    ttk.Button(
        save_bar,
        text="Save to pipeline_config.py",
        style="Accent.TButton",
        command=do_save,
    ).pack(side="left")
    ttk.Button(save_bar, text="Revert form", command=do_revert).pack(side="left", padx=6)

    root.after(80, refresh_models)
    log(f"Loaded {len(cfg.EDITABLE_PARAMS)} editable parameters.")
    log(f"Config: {config_path}")
    log(f"Per-role tunings: {len(cfg.DISCOVERY_MODEL_TUNINGS)} discovery, {len(cfg.JUDGE_MODEL_TUNINGS)} judge (installed models auto-detected via Scan).")
    root.mainloop()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = argv[1:] if argv is not None else sys.argv[1:]
    if "--cli" in args:
        print("Edit pipeline_config.py directly or use the GUI.")
        return 0
    try:
        import tkinter  # noqa: F401
    except ImportError:
        print("[INFO] tkinter is not available.")
        return 1
    return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
