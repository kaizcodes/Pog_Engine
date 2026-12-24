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
_API_TEXT_KEYS = ("API_BASE_URL", "API_MODEL", "API_JUDGE_MODEL", "API_REASONING_EFFORT", "JEV_MODEL", "NACE_MODEL")
_LLM_API_MISSING = "llm_api.py is missing - update or reinstall Pog_Engine."


def api_field_problems(values: dict) -> list[str]:
    """Reasons the form's API fields cannot be saved (empty list = fine)."""
    problems: list[str] = []
    for key in _API_TEXT_KEYS:
        # The config writer puts these between quotes without escaping them.
        text = str(values.get(key) or "")
        if any(ch in "\"'\\()" or ch.isspace() or not ch.isprintable() for ch in text):
            problems.append(f"{key}: remove quotes, backslashes, parentheses, spaces and control characters")
    if str(values.get("LLM_BACKEND", "")).strip().lower() != "api":
        return problems
    if not str(values.get("API_MODEL") or "").strip():
        problems.append("API_MODEL: enter a model name")
    try:
        import llm_api
    except ImportError:
        return problems + [_LLM_API_MISSING]
    try:
        llm_api.validate_base_url(str(values.get("API_BASE_URL") or ""))
    except llm_api.ApiError as exc:
        problems.append(str(exc))  # llm_api's text already names the setting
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


def picker_rows(backend: str, api_key: bool, service: str, service_key: bool) -> set[str]:
    """The rows the model picker shows. A hosted model box appears once its key exists."""
    judged_by_service = service in ("jev", "nace")
    rows = {"JUDGE_SERVICE"}
    if backend == "api":
        rows |= {"API_BASE_URL", "API_KEY"}
        if api_key:
            rows |= {"API_MODEL"} if judged_by_service else {"API_MODEL", "API_JUDGE_MODEL"}
    else:
        rows |= {"MODEL", "SCAN"} if judged_by_service else {"MODEL", "JUDGE_MODEL", "SCAN"}
    if judged_by_service:
        rows.add("SERVICE_KEY")
        if service_key:
            rows |= {"JEV_MODEL"} if service == "jev" else {"NACE_MODEL", "NACE_PLAN"}
    return rows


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


def run_gui() -> int:
    import tkinter as tk
    from tkinter import messagebox, ttk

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
    style.map("TButton", background=[("active", "#333333")], foreground=[("disabled", "#666666")])
    style.configure("TEntry", fieldbackground="#1e1e1e", foreground="#f2f2f2")
    style.configure("TCombobox", fieldbackground="#1e1e1e", foreground="#f2f2f2", background="#1e1e1e")
    style.map("TCombobox", fieldbackground=[("readonly", "#1e1e1e")], foreground=[("readonly", "#f2f2f2")])
    style.configure("Accent.TButton", background="#2a6a4a", foreground="#f2f2f2", bordercolor="#3a8a5a")
    style.map("Accent.TButton", background=[("active", "#357a55")])

    var_state: dict[str, tk.Variable] = {}
    phrase_editors: dict[str, tk.Text] = {}
    installed_models: list[str] = []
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
        nonlocal installed_models
        names, warning = cfg.list_ollama_models()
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
        root.update_idletasks()
        _warn_memory_fit("discovery", str(var_state["MODEL"].get()).strip())
        _warn_memory_fit("judge", str(var_state["JUDGE_MODEL"].get()).strip())

    models_status_var = tk.StringVar(value="Click 'Scan models' to detect installed Ollama models.")

    model_combos: dict[str, list[ttk.Combobox]] = {}
    picker = ttk.Frame(top)
    picker.pack(fill="x")
    picker.columnconfigure(0, weight=1)
    picker_frames: dict[str, ttk.Frame] = {}

    def add_picker_frame(row_id: str) -> ttk.Frame:
        frame = ttk.Frame(picker)
        frame.grid(row=len(picker_frames), column=0, sticky="ew", pady=2)
        frame.columnconfigure(1, weight=1)
        picker_frames[row_id] = frame
        return frame

    def add_picker_help(frame: ttk.Frame, **text) -> None:
        label = ttk.Label(frame, foreground="#8a8a8a", justify="left", anchor="w", wraplength=900, **text)
        label.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        help_labels.append((frame, label))

    def add_key_row(row_id: str, label: str, get_api) -> None:
        """The key never enters var_state, so Save cannot write it to disk.

        get_api returns (address, environment variable) of the service in use.
        """
        frame = add_picker_frame(row_id)
        ttk.Label(frame, text=label, width=42, anchor="w").grid(row=0, column=0, sticky="w", padx=(0, 8))
        controls = ttk.Frame(frame)
        controls.grid(row=0, column=1, sticky="ew")
        key_entry = ttk.Entry(controls, show="*")
        key_entry.pack(side="left", fill="x", expand=True)
        key_status_var = tk.StringVar()
        add_picker_help(frame, textvariable=key_status_var)
        key_status_refreshers.append(lambda: key_status_var.set(api_key_status(*get_api())))

        def report(ok: bool, message: str) -> None:
            log(f"[{'OK' if ok else '!'}] {message}")
            status_var.set(message)
            refresh_picker()
            if not ok:
                messagebox.showerror("Pog_Engine", message, parent=root)

        def do_save_key() -> None:
            ok, message = save_api_key(get_api()[0], key_entry.get())
            if ok:
                key_entry.delete(0, "end")
            report(ok, message)

        ttk.Button(controls, text="Save key", command=do_save_key).pack(side="left", padx=(6, 0))
        ttk.Button(
            controls, text="Remove key", command=lambda: report(*remove_api_key(get_api()[0]))
        ).pack(side="left", padx=(6, 0))

    def form_text(key: str) -> str:
        return str(var_state[key].get()).strip()

    def current_service_api() -> tuple[str, str]:
        service = form_text("JUDGE_SERVICE")
        return service_api(service if service in ("jev", "nace") else "nace")

    grown = 0  # height added to the window for extra picker rows

    def fit_window() -> None:
        """Make room for extra picker rows, so the list below keeps its height."""
        nonlocal grown
        root.update_idletasks()
        if root.state() != "normal":
            return
        usual = sum(picker_frames[row].winfo_reqheight() + 4 for row in ("MODEL", "JUDGE_MODEL", "SCAN"))
        height, screen = root.winfo_height() - grown, root.winfo_screenheight() - 90
        grown = max(0, min(picker.winfo_reqheight() - usual, screen - height))
        top_edge = max(0, min(root.winfo_y(), screen - height - grown))
        root.geometry(f"{root.winfo_width()}x{height + grown}+{root.winfo_x()}+{top_edge}")

    key_status_refreshers: list = []
    api_only_widgets: list = []  # hosted-API rows of the list below the picker

    def refresh_picker(*_args) -> None:
        for refresh in key_status_refreshers:
            refresh()
        backend, service = form_text("LLM_BACKEND"), form_text("JUDGE_SERVICE")
        shown = picker_rows(
            backend,
            backend == "api" and has_api_key(form_text("API_BASE_URL")),
            service,
            service in ("jev", "nace") and has_api_key(*service_api(service)),
        )
        for row_id, frame in picker_frames.items():
            frame.grid() if row_id in shown else frame.grid_remove()
        for widget in api_only_widgets:
            widget.grid() if backend == "api" else widget.grid_remove()
        if root.winfo_viewable():
            fit_window()

    for param in [param for param in cfg.EDITABLE_PARAMS if param["stage"] == "Models"]:
        key, kind = param["key"], param["kind"]
        row_frame = add_picker_frame(key)
        ttk.Label(row_frame, text=param["label"], width=42, anchor="w").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        if kind == "model":
            widget = ttk.Combobox(row_frame, textvariable=var_state[key], values=installed_models)
            model_combos.setdefault(key, []).append(widget)
        elif kind == "choice":
            widget = ttk.Combobox(row_frame, textvariable=var_state[key], values=param["choices"], state="readonly")
        else:
            widget = ttk.Entry(row_frame, textvariable=var_state[key])
        widget.grid(row=0, column=1, sticky="ew")
        add_picker_help(row_frame, text=param["help"])
        if key == "API_BASE_URL":
            add_key_row("API_KEY", "Hosted API key", lambda: (form_text("API_BASE_URL"), None))
        elif key == "API_JUDGE_MODEL":
            scan_row = add_picker_frame("SCAN")
            ttk.Button(scan_row, text="Scan models", command=refresh_models).pack(side="left")
            ttk.Label(scan_row, textvariable=models_status_var, width=80, anchor="w").pack(side="left", padx=10)
        elif key == "JUDGE_SERVICE":
            add_key_row("SERVICE_KEY", "Clip judge API key", current_service_api)
    for key in ("LLM_BACKEND", "API_BASE_URL", "JUDGE_SERVICE"):
        var_state[key].trace_add("write", refresh_picker)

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
        if stage in ("General", "Models"):
            # General lives in the header block; model pickers render once
            # up top beside 'Scan models'. A second copy here used to
            # duplicate every model dropdown in this scrolling list.
            continue
        section = ttk.LabelFrame(params_frame, text=stage, padding=(10, 6))
        section.grid(row=section_row, column=0, sticky="ew", pady=(0, 8))
        section.columnconfigure(1, weight=1)
        section_row += 1

        for row_index, param in enumerate(params):
            row = row_index * 2
            name_label = ttk.Label(section, text=param["label"], anchor="w")
            name_label.grid(row=row, column=0, sticky="ew", padx=(0, 8), pady=(2, 0))
            kind = param["kind"]
            if kind == "bool":
                widget = ttk.Checkbutton(section, variable=var_state[param["key"]])
            elif kind == "backend":
                widget = ttk.Combobox(
                    section,
                    textvariable=var_state[param["key"]],
                    values=["ollama", "llamacpp", "api"],
                    state="readonly",
                    width=14,
                )
            elif kind == "model":
                widget = ttk.Combobox(
                    section,
                    textvariable=var_state[param["key"]],
                    values=installed_models,
                    width=28,
                )
                model_combos.setdefault(param["key"], []).append(widget)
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
            if param["key"].startswith("API_"):
                api_only_widgets.extend((name_label, widget, help_label))
    refresh_picker()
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
            elif kind == "backend" and str(values[key]).strip().lower() not in ("ollama", "llamacpp", "api"):
                problems.append(f"{key}: choose ollama, llamacpp or api")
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
            messagebox.showinfo(
                "Pog_Engine",
                "Saved. The next pipeline run will use these defaults.",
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
