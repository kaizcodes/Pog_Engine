"""The HTML Run All window (pywebview + WebView2).

It only draws. The run itself is OrganizeVODAndFixSRT_Emotion.PipelineRun, which
is also what the classic tkinter window uses. run_all_window.html is loaded from
memory, so no local web server is started.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import threading
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
PAGE = HERE / "run_all_window.html"
FONT = HERE / "Anton-Regular.ttf"
PUMP_SECONDS = 0.08
LOAD_TIMEOUT_SECONDS = 20
# The page reads the VOD through this made-up host name. WebView2 answers it from
# the VOD folder, for this window only. ".example" can never be a real site.
VIDEO_HOST = "pog-engine-vod.example"


def load_page() -> str:
    page = PAGE.read_text(encoding="utf-8")
    if FONT.exists():
        data = base64.b64encode(FONT.read_bytes()).decode("ascii")
        page = page.replace("Anton-Regular.ttf", f"data:font/ttf;base64,{data}", 1)
    return page


def problem() -> str | None:
    """Why this PC cannot show the HTML window, or None if it can."""
    if not PAGE.exists():
        return f"{PAGE.name} is missing. Run Update_PogEngine.bat --force to get it"
    try:
        import webview  # noqa: F401
        from webview.platforms import winforms
    except Exception as exc:
        return f"pywebview cannot load ({exc}). Run Install_PogEngine.bat and click Start Setup"
    if winforms.renderer != "edgechromium":
        # pywebview would silently use the Internet Explorer engine instead.
        return "the Microsoft Edge WebView2 Runtime is missing. Install it from Microsoft"
    return None


class WebView:
    """What PipelineRun draws on. Collects changes; flush() sends them in one go."""

    def __init__(self, run, colors: dict[str, str]) -> None:
        self.run = run
        self.colors = colors
        self.lock = threading.Lock()
        self.pending: dict = {}

    def cell(self, key: str) -> dict[str, str]:
        kind, *rest = key.split(":")
        run = self.run
        if kind == "st":
            return {"s": run.step_state[int(rest[0])]}
        if kind == "mini":
            mini = (int(rest[0]), rest[1])
            return {"s": run.mini_state[mini], "d": run.mini_detail[mini]}
        if kind == "sync":
            state = run.sync_state[int(rest[0])]  # "Running", or a color
            return {"s": state if state == "Running" else "Waiting" if state == self.colors["waiting"] else "Done"}
        return {"s": "Done" if run.finish_lit else "Waiting"}

    def all_cells(self) -> dict[str, dict[str, str]]:
        run = self.run
        keys = [f"st:{i}" for i in range(len(run.steps))]
        keys += [run._mini_key(index, code) for index, code in run.mini_state]
        keys += [f"sync:{j}" for j in range(len(run.sync_state))] + ["finish"]
        return {key: self.cell(key) for key in keys}

    def paint(self, key: str) -> None:
        with self.lock:
            self.pending.setdefault("cells", {})[key] = self.cell(key)

    def log(self, text: str, tag: str) -> None:
        with self.lock:
            self.pending.setdefault("log", []).append([text, tag])

    def box(self, title, code, name, word, color, detail, *, show_github=False) -> None:
        with self.lock:
            self.pending["box"] = {
                "title": title, "code": code, "name": name, "word": word,
                "color": color, "detail": detail, "github": show_github,
                "mode": self.run.box_mode,
            }

    def stop_label(self, text: str, color: str | None = None) -> None:
        with self.lock:
            self.pending["stop"] = {"text": text, "color": color or self.colors["waiting"]}

    def warn(self, title: str, message: str) -> None:
        with self.lock:
            self.pending["warn"] = [title, message]

    def take(self) -> dict:
        with self.lock:
            changes, self.pending = self.pending, {}
        return changes


class Api:
    """The only calls the page can make. Names starting with _ are not exposed."""

    def __init__(self, run, view: WebView, page_info: dict, images: list[Path], review, choose) -> None:
        self._run = run
        self._view = view
        self._info = page_info
        self._images = images
        self._review = review
        self._choose = choose
        self._choose_lock = threading.Lock()
        self._window = None
        self._started = threading.Event()
        self._closed = threading.Event()
        self._fullscreen = False

    def ready(self) -> dict:
        """The page is on screen: hand it the map and start the run (once)."""
        info = {**self._info, "cells": self._view.all_cells()}
        if not self._started.is_set():
            self._started.set()
            self._run.start()
            threading.Thread(target=self._pump, daemon=True).start()
        return info

    def stop(self) -> None:
        self._run.stop()

    def image(self, index: int) -> str:
        path = self._images[int(index) % len(self._images)]
        kind = mimetypes.guess_type(path.name)[0] or "image/png"
        return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"

    def review(self) -> dict | None:
        """The ranked highlights and an address the page can play the VOD from."""
        found = self._review()
        if found is None:
            return None
        video = found["video"]
        if video is not None:
            found["video"] = f"https://{VIDEO_HOST}/{quote(video.name)}"
        return found

    def choose(self, rank: int, choice: str) -> dict:
        """Keep, reject or clear one highlight. The page shows the error, if any."""
        try:
            with self._choose_lock:
                return {"kept": self._choose(int(rank), str(choice))}
        except OSError as exc:
            return {"error": str(exc)}

    def fullscreen(self, on: bool) -> None:
        if bool(on) != self._fullscreen:
            self._fullscreen = bool(on)
            self._window.toggle_fullscreen()

    def _pump(self) -> None:
        while not self._closed.wait(PUMP_SECONDS):
            self._run.pump()
            changes = self._view.take()
            if changes:
                self._send(changes)

    def _send(self, changes: dict) -> None:
        if self._closed.is_set():
            return
        try:
            self._window.evaluate_js(f"update({json.dumps(changes)})")
        except Exception:
            pass  # the window is closing; logs are written by the run itself


def share_folder(window, folder: Path) -> None:
    """Let this window's page, and nothing else, read files from ``folder``."""
    from Microsoft.Web.WebView2.Core import CoreWebView2HostResourceAccessKind
    from System import Action

    form = window.native
    form.Invoke(Action(lambda: form.webview.CoreWebView2.SetVirtualHostNameToFolderMapping(
        VIDEO_HOST, str(folder), CoreWebView2HostResourceAccessKind.Allow
    )))


def show(run, page_info: dict, images: list[Path], colors: dict[str, str],
         review=lambda: None, choose=lambda rank, choice: 0) -> str | None:
    """Show the window until it is closed. Returns None, or, if the run was not
    started, the reason, so the caller can open the classic window instead."""
    reason = problem()
    if reason:
        return reason
    import webview

    view = WebView(run, colors)
    api = Api(run, view, page_info, images, review, choose)
    run.view = view
    window = webview.create_window(
        "Run All  /  VOD Highlight Pipeline", html="<title>Run All</title>", js_api=api,
        width=1440, height=900, min_size=(1000, 660), maximized=True,
        background_color=colors["background"], text_select=True,
    )
    api._window = window
    window.events.closed += api._closed.set

    def load_real_page() -> None:
        # Folder sharing only reaches pages loaded after it was set up, so the
        # window opens blank and gets its page here.
        window.events.loaded -= load_real_page
        try:
            share_folder(window, run.target_folder)
        except Exception as exc:
            run.events.put(("log", f"[window] The video review will not play the VOD: {exc}\n"))
        window.load_html(load_page())

    window.events.loaded += load_real_page

    def give_up_if_blank() -> None:
        if not api._started.wait(LOAD_TIMEOUT_SECONDS) and not api._closed.is_set():
            window.destroy()

    threading.Thread(target=give_up_if_blank, daemon=True).start()
    # WebView2 hides HTMLMediaElement.audioTracks by default. Review needs
    # it to select the original OBS mic stream without rendering a second VOD.
    args_key = "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS"
    previous_args = os.environ.get(args_key)
    os.environ[args_key] = f"{previous_args or ''} --enable-blink-features=AudioVideoTracks".strip()
    try:
        webview.start()
    except Exception as exc:
        if api._started.is_set():
            raise
        return f"the window could not open ({exc})"
    finally:
        if previous_args is None:
            os.environ.pop(args_key, None)
        else:
            os.environ[args_key] = previous_args
    if not api._started.is_set():
        return "the page did not load"
    return None
