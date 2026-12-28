"""Setup / verification helper for the Pog_Engine VOD highlight pipeline.

Not meant to be run directly - Install_PogEngine.bat calls this after making
sure some version of Python exists. It:

  1. Checks the Pog_Engine folder for the 7 pipeline scripts, the 5 required
     files in the models folder, a whisper-cli.exe (whisper.cpp CUDA build),
     and ffmpeg/ffprobe on PATH.
  2. Patches the machine-specific path constants (WHISPER_CLI, WHISPER_MODEL,
     GALLERY_DIR, EMOTION_LOCAL_MODEL_DIR/FILE) in the two
     pipeline scripts to point at THIS machine's Pog_Engine folder, instead
     of whatever machine they were last edited on.
  3. Installs the Python packages the pipeline actually imports (requests,
     numpy, torch, demucs, transformers, librosa, soundfile, safetensors,
     Pillow), skipping anything already present - and picks a GPU build of
     torch whenever a supported GPU is detected (CUDA wheels for NVIDIA,
     ROCm wheels for AMD Radeon 7000/9000-series incl. the 9070XT), falling
     back to CPU-only torch otherwise. demucs
     (used by isolate_vocals.py to separate a streamer's voice out of a
     single-track/Twitch-style VOD's merged audio) is installed after torch
     so it picks up that same build; its own audio I/O goes through
     ffmpeg/ffprobe directly rather than torchaudio, which is why those are
     checked separately below.
  4. Checks (does not install) Ollama and the qwen models pipeline_config.py
     expects - installing those is left to you, same as before. With the
     hosted API backend it skips Ollama and only reports whether an API key
     was found.

Safe to re-run any time - every step only fixes/installs what's actually
missing, and re-running does not undo anything you've already fixed by hand.

Usage:
  python pog_engine_setup.py [folder]          -> opens the GUI, folder is
                                                   just a prefilled suggestion
  python pog_engine_setup.py [folder] --cli    -> console-only, no GUI
(Install_PogEngine.bat always calls this with its own folder as [folder].)
"""

# Keeps every `X | None` / `list[str]` type hint below as an unevaluated
# string, so this file still parses and runs fine even if the Python already
# on the machine turns out to be older than the 3.12 we target - the
# version check further down can then print a clear warning instead of the
# script just crashing on import with a SyntaxError/TypeError.
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import queue
import re
import shutil
import subprocess
try:
    import requests
except ImportError:
    # The installer must be able to install requests on a clean Python.
    requests = None  # type: ignore[assignment]
import winreg

import sys
import tempfile
import threading
import urllib.request
import wave
import zipfile
from pathlib import Path


def _requests_importable() -> bool:
    """Fresh import probe (not the module-global) so retries see new paths."""
    try:
        import requests  # noqa: F401
        return True
    except ImportError:
        return False


def _repair_user_site() -> bool:
    """pip fell back to --user but the package still won't import (admin-owned
    interpreter + user site off sys.path, PYTHONNOUSERSITE, neutered `site`
    bits, ...). Point sys.path at the user site directly and retry -
    deterministic, no admin rights needed."""
    try:
        import site
        usersite = site.getusersitepackages()
    except Exception:
        return False
    try:
        site.addsitedir(usersite)
    except Exception:
        if usersite and usersite not in sys.path:
            sys.path.insert(0, usersite)
    return _requests_importable()


def _vendor_requests() -> bool:
    """Last resort: pip --target into TEMP (never the repo folder, so syncs
    and git status stay clean) and import from there. Bypasses
    site-packages/user-site/admin entirely."""
    try:
        vendor = Path(tempfile.gettempdir()) / "pog_engine_vendor"
        vendor.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install",
             "--disable-pip-version-check", "--target", str(vendor), "requests"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            return False
        if str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))
        return _requests_importable()
    except Exception:
        return False


def _requests_diagnostics() -> str:
    """One-shot env snapshot for the failure message, so a remote user can
    paste it and we can see which site mechanism broke."""
    try:
        import site
        enabled = site.ENABLE_USER_SITE
        usersite = site.getusersitepackages()
    except Exception:
        enabled, usersite = "unknown", "unknown"
    return (
        f"Python used: {sys.executable}\n"
        f"       user site enabled: {enabled} (PYTHONNOUSERSITE={os.environ.get('PYTHONNOUSERSITE')!r})\n"
        f"       user site dir: {usersite}"
    )


def ensure_requests() -> bool:
    """Make the installer's own HTTP dependency available before setup starts."""
    global requests
    if requests is not None:
        return True

    print("[INFO] requests is missing; installing it into this Python interpreter...")
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install",
         "--disable-pip-version-check", "requests"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.stdout.strip():
        print(result.stdout.rstrip())
    if result.returncode != 0:
        print("[ERROR] Could not install requests.")
        if result.stderr.strip():
            print(result.stderr.rstrip())
        print(f"       Python used: {sys.executable}")
        print("       Run this same interpreter with -m pip, then rerun the installer.")
        return False

    try:
        import requests as installed_requests
    except ImportError:
        pass
    else:
        requests = installed_requests
        print("[OK]     requests is ready.")
        return True

    # Installed but not importable (seen live: admin-owned C:\\Python314 with
    # pip falling back to --user). Escalate before giving up.
    print("[INFO] requests installed but not yet importable; repairing site path...")
    if _repair_user_site():
        import requests as installed_requests
        requests = installed_requests
        print("[OK]     requests is ready (via user site repair).")
        return True
    print("[INFO] site repair did not help; trying an isolated --target vendor dir...")
    if _vendor_requests():
        import requests as installed_requests
        requests = installed_requests
        print("[OK]     requests is ready (via isolated vendor dir).")
        return True
    print("[ERROR] requests was installed but cannot be imported, and all repairs failed.")
    print(_requests_diagnostics())
    print("       Quickest workaround: re-run this installer as administrator, then re-run normally.")
    return False


REQUIRED_SCRIPTS = [
    "analyze_highlights_emotion.py",
    "OrganizeVODAndFixSRT_Emotion.py",
    "OrganizeVODAndFixSRT_Emotion.bat",
    "pipeline_config.py",
    # Vocal isolation for single-track (Twitch-style) VODs - see
    # count_audio_streams() / make_extract_mic_bat_singletrack() in
    # OrganizeVODAndFixSRT_Emotion.py.
    "isolate_vocals.py",
    # Client for the optional hosted API backend (LLM_BACKEND="api").
    "llm_api.py",
    "judge_service.py",
]

REQUIRED_MODEL_FILES = [
    "ggml-large-v3.bin",
    "speech-emotion-recognition-with-openai-whisper-large-v3.safetensors",
    "config.json",
    "preprocessor_config.json",
]

# module name (what `import` uses) -> pip package name (what `pip install` uses)
SIMPLE_PACKAGES = {
    "requests": "requests",
    "numpy": "numpy",
    "transformers": "transformers",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "safetensors": "safetensors",
    "PIL": "Pillow",
}

# Nice to have: without it the Run All window opens in its classic version.
OPTIONAL_PACKAGES = {
    "webview": "pywebview",
}

# PyTorch CUDA wheel index tags, newest first - checked against the driver's
# max supported CUDA version, so this list can just be extended over time as
# PyTorch adds new tags without changing the logic around it.
CUDA_WHEEL_TAGS = [
    (13, 0, "cu130"),
    (12, 9, "cu129"),
    (12, 8, "cu128"),
    (12, 6, "cu126"),
    (11, 8, "cu118"),
]
# AMD ROCm PyTorch for Windows (public preview) - the torch path for Radeon
# 7000/9000-series cards incl. the 9070XT (gfx1201). ROCm torch exposes the
# same torch.cuda API as the NVIDIA build, so isolate_vocals.py and the
# emotion stage need no code change once this is installed:
# torch.cuda.is_available() is True and device "cuda" just works.
# Unlike the CUDA tags above these are direct wheel URLs (no index), pinned
# to one ROCm release - bump ROCM_WINDOWS_REL when AMD publishes a newer
# Windows release. Wheels are cp312-only, so ensure_torch() falls back to
# CPU torch with a clear message on any other Python version.
ROCM_WINDOWS_REL = "rocm-rel-7.2.1"
ROCM_WINDOWS_BASE = f"https://repo.radeon.com/rocm/windows/{ROCM_WINDOWS_REL}"
ROCM_WINDOWS_SDK_WHEELS = (
    f"{ROCM_WINDOWS_BASE}/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
    f"{ROCM_WINDOWS_BASE}/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
    f"{ROCM_WINDOWS_BASE}/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
    f"{ROCM_WINDOWS_BASE}/rocm-7.2.1.tar.gz",
)
ROCM_WINDOWS_TORCH_WHEELS = (
    f"{ROCM_WINDOWS_BASE}/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    f"{ROCM_WINDOWS_BASE}/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
    f"{ROCM_WINDOWS_BASE}/torchvision-0.24.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
)


def mark(ok: bool) -> str:
    return "[OK]     " if ok else "[MISSING]"


def is_importable(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


# ============================================================================
# Reporter - the only thing that differs between --cli and the GUI. Every
# check/install function below takes one of these instead of print()-ing or
# updating widgets directly, so the exact same logic drives both.
# ============================================================================

class Reporter:
    """Console default. GuiReporter (in run_gui) overrides all of this to
    push onto a thread-safe queue instead."""

    def log(self, msg: str = "") -> None:
        print(msg)

    def status(self, key: str, value: str) -> None:
        pass  # console mode already shows this via the log() lines above

    def add_row(self, section: str, key: str, label: str) -> None:
        pass  # GUI-only: register a row not known until runtime (model names)

    def section(self, title: str) -> None:
        print()
        print("=" * 70)
        print(title)
        print("=" * 70)


# ============================================================================
# 1. Folder / file inventory
# ============================================================================

def check_scripts(pog_dir: Path, reporter: Reporter) -> list[str]:
    reporter.section(f"Checking for the {len(REQUIRED_SCRIPTS)} Pog_Engine scripts")
    missing = []
    for name in REQUIRED_SCRIPTS:
        ok = (pog_dir / name).is_file()
        reporter.log(f"  {mark(ok)} {name}")
        reporter.status(name, "OK" if ok else "Missing")
        if not ok:
            missing.append(name)
    reporter.log(f"  {mark(True)} pog_engine_setup.py (this script)")
    reporter.status("pog_engine_setup.py", "OK")
    return missing


def check_models(pog_dir: Path, reporter: Reporter) -> tuple[Path, list[str], Path | None]:
    reporter.section("Checking models folder")
    models_dir = pog_dir / "models"
    if not models_dir.is_dir():
        reporter.log("  [MISSING] models folder does not exist yet")
        for name in REQUIRED_MODEL_FILES:
            reporter.status(name, "Missing")
        # Also check for whisper-cli.exe in models/Release/
        reporter.status("whisper-cli.exe", "Missing")
        reporter.status("Installed Whisper model", "none")
        return models_dir, sorted(REQUIRED_MODEL_FILES) + ["whisper-cli.exe"], None

    missing = []
    for name in REQUIRED_MODEL_FILES:
        ok = (models_dir / name).is_file()
        reporter.log(f"  {mark(ok)} models\\{name}")
        reporter.status(name, "OK" if ok else "Missing")
        if not ok:
            missing.append(name)
    large_ok = (models_dir / "ggml-large-v3.bin").is_file()
    installed = "large" if large_ok else "none"
    reporter.log(f"  Installed Whisper model(s): {installed}")
    reporter.status("Installed Whisper model", installed)
    # Check for whisper-cli.exe in models/Release/
    whisper_cli_path = models_dir / "Release" / "whisper-cli.exe"
    whisper_cli_ok = whisper_cli_path.is_file()
    reporter.log(f"  {mark(whisper_cli_ok)} models\\Release\\whisper-cli.exe")
    reporter.status("whisper-cli.exe", "OK" if whisper_cli_ok else "Missing")
    if not whisper_cli_ok:
        missing.append("whisper-cli.exe")
        whisper_cli_path = None
    return models_dir, missing, whisper_cli_path


def remote_file_size(url: str) -> int | None:
    """Best-effort origin size, using authoritative HF metadata when available.

    Hugging Face's redirected ``resolve`` endpoint can return the size of a
    tiny redirect/error response to HEAD (roughly 1 KB), not the LFS blob.
    The tree API publishes the actual file size, so prefer it for HF URLs and
    fall back to HEAD for other origins.
    """
    m = re.match(r"https://huggingface\.co/([^/]+)/([^/]+)/resolve/([^/]+)/(.+)$", url)
    if m:
        repo, rev, path = f"{m.group(1)}/{m.group(2)}", m.group(3), m.group(4)
        entry = _huggingface_tree_entry(repo, rev, path)
        size = entry.get("size")
        if isinstance(size, int):
            return size
        return None
    try:
        with requests.head(url, timeout=60) as r:
            if r.ok:
                cl = r.headers.get("content-length")
                if cl and cl.isdigit():
                    return int(cl)
    except Exception:
        pass
    return None


def _huggingface_tree_entry(repo: str, rev: str, path: str) -> dict:
    key = (repo, rev)
    if key not in _HF_TREE_CACHE:
        try:
            r = requests.get(
                f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true",
                timeout=60,
            )
            r.raise_for_status()
            _HF_TREE_CACHE[key] = {
                entry["path"]: entry for entry in r.json()
                if isinstance(entry.get("path"), str)
            }
        except Exception:
            _HF_TREE_CACHE[key] = {}
    return _HF_TREE_CACHE[key].get(path, {})


_PINNED_SHA256 = {
    # GitHub release assets are immutable: the digest is published by the
    # GitHub API (releases/tags/v1.7.6 -> assets[].digest) and can never
    # change for this tag. Verified 2026-08-11.
    "https://github.com/ggml-org/whisper.cpp/releases/download/v1.7.6/whisper-cublas-12.4.0-bin-x64.zip":
        "3fc4d3ebd9a678313de50c04d9e59c43117ae190f0cb7bff602d4aeefc4efe3d",
    # CPU (OpenBLAS) build for non-NVIDIA boxes - same release, same API
    # listing, digest likewise immutable for the tag.
    "https://github.com/ggml-org/whisper.cpp/releases/download/v1.7.6/whisper-blas-bin-x64.zip":
        "adde1afb6e915ae522fffeef117ca178e2561d39487c164f1a7c3899d41b4a1d",
}

_HF_TREE_CACHE: dict[tuple[str, str], dict[str, dict]] = {}
_HF_SHA_CACHE: dict[tuple[str, str], dict[str, str]] = {}


def origin_sha256(url: str) -> str | None:
    """The origin's SHA-256 for a file URL, when the source publishes one.

    Hugging Face's tree API reports the LFS oid (a real SHA-256) per file.
    """
    pinned = _PINNED_SHA256.get(url)
    if pinned is not None:
        return pinned
    m = re.match(r"https://huggingface\.co/([^/]+)/([^/]+)/resolve/([^/]+)/(.+)$", url)
    if not m:
        return None
    repo, rev, path = f"{m.group(1)}/{m.group(2)}", m.group(3), m.group(4)
    key = (repo, rev)
    if key not in _HF_SHA_CACHE:
        _huggingface_tree_entry(repo, rev, path)
        tree = _HF_TREE_CACHE.get(key, {})
        _HF_SHA_CACHE[key] = {
            file_path: (entry.get("lfs") or {}).get("oid", "")
            for file_path, entry in tree.items()
            if len((entry.get("lfs") or {}).get("oid", "")) == 64
        }
    return _HF_SHA_CACHE[key].get(path)


def sha256_file(path: Path) -> str:
    """Full-file SHA-256 hex digest (chunked; a 3 GB model takes a few seconds)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest_path: Path, reporter: Reporter, description: str) -> bool:
    """Stream download with progress, skip-if-exists, atomic rename via temp file.

    Skip-if-exists and fresh downloads are both verified against the origin:
    content-length (HEAD) and, when published (HF LFS / pinned GitHub asset),
    SHA-256. Mismatched files re-download; a bad fresh download is never
    renamed over the destination.
    """
    if dest_path.is_file():
        local_size = dest_path.stat().st_size
        size_expected = remote_file_size(url)
        size_ok = size_expected is None or local_size == size_expected
        hash_expected = origin_sha256(url)
        hash_ok = hash_expected is None or sha256_file(dest_path) == hash_expected
        if size_ok and hash_ok:
            verified = " (sha256 verified)" if hash_expected is not None else ""
            reporter.log(f"  [OK]     {description} already exists at {dest_path}{verified}")
            reporter.status(description, "Already downloaded")
            return True
        reasons = []
        if not size_ok:
            reasons.append(f"size {local_size} != expected {size_expected}")
        if not hash_ok:
            reasons.append("sha256 mismatch")
        reporter.log(f"  [WARN]   {description} exists but {'; '.join(reasons)}, re-downloading")

    reporter.log(f"  [INFO]   Downloading {description}...")
    reporter.status(description, "Downloading...")
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    try:
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            cl = r.headers.get("content-length")
            total = int(cl) if cl and cl.isdigit() else 0
            if total == 0:
                total = remote_file_size(url) or 0
            downloaded = 0
            with open(tmp_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = downloaded * 100 // total
                            if pct % 10 == 0:
                                reporter.log(f"    {pct}% ({downloaded // (1024*1024)}MB / {total // (1024*1024)}MB)")
        if total > 0 and downloaded != total:
            raise IOError(f"download truncated: got {downloaded} bytes, expected {total}")
        sha_expected = origin_sha256(url)
        if sha_expected is not None:
            actual = sha256_file(tmp_path)
            if actual != sha_expected:
                raise IOError(f"checksum mismatch: got {actual[:12]}..., expected {sha_expected[:12]}...")
            reporter.log(f"    sha256 verified ({sha_expected[:12]}...)")
        tmp_path.replace(dest_path)
        reporter.log(f"  [OK]     {description} downloaded to {dest_path}")
        reporter.status(description, "Downloaded")
        return True
    except Exception as exc:
        reporter.log(f"  [WARN] {description} download failed: {exc}")
        reporter.status(description, "Failed")
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        return False


def download_whisper_model(models_dir: Path, reporter: Reporter) -> bool:
    return download_file(
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3.bin",
        models_dir / "ggml-large-v3.bin",
        reporter,
        "whisper.cpp model (ggml-large-v3.bin)"
    )


def download_emotion_model_files(models_dir: Path, reporter: Reporter) -> bool:
    base = "https://huggingface.co/firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3/resolve/main/"
    ok = True
    ok &= download_file(base + "model.safetensors", 
        models_dir / "speech-emotion-recognition-with-openai-whisper-large-v3.safetensors", 
        reporter, "Emotion model (safetensors)")
    ok &= download_file(base + "config.json",
        models_dir / "config.json",
        reporter, "Emotion model config.json")
    ok &= download_file(base + "preprocessor_config.json",
        models_dir / "preprocessor_config.json",
        reporter, "Emotion model preprocessor_config.json")
    return ok


WHISPER_CUBLAS_URL = "https://github.com/ggml-org/whisper.cpp/releases/download/v1.7.6/whisper-cublas-12.4.0-bin-x64.zip"
WHISPER_BLAS_URL = "https://github.com/ggml-org/whisper.cpp/releases/download/v1.7.6/whisper-blas-bin-x64.zip"


def _whisper_exe_runs(exe: Path) -> bool:
    """True when whisper-cli.exe actually starts (--help exits 0). Catches a
    cublas build stranded on a driver-less box (0xC0000135, missing
    nvcuda.dll - seen live on the 9070XT machine) so the installer never
    blesses a dead binary."""
    try:
        result = subprocess.run([str(exe), "--help"], capture_output=True, timeout=30)
        return result.returncode == 0
    except Exception:
        return False


def download_whisper_cpp_build(models_dir: Path, reporter: Reporter) -> bool:
    """Download the whisper.cpp release ZIP (via download_file()'s
    size/sha256-verified fetch) and extract whisper-cli.exe to models/Release/.

    cublas build on NVIDIA boxes; OpenBLAS CPU build wherever nvidia-smi is
    absent (AMD, Intel, no GPU) - the cublas exe can't even start there
    (loader error 0xC0000135, no nvcuda.dll), so "CPU fallback" was never
    real. Both zips share the same top-level Release/ layout, so one
    extractor serves both. An existing but dead exe (cublas leftover from a
    GPU swap) is wiped and replaced with the working build."""
    dest_exe = models_dir / "Release" / "whisper-cli.exe"
    use_blas = detect_cuda_driver_version() is None
    if use_blas and detect_amd_gpu() is not None:
        box = "AMD GPU detected - OpenBLAS CPU build"
    elif use_blas:
        box = "no NVIDIA GPU detected - OpenBLAS CPU build"
    else:
        box = "NVIDIA GPU detected - cublas build"
    label = "whisper.cpp OpenBLAS" if use_blas else "whisper.cpp cublas"
    url = WHISPER_BLAS_URL if use_blas else WHISPER_CUBLAS_URL
    tmp_zip = models_dir / ("whisper-blas.zip.tmp" if use_blas else "whisper-cublas.zip.tmp")
    if dest_exe.is_file():
        if _whisper_exe_runs(dest_exe):
            reporter.log(f"  [OK]     whisper-cli.exe already exists and starts at {dest_exe}")
            reporter.status("whisper-cli.exe", "Already downloaded")
            return True
        reporter.log(f"  [WARN]   existing whisper-cli.exe does not start ({box}); replacing it...")
        shutil.rmtree(dest_exe.parent, ignore_errors=True)

    reporter.status(label, "Downloading...")
    reporter.log(f"  [INFO]   {box}: {url}")
    dest_exe.parent.mkdir(parents=True, exist_ok=True)
    if not download_file(url, tmp_zip, reporter, f"{label} release"):
        reporter.status(label, "Failed")
        return False

    reporter.log(f"  [INFO]   Extracting whisper.cpp release...")
    tmp_extract = models_dir / ("whisper-blas-extract.tmp" if use_blas else "whisper-cublas-extract.tmp")
    try:
        with zipfile.ZipFile(tmp_zip, 'r') as z:
            z.extractall(tmp_extract)
        # Both ZIPs contain a top-level Release/ folder; move its contents to models/Release/
        inner_release = tmp_extract / "Release"
        if not inner_release.is_dir():
            reporter.log(f"  [WARN] Release folder not found in ZIP")
            reporter.status(label, "Failed")
            return False
        for item in inner_release.iterdir():
            shutil.move(str(item), str(dest_exe.parent / item.name))
    except Exception as exc:
        reporter.log(f"  [WARN] {label} extract failed: {exc}")
        reporter.status(label, "Failed")
        return False
    finally:
        tmp_zip.unlink(missing_ok=True)
        shutil.rmtree(tmp_extract, ignore_errors=True)

    if not _whisper_exe_runs(dest_exe):
        reporter.log(f"  [WARN] extracted whisper-cli.exe does not start - see above.")
        reporter.status(label, "Failed")
        return False
    reporter.log(f"  [OK]     Extracted working whisper.cpp release to {dest_exe.parent}")
    reporter.status(label, "Downloaded")
    return True


def download_all_models(models_dir: Path, reporter: Reporter) -> None:
    reporter.section("Downloading model files (skip-if-exists)")
    download_whisper_model(models_dir, reporter)
    download_emotion_model_files(models_dir, reporter)
    download_whisper_cpp_build(models_dir, reporter)


def find_whisper_cli(pog_dir: Path, reporter: Reporter) -> Path | None:
    reporter.section("Checking for whisper.cpp (cublas on NVIDIA, OpenBLAS CPU otherwise)")
    for candidate in pog_dir.rglob("whisper-cli.exe"):
        if _whisper_exe_runs(candidate):
            reporter.log(f"  {mark(True)} found working: {candidate}")
            reporter.status("whisper-cli.exe", "OK")
            return candidate
        reporter.log(f"  [SKIP]   found but does not start (dead build?): {candidate}")
    reporter.log(f"  {mark(False)} no working whisper-cli.exe anywhere under {pog_dir}")
    reporter.log("      -> re-run Start Setup to download the matching build (cublas for")
    reporter.log("         NVIDIA, OpenBLAS CPU otherwise), or place one manually.")
    reporter.status("whisper-cli.exe", "Missing")
    return None

FFMPEG_SOURCES = (
    # gyan.dev is a single personal host that fails for some users (region,
    # ISP, antivirus interference), so every download attempt falls through
    # these mirrors in order until one produces a working bundle.
    ("gyan.dev", "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"),
    ("GitHub mirror (GyanD/codexffmpeg)",
     "https://github.com/GyanD/codexffmpeg/releases/download/9.0.1/ffmpeg-9.0.1-essentials_build.zip"),
    ("GitHub mirror (BtbN/FFmpeg-Builds)",
     "https://github.com/BtbN/FFmpeg-Builds/releases/latest/download/ffmpeg-master-latest-win64-gpl.zip"),
)


def download_ffmpeg(pog_dir: Path, reporter: Reporter) -> bool:
    """Download the Windows ffmpeg/ffprobe bundle when neither is available.

    Walks FFMPEG_SOURCES in order until one source downloads an archive that
    extracts to ffmpeg.exe + ffprobe.exe; each failed source is logged and
    cleaned up before the next is tried.
    """
    local_bin = pog_dir / "ffmpeg" / "bin"
    local_ffmpeg = local_bin / "ffmpeg.exe"
    local_ffprobe = local_bin / "ffprobe.exe"
    if local_ffmpeg.is_file() and local_ffprobe.is_file():
        os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")
        persist_ffmpeg_path(local_bin)
        reporter.log(f"  [OK]     ffmpeg bundle already exists at {local_bin}")
        reporter.status("ffmpeg download", "Already downloaded")
        return True

    reporter.section("Downloading ffmpeg / ffprobe")
    zip_path = pog_dir / "ffmpeg-release-essentials.zip.tmp"
    extract_dir = pog_dir / "ffmpeg-release-essentials.extract.tmp"
    last_error = "no download source was attempted"
    for source_index, (source_name, url) in enumerate(FFMPEG_SOURCES, start=1):
        reporter.log(f"  [..]     source {source_index}/{len(FFMPEG_SOURCES)}: {source_name}")
        try:
            zip_path.unlink(missing_ok=True)
            with requests.get(url, stream=True, timeout=300) as response:
                response.raise_for_status()
                total = int(response.headers["content-length"])                     if response.headers.get("content-length", "").isdigit() else 0
                downloaded = 0
                with open(zip_path, "wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
                            downloaded += len(chunk)
                if total > 0 and downloaded != total:
                    raise IOError(f"download truncated: got {downloaded} bytes, expected {total}")
            shutil.rmtree(extract_dir, ignore_errors=True)
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(extract_dir)
            ffmpeg_candidates = list(extract_dir.rglob("ffmpeg.exe"))
            ffprobe_candidates = list(extract_dir.rglob("ffprobe.exe"))
            if not ffmpeg_candidates or not ffprobe_candidates:
                raise IOError("the archive did not contain ffmpeg.exe and ffprobe.exe")
            local_bin.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ffmpeg_candidates[0], local_ffmpeg)
            shutil.copy2(ffprobe_candidates[0], local_ffprobe)
            os.environ["PATH"] = str(local_bin) + os.pathsep + os.environ.get("PATH", "")
            zip_path.unlink(missing_ok=True)
            shutil.rmtree(extract_dir, ignore_errors=True)
            persist_ffmpeg_path(local_bin)
            reporter.status("ffmpeg download", "Downloaded")
            return True
        except Exception as exc:
            last_error = f"{source_name}: {exc}"
            tail = "; trying the next mirror..." if source_index < len(FFMPEG_SOURCES) else " (no mirrors left)"
            reporter.log(f"  [WARN]   {source_name} failed: {exc}{tail}")
            zip_path.unlink(missing_ok=True)
            shutil.rmtree(extract_dir, ignore_errors=True)
    reporter.log(f"  [WARN] ffmpeg download failed from every source ({last_error})")
    reporter.status("ffmpeg download", "Failed")
    return False

def persist_ffmpeg_path(local_bin: Path) -> None:
    """Make the private bundle available to future .bat/Python processes."""
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment", 0,
                        winreg.KEY_READ | winreg.KEY_WRITE) as key:
        try:
            current = winreg.QueryValueEx(key, "Path")[0]
        except FileNotFoundError:
            current = ""
        entries = [item for item in current.split(";") if item]
        normalized = str(local_bin).rstrip("\\").casefold()
        if not any(item.rstrip("\\").casefold() == normalized for item in entries):
            entries.append(str(local_bin))
            winreg.SetValueEx(key, "Path", 0, winreg.REG_EXPAND_SZ, ";".join(entries))


def check_ffmpeg(reporter: Reporter) -> bool:
    """Check ffmpeg and ffprobe, including the installer's local bundle."""
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffprobe_ok = shutil.which("ffprobe") is not None
    reporter.section("Checking for ffmpeg / ffprobe")
    reporter.log(f"  {mark(ffmpeg_ok)} ffmpeg on PATH")
    reporter.status("ffmpeg", "OK" if ffmpeg_ok else "Missing")
    reporter.log(f"  {mark(ffprobe_ok)} ffprobe on PATH")
    reporter.status("ffprobe", "OK" if ffprobe_ok else "Missing")
    if not (ffmpeg_ok and ffprobe_ok):
        reporter.log("      -> ffmpeg/ffprobe were not found. The installer downloads them")
        reporter.log("         into ffmpeg\\bin when setup runs; rerun setup if needed.")
    return ffmpeg_ok and ffprobe_ok


# ============================================================================
# 2. Patch machine-specific paths in the two pipeline scripts
# ============================================================================

def patch_raw_string_constant(file_path: Path, var_name: str, new_value: str,
                               path_wrapped: bool, reporter: Reporter) -> None:
    """Rewrite `VAR = r"..."` (or `VAR = Path(r"...")`) to point at new_value,
    leaving everything else in the file - including its existing line-ending
    style - untouched. Uses open() rather than Path.read_text/write_text
    since the newline="" parameter those gained is Python 3.13+ only."""
    with open(file_path, encoding="utf-8", newline="") as f:
        text = f.read()
    if path_wrapped:
        pattern = rf'^{re.escape(var_name)} = Path\(r".*?"\)'
        replacement = f'{var_name} = Path(r"{new_value}")'
    else:
        pattern = rf'^{re.escape(var_name)} = r".*?"'
        replacement = f'{var_name} = r"{new_value}"'

    # A lambda, not the plain string, as the replacement: re.sub/subn treats
    # backslashes in a *string* replacement as escape sequences (\1, \g<0>,
    # etc.), so a Windows path like G:\Pog_Engine\... blows up with "bad
    # escape \P". A callable's return value is inserted literally instead.
    new_text, count = re.subn(pattern, lambda m: replacement, text, count=1, flags=re.MULTILINE)
    if count == 0:
        reporter.log(f"  [WARN] couldn't find `{var_name}` in {file_path.name} - left it untouched")
        reporter.status(var_name, "Warn")
        return
    if new_text == text:
        reporter.log(f"  [OK]     {file_path.name}: {var_name} already correct")
    else:
        with open(file_path, "w", encoding="utf-8", newline="") as f:
            f.write(new_text)
        reporter.log(f"  [UPDATED] {file_path.name}: {var_name} -> {new_value}")
    reporter.status(var_name, "OK")


def patch_paths(pog_dir: Path, models_dir: Path, whisper_cli: Path | None,
                 reporter: Reporter) -> None:
    reporter.section("Pointing the scripts at this machine's Pog_Engine folder")

    organize_py = pog_dir / "OrganizeVODAndFixSRT_Emotion.py"
    analyze_py = pog_dir / "analyze_highlights_emotion.py"

    if whisper_cli is not None:
        if organize_py.is_file():
            patch_raw_string_constant(organize_py, "WHISPER_CLI", str(whisper_cli), False, reporter)
    else:
        # Falls back to where download_whisper_cpp_build() extracts the exe
        # (models\Release\whisper-cli.exe) so the patched constant lands on a
        # path the installer can actually populate. Once you run Start Setup
        # again with the exe present, find_whisper_cli() locates it via rglob
        # and patch_paths rewrites the constant to that discovered path.
        guess = models_dir / "Release" / "whisper-cli.exe"
        reporter.log(f"  [WARN] whisper-cli.exe not found - guessing WHISPER_CLI = {guess}")
        reporter.log("         (run Start Setup again after the cublas download places it there)")
        if organize_py.is_file():
            patch_raw_string_constant(organize_py, "WHISPER_CLI", str(guess), False, reporter)
        reporter.status("WHISPER_CLI", "Warn")

    if organize_py.is_file():
        patch_raw_string_constant(organize_py, "WHISPER_MODEL", str(models_dir / "ggml-large-v3.bin"), False, reporter)

        gallery_dir = pog_dir / "gallery" / "best of"
        gallery_dir.mkdir(parents=True, exist_ok=True)
        patch_raw_string_constant(organize_py, "GALLERY_DIR", str(gallery_dir), True, reporter)
        reporter.log(f"  [INFO]   GALLERY_DIR defaulted to {gallery_dir} (cosmetic only - change")
        reporter.log("           it by hand in OrganizeVODAndFixSRT_Emotion.py if you'd rather")
        reporter.log("           point it at an existing folder of images.)")

    if analyze_py.is_file():
        patch_raw_string_constant(analyze_py, "EMOTION_LOCAL_MODEL_DIR", str(models_dir), False, reporter)
        patch_raw_string_constant(
            analyze_py, "EMOTION_LOCAL_MODEL_FILE",
            str(models_dir / "speech-emotion-recognition-with-openai-whisper-large-v3.safetensors"),
            False, reporter,
        )

    isolate_vocals_py = pog_dir / "isolate_vocals.py"
    if isolate_vocals_py.is_file():
        patch_raw_string_constant(isolate_vocals_py, "TORCH_CACHE_DIR", str(models_dir / "torch_cache"), False, reporter)
        patch_raw_string_constant(isolate_vocals_py, "HF_CACHE_DIR", str(models_dir / "hf_cache"), False, reporter)


# ============================================================================
# 3. Python package installation (GPU-aware, skip-if-present)
# ============================================================================

def pip_install(reporter: Reporter, *args: str, upgrade: bool = False, force: bool = False) -> bool:
    """Streams pip's own output line-by-line through the reporter (so a
    multi-GB CUDA torch download shows real progress in the GUI log, not
    just a frozen-looking wait) instead of letting it print straight to
    whatever console happens to be attached."""
    cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check"]
    if upgrade:
        cmd.append("--upgrade")
    if force:
        cmd.append("--force-reinstall")
    cmd.extend(args)
    reporter.log(f"    $ {' '.join(cmd)}")
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        reporter.log("    " + line.rstrip("\n"))
    return process.wait() == 0


def detect_cuda_driver_version() -> tuple[int, int] | None:
    """Max CUDA version the installed NVIDIA driver supports, or None if
    nvidia-smi isn't found (no NVIDIA GPU / driver not installed)."""
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", result.stdout)
    return (int(match.group(1)), int(match.group(2))) if match else None


def detect_amd_gpu() -> str | None:
    """AMD Radeon adapter name (e.g. 'AMD Radeon RX 9070 XT'), or None.
    Only consulted when no NVIDIA GPU was found - a machine with both keeps
    the NVIDIA/CUDA path. Queries Win32_VideoController via powershell CIM
    (wmic is removed from current Win11 builds); never raises."""
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
            capture_output=True, text=True, timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        name = line.strip()
        if name and re.search(r"\b(AMD|Radeon)\b", name, re.IGNORECASE):
            return name
    return None


def torch_status() -> dict | None:
    """Checks torch in a fresh subprocess (not this process) so a package we
    just pip-installed can't be shadowed by stale import state. Returns None
    if torch isn't importable at all. 'device' is the cuda device name when a
    GPU backend is active (NVIDIA CUDA or AMD ROCm, which exposes the same
    torch.cuda API); 'hip' is the ROCm version on AMD builds, else None."""
    probe = (
        "import torch, json\n"
        "info = {'version': torch.__version__, 'cuda': torch.cuda.is_available(), "
        "'device': None, 'hip': getattr(torch.version, 'hip', None)}\n"
        "try:\n"
        "    info['device'] = torch.cuda.get_device_name(0) if info['cuda'] else None\n"
        "except Exception:\n"
        "    info['device'] = None\n"
        "print(json.dumps(info))"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        return None
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def _torch_summary(status: dict | None) -> str:
    """One-line 'torch <ver> (cuda: <device|True|False>, hip: <ver|None>)' for logs."""
    if status is None:
        return "not importable"
    detail = f"CUDA available: {status.get('cuda')}"
    if status.get("device"):
        detail += f" ({status['device']})"
    if status.get("hip"):
        detail += f" [ROCm HIP {status['hip']}]"
    return f"torch {status.get('version')} ({detail})"


def _install_rocm_torch_windows(reporter: Reporter) -> bool:
    """Install AMD's ROCm SDK wheels + ROCm torch for Windows. Returns True
    when torch reports a GPU backend afterwards. Any failure returns False so
    the caller can fall back to CPU torch (still fully functional, torch
    stages just run CPU-bound) - a stale pin or network blip must never leave
    the machine without a working torch."""
    for url in ROCM_WINDOWS_SDK_WHEELS:
        reporter.log(f"    installing ROCm SDK component: {Path(url).name}")
        if not pip_install(reporter, "--no-cache-dir", url):
            reporter.log(f"    [WARN] ROCm SDK install failed at {Path(url).name}.")
            return False
    for url in ROCM_WINDOWS_TORCH_WHEELS:
        reporter.log(f"    installing ROCm torch component: {Path(url).name}")
        # --no-deps: with --upgrade/--force-reinstall pip would otherwise
        # resolve the wheels' `rocm==7.2.1` dependency from PyPI (which only
        # hosts a 0.1.0 stub) and clobber the SDK installed just above -
        # every install then silently fell back to CPU torch while reporting
        # green (seen live on the 9070XT box). Transitive deps left missing
        # here are picked up by the later demucs/package installs' resolver.
        if not pip_install(reporter, "--no-cache-dir", "--no-deps", url, upgrade=True, force=True):
            reporter.log(f"    [WARN] ROCm torch install failed at {Path(url).name}.")
            return False
    final = torch_status()
    if final is not None and final.get("cuda"):
        reporter.log(f"    ROCm torch active: {_torch_summary(final)}")
        return True
    reporter.log(f"    [WARN] ROCm wheels installed but no GPU backend: {_torch_summary(final)}.")
    return False


def _stale_gpu_torch(status: dict | None) -> bool:
    """True when a GPU torch wheel is installed but has no GPU backend - e.g.
    CUDA torch left over after swapping an NVIDIA card for an AMD one. A
    plain CPU `pip install` would no-op on 'already satisfied' and leave the
    ~2 GB dead wheel behind, so callers force-replace only in this case (and
    never when CPU torch is already there, avoiding a pointless redownload
    on every setup re-run)."""
    if not status or status.get("cuda"):
        return False
    ver = str(status.get("version") or "")
    return "+cu" in ver or "+rocm" in ver


def ensure_torch(reporter: Reporter) -> None:
    reporter.log("  torch (PyTorch - needed for the speech-emotion model)")
    reporter.status("torch", "Checking...")
    driver_version = detect_cuda_driver_version()
    # AMD is only consulted when no NVIDIA GPU is present - a mixed machine
    # keeps the mature CUDA path.
    amd_name = detect_amd_gpu() if driver_version is None else None
    status = torch_status()

    if driver_version:
        reporter.log(f"    NVIDIA GPU detected - driver supports up to CUDA {driver_version[0]}.{driver_version[1]}")
    elif amd_name:
        reporter.log(f"    AMD GPU detected: {amd_name} - ROCm torch path (torch.cuda API via HIP).")
    else:
        reporter.log("    No NVIDIA or AMD GPU detected - using CPU-only PyTorch.")

    if status is not None:
        if status["cuda"] or (driver_version is None and amd_name is None):
            reporter.log(f"    [OK]     already installed: {_torch_summary(status)} - skipping.")
            reporter.status("torch", "Already installed")
            return
        if driver_version is not None:
            reporter.log(f"    torch {status['version']} is installed but CPU-only, and an NVIDIA GPU was "
                         f"detected - upgrading to a CUDA build...")
        else:
            reporter.log(f"    {_torch_summary(status)} is installed but has no GPU backend, and an AMD GPU was "
                         f"detected - trying the ROCm build...")

    reporter.status("torch", "Installing...")
    if driver_version is None and amd_name is None:
        pip_install(reporter, "torch", "--index-url", "https://download.pytorch.org/whl/cpu")
    elif driver_version is not None:
        candidates = [tag for (maj, minr, tag) in CUDA_WHEEL_TAGS if (maj, minr) <= driver_version]
        candidates = candidates or ["cu118"]
        for tag in candidates:
            reporter.log(f"    trying PyTorch CUDA build: {tag}")
            if pip_install(reporter, "torch", "--index-url", f"https://download.pytorch.org/whl/{tag}",
                            upgrade=True, force=True):
                break
        else:
            reporter.log("    [WARN] all CUDA wheel attempts failed - falling back to CPU-only PyTorch.")
            pip_install(reporter, "torch", "--index-url", "https://download.pytorch.org/whl/cpu")
    else:
        # AMD ROCm wheels are cp312-only; anything else means the user brought
        # their own older Python (the launcher bootstraps 3.12.10 on fresh
        # PCs). That is a setup message, not a dead end: install Python 3.12
        # from python.org and re-run, or keep CPU torch below.
        if sys.version_info[:2] != (3, 12):
            reporter.log(f"    [WARN] ROCm torch for Windows needs Python 3.12 (this is "
                         f"{sys.version.split()[0]}; wheels are cp312-only) - using CPU-only PyTorch.")
            reporter.log("           For 9070XT GPU acceleration you need Python 3.12 - the launcher")
            reporter.log("           installs it automatically; if you ran this script directly, switch")
            reporter.log("           your default `python` to 3.12 and re-run (plus Adrenalin 26.2.2+).")
            replace = _stale_gpu_torch(status)
            if replace:
                reporter.log("           Removing the stale GPU torch wheel left over from the previous card...")
            pip_install(reporter, "torch", "--index-url", "https://download.pytorch.org/whl/cpu",
                        upgrade=replace, force=replace)
        elif not _install_rocm_torch_windows(reporter):
            reporter.log("    [WARN] ROCm torch install failed - falling back to CPU-only PyTorch.")
            reporter.log("           If the links above 404'd, AMD published a newer release: bump ROCM_WINDOWS_REL")
            reporter.log("           in pog_engine_setup.py and re-run.")
            replace = _stale_gpu_torch(status)
            if replace:
                reporter.log("           Removing the stale GPU torch wheel left over from the previous card...")
            pip_install(reporter, "torch", "--index-url", "https://download.pytorch.org/whl/cpu",
                        upgrade=replace, force=replace)

    final = torch_status()
    if final is None:
        reporter.log("    [WARN] torch still isn't importable after install - check the log above.")
        reporter.status("torch", "Failed")
    else:
        reporter.log(f"    now installed: {_torch_summary(final)}")
        gpu_active = bool(final.get("cuda"))
        reporter.status("torch", "Done" if gpu_active or (driver_version is None and amd_name is None) else "Done (CPU only)")


def ensure_demucs(reporter: Reporter) -> None:
    """demucs (vocal isolation for single-track/Twitch-style VODs - see
    isolate_vocals.py). Installed after ensure_torch() so it picks up the
    GPU build already installed there rather than pip resolving its own;
    demucs's separate CLI shells out to ffmpeg/ffprobe directly for audio
    I/O (see demucs/audio.py's AudioFile), not torchaudio, so there's no
    separate CUDA-wheel-matching needed the way there is for torch itself -
    see check_ffmpeg() for the ffmpeg/ffprobe check this depends on.
    """
    reporter.log("  demucs (vocal isolation, for single-track/Twitch-style VODs)")
    reporter.status("demucs", "Checking...")

    if is_importable("demucs"):
        reporter.log("    [OK]     demucs already installed - skipping.")
        reporter.status("demucs", "Already installed")
        return

    reporter.status("demucs", "Installing...")
    reporter.log("    installing demucs ...")
    if pip_install(reporter, "demucs"):
        reporter.log("    [OK]     demucs installed.")
        reporter.status("demucs", "Done")
    else:
        reporter.log("    [WARN] demucs failed to install - check the log above.")
        reporter.status("demucs", "Failed")


def _demucs_repo_dir(hub_root: Path) -> Path | None:
    """Returns the HF-Hub repo dir for adefossez/HTDemucs if present under
    hub_root, else None. Demucs >=4 fetches the htdemucs weights from this
    single HF repo (models--adefossez--HTDemucs), so its existence is a
    reliable 'already downloaded' signal - unlike matching by file extension,
    which would falsely match any other .safetensors/.bin in the cache
    (Ollama GGUF pulls, transformers weights, etc.).

    Older Demucs fetched a torch-hub bundle (htdemucs.th) instead, so also
    accept a .th under hub_root/torch/hub/checkpoints/ for back-compat.
    """
    hf_repo = hub_root / "huggingface" / "hub" / "models--adefossez--HTDemucs"
    if (hf_repo / "refs" / "main").exists():
        return hf_repo
    # Demucs' default htdemucs is HF-only on modern installs, but the original
    # torch-hub bundle (htdemucs.th) still works if a user has it from before.
    legacy = hub_root / "torch" / "hub" / "checkpoints"
    if legacy.exists():
        for f in legacy.iterdir():
            if f.suffix == ".th" and "htdemucs" in f.name.lower():
                return f
    return None


def _migrate_default_hf_htdemucs(dst_hub_root: Path, reporter: Reporter) -> bool:
    """If a previous broken run left the HTDemucs weights in the user's
    default HF cache (~/.cache/huggingface) instead of the redirect - which
    happened whenever HF_HOME silently failed to override the default cache on
    older huggingface_hub - move that repo dir into dst_hub_root/huggingface/hub
    so future installs and runs all read from one place, as originally
    intended (see the comment on TORCH_CACHE_DIR in isolate_vocals.py).

    Moves (not copies) to avoid duplicating ~80MB. Returns True if a
    migration happened, False if nothing was found to move (the usual case
    on a clean install). A leftover empty/partial models--adefossez--HTDemucs
    dir without refs/main is treated as 'not found' - predownload will
    re-download it cleanly rather than trust a truncated cache.
    """
    src = _demucs_repo_dir(Path.home() / ".cache")
    if src is None:
        return False
    try:
        dst = dst_hub_root / "huggingface" / "hub" / "models--adefossez--HTDemucs"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        reporter.log(f"    [OK]     moved existing HTDemucs cache from default location to {dst}")
        return True
    except (OSError, shutil.Error) as exc:
        reporter.log(f"    [WARN] could not move existing HTDemucs cache into the redirect ({exc}).")
        reporter.log(f"           The model stays usable from its original location; only the")
        reporter.log(f"           redirect layout remains empty. Re-run after closing any program")
        reporter.log(f"           that may hold the cache open (e.g. another demucs process).")
        return False


def predownload_demucs_model(models_dir: Path, reporter: Reporter, download: bool = True) -> bool:
    """Check for, and optionally download, Demucs' separation model.

    The initial GUI inventory passes ``download=False`` so opening the
    installer is read-only.  Start Setup uses the default ``True`` and
    downloads the model when it is missing.

    Downloads go into models_dir/torch_cache (TORCH_HUB_CACHE + TORCH_HOME)
    and models_dir/hf_cache (HF_HUB_CACHE + HF_HOME), matching
    TORCH_CACHE_DIR in isolate_vocals.py (patched to the same path in
    patch_paths()).

    Presence is anchored on the actual HTDemucs repository, not on a loose
    file extension that unrelated cached models could satisfy.
    """
    reporter.log("  demucs separation model (~80MB, one-time download)")
    reporter.status("demucs model", "Checking...")

    if not is_importable("demucs"):
        reporter.log("    [WARN] demucs isn't installed - cannot check its model.")
        reporter.log("           Start Setup will install demucs before downloading its model.")
        reporter.status("demucs model", "Missing")
        return False

    torch_cache_dir = models_dir / "torch_cache"
    hf_cache_dir = models_dir / "hf_cache"
    hf_hub_cache_dir = hf_cache_dir / "huggingface" / "hub"
    default_hub_root = Path.home() / ".cache"

    # Presence check is now anchored on the *actual* repo, not on a loose
    # file extension that any other model in the cache would satisfy.
    already_in_redirect = _demucs_repo_dir(hf_cache_dir) is not None
    already_in_default = _demucs_repo_dir(default_hub_root) is not None

    if already_in_redirect:
        reporter.log(f"    [OK]     already cached in redirect ({hf_cache_dir}) - skipping.")
        reporter.status("demucs model", "Already downloaded")
        return True

    if already_in_default:
        if not download:
            reporter.log("    [OK]     found HTDemucs in the default user cache.")
            reporter.log("           Start Setup will move it into the Pog_Engine cache.")
            reporter.status("demucs model", "Already downloaded")
            return True
        reporter.log("    Found HTDemucs in the default user cache (left there by a previous")
        reporter.log("    install whose HF redirect didn't take). Moving it into the redirect...")
        if _migrate_default_hf_htdemucs(hf_cache_dir, reporter):
            reporter.status("demucs model", "Already downloaded")
            return True
        # Migration failed (e.g. cache locked) - leave it; the pipeline still
        # works from the default location at runtime. Fall through to attempt
        # a fresh download into the redirect anyway, since the redirect being
        # empty means a future clean run is still wrong.

    if not download:
        reporter.log("    [MISSING] HTDemucs model is not cached.")
        reporter.log("              Click Start Setup to download it.")
        reporter.status("demucs model", "Missing")
        return False

    reporter.status("demucs model", "Downloading...")
    torch_cache_dir.mkdir(parents=True, exist_ok=True)
    hf_hub_cache_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(prefix="pog_demucs_predownload_"))
    try:
        silent_wav = tmp_dir / "silence.wav"
        with wave.open(str(silent_wav), "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(8000)
            wf.writeframes(b"\x00\x00" * 8000)  # 1 second of silence, just enough to make demucs load the model

        env = os.environ.copy()
        env["TORCH_HOME"] = str(torch_cache_dir)
        env["TORCH_HUB_CACHE"] = str(torch_cache_dir / "hub")  # torch >=2.4 honors this for the checkpoints dir
        env["HF_HOME"] = str(hf_cache_dir)
        env["HF_HUB_CACHE"] = str(hf_hub_cache_dir)  # huggingface_hub honors this over HF_HOME
        cmd = [
            sys.executable, "-m", "demucs",
            "-n", "htdemucs", "--two-stems", "vocals",
            "--device", "cpu",
            "-o", str(tmp_dir / "out"),
            str(silent_wav),
        ]
        reporter.log(f"    $ {' '.join(cmd)}")
        reporter.log(f"    (TORCH_HUB_CACHE={env['TORCH_HUB_CACHE']}  HF_HUB_CACHE={env['HF_HUB_CACHE']})")
        process = subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            reporter.log("    " + line.rstrip("\n"))
        return_code = process.wait()

        if return_code == 0 and _demucs_repo_dir(hf_cache_dir) is not None:
            reporter.log(f"    [OK]     separation model downloaded and cached in {hf_cache_dir}")
            reporter.status("demucs model", "Downloaded")
            return True
        if return_code == 0:
            # Demucs exited clean but did not land in the redirect. Surface
            # that mismatch instead of claiming the cache is ready.
            if _demucs_repo_dir(default_hub_root) is not None:
                reporter.log(f"    [WARN] demucs exited OK but HTDemucs is NOT in the redirect")
                reporter.log(f"           ({hf_cache_dir}); a newer huggingface_hub ignored HF_HUB_CACHE.")
                reporter.log("           Found it in the default cache instead - the pipeline still")
                reporter.log("           works at runtime, but the redirect stayed empty.")
            else:
                reporter.log("    [WARN] demucs exited OK but no HTDemucs cache was created anywhere")
                reporter.log("           we can find. The pipeline will re-download on first use.")
        else:
            reporter.log(f"    [WARN] model pre-download exited with code {return_code}. It will be")
            reporter.log("           retried automatically the first time a single-track VOD actually")
            reporter.log("           needs it (needs internet then).")
        reporter.status("demucs model", "Failed")
        return False
    except Exception as exc:
        reporter.log(f"    [WARN] model pre-download failed: {exc}")
        reporter.log("           It will be retried automatically the first time a single-track VOD")
        reporter.log("           actually needs it (needs internet then).")
        reporter.status("demucs model", "Failed")
        return False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

def ensure_simple_packages(reporter: Reporter) -> None:
    for module_name, pip_name in {**SIMPLE_PACKAGES, **OPTIONAL_PACKAGES}.items():
        reporter.status(pip_name, "Checking...")
        if is_importable(module_name):
            reporter.log(f"  [OK]     {pip_name} already installed - skipping.")
            reporter.status(pip_name, "Already installed")
        else:
            reporter.log(f"  installing {pip_name} ...")
            reporter.status(pip_name, "Installing...")
            if pip_install(reporter, pip_name):
                reporter.status(pip_name, "Done")
            else:
                reporter.log(f"    [WARN] {pip_name} failed to install - check the log above.")
                reporter.status(pip_name, "Failed")


def ensure_whisper_packages(reporter: Reporter) -> None:
    """Whisper large-v3 runtime deps (from the openai/whisper-large-v3 model
    card: https://huggingface.co/openai/whisper-large-v3):
    `pip install --upgrade pip` then
    `pip install --upgrade transformers datasets[audio] accelerate`.
    The ggml large bin needs nothing new, but a user on the HF transformers
    path does, so Start Setup keeps these importable. Skip-if-present:
    pip --upgrade only runs when the module won't import."""
    reporter.section("Whisper packages (transformers path)")
    pip_ok = pip_install(reporter, "pip", upgrade=True)
    if not pip_ok:
        reporter.log("    [WARN] pip self-upgrade failed - continuing with the current pip.")
    for module_name, pip_name in (("transformers", "transformers"), ("datasets", "datasets[audio]"), ("accelerate", "accelerate")):
        reporter.status(pip_name, "Checking...")
        if is_importable(module_name):
            reporter.log(f"  [OK]     {pip_name} already installed - skipping.")
            reporter.status(pip_name, "Already installed")
        else:
            reporter.log(f"  installing {pip_name} ...")
            reporter.status(pip_name, "Installing...")
            if pip_install(reporter, pip_name, upgrade=True):
                reporter.status(pip_name, "Done")
            else:
                reporter.log(f"    [WARN] {pip_name} failed to install - check the log above.")
                reporter.status(pip_name, "Failed")


def install_dependencies(reporter: Reporter, models_dir: Path) -> None:
    reporter.section("Installing Python packages (skipping anything already present)")
    ensure_torch(reporter)
    ensure_demucs(reporter)
    predownload_demucs_model(models_dir, reporter)
    ensure_simple_packages(reporter)
    ensure_whisper_packages(reporter)


# ============================================================================
# 4. Ollama + model check (verify only - installing Ollama itself is on you)
# ============================================================================

def check_ollama(pog_dir: Path, reporter: Reporter) -> bool:
    # Backend-aware: when LLM_BACKEND is llamacpp this checks llama-server +
    # the GGUF file and /health; when it is api it only looks for a saved key;
    # otherwise the original Ollama checks.
    backend = "ollama"
    model_name = judge_model_name = None
    cfg = None
    judge_api = False
    try:
        sys.path.insert(0, str(pog_dir))
        import pipeline_config as cfg  # noqa: F401  (local import, path set above)
        backend = str(getattr(cfg, "LLM_BACKEND", "ollama") or "ollama").strip().lower()
        model_name = getattr(cfg, "MODEL", None)
        judge_model_name = getattr(cfg, "JUDGE_MODEL", None)
        judge_api = bool(cfg.judge_uses_api())
        if judge_api:
            judge_model_name = None  # hosted judge provider, not an Ollama model
    except Exception as exc:
        reporter.log(f"  [WARN] couldn't read pipeline_config.py for model names: {exc}")
        cfg = None

    if backend == "api":
        # No network probe and nothing local to verify. A missing key is not a
        # failure: the run window checks it again before Step 5.
        reporter.section("Checking hosted API settings")
        reporter.log("  [OK]     hosted API selected (LLM_BACKEND=api) - Ollama checks skipped")
        reporter.status("Ollama server", "Skipped")
        base_url = str(getattr(cfg, "API_BASE_URL", "") or "")
        try:
            import llm_api
            has_key = bool(llm_api.load_key(base_url))
        except Exception as exc:
            reporter.log(f"  [WARN]   couldn't check for an API key: {exc}")
            reporter.status("ollama", "API, key unknown")
            return True
        if has_key:
            reporter.log("  [OK]     API key found")
            reporter.status("ollama", "API, key found")
        else:
            reporter.log("  [INFO]   no API key saved yet. Add one before running Step 5:")
            reporter.log("           open ConfigurePogEngine.bat, set the backend to api, check the")
            reporter.log("           address and model, paste your key and click Save key.")
            reporter.log("           Or set the POG_API_KEY environment variable.")
            reporter.status("ollama", "API, no key yet")
        if judge_api:
            try:
                judge_url = llm_api.validate_base_url(str(getattr(cfg, "JUDGE_API_BASE_URL", "") or ""), "JUDGE_API_BASE_URL")
                judge_key = bool(llm_api.load_key(judge_url, getattr(llm_api, "JUDGE_KEY_ENV", "POG_JUDGE_API_KEY")))
            except Exception:
                judge_key = False
            if judge_key:
                reporter.log("  [OK]     judge API key found")
            else:
                reporter.log("  [INFO]   no judge API key saved yet; open ConfigurePogEngine.bat, choose the")
                reporter.log("           api judge provider, paste its key and click Save key (or set POG_JUDGE_API_KEY).")
        return True

    if backend == "llamacpp":
        reporter.section("Checking llama.cpp llama-server + GGUFs (managed hot-swap)")
        all_ok = True
        llama_url = getattr(cfg, "LLAMA_SERVER_URL", "http://localhost:8080") if cfg is not None else "http://localhost:8080"
        # Resolve per-role paths with same fallback logic as pipeline_config
        disc_raw = str(getattr(cfg, "LLAMA_DISCOVERY_MODEL_PATH", "") or "").strip() if cfg is not None else ""
        judge_raw = str(getattr(cfg, "LLAMA_JUDGE_MODEL_PATH", "") or "").strip() if cfg is not None else ""
        fallback_raw = str(getattr(cfg, "LLAMA_MODEL_PATH", "") or "").strip() if cfg is not None else ""
        if not disc_raw:
            disc_raw = fallback_raw
        if not judge_raw:
            judge_raw = disc_raw or fallback_raw
        llama_server_url_display = str(llama_url).strip()

        reporter.status("llama-server", "Checking...")
        llama_found = shutil.which("llama-server") is not None or shutil.which("llama-server.exe") is not None
        reporter.log(f"  {mark(llama_found)} llama-server command available on PATH")
        reporter.status("llama-server", "OK" if llama_found else "Missing")
        if not llama_found:
            reporter.log("      -> install it yourself from https://github.com/ggml-org/llama.cpp/releases,")
            reporter.log("         ensure llama-server is on PATH, then re-run this installer.")
            all_ok = False
        else:
            reporter.add_row("llama-server", "llama-server", "llama-server on PATH")

        # Check each unique GGUF
        seen: set[str] = set()
        gguf_roles = [("Discovery GGUF", disc_raw)]
        if not judge_api:
            gguf_roles.append(("Judge GGUF", judge_raw))
        for label, gguf_path in gguf_roles:
            if not gguf_path:
                reporter.log(f"  [WARN]   {label} is empty - set LLAMA_{'DISCOVERY' if 'Discovery' in label else 'JUDGE'}_MODEL_PATH (or LLAMA_MODEL_PATH) in the configurator.")
                reporter.status(label, "Not set")
                continue
            if gguf_path in seen:
                reporter.log(f"  [OK]     {label} same as discovery: {gguf_path} (single-GGUF mode)")
                continue
            seen.add(gguf_path)
            reporter.add_row("llama-server", gguf_path, f"{label}: {gguf_path}")
            reporter.status(label, "Checking...")
            gguf_exists = Path(gguf_path).exists()
            reporter.log(f"  {mark(gguf_exists)} {label} exists: {gguf_path}")
            reporter.status(label, "OK" if gguf_exists else "Missing")
            if not gguf_exists:
                reporter.log(f"      -> place the GGUF at that path or update the path, then re-run.")
                all_ok = False
        reporter.status("llama-server", "Checking...")
        host_root = llama_server_url_display.rstrip("/")
        # llama-server health endpoint is /health, not /api/version
        health_url = host_root.rstrip("/") + "/health"
        try:
            urllib.request.urlopen(health_url, timeout=3)
            reporter.log(f"  [OK]     llama-server responding at {health_url}")
            reporter.status("llama-server", "OK")
        except Exception:
            try:
                urllib.request.urlopen(host_root, timeout=3)
                reporter.log(f"  [OK]     llama-server responding at {host_root} (no /health, but host is up)")
                reporter.status("llama-server", "OK")
            except Exception:
                reporter.log(f"  [INFO]   llama-server isn't responding at {health_url} right now.")
                reporter.log("           That's fine if it's just not running yet - double-click")
                reporter.log("           Start_LlamaServer.bat (in the VOD folder) to launch it,")
                reporter.log("           then re-run this installer or just run the pipeline;")
                reporter.log("           Step 5 will refuse until the server answers /health.")
                reporter.status("llama-server", "Not running")
                all_ok = False
        return all_ok

    # --- Ollama path (default) ---
    reporter.section("Checking Ollama + models")
    all_ok = True

    ollama_url = getattr(cfg, "OLLAMA_URL", "http://localhost:11434/api/generate") if cfg is not None else "http://localhost:11434/api/generate"

    reporter.status("ollama", "Checking...")
    ollama_found = shutil.which("ollama") is not None
    reporter.log(f"  {mark(ollama_found)} ollama command available on PATH")
    reporter.status("ollama", "OK" if ollama_found else "Missing")
    if not ollama_found:
        reporter.log("      -> install it yourself from https://ollama.com/download, pull the")
        reporter.log("         models pipeline_config.py expects, then re-run this installer.")
        all_ok = False
    else:
        try:
            listing = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=15)
            # Parse `ollama list` first-column names (skip the NAME header) and
            # compare case-insensitively: Ollama tags differ only by case
            # (qwen3.5:9b-q4_k_m vs qwen3.5:9b-q4_K_M) for the same model.
            pulled: set[str] = set()
            for line in (listing.stdout or "").splitlines()[1:]:
                token = line.strip().split()[0] if line.strip() else ""
                if token:
                    pulled.add(token.lower())
            # dedupe: both roles default to the same model, so check it once
            unique_names = list(dict.fromkeys(n for n in (model_name, judge_model_name) if n))
            for name in unique_names:
                reporter.add_row("ollama", name, f"model: {name}")
                wanted = str(name).strip().lower()
                got = wanted in pulled
                # Ollama defaults a missing tag to :latest (`pull qwen3:8b`
                # lists as qwen3:8b:latest); match both directions.
                if not got and not wanted.endswith(":latest"):
                    got = wanted + ":latest" in pulled
                if not got and wanted.endswith(":latest"):
                    got = wanted[: -len(":latest")] in pulled
                reporter.log(f"  {mark(got)} model pulled: {name}")
                reporter.status(name, "OK" if got else "Missing")
                if not got:
                    reporter.log(f"      -> run: ollama pull {name}")
                    all_ok = False
        except Exception as exc:
            reporter.log(f"  [WARN] couldn't run `ollama list`: {exc}")
            all_ok = False

    reporter.status("Ollama server", "Checking...")
    host_root = ollama_url.split("/api/")[0] if ollama_url else "http://localhost:11434"
    try:
        urllib.request.urlopen(host_root, timeout=3)
        reporter.log(f"  [OK]     Ollama server responding at {host_root}")
        reporter.status("Ollama server", "OK")
    except Exception:
        reporter.log(f"  [INFO]   Ollama server isn't responding at {host_root} right now.")
        reporter.log("           That's fine if it's just not running yet - the Ollama app or")
        reporter.log("           `ollama serve` starts it.")
        reporter.status("Ollama server", "Not running")
        all_ok = False

    return all_ok


def check_config_paths(pog_dir: Path, models_dir: Path, whisper_cli: Path | None,
                        reporter: Reporter) -> bool:
    """Check if all machine-specific paths in scripts are correctly patched."""
    reporter.section("Checking configuration (machine-specific paths)")
    all_ok = True
    
    organize_py = pog_dir / "OrganizeVODAndFixSRT_Emotion.py"
    analyze_py = pog_dir / "analyze_highlights_emotion.py"
    isolate_vocals_py = pog_dir / "isolate_vocals.py"
    
    # Resolve expected paths to absolute
    if whisper_cli is not None:
        expected_whisper_cli = str(whisper_cli.resolve())
    else:
        # Matches where download_whisper_cpp_build() actually extracts the
        # exe (models\Release\whisper-cli.exe, see download_whisper_cpp_build
        # and check_models). The old guess pointed at a side folder named
        # "whisper cublas 12.4.0\Release\" - the installer never writes there,
        # so the constant could never match even after a successful download.
        expected_whisper_cli = str((models_dir / "Release" / "whisper-cli.exe").resolve())
    expected_whisper_model = str((models_dir / "ggml-large-v3.bin").resolve())
    expected_gallery_dir = str((pog_dir / "gallery" / "best of").resolve())
    expected_emotion_model_dir = str(models_dir.resolve())
    expected_emotion_model_file = str((models_dir / "speech-emotion-recognition-with-openai-whisper-large-v3.safetensors").resolve())
    expected_torch_cache = str((models_dir / "torch_cache").resolve())
    expected_hf_cache = str((models_dir / "hf_cache").resolve())

    def check_var(content: str, var_name: str, expected: str) -> bool:
        # Check for both raw string and regular string formats
        patterns = [
            f'{var_name} = r"{expected}"',
            f'{var_name} = "{expected}"',
            f'{var_name} = Path(r"{expected}")',
        ]
        return any(p in content for p in patterns)

    if organize_py.is_file():
        content = organize_py.read_text(encoding="utf-8")

        for var_name, expected in [
            ("WHISPER_CLI", expected_whisper_cli),
            ("WHISPER_MODEL", expected_whisper_model),
            ("GALLERY_DIR", expected_gallery_dir),
        ]:
            if check_var(content, var_name, expected):
                reporter.log(f"  [OK]     {organize_py.name}: {var_name} already correct")
                reporter.status(var_name, "OK")
            else:
                reporter.log(f"  [WARN] {organize_py.name}: {var_name} needs patching")
                reporter.status(var_name, "Warn")
                all_ok = False

    if analyze_py.is_file():
        content = analyze_py.read_text(encoding="utf-8")

        for var_name, expected in [
            ("EMOTION_LOCAL_MODEL_DIR", expected_emotion_model_dir),
            ("EMOTION_LOCAL_MODEL_FILE", expected_emotion_model_file),
        ]:
            if check_var(content, var_name, expected):
                reporter.log(f"  [OK]     {analyze_py.name}: {var_name} already correct")
                reporter.status(var_name, "OK")
            else:
                reporter.log(f"  [WARN] {analyze_py.name}: {var_name} needs patching")
                reporter.status(var_name, "Warn")
                all_ok = False
    
    if isolate_vocals_py.is_file():
        content = isolate_vocals_py.read_text(encoding="utf-8")

        for var_name, expected in [
            ("TORCH_CACHE_DIR", expected_torch_cache),
            ("HF_CACHE_DIR", expected_hf_cache),
        ]:
            if check_var(content, var_name, expected):
                reporter.log(f"  [OK]     {isolate_vocals_py.name}: {var_name} already correct")
                reporter.status(var_name, "OK")
            else:
                reporter.log(f"  [WARN] {isolate_vocals_py.name}: {var_name} needs patching")
                reporter.status(var_name, "Warn")
                all_ok = False

    return all_ok


def _verify_python_packages(models_dir: Path, reporter: Reporter,
                            installed_label: str = "installed",
                            download_models: bool = False) -> bool:
    """Re-import every required package and report its real status.

    The launch-time inventory passes ``download_models=False`` so checking
    does not change the machine. Start Setup enables it after the user clicks
    the button.
    """
    all_ok = True

    reporter.log("  torch (PyTorch - needed for the speech-emotion model)")
    reporter.status("torch", "Checking...")
    if is_importable("torch"):
        import torch
        cuda_available = torch.cuda.is_available()
        reporter.log(f"    [OK]     {installed_label}: torch {torch.__version__} (CUDA available: {cuda_available})")
        reporter.status("torch", "Already installed" if installed_label.startswith("already") else "OK")
    else:
        reporter.log("    [MISSING] torch not installed")
        reporter.status("torch", "Missing")
        all_ok = False

    reporter.log("  demucs (vocal isolation, for single-track/Twitch-style VODs)")
    reporter.status("demucs", "Checking...")
    if is_importable("demucs"):
        reporter.log(f"    [OK]     demucs {installed_label}")
        reporter.status("demucs", "Already installed" if installed_label.startswith("already") else "OK")
    else:
        reporter.log("    [MISSING] demucs not installed")
        reporter.status("demucs", "Missing")
        all_ok = False

    demucs_model_ok = predownload_demucs_model(
        models_dir, reporter, download=download_models
    )

    for module_name, pip_name in SIMPLE_PACKAGES.items():
        reporter.status(pip_name, "Checking...")
        if is_importable(module_name):
            reporter.log(f"  [OK]     {pip_name} {installed_label}")
            reporter.status(pip_name, "Already installed" if installed_label.startswith("already") else "OK")
        else:
            reporter.log(f"  [MISSING] {pip_name} not installed")
            reporter.status(pip_name, "Missing")
            all_ok = False

    for module_name, pip_name in (("datasets", "datasets[audio]"), ("accelerate", "accelerate")):
        reporter.status(pip_name, "Checking...")
        if is_importable(module_name):
            reporter.log(f"  [OK]     {pip_name} {installed_label} (whisper large-v3 dep)")
            reporter.status(pip_name, "Already installed" if installed_label.startswith("already") else "OK")
        else:
            reporter.log(f"  [MISSING] {pip_name} not installed (whisper large-v3 dep)")
            reporter.status(pip_name, "Missing")
            all_ok = False

    for module_name, pip_name in OPTIONAL_PACKAGES.items():
        if is_importable(module_name):
            reporter.log(f"  [OK]     {pip_name} {installed_label}")
            reporter.status(pip_name, "Already installed" if installed_label.startswith("already") else "OK")
        else:
            reporter.log(f"  [INFO]   {pip_name} not installed - Run All will use its classic window")
            reporter.status(pip_name, "Optional")
    return all_ok


def check_python_packages(models_dir: Path, reporter: Reporter, install: bool) -> bool:
    """Install packages when requested, then verify what's importable."""
    if install:
        install_dependencies(reporter, models_dir)
        reporter.section("Verifying Python packages")
        return _verify_python_packages(
            models_dir, reporter, installed_label="installed", download_models=True
        )

    reporter.section("Checking Python packages")
    return _verify_python_packages(
        models_dir, reporter, installed_label="already installed", download_models=False
    )

# ============================================================================
# Drag-and-drop shortcut
# ============================================================================

def create_drag_shortcut(pog_dir: Path, reporter: Reporter) -> None:
    """Create a Windows shortcut to OrganizeVODAndFixSRT_Emotion.bat named
    "Drag MP4 on me.lnk" inside the Pog folder.

    The shortcut is the user-facing entry point: copy it into a VOD folder
    and drop any .mkv/mp4 onto it. Windows passes the dropped file as %1 to
    the target .bat, which runs the full pipeline against that VOD. The .bat
    uses %~dp0 (its own dir) to locate the .py alongside it, so the shortcut
    works from anywhere - %~dp0 still resolves to the real Pog folder, not
    the folder the .lnk was copied into.

    Builds the .lnk via PowerShell New-Object -ComObject WScript.Shell, which
    ships with every Windows install and avoids adding a pywin32 dependency.
    Idempotent: re-running Start Setup overwrites the .lnk in place, so moving
    the Pog folder and re-running Setup rewrites TargetPath to the new home.
    """
    reporter.section("Creating drag-and-drop shortcut")
    bat = pog_dir / "OrganizeVODAndFixSRT_Emotion.bat"
    if not bat.is_file():
        reporter.log(f"  [WARN] OrganizeVODAndFixSRT_Emotion.bat not found in {pog_dir} - skipping shortcut")
        reporter.status("Drag MP4 on me", "Warn")
        return

    lnk = pog_dir / "Drag MP4 on me.lnk"
    # TargetPath/WorkingDirectory/Shortcut full path are absolute Windows paths
    # inlined straight into the PowerShell string. WScript.Shell.CreateShortcut
    # takes a single string (the .lnk path); we pass it literally to avoid
    # PowerShell's space-sensitive parsing of Join-Path inside a method call.
    ps = (
        f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut('{lnk}') ;"
        f"$s.TargetPath = '{bat}' ;"
        f"$s.WorkingDirectory = '{pog_dir}' ;"
        f"$s.Description = 'Drag an .mp4/.mkv onto me to run Pog_Engine' ;"
        f"$s.IconLocation = '{bat},0' ;"
        "$s.Save()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
        capture_output=True, text=True,
    )
    if proc.returncode == 0 and lnk.is_file():
        reporter.log(f"  [OK]     created {lnk.name} in the Pog folder")
        reporter.log("           Copy it into your VOD folder and drag any video onto it.")
        reporter.status("Drag MP4 on me", "OK")
    else:
        reporter.log(f"  [WARN] shortcut creation failed (exit {proc.returncode})")
        if proc.stderr.strip():
            reporter.log(f"           powershell: {proc.stderr.strip()}")
        reporter.log("           You can still run the pipeline by dragging a video onto")
        reporter.log(f"           {bat.name} directly.")
        reporter.status("Drag MP4 on me", "Warn")


def run_all_checks(pog_dir: Path, reporter: Reporter, install: bool = True) -> bool:
    reporter.log(f"Pog_Engine folder: {pog_dir}")
    reporter.log(f"Python: {sys.version.split()[0]} ({sys.executable})")
    if sys.version_info < (3, 12):
        reporter.log("[WARN] This pipeline targets Python 3.12+ (this is "
                     f"{sys.version.split()[0]}). Older interpreters still work except ROCm torch.")
        reporter.log("       Consider installing Python 3.12 and re-running this installer.")

    missing_scripts = check_scripts(pog_dir, reporter)
    models_dir, missing_models, whisper_cli = check_models(pog_dir, reporter)

    if install:
        download_all_models(models_dir, reporter)
        # Re-check models after downloads so summary is accurate
        _, missing_models, whisper_cli = check_models(pog_dir, reporter)
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            download_ffmpeg(pog_dir, reporter)

    ffmpeg_ok = check_ffmpeg(reporter)

    # Repoint the machine-specific path constants in the three pipeline scripts
    # to THIS machine's pog_dir / models_dir. check_config_paths below then
    # verifies the patched result. Previously patch_paths() was defined but
    # never called - so Start Setup downloaded models and installed packages
    # but left WHISPER_CLI / WHISPER_MODEL / GALLERY_DIR / etc. pointing at
    # wherever the repo was copied from, and the config check warned forever.
    # Skipped in check-only mode so a read-only Re-check never rewrites source.
    if install:
        patch_paths(pog_dir, models_dir, whisper_cli, reporter)

    config_ok = check_config_paths(pog_dir, models_dir, whisper_cli, reporter)

    packages_ok = check_python_packages(models_dir, reporter, install)

    ollama_ok = check_ollama(pog_dir, reporter)

    reporter.section("Summary")
    all_good = (not missing_scripts and not missing_models and
                whisper_cli is not None and ffmpeg_ok and
                config_ok and packages_ok and ollama_ok)
    if all_good:
        reporter.log("  Everything needed is in place. You're ready to run the pipeline.")
        if install:
            # Drop a drag-and-drop shortcut in the Pog folder so the user never
            # has to touch code again: copy "Drag MP4 on me.lnk" into a VOD
            # folder and drop any .mp4 on it. The shortcut targets the real
            # OrganizeVODAndFixSRT_Emotion.bat, so %~dp0 inside it still resolves
            # to this Pog folder and %~1 receives the dropped file. Only created
            # on a fully-green install, never during check-only or a failed run.
            create_drag_shortcut(pog_dir, reporter)
    else:
        reporter.log("  Still needed before the pipeline will run end-to-end:")
        for name in missing_scripts:
            reporter.log(f"    - {name} (copy it into {pog_dir})")
        for name in missing_models:
            reporter.log(f"    - models\\{name}")
        if whisper_cli is None:
            reporter.log("    - whisper.cpp CUDA/cublas build (whisper-cli.exe in models\\Release\\)")
        if not ffmpeg_ok:
            reporter.log("    - ffmpeg/ffprobe on PATH")
        if not config_ok:
            reporter.log("    - configuration paths need patching (run Start Setup)")
        if not packages_ok:
            reporter.log("    - Python packages missing (run Start Setup)")
        if not ollama_ok:
            reporter.log("    - Ollama models/server not ready (run Start Setup)")
    reporter.log("")
    reporter.log("  Re-run this installer any time after adding files - it only")
    reporter.log("  installs/fixes what's still missing.")
    return all_good


# ============================================================================
# --cli mode
# ============================================================================

def run_cli(pog_dir_str: str) -> int:
    pog_dir = Path(pog_dir_str).expanduser().resolve()
    if not pog_dir.is_dir():
        print(f"ERROR: '{pog_dir}' is not a folder that exists.")
        return 1
    run_all_checks(pog_dir, Reporter())
    return 0


# ============================================================================
# GUI mode (default)
# ============================================================================

def run_gui(default_dir_str: str) -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Pog_Engine Installer")
    root.geometry("880x760")
    root.configure(bg="#121212")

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

    STATUS_COLORS = {
        "Waiting": "#777777",
        "Checking...": "#f2f2f2",
        "Installing...": "#ff8c00",
        "OK": "#4caf50",
        "Done": "#4caf50",
        "Done (CPU only)": "#8bc34a",
        "Already installed": "#4caf50",
        "Already downloaded": "#4caf50",
        "Skipped": "#777777",
        "Missing": "#e05252",
        "Failed": "#e05252",
        "Warn": "#e0a852",
        "Not running": "#e0a852",
        "API, key found": "#4caf50",
        "API, no key yet": "#e0a852",
        "API, key unknown": "#e0a852",
    }

    # ---- top: folder picker -------------------------------------------------
    top_frame = ttk.Frame(root, padding=(12, 12, 12, 6))
    top_frame.pack(fill="x")
    ttk.Label(top_frame, text="Pog_Engine Installer", font=("Segoe UI", 15, "bold")).pack(anchor="w")
    ttk.Label(top_frame, text="Checks your folder, points the scripts at it, and installs "
                              "the Python packages the pipeline needs.").pack(anchor="w", pady=(2, 8))

    path_row = ttk.Frame(top_frame)
    path_row.pack(fill="x")
    path_row.columnconfigure(0, weight=1)
    folder_var = tk.StringVar(value=default_dir_str)
    folder_entry = ttk.Entry(path_row, textvariable=folder_var)
    folder_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))

    def browse_folder() -> None:
        chosen = filedialog.askdirectory(initialdir=folder_var.get() or ".", title="Select your Pog_Engine folder")
        if chosen:
            folder_var.set(chosen)

    browse_button = ttk.Button(path_row, text="Browse...", command=browse_folder)
    browse_button.grid(row=0, column=1)
    start_button = ttk.Button(path_row, text="Start Setup")
    start_button.grid(row=0, column=2, padx=(6, 0))

    status_var = tk.StringVar(value="Ready to start.")
    ttk.Label(top_frame, textvariable=status_var).pack(anchor="w", pady=(8, 0))

    # ---- middle: scrollable checklist --------------------------------------
    middle_container = ttk.Frame(root, padding=(12, 6))
    middle_container.pack(fill="both", expand=True)
    canvas = tk.Canvas(middle_container, bg="#121212", highlightthickness=0)
    scrollbar = ttk.Scrollbar(middle_container, orient="vertical", command=canvas.yview)
    checklist_frame = ttk.Frame(canvas)
    checklist_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
    canvas.create_window((0, 0), window=checklist_frame, anchor="nw")
    canvas.configure(yscrollcommand=scrollbar.set)
    canvas.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")

    def on_mousewheel(event) -> None:
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
    canvas.bind_all("<MouseWheel>", on_mousewheel)

    row_widgets: dict[str, tk.StringVar] = {}
    section_frames: dict[str, ttk.LabelFrame] = {}
    section_next_row: dict[str, int] = {}

    def make_section(key: str, title: str) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(checklist_frame, text=title, padding=(10, 6))
        frame.pack(fill="x", pady=(0, 8))
        frame.columnconfigure(0, weight=1)
        section_frames[key] = frame
        section_next_row[key] = 0
        return frame

    def add_row_widget(section_key: str, item_key: str, label_text: str) -> None:
        frame = section_frames[section_key]
        row = section_next_row[section_key]
        section_next_row[section_key] = row + 1
        ttk.Label(frame, text=label_text).grid(row=row, column=0, sticky="w", pady=2)
        status_string = tk.StringVar(value="Waiting")
        status_label = ttk.Label(frame, textvariable=status_string, width=18, anchor="e",
                                  foreground=STATUS_COLORS["Waiting"])
        status_label.grid(row=row, column=1, sticky="e", pady=2)
        row_widgets[item_key] = status_string
        row_widgets[item_key + "__label"] = status_label  # type: ignore[assignment]

    scripts_frame = make_section("scripts", "Pog_Engine Scripts")
    for name in REQUIRED_SCRIPTS:
        add_row_widget("scripts", name, name)
    add_row_widget("scripts", "pog_engine_setup.py", "pog_engine_setup.py (this script)")

    models_frame = make_section("models", "Model Files (in models\\)")
    for name in REQUIRED_MODEL_FILES:
        add_row_widget("models", name, name)
    add_row_widget("models", "whisper-cli.exe", "whisper-cli.exe (in models\\Release\\)")
    add_row_widget("models", "Installed Whisper model", "Installed Whisper model (large/none)")

    ffmpeg_frame = make_section("ffmpeg", "ffmpeg / ffprobe")
    add_row_widget("ffmpeg", "ffmpeg", "ffmpeg on PATH")
    add_row_widget("ffmpeg", "ffprobe", "ffprobe on PATH (VOD track-count detection)")

    config_frame = make_section("config", "Configuration (machine-specific paths)")
    for var_name in ["WHISPER_CLI", "WHISPER_MODEL", "GALLERY_DIR",
                     "EMOTION_LOCAL_MODEL_DIR", "EMOTION_LOCAL_MODEL_FILE",
                     "TORCH_CACHE_DIR", "HF_CACHE_DIR"]:
        add_row_widget("config", var_name, var_name)

    packages_frame = make_section("packages", "Python Packages")
    add_row_widget("packages", "torch", "torch (PyTorch, GPU if available)")
    add_row_widget("packages", "demucs", "demucs (vocal isolation, single-track VODs)")
    add_row_widget("packages", "demucs model", "demucs separation model (~80MB)")
    for pip_name in (*SIMPLE_PACKAGES.values(), *OPTIONAL_PACKAGES.values()):
        add_row_widget("packages", pip_name, pip_name)
    add_row_widget("packages", "datasets[audio]", "datasets[audio] (whisper large-v3 dep)")
    add_row_widget("packages", "accelerate", "accelerate (whisper large-v3 dep)")

    ollama_frame = make_section("ollama", "Ollama")
    add_row_widget("ollama", "ollama", "ollama command on PATH")
    add_row_widget("ollama", "Ollama server", "Ollama server reachable")

    # ---- bottom: log box -----------------------------------------------------
    bottom_frame = ttk.Frame(root, padding=(12, 6, 12, 12))
    bottom_frame.pack(fill="both", expand=False)
    ttk.Label(bottom_frame, text="Log").pack(anchor="w")
    log_box = tk.Text(bottom_frame, height=10, wrap="word", state="disabled",
                       bg="#0f0f0f", fg="#f2f2f2", insertbackground="#f2f2f2")
    log_box.pack(fill="both", expand=True)

    def append_log(text: str) -> None:
        log_box.configure(state="normal")
        log_box.insert("end", text + "\n")
        log_box.see("end")
        log_box.configure(state="disabled")

    def set_row_status(key: str, value: str) -> None:
        if key not in row_widgets:
            return
        row_widgets[key].set(value)
        label_widget = row_widgets.get(key + "__label")
        if label_widget is not None:
            label_widget.configure(foreground=STATUS_COLORS.get(value, "#f2f2f2"))  # type: ignore[union-attr]

    # ---- worker thread + queue -------------------------------------------------
    event_queue: queue.Queue[tuple[str, object]] = queue.Queue()

    class GuiReporter(Reporter):
        def log(self, msg: str = "") -> None:
            event_queue.put(("log", msg))

        def status(self, key: str, value: str) -> None:
            event_queue.put(("status", (key, value)))

        def add_row(self, section: str, key: str, label: str) -> None:
            event_queue.put(("add_row", (section, key, label)))

        def section(self, title: str) -> None:
            event_queue.put(("log", ""))
            event_queue.put(("log", "=" * 60))
            event_queue.put(("log", title))
            event_queue.put(("log", "=" * 60))

    def check_only_worker(pog_dir_str: str) -> None:
        try:
            pog_dir = Path(pog_dir_str).expanduser().resolve()
            if not pog_dir.is_dir():
                event_queue.put(("log", f"ERROR: '{pog_dir}' is not a folder that exists."))
                event_queue.put(("check_finished", False))
                return
            ok = run_all_checks(pog_dir, GuiReporter(), install=False)
            event_queue.put(("check_finished", ok))
        except Exception as exc:
            event_queue.put(("log", f"ERROR: unexpected failure: {exc}"))
            event_queue.put(("check_finished", False))

    def worker(pog_dir_str: str) -> None:
        try:
            pog_dir = Path(pog_dir_str).expanduser().resolve()
            if not pog_dir.is_dir():
                event_queue.put(("log", f"ERROR: '{pog_dir}' is not a folder that exists."))
                event_queue.put(("finished", False))
                return
            ok = run_all_checks(pog_dir, GuiReporter(), install=True)
            event_queue.put(("finished", ok))
        except Exception as exc:
            event_queue.put(("log", f"ERROR: unexpected failure: {exc}"))
            event_queue.put(("finished", False))

    def on_finished(all_good: bool) -> None:
        start_button.configure(state="normal", text="Re-check")
        folder_entry.configure(state="normal")
        browse_button.configure(state="normal")
        status_var.set("Finished - everything needed is in place." if all_good
                        else "Finished - see the checklist above for what's still missing.")

    def on_check_finished(all_good: bool) -> None:
        start_button.configure(state="normal", text="Start Setup")
        folder_entry.configure(state="normal")
        browse_button.configure(state="normal")
        status_var.set("Check complete. Click Start Setup to install missing components." if not all_good
                        else "Everything needed is in place. You're ready to run the pipeline.")

    def start_setup() -> None:
        pog_dir_str = folder_var.get().strip()
        if not pog_dir_str:
            messagebox.showerror("Pog_Engine Installer", "Enter or browse to your Pog_Engine folder first.")
            return
        if not Path(pog_dir_str).expanduser().is_dir():
            messagebox.showerror("Pog_Engine Installer", f"'{pog_dir_str}' is not a folder that exists.")
            return

        btn_text = start_button.cget("text")
        if btn_text == "Re-check":
            # Run check-only
            start_button.configure(state="disabled", text="Checking...")
            folder_entry.configure(state="disabled")
            browse_button.configure(state="disabled")
            status_var.set("Re-checking...")
            threading.Thread(target=check_only_worker, args=(pog_dir_str,), daemon=True).start()
        else:
            # Run full install
            start_button.configure(state="disabled", text="Running...")
            folder_entry.configure(state="disabled")
            browse_button.configure(state="disabled")
            status_var.set("Running - this can take a while the first time (PyTorch is a big download).")
            threading.Thread(target=worker, args=(pog_dir_str,), daemon=True).start()

    start_button.configure(command=start_setup)

    def drain_events() -> None:
        if not root.winfo_exists():
            return
        while True:
            try:
                kind, payload = event_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                append_log(str(payload))
            elif kind == "status":
                key, value = payload  # type: ignore[misc]
                set_row_status(key, value)
            elif kind == "add_row":
                section, key, label = payload  # type: ignore[misc]
                if key not in row_widgets:
                    add_row_widget(section, key, label)
            elif kind == "finished":
                on_finished(bool(payload))
            elif kind == "check_finished":
                on_check_finished(bool(payload))
        root.after(100, drain_events)

    # Auto-check on startup
    threading.Thread(target=check_only_worker, args=(default_dir_str,), daemon=True).start()

    root.after(100, drain_events)
    root.mainloop()
    return 0


# ============================================================================
# main
# ============================================================================

def main(argv: list[str]) -> int:
    args = argv[1:]
    cli_mode = "--cli" in args
    args = [a for a in args if a != "--cli"]
    default_dir = args[0] if args else str(Path(__file__).resolve().parent)

    if not ensure_requests():
        return 1
    if cli_mode:
        return run_cli(default_dir)

    try:
        import tkinter  # noqa: F401
    except ImportError:
        print("[INFO] tkinter isn't available on this Python install - falling back to console mode.")
        return run_cli(default_dir)

    return run_gui(default_dir)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
