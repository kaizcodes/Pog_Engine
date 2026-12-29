"""Shared tunables for the VOD highlight pipeline.

Imported by analyze_highlights_emotion.py, OrganizeVODAndFixSRT_Emotion.py, and
isolate_vocals.py. Machine-specific paths (whisper.cpp install, emotion-model
dir, gallery folder) are NOT here - they stay hardcoded in the scripts that
use them, since they're tied to this machine, not tunable per-run. Everything
below can still be overridden per-run via env var without editing this file
(same os.environ.get pattern the original script used).
"""

import os
import re
import requests
import subprocess
from pathlib import Path

# AMD GPUs only (NVIDIA ignores it). By default MIOpen times several kernels on
# first use, and on Windows a fast one can measure as 0 ms: "Error
# [EvaluateInvokers] ... Invalid elapsed time". FAST skips that race. Demucs, one
# 10-minute part on an RX 9070: first run 34 s instead of 62-80 s, later runs the
# same 32 s. Set here because it must be in place before torch loads.
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")


def _env_int(name, default):
    return int(os.environ.get(name, default))


def _env_float(name, default):
    return float(os.environ.get(name, default))


def _env_bool(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.lower() not in {"0", "false", "no"}


def _env_list(name, default):
    """Read a newline- or semicolon-separated list from the environment."""
    raw = os.environ.get(name)
    values = default if raw is None else re.split(r"[\r\n;]+", raw)
    unique: list[str] = []
    seen: set[str] = set()
    for item in values:
        item = item.strip()
        key = item.casefold()
        if item and key not in seen:
            unique.append(item)
            seen.add(key)
    return unique


# --- Release version -----------------------------------------------------------
# Single source of truth for the installed version. pog_engine_update.py reads
# this literal (via regex, never import) and compares it to the latest GitHub
# release tag. Bump on every release; release tags are "v" + this value
# (e.g. v2.0.0). Keep OUT of EDITABLE_PARAMS so the config GUI never rewrites
# it and user's tunings never collide with it.
POG_ENGINE_VERSION = "2.0.0"


# --- Per-step VOD folder layout ----------------------------------------------
# The RunAll GUI organizes each step's artifacts into its own subfolder so the
# VOD folder stays readable: the runner bat, the big run log, and the two
# DaVinci hand-off files (fixed SRT + marker EDL) stay at the root; everything
# a step generates (including its debug bats for step 5) lives in that step's
# folder. Helper shared by the organizer and the analyzer.
STEP_FOLDER_NAMES = {
    1: "step1_extract_mic_audio",
    2: "step2_transcribe_audio",
    3: "step3_fix_srt",
    4: "step4_split_srt",
    5: "step5_analyze_highlights",
}


def step_subdir(stream_folder, step: int):
    """Per-step subfolder inside a VOD folder (created on demand)."""
    return Path(stream_folder) / STEP_FOLDER_NAMES[step]


# --- Ollama models ---------------------------------------------------------
# JUDGE_MODEL is separate from MODEL: discovery just reads a transcript chunk
# and proposes candidates; verify/judge need more careful structured
# reasoning over shorter, denser prompts. Audio-scan titling (short-title
# writing, no comparative ranking) runs on MODEL, already resident.
# qwen3.5:9b-q4_K_M (~6.6 GB) serves BOTH roles by default - it fits a
# 10GB 3080 with 8192 context in either role, and the per-role tunings
# below carry the entries for every other model (including qwen3:8b).
# qwen3.6:35b-a3b / qwen3.5:35b need partial CPU offload, so their presets
# use a smaller context to leave memory for KV cache.
# NOTE 2026-10-08: an "untrusted mount point" CreateFile 500 on every load of
# a model tag means the local Ollama store is corrupt for that tag (seen
# once: a cp-created alias left a symlink-to-manifest-LIST the server kept
# re-resolving and failing to open). Reinstalling Ollama / re-pulling the tag
# clean resolves it - a healthy tag is a regular-file manifest (verified
# stable across rapid + idle-crossing loads). This is NOT an Ollama 0.40
# regression: fresh pulls write the same layout and stay stable.
MODEL = os.environ.get("HIGHLIGHT_MODEL", "qwen3.5:9b-q4_K_M")
JUDGE_MODEL = os.environ.get("HIGHLIGHT_JUDGE_MODEL", "qwen3.5:9b-q4_K_M")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
# qwen3.5 thinking is controlled via Ollama's renderer, not the old
# "/no_think" prompt tag. /api/generate ignores think:false for qwen3.5
# (ollama/ollama#14793) and newer Ollama emits its reasoning into a separate
# `thinking` field that counts against num_predict, leaving "response" empty.
# Every JUDGE_MODEL call needing thinking OFF (verify, judge) must
# therefore use OLLAMA_CHAT_URL with top-level think:false - and since the
# discovery default switched to qwen3.5:9b, the MODEL discovery calls do too.
# See the call sites in analyze_highlights_emotion.py.
OLLAMA_CHAT_URL = os.environ.get("OLLAMA_CHAT_URL", "http://localhost:11434/api/chat")
OLLAMA_RETRIES = _env_int("OLLAMA_RETRIES", 2)
OLLAMA_RETRY_BACKOFF_SECONDS = _env_float("OLLAMA_RETRY_BACKOFF_SECONDS", 5)
# Ollama must be running before the highlight analyzer starts. The analyzer
# performs a /api/version preflight and stops with instructions to close the
# RunAll GUI, launch Ollama manually, and rerun it if the server is unavailable.
# Ollama's `options.num_ctx` is sent with each API request, so keep separate
# budgets for the long transcript discovery prompt and the shorter judge-side
# prompts. Discovery needs the larger window; qwen3.6's judge preset lowers
# the judge window to reduce memory pressure.
DISCOVERY_NUM_CTX = _env_int("HIGHLIGHT_DISCOVERY_NUM_CTX", 8192)
JUDGE_NUM_CTX = _env_int("HIGHLIGHT_JUDGE_NUM_CTX", 8192)
# Discovery's generation cap. With think:false the model goes straight to CSV
# rows, but a finite cap still bounds a runaway so one stuck pass can't spin
# forever; VERIFY_NUM_PREDICT covers the same risk on the judge-side calls.
DISCOVERY_NUM_PREDICT = _env_int("HIGHLIGHT_DISCOVERY_NUM_PREDICT", 2000)

# --- LLM backend toggle ------------------------------------------------------
# "ollama" (default) talks to an Ollama daemon at OLLAMA_URL/OLLAMA_CHAT_URL.
# "llamacpp" talks to a llama.cpp `llama-server` process at LLAMA_SERVER_URL
# (OpenAI-style endpoints). The backend is a single toggle: with llamacpp the
# same ONE GGUF model serves every role (discovery, titling, verify, judge) -
# llama-server hosts exactly one model per process, so the two-tier Ollama
# model split collapses. Launch llama-server before Step 5; the analyzer only
# preflights /health and never starts or stops the server itself (same policy
# as Ollama since 2026-08-21).
# "api" is opt-in: the text prompts (with the transcript text in them) go to a
# hosted OpenAI-compatible endpoint at API_BASE_URL, using the user's own key.
LLM_BACKEND = os.environ.get("LLM_BACKEND", "ollama").strip().lower()
# The API key is deliberately NOT a setting: settings Save and the updater copy
# this file around. llm_api.py reads it from the POG_API_KEY environment
# variable or from Windows Credential Manager (one entry per API host).
API_BASE_URL = os.environ.get("HIGHLIGHT_API_BASE_URL", "https://api.openai.com/v1")
API_MODEL = os.environ.get("HIGHLIGHT_API_MODEL", "gpt-6-luna")
# Empty = same as API_MODEL.
API_JUDGE_MODEL = os.environ.get("HIGHLIGHT_API_JUDGE_MODEL", "")
API_JUDGE_MODEL = API_JUDGE_MODEL or ""  # Save writes an empty field as None
API_REASONING_EFFORT = os.environ.get("HIGHLIGHT_API_REASONING_EFFORT", "none")
# Normalised here for every reader; a blank saved field (None) means "none".
API_REASONING_EFFORT = (API_REASONING_EFFORT or "").strip().lower() or "none"
API_MAX_REQUESTS = _env_int("HIGHLIGHT_API_MAX_REQUESTS", 300)
# OpenAI's flex tier: half price, slower, not offered for every model. When it
# has no room, that request is sent again at the normal price.
API_FLEX = _env_bool("HIGHLIGHT_API_FLEX", False)

# Optional separate hosted provider for the judge role (verify + judge stages),
# independent of LLM_BACKEND. "same" (default) keeps LLM_BACKEND for both
# roles; "api" sends only the judge prompts to JUDGE_API_BASE_URL/JUDGE_API_MODEL
# with the key under POG_JUDGE_API_KEY (or the Credential Manager entry for that
# host). Discovery and audio-scan titling still use LLM_BACKEND.
JUDGE_BACKEND = os.environ.get("HIGHLIGHT_JUDGE_BACKEND", "same").strip().lower()
JUDGE_API_BASE_URL = os.environ.get("HIGHLIGHT_JUDGE_API_BASE_URL", "")
JUDGE_API_BASE_URL = (JUDGE_API_BASE_URL or "").strip()
JUDGE_API_MODEL = os.environ.get("HIGHLIGHT_JUDGE_API_MODEL", "")
JUDGE_API_MODEL = JUDGE_API_MODEL or ""
JUDGE_API_KEY_ENV = "POG_JUDGE_API_KEY"


def active_models() -> tuple[str, str]:
    """(discovery model, judge model) for the configured backends."""
    if LLM_BACKEND == "api":
        discovery = (API_MODEL or "").strip()
        judge = API_JUDGE_MODEL.strip() or discovery
    else:
        discovery, judge = MODEL, JUDGE_MODEL
    if JUDGE_BACKEND == "api" and JUDGE_SERVICE not in ("jev", "nace"):
        judge = (JUDGE_API_MODEL or "").strip()
    return discovery, judge


# Who checks and ranks the clips after discovery. "llm" = the judge model of the
# backend above. "jev" (TypeSafe) and "nace" (Nace Drex) are hosted models that
# answer yes/no questions about each clip; see judge_service.py.
JUDGE_SERVICE = os.environ.get("HIGHLIGHT_JUDGE_SERVICE", "llm").strip().lower()
# jev-latest still means 1.14, so the newest release is named here.
JEV_MODEL = os.environ.get("HIGHLIGHT_JEV_MODEL", "jev-1.16.0") or "jev-1.16.0"
NACE_MODEL = os.environ.get("HIGHLIGHT_NACE_MODEL", "drex-latest") or "drex-latest"
# "free" or "paid": sets how fast requests are sent, see judge_service.py.
NACE_PLAN = os.environ.get("HIGHLIGHT_NACE_PLAN", "free").strip().lower()


def active_judge_service() -> tuple[str, str]:
    """(service, model) when Jev or Nace judges the clips, else two empty strings."""
    model = {"jev": JEV_MODEL, "nace": NACE_MODEL}.get(JUDGE_SERVICE)
    return (JUDGE_SERVICE, model.strip()) if model else ("", "")


def judge_uses_api() -> bool:
    """True when verify/judge run on the separate JUDGE_API_* provider."""
    return JUDGE_BACKEND == "api" and not active_judge_service()[0]


LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", "http://localhost:8080")
# Two-model support for llama.cpp: discovery and judge can use different GGUFs.
# The server is managed by the pipeline - it starts with the discovery model,
# stops to free VRAM for the emotion stage, then restarts with the judge model
# for audioscan/verify/judge - matching Ollama's sequential load/unload pattern.
# LLAMA_MODEL_PATH is kept for backward compat and as a fallback when the
# per-role path is empty (single-GGUF mode).
LLAMA_MODEL_PATH = os.environ.get("LLAMA_MODEL_PATH", "")
LLAMA_DISCOVERY_MODEL_PATH = os.environ.get("LLAMA_DISCOVERY_MODEL_PATH", LLAMA_MODEL_PATH)
LLAMA_JUDGE_MODEL_PATH = os.environ.get("LLAMA_JUDGE_MODEL_PATH", LLAMA_MODEL_PATH)
# Server-launch context window. Unlike Ollama's per-request options.num_ctx,
# llama.cpp's context is fixed at launch (-c), so DISCOVERY_NUM_CTX and
# JUDGE_NUM_CTX do not apply on this backend; this value drives the generated
# Start_LlamaServer.bat(s) and the configurator's guidance text. A single value
# is used for both roles to keep the toggle simple; per-role ctx can be added
# later if VRAM tuning needs it.
LLAMA_CONTEXT_SIZE = _env_int("LLAMA_CONTEXT_SIZE", 8192)

# --- Transcription -----------------------------------------------------------
# Whisper decodes each saved chunk in its own process; chunks make Step 2
# resumable and bound per-process memory, overlap protects words at chunk
# boundaries. Both values remain environment-overridable for tuning.
# Repeat loops are prevented at the source (TRANSCRIPTION_MAX_CONTEXT below),
# not recovered after the fact: Step 2 decodes every chunk once, strips
# captions the audio cannot support (digital silence, or filler phrases over
# faint noise), and only then checks the result for loops. A loop that still
# gets through is recorded in transcription_warnings.json and collapsed by
# Step 3 using the same detector. Empty chunk SRTs over near-silent audio (a
# muted mic) are accepted as-is.
# VAD is gone: whisper.cpp's --vad concatenated detected speech, decoded it
# as one contiguous buffer, then stretched the captions back across the
# excised silence (one caption per ~11 s compressed-speech span remapped onto
# minutes of wall audio; 267/471 chunk blocks >12 s on the sparse 09-12 VOD,
# worst 346 s). Wall-clock decode is slower but timestamps stay true.
TRANSCRIPTION_CHUNK_MINUTES = _env_int("TRANSCRIPTION_CHUNK_MINUTES", 30)
TRANSCRIPTION_CHUNK_OVERLAP_SECONDS = _env_int("TRANSCRIPTION_CHUNK_OVERLAP_SECONDS", 10)
TRANSCRIPTION_LOOP_MIN_REPEATS = _env_int("TRANSCRIPTION_LOOP_MIN_REPEATS", 10)
TRANSCRIPTION_LOOP_MIN_SPAN_SECONDS = _env_int("TRANSCRIPTION_LOOP_MIN_SPAN_SECONDS", 180)
# Burst gate (OR-condition with the two above): a fast silence-hallucination
# chain ("Thank you" every ~3 s) hits 30 repeats in ~90 s without tripping the
# 180 s span gate. Real choruses repeat 3-5x, so 30 stays far above them.
TRANSCRIPTION_LOOP_BURST_REPEATS = _env_int("TRANSCRIPTION_LOOP_BURST_REPEATS", 30)
# Diversity gate (third OR-condition): this many captions inside a 180 s
# window carrying at most MAX_DISTINCT different texts. Catches loops that
# are neither a run nor a strict A/B alternation (3-cycles, "A A B") and fast
# runs under the burst gate (18 identical captions in 18 s). Real speech
# puts far more distinct text into 16 captions.
TRANSCRIPTION_LOOP_DIVERSITY_CAPTIONS = _env_int("TRANSCRIPTION_LOOP_DIVERSITY_CAPTIONS", 16)
TRANSCRIPTION_LOOP_DIVERSITY_MAX_DISTINCT = _env_int("TRANSCRIPTION_LOOP_DIVERSITY_MAX_DISTINCT", 3)
TRANSCRIPTION_GENERIC_PHRASE_RMS = _env_float("TRANSCRIPTION_GENERIC_PHRASE_RMS", 0.02)
TRANSCRIPTION_SILENCE_RMS = _env_float("TRANSCRIPTION_SILENCE_RMS", 0.002)
# Text-context carry-over between whisper.cpp 30 s decode windows (-mc).
# whisper.cpp's default (-1) feeds every previous window's text back in as a
# prompt. On streamer audio (sparse speech over noise-gated dead air) the
# decoder locks onto its own last caption and re-emits it once per window
# ("The rest of that team was so bad." x18 = 6 min, "Why are you orange?" /
# "I don't know." alternating for 13 min): the transcript hole is the loop
# itself, the real speech under it is never decoded. 0 = every window decodes
# independently (benchmarked 2026-10-14 on 3 looped chunks: all loops gone,
# real speech recovered, healthy regions equal or better, punctuation/casing
# restored). Changing it bumps the decode_flags fingerprint, so existing
# chunk SRTs re-decode once.
TRANSCRIPTION_MAX_CONTEXT = _env_int("TRANSCRIPTION_MAX_CONTEXT", 0)
# Whisper weights used by Step 2 (whisper.cpp): ggml-large-v3.bin (~3 GB)
# from the ggerganov/whisper.cpp repo. The large-v3-turbo bin was removed
# 2026-10-03 (accuracy drop too big) - Step 2 always decodes large now, via
# the organizer's machine-specific WHISPER_MODEL path constant (patched by
# setup). A stale ggml-large-v3-turbo.bin left in models/ is inert.

# --- Pipeline behavior -------------------------------------------------------
# The RunAll GUI can optionally suspend Windows after every pipeline step
# completes successfully. Keep this opt-in so an unattended run never sleeps
# the machine unless the user explicitly enables it in the configurator.
AUTO_SLEEP_AFTER_PIPELINE = _env_bool("AUTO_SLEEP_AFTER_PIPELINE", False)
# Grace period between the pipeline finishing and Windows actually suspending.
# Any mouse movement or keystroke during the countdown cancels the auto-sleep
# entirely (the PC stays awake and the GUI returns to its normal Done state).
# Only used when AUTO_SLEEP_AFTER_PIPELINE is enabled; default 30 seconds.
AUTO_SLEEP_DELAY_SECONDS = _env_int("AUTO_SLEEP_DELAY_SECONDS", 30)
# The RunAll window: "html" (needs pywebview and WebView2, and falls back to the
# classic one without them) or "classic" (tkinter).
RUN_ALL_WINDOW = os.environ.get("RUN_ALL_WINDOW", "html")


# --- Output size / selection ------------------------------------------------
TOP_N = _env_int("HIGHLIGHT_TOP_N", 50)
# 320 holds about every candidate of a 4-hour VOD, so the judge decides instead
# of the pre-judge score. Calls per run at batch 10 / 20 and 3 rounds: about 32
# verify + 48 judge. Lower both pool sizes if a provider rate-limits.
JUDGE_POOL_SIZE = _env_int("HIGHLIGHT_JUDGE_POOL_SIZE", 320)
# Trimmed to this size before verification, not after - only JUDGE_POOL_SIZE
# ever reach judging, so verifying much more than that wastes LLM calls on
# candidates that were never going to make the cut.
VERIFY_POOL_SIZE = _env_int("HIGHLIGHT_VERIFY_POOL_SIZE", JUDGE_POOL_SIZE)
# Final picks closer together than this are the same moment: only the best
# ranked stays, and the next rank takes the free place.
DEDUP_WINDOW_SECONDS = _env_int("HIGHLIGHT_DEDUP_WINDOW_SECONDS", 30)
VERIFY_BATCH_SIZE = _env_int("HIGHLIGHT_VERIFY_BATCH_SIZE", 10)
# A batch that fails to parse keeps its candidates unverified rather than
# dropping them (see verify_candidates()) - fine for one flaky batch, but if
# most/all batches fail to parse that same fallback silently makes verify a
# no-op. Below this parsed-verdicts/items-sent ratio, the stage is untrusted
# and not checkpointed (see run_stage_verify()).
VERIFY_MIN_COVERAGE_RATIO = _env_float("HIGHLIGHT_VERIFY_MIN_COVERAGE_RATIO", 0.5)
# Most likely value to raise if you see the 0-coverage warning above: a
# thinking-capable JUDGE_MODEL needs room to finish reasoning before it
# reaches the actual PASS/FAIL lines if /no_think isn't fully suppressed.
VERIFY_NUM_PREDICT = _env_int("HIGHLIGHT_VERIFY_NUM_PREDICT", 1500)
JUDGE_BATCH_SIZE = _env_int("HIGHLIGHT_JUDGE_BATCH_SIZE", 20)
# How often every candidate is judged, each time in a new group of
# JUDGE_BATCH_SIZE. Calls = rounds x pool / batch: 3 x 100 / 20 = 15. In a
# simulated pool with a noisy judge, 1 / 2 / 3 / 5 rounds put 83 / 88 / 90 /
# 92% of the true top 50 in the top 50.
JUDGE_ROUNDS = _env_int("HIGHLIGHT_JUDGE_ROUNDS", 3)

# --- Anti-hallucination ------------------------------------------------------
# Max seconds between a candidate's claimed timestamp and the nearest one
# actually in the transcript; beyond this it's treated as hallucinated.
TIMESTAMP_TOLERANCE_SECONDS = _env_int("HIGHLIGHT_TIMESTAMP_TOLERANCE_SECONDS", 15)

# --- Vocal isolation (single merged-track VODs, e.g. downloaded Twitch VODs) -
# A locally recorded OBS VOD has separate game/mic audio tracks, so step 1
# just extracts track index 1 directly (unchanged, see
# make_extract_mic_bat_multitrack() in OrganizeVODAndFixSRT_Emotion.py). A
# downloaded Twitch VOD has everything - game audio, music, alerts, mic -
# flattened into one track, so there's nothing to "extract"; instead
# isolate_vocals.py runs a Demucs source-separation pass on the full mix to
# pull the streamer's voice back out before the rest of the pipeline (which
# never needs to know which path produced its *_mic.wav) sees it.
# OrganizeVODAndFixSRT_Emotion.py picks between the two paths automatically
# via count_audio_streams() (ffprobe) when a video is first dropped/organized.
VOCAL_ISOLATION_MODEL = os.environ.get("VOCAL_ISOLATION_MODEL", "htdemucs")
VOCAL_ISOLATION_DEVICE = os.environ.get("VOCAL_ISOLATION_DEVICE", "auto")
# "auto" picks a GPU backend when torch has one (CUDA on NVIDIA, ROCm HIP on
# AMD - ROCm torch exposes the same torch.cuda API, so "cuda" just works),
# else CPU - see detect_device() in isolate_vocals.py. CPU works but is much
# slower on a multi-hour VOD.
# HTDemucs' model-native window is 7.8 seconds; Demucs' CLI accepts integer
# overrides only, so the safe default is 7. Long inputs are externally split
# into bounded windows by isolate_vocals.py because Demucs otherwise allocates
# its output tensor for the entire file.
VOCAL_ISOLATION_SEGMENT_SECONDS = os.environ.get("VOCAL_ISOLATION_SEGMENT_SECONDS") or "7"
# Shared ffmpeg noise gate used by both audio-extraction paths.
NOISE_GATE_THRESHOLD_DB = _env_int("HIGHLIGHT_NOISE_GATE_THRESHOLD_DB", -35)
NOISE_GATE_RATIO = _env_int("HIGHLIGHT_NOISE_GATE_RATIO", 8)
NOISE_GATE_ATTACK_MS = _env_int("HIGHLIGHT_NOISE_GATE_ATTACK_MS", 10)
NOISE_GATE_RELEASE_MS = _env_int("HIGHLIGHT_NOISE_GATE_RELEASE_MS", 200)


# --- Speech-emotion sidecar (existing signal, unchanged) ---------------------
# EMOTION_LOCAL_MODEL_DIR / _FILE stay in analyze_highlights_emotion.py
# (machine-specific, see top-of-file note).
EMOTION_MODEL_ID = "firdhokk/speech-emotion-recognition-with-openai-whisper-large-v3"
EMOTION_SCORES_CSV = "emotion_scores.csv"
EMOTION_WINDOW_SECONDS = 10
EMOTION_MODEL_INPUT_SECONDS = 30
EMOTION_MAX_CANDIDATES = _env_int("EMOTION_MAX_CANDIDATES", 250)
EMOTION_BATCH_SIZE = max(1, _env_int("EMOTION_BATCH_SIZE", 4))
EMOTION_USE_FP16 = _env_bool("EMOTION_USE_FP16", True)
# Off by default: its labels only go to the CSV and never change a score.
EMOTION_ENABLED = False

# --- Hype phrase signal -------------------------------------------------------
# Enter one phrase per line in the configurator. Matching is case-insensitive
# substring matching within the configured window around each candidate.
HYPE_PHRASES_ENABLED = _env_bool("HYPE_PHRASES_ENABLED", True)
HYPE_PHRASE_WINDOW_SECONDS = _env_int("HYPE_PHRASE_WINDOW_SECONDS", 15)
HYPE_PHRASE_BOOST = _env_float("HYPE_PHRASE_BOOST", 1.5)
HYPE_PHRASE_MIN_MATCHES = _env_int("HYPE_PHRASE_MIN_MATCHES", 1)

DEFAULT_HYPE_PHRASES = [
    "clip that",
    "someone clip",
    "did you see that",
    "no shot",
    "let's fucking go",
    "what was that",
    "i'm built different",
    "easy",
    "i'm crazy",
    "i'm cracked",
    "did i just",
    "that was disgusting",
    "i can't believe it",
    "outplayed",
    "outsmarted",
    "get out of my lobby",
    "clip it",
    "clip it chat",
    "that's crazy",
    "insane",
    "bruh",
    "i'm the goat",
    "what can i say",
    "someone clip that",
    "chat clip it",
    "holy shit",
    "hell yeah",
    "crazy movement",
    "killed everyone",
    "deleted",
    "nuked",
    "what just happened",
    "what the fuck",
    "no way",
    "oh my god",
]
HYPE_PHRASES = _env_list("HYPE_PHRASES", DEFAULT_HYPE_PHRASES)

# --- Full-file audio scan (new candidate source) -----------------------------
# Closes a gap: candidates used to come only from LLM discovery reading
# transcript text, so a wordless reaction (scream, silence-then-yell) could
# never qualify no matter how loud. This scans the whole mic track with cheap
# DSP (no model) for energetic/fast moments, then runs the expensive emotion
# model only on that shortlist. See find_audio_scan_candidates().
AUDIO_SCAN_ENABLED = _env_bool("AUDIO_SCAN_ENABLED", True)
AUDIO_SCAN_HOP_SECONDS = _env_float("AUDIO_SCAN_HOP_SECONDS", 2.0)
# Peaks closer than this collapse into one, so one long scream doesn't become
# ten near-identical candidates.
AUDIO_SCAN_MIN_SEPARATION_SECONDS = _env_float("AUDIO_SCAN_MIN_SEPARATION_SECONDS", 20.0)
# Std devs above *this stream's own* average loudness/rate needed to qualify -
# relative to its own baseline, not a fixed dB/rate, since mic gain and
# baseline energy vary a lot between streamers.
AUDIO_SCAN_MIN_ZSCORE = _env_float("AUDIO_SCAN_MIN_ZSCORE", 1.0)
# Cap on DSP peaks promoted to real (titled + emotion-scored) candidates,
# bounding the expensive stages on long VODs.
AUDIO_SCAN_MAX_CANDIDATES = _env_int("AUDIO_SCAN_MAX_CANDIDATES", 120)
# Skip an audio-scan candidate within this many seconds of an existing
# LLM-discovered highlight - audio scan should fill gaps, not duplicate.
AUDIO_SCAN_SKIP_NEAR_EXISTING_SECONDS = _env_float("AUDIO_SCAN_SKIP_NEAR_EXISTING_SECONDS", 12.0)
# Loudness weighted higher by default - cleaner signal than onset-rate, which
# reacts to any percussive sound, not just speech.
AUDIO_SCAN_LOUDNESS_WEIGHT = _env_float("AUDIO_SCAN_LOUDNESS_WEIGHT", 0.6)
AUDIO_SCAN_RATE_WEIGHT = _env_float("AUDIO_SCAN_RATE_WEIGHT", 0.4)
AUDIO_SCAN_TITLE_BATCH_SIZE = _env_int("AUDIO_SCAN_TITLE_BATCH_SIZE", 10)
# Raise if titles come back empty. Titling calls MODEL via OLLAMA_CHAT_URL
# with think:false (same path as discovery), so this no longer needs to cover
# a hidden reasoning trace - 1200 holds with margin.
AUDIO_SCAN_TITLE_NUM_PREDICT = _env_int("AUDIO_SCAN_TITLE_NUM_PREDICT", 1200)

# --- Preview clips (optional, off by default) --------------------------------
# Cuts a short stream-copy mp4 (fast, no re-encode) around each final
# highlight into stream_folder/clips/, for scrubbing on phone/couch before
# opening Resolve. Start may land on the nearest keyframe, not the exact
# second - fine for a preview, not a real-edit EDL replacement.
EXPORT_PREVIEW_CLIPS = _env_bool("EXPORT_PREVIEW_CLIPS", False)
PREVIEW_CLIP_SECONDS_BEFORE = _env_float("PREVIEW_CLIP_SECONDS_BEFORE", 5.0)
PREVIEW_CLIP_SECONDS_AFTER = _env_float("PREVIEW_CLIP_SECONDS_AFTER", 10.0)

# --- Run metadata -------------------------------------------------------------
RUN_INFO_FILENAME = "run_info.json"
# Unlike RUN_INFO_FILENAME, NOT written into the stream folder - see
# SCRIPT_DIR / record_pipeline_run_history().
RUN_HISTORY_FILENAME = "pipeline_run_history.csv"
# One row is appended for every big step attempted by the RunAll GUI. The
# separate file keeps these five user-facing durations independent from the
# analyzer's six internal-stage history.
STEP_HISTORY_FILENAME = "View_Pipeline_Duration_History.csv"
BIG_STEP_LABELS = (
    "1. Extract mic audio",
    "2. Transcribe audio",
    "3. Fix SRT",
    "4. Split SRT",
    "5. Analyze highlights",
)


# The GUI in configure_models.py reads this registry and writes selected
# defaults back to the definitions above. Runtime imports stay unchanged.
#
# Keeping the registry here gives the GUI one source for fields, labels,
# presets, and the environment names used by the save-back code.
# kind controls the editor shown by the GUI. stage controls grouping.
# env is the environment variable used by the corresponding definition above.
# Keep environment names unique.
EDITABLE_PARAMS = [
    # --- LLM backend: the box at the top, only the rows of the current choices ---
    # Two groups, finding then ranking. Each goes: service, connection and key, model.
    {"key": "LLM_BACKEND", "env": "LLM_BACKEND", "kind": "choice", "choices": ["ollama", "llamacpp", "api"], "stage": "LLM backend",
     "label": "LLM backend (LLM_BACKEND)",
     "help": {
         "ollama": "Finds the clips on this PC with Ollama.",
         "llamacpp": "Finds the clips on this PC with llama.cpp. Choose the GGUF files below.",
         "api": "Finds the clips at a hosted provider with your own key. The provider gets the transcript text and bills you."}},
    {"key": "API_BASE_URL", "env": "HIGHLIGHT_API_BASE_URL", "kind": "text", "suggestions": {
        "https://api.openai.com/v1": "gpt-6-luna",
        "https://api.anthropic.com/v1": "claude-haiku-5-5",
        "https://openrouter.ai/api/v1": "openai/gpt-6-luna"}, "stage": "LLM backend",
     "label": "LLM address (API_BASE_URL)",
     "help": "Pick OpenAI, Claude or OpenRouter, or type the address of any OpenAI-compatible provider."},
    {"key": "LLAMA_SERVER_URL", "env": "LLAMA_SERVER_URL", "kind": "text", "stage": "LLM backend",
     "label": "Server address (LLAMA_SERVER_URL)",
     "help": "Pog Engine starts and stops llama-server itself at this address."},
    {"key": "LLAMA_CONTEXT_SIZE", "env": "LLAMA_CONTEXT_SIZE", "kind": "int", "stage": "LLM backend",
     "label": "Context window (LLAMA_CONTEXT_SIZE, tokens)",
     "help": "The -c value llama-server starts with, for both models."},
    {"key": "LLAMA_MODEL_PATH", "env": "LLAMA_MODEL_PATH", "kind": "path", "stage": "LLM backend",
     "label": "GGUF for both (LLAMA_MODEL_PATH)",
     "help": "Used when the Discovery GGUF below is empty."},
    {"key": "MODEL", "env": "HIGHLIGHT_MODEL", "kind": "model", "stage": "LLM backend",
     "label": "Discovery model (MODEL)",
     "help": "Reads the transcript and finds the clips. Pick one that fits in your VRAM: 8b to 14b suits a 10 GB card."},
    {"key": "API_MODEL", "env": "HIGHLIGHT_API_MODEL", "kind": "text", "stage": "LLM backend",
     "label": "Discovery model (API_MODEL)",
     "help": "Finds the clips. Type the name as the provider spells it; OpenRouter names contain a '/'."},
    {"key": "LLAMA_DISCOVERY_MODEL_PATH", "env": "LLAMA_DISCOVERY_MODEL_PATH", "kind": "path", "stage": "LLM backend",
     "label": "Discovery GGUF (LLAMA_DISCOVERY_MODEL_PATH)",
     "help": "Finds the clips and titles the audio-scan ones."},
    {"key": "JUDGE_SERVICE", "env": "HIGHLIGHT_JUDGE_SERVICE", "kind": "choice", "choices": ["llm", "jev", "nace"], "stage": "LLM backend",
     "label": "Judge (JUDGE_SERVICE)",
     "help": {
         "llm": "The LLM backend also checks and ranks the clips. Or pick jev or nace: hosted, fast and made for this.",
         "jev": "TypeSafe Jev checks and ranks the clips. It gets their titles, reasons and nearby transcript text.",
         "nace": "Nace Drex checks and ranks the clips. It gets their titles, reasons and nearby transcript text."}},
     {"key": "JUDGE_BACKEND", "env": "HIGHLIGHT_JUDGE_BACKEND", "kind": "choice", "choices": ["same", "api"], "stage": "LLM backend",
      "label": "Judge provider (JUDGE_BACKEND)",
      "help": {
          "same": "The LLM backend above also checks and ranks the clips.",
          "api": "A separate hosted provider checks and ranks the clips. Set its address, model and key below."}},
     {"key": "JUDGE_API_BASE_URL", "env": "HIGHLIGHT_JUDGE_API_BASE_URL", "kind": "text", "stage": "LLM backend",
      "label": "Judge API address (JUDGE_API_BASE_URL)",
      "help": "OpenAI-compatible address of the judge provider, for example https://api.perplexity.ai. For OpenRouter Decisions models such as Perplexity Decider, use https://openrouter.ai/api/v1/decisions."},
     {"key": "JUDGE_API_MODEL", "env": "HIGHLIGHT_JUDGE_API_MODEL", "kind": "text", "stage": "LLM backend",
      "label": "Judge model (JUDGE_API_MODEL)",
      "help": "Model name as the judge provider spells it. OpenRouter Decisions example: perplexity/pplx-decider-v1.3:free."},
    {"key": "NACE_PLAN", "env": "HIGHLIGHT_NACE_PLAN", "kind": "choice", "choices": ["free", "paid"], "stage": "LLM backend",
     "label": "Nace plan (NACE_PLAN)",
     "help": "free = up to 120 requests a minute. paid = up to 1200; your account is paid after its first top-up."},
    {"key": "JUDGE_MODEL", "env": "HIGHLIGHT_JUDGE_MODEL", "kind": "model", "stage": "LLM backend",
     "label": "Judge model (JUDGE_MODEL)",
     "help": "Checks and ranks the clips. Pick the smartest model your PC can run; big ones need about 16 GB of free RAM."},
    {"key": "API_JUDGE_MODEL", "env": "HIGHLIGHT_API_JUDGE_MODEL", "kind": "text", "stage": "LLM backend",
     "label": "Judge model (API_JUDGE_MODEL)",
     "help": "Checks and ranks the clips. Leave empty to use the discovery model."},
    {"key": "LLAMA_JUDGE_MODEL_PATH", "env": "LLAMA_JUDGE_MODEL_PATH", "kind": "path", "stage": "LLM backend",
     "label": "Judge GGUF (LLAMA_JUDGE_MODEL_PATH)",
     "help": "Checks and ranks the clips. Pog Engine swaps to it when discovery is done."},
    {"key": "JEV_MODEL", "env": "HIGHLIGHT_JEV_MODEL", "kind": "text", "stage": "LLM backend",
     "label": "Judge model (JEV_MODEL)",
     "help": "Type any Jev model. jev-1.16.0 is the newest release (December 2026)."},
    {"key": "NACE_MODEL", "env": "HIGHLIGHT_NACE_MODEL", "kind": "text", "stage": "LLM backend",
     "label": "Judge model (NACE_MODEL)",
     "help": "Type any Drex model. drex-latest is always the newest one Nace serves."},
    # --- Hosted extras: in the list, shown while a hosted model is chosen ---
    {"key": "API_REASONING_EFFORT", "env": "HIGHLIGHT_API_REASONING_EFFORT", "kind": "text", "stage": "Hosted API options",
     "label": "Reasoning effort (API_REASONING_EFFORT)",
     "help": "none is cheapest. low, medium and high are passed to the provider, and reasoning is billed as output. Applies to the main hosted provider and the judge API provider."},
    {"key": "API_MAX_REQUESTS", "env": "HIGHLIGHT_API_MAX_REQUESTS", "kind": "int", "stage": "Hosted API options",
     "label": "Request cap (API_MAX_REQUESTS)",
     "help": "The run stops instead of sending more paid requests than this."},
    {"key": "API_FLEX", "env": "HIGHLIGHT_API_FLEX", "kind": "bool", "stage": "Hosted API options",
     "label": "OpenAI flex tier (API_FLEX)",
     "help": "Half price but slower; good for overnight runs. OpenAI only, and not for every model (gpt-6-luna supports it)."},
    # --- General pipeline behavior ---
    {"key": "RUN_ALL_WINDOW", "env": "RUN_ALL_WINDOW", "kind": "choice", "choices": ["html", "classic"], "stage": "General",
     "label": "Run All window",
     "help": "html is the new window. classic is the older one; it uses less memory and no video memory. The classic window also opens by itself when the new one cannot."},
    {"key": "AUTO_SLEEP_AFTER_PIPELINE", "env": "AUTO_SLEEP_AFTER_PIPELINE", "kind": "bool", "stage": "General",
     "label": "Put PC to sleep after pipeline completes",
     "help": "When ON, the RunAll GUI puts this Windows PC to sleep after all five pipeline steps finish successfully. Moving the mouse or pressing any key during the countdown cancels the sleep. Default: OFF."},
    {"key": "AUTO_SLEEP_DELAY_SECONDS", "env": "AUTO_SLEEP_DELAY_SECONDS", "kind": "int", "stage": "General",
     "label": "Seconds to wait before sleep",
     "help": "How long the RunAll GUI waits after the pipeline finishes before putting the PC to sleep. Any mouse movement or keystroke during the countdown cancels the sleep. Default: 30."},
    # --- Transcription ---
    {"key": "TRANSCRIPTION_CHUNK_MINUTES", "env": "TRANSCRIPTION_CHUNK_MINUTES", "kind": "int", "stage": "Transcription",
     "label": "Whisper chunk length (minutes)",
     "help": "Each audio chunk starts a fresh Whisper decoder context. 30 minutes is a safe default for long VODs."},
    {"key": "TRANSCRIPTION_CHUNK_OVERLAP_SECONDS", "env": "TRANSCRIPTION_CHUNK_OVERLAP_SECONDS", "kind": "int", "stage": "Transcription",
     "label": "Whisper chunk overlap (seconds)",
     "help": "Overlap between adjacent audio chunks so speech at boundaries is not lost. 10 seconds is the default."},
    {"key": "TRANSCRIPTION_LOOP_MIN_REPEATS", "env": "TRANSCRIPTION_LOOP_MIN_REPEATS", "kind": "int", "stage": "Transcription",
     "label": "Loop detection min repeats (TRANSCRIPTION_LOOP_MIN_REPEATS)",
     "help": "A chunk SRT flags as a decoder loop when this many consecutive identical captions span the min span below."},
    {"key": "TRANSCRIPTION_LOOP_MIN_SPAN_SECONDS", "env": "TRANSCRIPTION_LOOP_MIN_SPAN_SECONDS", "kind": "int", "stage": "Transcription",
     "label": "Loop detection min span seconds (TRANSCRIPTION_LOOP_MIN_SPAN_SECONDS)",
     "help": "Short repeated choruses stay below this; a real decoder loop runs for minutes."},
    {"key": "TRANSCRIPTION_LOOP_BURST_REPEATS", "env": "TRANSCRIPTION_LOOP_BURST_REPEATS", "kind": "int", "stage": "Transcription",
     "label": "Loop burst repeats (TRANSCRIPTION_LOOP_BURST_REPEATS)",
     "help": "OR-condition: flags at this many consecutive identical captions even under the min span. Catches fast silence chains; choruses repeat far fewer times."},
    {"key": "TRANSCRIPTION_LOOP_DIVERSITY_CAPTIONS", "env": "TRANSCRIPTION_LOOP_DIVERSITY_CAPTIONS", "kind": "int", "stage": "Transcription",
     "label": "Loop diversity window captions (TRANSCRIPTION_LOOP_DIVERSITY_CAPTIONS)",
     "help": "OR-condition: flags when this many captions inside a 180 s window carry at most the max-distinct count below. Catches 3-cycles and fast loops the run and alternation checks miss."},
    {"key": "TRANSCRIPTION_LOOP_DIVERSITY_MAX_DISTINCT", "env": "TRANSCRIPTION_LOOP_DIVERSITY_MAX_DISTINCT", "kind": "int", "stage": "Transcription",
     "label": "Loop diversity max distinct texts (TRANSCRIPTION_LOOP_DIVERSITY_MAX_DISTINCT)",
     "help": "Most distinct caption texts allowed inside the diversity window before it counts as a loop. Real speech has far more."},
    {"key": "TRANSCRIPTION_GENERIC_PHRASE_RMS", "env": "TRANSCRIPTION_GENERIC_PHRASE_RMS", "kind": "float", "stage": "Transcription",
     "label": "Filler-phrase RMS ceiling (TRANSCRIPTION_GENERIC_PHRASE_RMS)",
     "help": "A 'Thank you.'-style filler caption over audio whose peak RMS is below this is Whisper inventing text over faint noise and is dropped. Raise it to drop more, lower it to keep quieter real filler."},
    {"key": "TRANSCRIPTION_SILENCE_RMS", "env": "TRANSCRIPTION_SILENCE_RMS", "kind": "float", "stage": "Transcription",
     "label": "Silence RMS threshold (TRANSCRIPTION_SILENCE_RMS)",
     "help": "Chunk audio below this RMS is a muted mic: Whisper is skipped, and any caption printed over audio this quiet is dropped as invented."},
    {"key": "TRANSCRIPTION_MAX_CONTEXT", "env": "TRANSCRIPTION_MAX_CONTEXT", "kind": "int", "stage": "Transcription",
     "label": "Whisper text-context carry-over (TRANSCRIPTION_MAX_CONTEXT)",
     "help": "Previous-window text fed back into the decoder. 0 decodes every 30 s window independently, which stops repeat loops that erase minutes of speech. -1 is whisper.cpp's default (unlimited carry-over, loop-prone). Changing it re-decodes existing chunk SRTs once."},
    # --- Ollama connection / generation budget ---
    {"key": "DISCOVERY_NUM_CTX", "env": "HIGHLIGHT_DISCOVERY_NUM_CTX", "kind": "int", "stage": "Ollama",
     "label": "Discovery context window (DISCOVERY_NUM_CTX, tokens)",
     "help": "Max prompt+output tokens for each full transcript discovery request. This is sent as API options.num_ctx; larger values preserve more transcript context but use more KV-cache VRAM."},
    {"key": "JUDGE_NUM_CTX",     "env": "HIGHLIGHT_JUDGE_NUM_CTX",     "kind": "int", "stage": "Ollama",
     "label": "Judge context window (JUDGE_NUM_CTX, tokens)",
     "help": "Max prompt+output tokens for verification and final judging. Keep lower for qwen3.6:35b-a3b to reduce CPU/GPU memory pressure."},
    {"key": "DISCOVERY_NUM_PREDICT", "env": "HIGHLIGHT_DISCOVERY_NUM_PREDICT", "kind": "int", "stage": "Ollama",
     "label": "Discovery max output tokens (DISCOVERY_NUM_PREDICT)",
     "help": "Per discovery pass. If discovery keeps parsing 0 candidates while responses arrive, raise this - the model is running out of output budget before finishing its CSV rows."},
    {"key": "VERIFY_NUM_PREDICT","env": "HIGHLIGHT_VERIFY_NUM_PREDICT","kind": "int",  "stage": "Ollama",
     "label": "Verify max output tokens (VERIFY_NUM_PREDICT)",
     "help": "Per verify batch. If you see '0 coverage' warnings, raise this - the model is running out of output budget before reaching the PASS/FAIL lines."},
    {"key": "AUDIO_SCAN_TITLE_NUM_PREDICT","env":"AUDIO_SCAN_TITLE_NUM_PREDICT","kind":"int","stage":"Ollama",
     "label": "Audio-scan titling max output tokens (AUDIO_SCAN_TITLE_NUM_PREDICT)",
     "help": "Per titling batch. Raise if audio-scan titles come back empty."},
    {"key": "OLLAMA_RETRIES",   "env": "OLLAMA_RETRIES",             "kind": "int",   "stage": "Ollama",
     "label": "Ollama retries on failure (OLLAMA_RETRIES)",
     "help": "Linear backoff between retries; transient failures no longer silently drop coverage."},
    {"key": "OLLAMA_RETRY_BACKOFF_SECONDS","env":"OLLAMA_RETRY_BACKOFF_SECONDS","kind":"float","stage":"Ollama",
     "label": "Ollama retry backoff seconds (OLLAMA_RETRY_BACKOFF_SECONDS)",
     "help": "Seconds between retries."},
    # --- Selection / counts ---
    {"key": "TOP_N",            "env": "HIGHLIGHT_TOP_N",           "kind": "int",   "stage": "Selection",
     "label": "Final highlights to export (TOP_N)",
     "help": "Number of rows in the CSV and markers in the EDL."},
    {"key": "JUDGE_POOL_SIZE",  "env": "HIGHLIGHT_JUDGE_POOL_SIZE",  "kind": "int",   "stage": "Selection",
     "label": "Judge pool size (JUDGE_POOL_SIZE)",
     "help": "Only this many top-scored candidates reach the judge. Larger = more judging calls."},
    {"key": "VERIFY_POOL_SIZE", "env": "HIGHLIGHT_VERIFY_POOL_SIZE", "kind": "int",   "stage": "Selection",
     "label": "Verify pool size (VERIFY_POOL_SIZE)",
     "help": "Candidates trimmed to this before verification. Defaults to the judge pool size."},
    {"key": "DEDUP_WINDOW_SECONDS", "env": "HIGHLIGHT_DEDUP_WINDOW_SECONDS", "kind": "int", "stage": "Selection",
     "label": "Same-moment window seconds (DEDUP_WINDOW_SECONDS)",
     "help": "Final picks this close together count as one moment; only the best ranked stays."},
    {"key": "VERIFY_BATCH_SIZE","env": "HIGHLIGHT_VERIFY_BATCH_SIZE","kind": "int",   "stage": "Selection",
     "label": "Verify batch size (VERIFY_BATCH_SIZE)",
     "help": "Candidates per verify LLM call."},
    {"key": "VERIFY_MIN_COVERAGE_RATIO","env":"HIGHLIGHT_VERIFY_MIN_COVERAGE_RATIO","kind":"float","stage":"Selection",
     "label": "Min verify coverage ratio (VERIFY_MIN_COVERAGE_RATIO)",
     "help": "If parsed-verdicts/items-sent drops below this, verify is untrusted and NOT checkpointed."},
    {"key": "JUDGE_BATCH_SIZE", "env": "HIGHLIGHT_JUDGE_BATCH_SIZE", "kind": "int",   "stage": "Selection",
     "label": "Judge batch size (JUDGE_BATCH_SIZE)",
     "help": "Candidates per judge LLM call. The judge ranks them comparatively within the batch."},
    {"key": "JUDGE_ROUNDS", "env": "HIGHLIGHT_JUDGE_ROUNDS", "kind": "int",   "stage": "Selection",
     "label": "Judge rounds (JUDGE_ROUNDS)",
     "help": "How many times every candidate is judged, in a new group each time. More rounds rank more reliably and take longer; 1 is fastest."},
    {"key": "TIMESTAMP_TOLERANCE_SECONDS","env":"HIGHLIGHT_TIMESTAMP_TOLERANCE_SECONDS","kind":"int","stage":"Selection",
     "label": "Anti-hallucination timestamp tolerance (seconds)",
     "help": "Max seconds between a candidate's claimed timestamp and the nearest real transcript timestamp; beyond this it's dropped as hallucinated."},
    # --- Vocal isolation ---
    {"key": "VOCAL_ISOLATION_SEGMENT_SECONDS","env":"VOCAL_ISOLATION_SEGMENT_SECONDS","kind":"text","stage":"Vocal isolation",
     "label": "Demucs segment seconds (VOCAL_ISOLATION_SEGMENT_SECONDS)",
     "help": "Demucs processes audio in windows this many seconds long. For HTDemucs, use an integer from 1 to 7; larger values are rejected by the model, so the runner uses its native 7.8-second window. Empty/0 uses that native window."},
    # --- Audio cleanup ---
    {"key": "NOISE_GATE_THRESHOLD_DB", "env": "HIGHLIGHT_NOISE_GATE_THRESHOLD_DB", "kind": "int", "stage": "Audio cleanup",
     "label": "Noise-gate threshold (dB)",
     "help": "Audio below this level is attenuated before transcription. Raise it to suppress more room noise; lower it to preserve quiet speech."},
    {"key": "NOISE_GATE_RATIO", "env": "HIGHLIGHT_NOISE_GATE_RATIO", "kind": "int", "stage": "Audio cleanup",
     "label": "Noise-gate ratio",
     "help": "How strongly the gate attenuates audio below the threshold."},
    {"key": "NOISE_GATE_ATTACK_MS", "env": "HIGHLIGHT_NOISE_GATE_ATTACK_MS", "kind": "int", "stage": "Audio cleanup",
     "label": "Noise-gate attack (ms)",
     "help": "How quickly the gate closes when the signal drops below the threshold."},
    {"key": "NOISE_GATE_RELEASE_MS", "env": "HIGHLIGHT_NOISE_GATE_RELEASE_MS", "kind": "int", "stage": "Audio cleanup",
     "label": "Noise-gate release (ms)",
     "help": "How quickly the gate reopens when speech resumes."},

    # --- Emotion sidecar ---
    {"key": "EMOTION_MAX_CANDIDATES","env":"EMOTION_MAX_CANDIDATES","kind":"int","stage":"Emotion",
     "label": "Max emotion-scored candidates (EMOTION_MAX_CANDIDATES)",
     "help": "Caps the expensive emotion-model pass on long VODs."},
    {"key": "EMOTION_BATCH_SIZE", "env": "EMOTION_BATCH_SIZE", "kind": "int", "stage": "Emotion",
     "label": "Emotion batch size (EMOTION_BATCH_SIZE)",
     "help": "Candidates per emotion model forward pass."},
    {"key": "EMOTION_ENABLED",  "env": "DISABLE_EMOTION_SCORING",   "kind": "bool",  "stage": "Emotion",
     "label": "Enable speech-emotion scoring (EMOTION_ENABLED)",
     "help": "When ON, adds speech-emotion labels to the highlights CSV. They do not change any score."},
    # --- Audio scan ---
    {"key": "AUDIO_SCAN_ENABLED","env":"AUDIO_SCAN_ENABLED","kind":"bool","stage":"Audio scan",
     "label": "Enable model-free audio scan (AUDIO_SCAN_ENABLED)",
     "help": "DSP loudness/rate scan for wordless-reaction candidates that transcript discovery can't find."},
    {"key": "AUDIO_SCAN_MAX_CANDIDATES","env":"AUDIO_SCAN_MAX_CANDIDATES","kind":"int","stage":"Audio scan",
     "label": "Max audio-scan candidates (AUDIO_SCAN_MAX_CANDIDATES)",
     "help": "Caps DSP peaks promoted to real titled+emotion-scored candidates."},
    {"key": "AUDIO_SCAN_TITLE_BATCH_SIZE","env":"AUDIO_SCAN_TITLE_BATCH_SIZE","kind":"int","stage":"Audio scan",
     "label": "Audio-scan titling batch size",
     "help": "Peaks titled per LLM call."},
    # --- Hype phrase signal ---
    {"key": "HYPE_PHRASES_ENABLED",    "env": "HYPE_PHRASES_ENABLED",    "kind": "bool",  "stage": "Hype phrase signal",
     "label": "Enable hype phrase detection (HYPE_PHRASES_ENABLED)",
     "help": "Detects streamer hype phrases like 'clip that', 'no shot', 'let\\'s fucking go', etc. in transcript around candidates and boosts their scores."},
    {"key": "HYPE_PHRASE_WINDOW_SECONDS","env": "HYPE_PHRASE_WINDOW_SECONDS","kind": "int",  "stage": "Hype phrase signal",
     "label": "Search window around candidate (seconds)",
     "help": "How many seconds before/after each candidate timestamp to search for hype phrases in the transcript."},
    {"key": "HYPE_PHRASE_BOOST",      "env": "HYPE_PHRASE_BOOST",      "kind": "float", "stage": "Hype phrase signal",
     "label": "Hype phrase score boost (HYPE_PHRASE_BOOST)",
     "help": "Score points added when hype phrases are detected (capped at 2.0). Applied like emotion boost."},
    {"key": "HYPE_PHRASE_MIN_MATCHES","env": "HYPE_PHRASE_MIN_MATCHES","kind": "int",   "stage": "Hype phrase signal",
     "label": "Min phrase matches to trigger boost",
     "help": "Minimum number of distinct hype phrase matches needed within the window to apply the boost."},
    {"key": "HYPE_PHRASES", "env": "HYPE_PHRASES", "kind": "phrases", "stage": "Hype phrase signal",
     "label": "Hype phrases",
     "help": "One phrase per line. Matching is case-insensitive and searches the transcript window around each candidate."},

]


# --- Per-role model tunings (replaces combo PRESETS) ----------------------------
# Each installed Ollama model has separate tunings for when it's used as
# discovery vs judge. The GUI auto-fills role-specific values on selection
# so switching qwen3.5:9b on discovery fills discovery-optimal values, and
# switching the same tag on judge fills judge-optimal values. Values are
# derived from the old combo presets but split per role; heavy 35B MoE
# (23 GB) must offload to CPU on a 10 GB 3080, so judge needs 6144 ctx,
# larger num_predict, higher retries/backoff, smaller batches and lower
# emotion caps. Light models (8b/9b/14b) fit fully at 8192 ctx.
#
# DISCOVERY_ROLE_KEYS and JUDGE_ROLE_KEYS enumerate which editable keys
# belong to each role; changing a model's assignment updates only its role.
DISCOVERY_ROLE_KEYS = ["DISCOVERY_NUM_CTX"]
JUDGE_ROLE_KEYS = [
    "JUDGE_NUM_CTX",
    "VERIFY_NUM_PREDICT",
    "AUDIO_SCAN_TITLE_NUM_PREDICT",
    "OLLAMA_RETRIES",
    "OLLAMA_RETRY_BACKOFF_SECONDS",
    "JUDGE_BATCH_SIZE",
    "VERIFY_BATCH_SIZE",
    "EMOTION_MAX_CANDIDATES",
    "EMOTION_BATCH_SIZE",
    "AUDIO_SCAN_MAX_CANDIDATES",
    "AUDIO_SCAN_TITLE_BATCH_SIZE",
]

# Discovery tunings: only DISCOVERY_NUM_CTX varies today, but keep as dict
# so future per-model discovery tuning (e.g. prompt size) can be added.
DISCOVERY_MODEL_TUNINGS: dict[str, dict] = {
    "qwen3:8b":                               {"DISCOVERY_NUM_CTX": 8192},
    "qwen3:14b-q4_K_M":                       {"DISCOVERY_NUM_CTX": 8192},
    "richardyoung/qwen3-14b-abliterated:IQ4_XS": {"DISCOVERY_NUM_CTX": 8192},
    "qwen3.5:9b-q4_K_M":                      {"DISCOVERY_NUM_CTX": 8192},
    "qwen3.6:35b-a3b":                        {"DISCOVERY_NUM_CTX": 6144},
    "qwen3.5:35b-a3b-q4_K_M":                 {"DISCOVERY_NUM_CTX": 6144},
    # phi4:14b is a dense 14B (Q4_K_M ~ 9.1 GB) - a 10GB card needs the
    # discovery window trimmed to leave room for KV cache. Pull it first:
    # ollama pull phi4:14b
    "phi4:14b":                               {"DISCOVERY_NUM_CTX": 6144},
    # qwen3.6-35b-a3b:iq4_xs is the lighter IQ4_XS quant of the 35B MoE
    # (~17 GB vs the 23 GB Q4/Q5 tag) - partial offload needs meaningfully
    # less system RAM than the bigger tag. Same MoE profile as the 35B
    # entries; matching is case-insensitive.
    "qwen3.6-35b-a3b:iq4_xs":                 {"DISCOVERY_NUM_CTX": 6144},
    # qwen3.8-27b-mtp:latest is a dense 27B at 14.54 GB (IQ4_XS) - past the
    # 10 GB card, so it always partial-offloads and every token runs all
    # 27.3B params (slower per token than the MoE 35B tags under offload).
    # Same VRAM-pressure profile as the 35B entries: trimmed discovery
    # window. Matching is case-insensitive.
    "qwen3.8-27b-mtp:latest":                 {"DISCOVERY_NUM_CTX": 6144},
    # qwen3.8 9B dense pair (Q4_K_M ~5.8 GB) - fits fully on a 10 GB card
    # at 8192 ctx like qwen3.5:9b. The -long tag ships Modelfile
    # num_ctx 16384 vs 8192 on the base tag; both stay at 8192 here so
    # KV cache leaves headroom for weights + compute buffers.
    "empero-qwen3.8-9b:latest":                {"DISCOVERY_NUM_CTX": 8192},
    "empero-qwen3.8-9b-long:latest":           {"DISCOVERY_NUM_CTX": 8192},
    # qwen3.8-27b-nodraft:latest is the same dense 27B IQ4_XS (~14 GB) as
    # the -mtp tag (Modelfile num_ctx 4096 / num_gpu 35) - partial offload
    # on a 10 GB card, so the same trimmed 6144 window.
    "qwen3.8-27b-nodraft:latest":              {"DISCOVERY_NUM_CTX": 6144},
    # huihui_ai abliterated 9B (Q4_K_M ~6.6 GB) - same light dense-9B
    # profile as qwen3.5:9b. Full tag is :9b-q4_K (no trailing M).
    "huihui_ai/qwen3.5-abliterated:9b-q4_K":   {"DISCOVERY_NUM_CTX": 8192},
    # batiai 35B MoE IQ4_XS (~18 GB) - lighter quant of the 35B MoE, still
    # partial-offloads a 10 GB card. Same trimmed window as the other 35B
    # entries. (Sibling tag qwen3.6-35b-a3b:iq4_xs covers the same weights
    # under a different registry name.)
    "batiai/qwen3.6-35b:iq4":                  {"DISCOVERY_NUM_CTX": 6144},
}


_JUDGE_LIGHT = {
    "JUDGE_NUM_CTX": 8192,
    "VERIFY_NUM_PREDICT": 1500,
    "AUDIO_SCAN_TITLE_NUM_PREDICT": 1200,
    "OLLAMA_RETRIES": 2,
    "OLLAMA_RETRY_BACKOFF_SECONDS": 5.0,
    "JUDGE_BATCH_SIZE": 20,
    "VERIFY_BATCH_SIZE": 10,
    "EMOTION_MAX_CANDIDATES": 250,
    "EMOTION_BATCH_SIZE": 4,
    "AUDIO_SCAN_MAX_CANDIDATES": 120,
    "AUDIO_SCAN_TITLE_BATCH_SIZE": 10,
}
_JUDGE_MEDIUM = {
    "JUDGE_NUM_CTX": 8192,
    "VERIFY_NUM_PREDICT": 1600,
    "AUDIO_SCAN_TITLE_NUM_PREDICT": 1300,
    "OLLAMA_RETRIES": 2,
    "OLLAMA_RETRY_BACKOFF_SECONDS": 5.0,
    "JUDGE_BATCH_SIZE": 16,
    "VERIFY_BATCH_SIZE": 10,
    "EMOTION_MAX_CANDIDATES": 230,
    "EMOTION_BATCH_SIZE": 3,
    "AUDIO_SCAN_MAX_CANDIDATES": 110,
    "AUDIO_SCAN_TITLE_BATCH_SIZE": 9,
}
_JUDGE_HEAVY = {
    "JUDGE_NUM_CTX": 6144,
    "VERIFY_NUM_PREDICT": 2200,
    "AUDIO_SCAN_TITLE_NUM_PREDICT": 1800,
    "OLLAMA_RETRIES": 3,
    "OLLAMA_RETRY_BACKOFF_SECONDS": 8.0,
    "JUDGE_BATCH_SIZE": 10,
    "VERIFY_BATCH_SIZE": 8,
    "EMOTION_MAX_CANDIDATES": 200,
    "EMOTION_BATCH_SIZE": 2,
    "AUDIO_SCAN_MAX_CANDIDATES": 100,
    "AUDIO_SCAN_TITLE_BATCH_SIZE": 8,
}

JUDGE_MODEL_TUNINGS: dict[str, dict] = {
    "qwen3:8b":                               dict(_JUDGE_LIGHT),
    "qwen3:14b-q4_K_M":                       dict(_JUDGE_MEDIUM),
    "richardyoung/qwen3-14b-abliterated:IQ4_XS": dict(_JUDGE_MEDIUM),
    "qwen3.5:9b-q4_K_M":                      dict(_JUDGE_LIGHT),
    "qwen3.6:35b-a3b":                        dict(_JUDGE_HEAVY),
    "qwen3.5:35b-a3b-q4_K_M":                 dict(_JUDGE_HEAVY),
    # phi4:14b judge uses the same VRAM-pressure profile as the 35B MoE:
    # smaller batches + more retries so the dense 14B's KV cache fits.
    "phi4:14b":                               dict(_JUDGE_HEAVY),
    "qwen3.6-35b-a3b:iq4_xs":                 dict(_JUDGE_HEAVY),
    # qwen3.8-27b-mtp:latest (dense 27B, 14.54 GB IQ4_XS) shares the 35B
    # VRAM-pressure profile: partial offload on a 10 GB card, so smaller
    # batches + more retries. Matching is case-insensitive.
    "qwen3.8-27b-mtp:latest":                 dict(_JUDGE_HEAVY),
    # qwen3.8 9B dense pair (Q4_K_M ~5.8 GB) - light profile: full offload
    # on a 10 GB card at 8192 ctx, same as qwen3.5:9b.
    "empero-qwen3.8-9b:latest":                dict(_JUDGE_LIGHT),
    "empero-qwen3.8-9b-long:latest":           dict(_JUDGE_LIGHT),
    # qwen3.8-27b-nodraft:latest (dense 27B IQ4_XS ~14 GB) - same heavy
    # profile as the -mtp tag: partial offload, smaller batches.
    "qwen3.8-27b-nodraft:latest":              dict(_JUDGE_HEAVY),
    # huihui_ai abliterated 9B (Q4_K_M ~6.6 GB) - light dense-9B profile.
    # Full tag is :9b-q4_K (no trailing M).
    "huihui_ai/qwen3.5-abliterated:9b-q4_K":   dict(_JUDGE_LIGHT),
    # batiai 35B MoE IQ4_XS (~18 GB) - heavy MoE profile like the other
    # 35B entries (sibling tag qwen3.6-35b-a3b:iq4_xs covers the same
    # weights under a different registry name).
    "batiai/qwen3.6-35b:iq4":                  dict(_JUDGE_HEAVY),
}

# Fallback tunings for models not explicitly listed (e.g. future pulls).
_FALLBACK_DISCOVERY_TUNING = {"DISCOVERY_NUM_CTX": 8192}
_FALLBACK_JUDGE_TUNING = dict(_JUDGE_LIGHT)


def tuning_for_role(model: str, role: str) -> dict:
    """Return role-specific tuning dict for *model*.

    *role* is ``"discovery"`` (MODEL) or ``"judge"`` (JUDGE_MODEL).
    Lookup is exact, then case-insensitive. Unknown models return a
    generic fallback that fits a 10 GB card.
    """
    name = str(model or "").strip()
    if not name:
        return {}
    if role == "discovery":
        for table in (DISCOVERY_MODEL_TUNINGS,):
            if name in table:
                return dict(table[name])
            low = name.lower()
            for key, val in table.items():
                if key.lower() == low:
                    return dict(val)
        return dict(_FALLBACK_DISCOVERY_TUNING)
    if role == "judge":
        for table in (JUDGE_MODEL_TUNINGS,):
            if name in table:
                return dict(table[name])
            low = name.lower()
            for key, val in table.items():
                if key.lower() == low:
                    return dict(val)
        return dict(_FALLBACK_JUDGE_TUNING)
    return {}


def discovery_tuning_for(model: str) -> dict:
    return tuning_for_role(model, "discovery")


def judge_tuning_for(model: str) -> dict:
    return tuning_for_role(model, "judge")


# Back-compat: old code imported PRESETS. Keep an empty mapping so
# ``cfg.PRESETS`` access does not crash; the GUI no longer uses it.
PRESETS: dict[str, dict] = {}


# --- Model detection ---------------------------------------------------------
def list_ollama_models() -> tuple[list[str], str | None]:
    """Return installed model names and an optional warning."""
    try:
        proc = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=20)
    except FileNotFoundError:
        return [], "ollama is not on PATH - install it from https://ollama.com/download, then `ollama pull <model>`."
    except Exception as exc:
        return [], f"couldn't run `ollama list`: {exc}"
    if proc.returncode != 0:
        return [], f"`ollama list` exited {proc.returncode}: {proc.stderr.strip()}"
    names: list[str] = []
    for line in proc.stdout.splitlines()[1:]:  # skip the "NAME ID SIZE MODIFIED" header
        line = line.strip()
        if not line:
            continue
        name = line.split()[0]
        if name:
            names.append(name)
    return names, None

def _api_readiness_problem(base_url: str) -> str | None:
    """None when the hosted API is ready, else llm_api's one-line fix.

    Free requests only. The judge model is checked without a second probe.
    """
    import llm_api  # here so the local backends never depend on it

    discovery, judge = active_models()
    problem = llm_api.readiness_problem(base_url, discovery)
    if problem is None and judge != discovery:
        if judge_uses_api():
            problem = llm_api.readiness_problem(
                JUDGE_API_BASE_URL, JUDGE_API_MODEL, probe=False,
                key_env=JUDGE_API_KEY_ENV, url_name="JUDGE_API_BASE_URL",
                model_name="JUDGE_API_MODEL")
        else:
            problem = llm_api.readiness_problem(base_url, judge, probe=False)
    return problem


def llm_is_reachable(base_url: str, timeout: float = 3) -> bool:
    """True only when the active backend's server answers its health endpoint:
    Ollama /api/version, llama-server /health. For api, True when llm_api finds
    no readiness problem (``timeout`` does not apply)."""
    if LLM_BACKEND == "api":
        return _api_readiness_problem(base_url) is None
    try:
        if LLM_BACKEND == "llamacpp":
            response = requests.get(base_url.rstrip("/") + "/health", timeout=timeout)
        else:
            response = requests.get(base_url.rstrip("/") + "/api/version", timeout=timeout)
        response.raise_for_status()
        return True
    except requests.exceptions.RequestException:
        return False


def llm_not_ready_message(base_url: str) -> str:
    if LLM_BACKEND == "api":
        problem = _api_readiness_problem(base_url) or "the readiness check failed; try again."
        return (
            f"The hosted API is not ready: {problem}\n"
            "Close the RunAll GUI, fix this (API settings and key are in ConfigurePogEngine.bat), "
            "then run 6_RunAllSteps.bat again."
        )
    if LLM_BACKEND == "llamacpp":
        return (
            f"llama-server is not active at {base_url}.\n"
            "Close the RunAll GUI, launch llama-server (double-click Start_LlamaServer.bat "
            "in the VOD folder, or run it from the install folder), wait for it to finish "
            "starting, then run 6_RunAllSteps.bat again."
        )
    return ollama_not_ready_message(base_url)


def ollama_base_url(url: str) -> str:
    """Strip the /api/... path off an Ollama endpoint to get the server base."""
    return url.split("/api/", 1)[0]


def ollama_is_reachable(base_url: str, timeout: float = 3) -> bool:
    """True only when the Ollama server answers /api/version."""
    try:
        response = requests.get(base_url.rstrip("/") + "/api/version", timeout=timeout)
        response.raise_for_status()
        return True
    except requests.exceptions.RequestException:
        return False


def ollama_not_ready_message(base_url: str) -> str:
    return (
        f"Ollama is not active at {base_url}.\n"
        "Close the RunAll GUI, launch Ollama manually, wait for it to finish "
        "starting, then run 6_RunAllSteps.bat again."
    )


# --- Model-load memory pre-flight ---------------------------------------------
# A partially-offloaded multi-GB load needs free RAM AND free VRAM; when
# either is short the load dies with a cryptic allocation error mid-warmup.
# Shared by the analyzer's stage pre-flight (ensure_ollama_model_ready) and
# the configurator's model-selection warning.

MODEL_LOAD_HEADROOM_GB = 2.0  # KV/compute buffers on top of the weights


def memory_status_gb() -> tuple[float, float]:
    """(available system RAM GB, total RAM GB) via GlobalMemoryStatusEx."""
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemStatus()
        stat.dwLength = ctypes.sizeof(_MemStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return stat.ullAvailPhys / 2**30, stat.ullTotalPhys / 2**30
    except Exception:
        pass
    return 0.0, 0.0


def free_vram_gb() -> float:
    """Free VRAM GB across all NVIDIA GPUs via nvidia-smi; 0.0 otherwise.

    Deliberately NVIDIA-only: the only other Windows-readable source,
    Win32_VideoController.AdapterRAM, is a uint32 that cannot hold modern
    cards (a 16 GB 9070XT reports garbage there), so there is no trustworthy
    AMD fallback. On AMD the memory pre-flight below goes RAM-only, which
    errs toward warning early rather than missing a real shortfall - and the
    load is attempted regardless, so a wrong-zero never blocks anything."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        return sum(float(line) for line in out.stdout.split() if line.strip().isdigit()) / 1024
    except Exception:
        return 0.0


def ollama_model_size_gb(model_name: str) -> float | None:
    """On-disk size of an installed Ollama model (GiB); None when not found.

    All sizes are collected into a dict before the lookup, so /api/tags
    ordering can never decide which sibling answers: the old first-match
    loop returned qwen3.5:35b-a3b-q4_K_M (22.2 GB) for a configured
    qwen3.5:9b-q4_K_M (6.1 GB) purely because the 35B was listed first,
    firing a false memory warning on every load. Matching is exact,
    case-insensitively (tags are case-sensitive in Ollama; a case typo
    between config and pull should not silently fall back); a name
    without a tag also matches its :latest. No family fallback at all.
    """
    try:
        response = requests.get(ollama_base_url(OLLAMA_URL).rstrip("/") + "/api/tags", timeout=5)
        response.raise_for_status()
    except Exception:
        return None
    wanted = str(model_name).strip().lower()
    sizes: dict[str, float] = {}
    for model in response.json().get("models", []):
        name = str(model.get("name", "")).strip().lower()
        size = model.get("size")
        if name and isinstance(size, (int, float)):
            sizes[name] = size / 2**30
    if wanted in sizes:
        return sizes[wanted]
    if ":" not in wanted:
        return sizes.get(wanted + ":latest")
    return None


def model_memory_fit(model_name: str) -> tuple[float, float, float, float] | None:
    """(weights GB, required GB, free RAM GB, free VRAM GB) for a model-load
    pre-flight; None when the model's installed size is unknown.
    required = weights + MODEL_LOAD_HEADROOM_GB; the load fits when
    free RAM + free VRAM covers it. free VRAM reads 0.0 on non-NVIDIA GPUs
    (see free_vram_gb), so on AMD this is effectively a RAM-only check."""
    weights_gb = ollama_model_size_gb(model_name)
    if weights_gb is None:
        return None
    avail_ram_gb, _total_ram = memory_status_gb()
    return weights_gb, weights_gb + MODEL_LOAD_HEADROOM_GB, avail_ram_gb, free_vram_gb()


# --- Save-back ---------------------------------------------------------------
# Rewrite only the default literal on definitions listed in EDITABLE_PARAMS.
# The source file is replaced atomically so a failed write cannot leave a
# partial configuration behind.
def _coerce_for_write(kind: str, value):
    """Return the source literal for a registry value."""
    if kind == "bool":
        return "True" if value else "False"
    if kind == "int":
        return str(int(value)) if value not in (None, "") else "0"
    if kind == "float":
        return repr(float(value)) if value not in (None, "") else "0.0"
    if value in (None, ""):
        return "None"
    return f'"{value}"'


def _phrase_defaults_source(value, indent: str, newline: str) -> str:
    raw_phrases = value.splitlines() if isinstance(value, str) else (value or [])
    phrases: list[str] = []
    seen: set[str] = set()
    for raw_phrase in raw_phrases:
        phrase = str(raw_phrase).strip()
        key = phrase.casefold()
        if phrase and key not in seen:
            phrases.append(phrase)
            seen.add(key)
    rows = "".join(f"{indent}    {phrase!r},{newline}" for phrase in phrases)
    return f"{indent}DEFAULT_HYPE_PHRASES = [{newline}{rows}{indent}]{newline}"


def apply_config_values(values: dict, file_path: str | None = None) -> tuple[bool, str]:
    """Write the supplied defaults to the config file.

    Only keys present in ``values`` are changed. The two definitions that do
    not use the standard helper-call form are handled separately below.
    """
    path = Path(file_path) if file_path else Path(__file__).resolve()
    source = path.read_text(encoding="utf-8")
    newline = "\r\n" if "\r\n" in source else "\n"
    changed = 0
    touched: set[str] = set()

    if "HYPE_PHRASES" in values:
        phrase_block = re.compile(
            r"(?ms)^DEFAULT_HYPE_PHRASES\s*=\s*\[.*?^\]\s*(?:\r?\n|$)"
        )
        replacement = _phrase_defaults_source(values["HYPE_PHRASES"], "", newline)
        new_source, replacements = phrase_block.subn(replacement, source, count=1)
        if replacements:
            touched.add("HYPE_PHRASES")
            if new_source != source:
                changed += 1
            source = new_source

    lines = source.splitlines(keepends=True)

    env_to_param = {param["env"]: param for param in EDITABLE_PARAMS}
    keys_in_values = set(values.keys())

    helper_alt = r'(?:os\.environ\.get|_env_int|_env_float|_env_bool)'
    nested_default = r'[^()]*(?:\([^()]*\)[^()]*)*'
    lhs_pat = re.compile(r'^(\s*)([A-Za-z_][A-Za-z0-9_]*)(\s*=\s*)')
    helper_pat = re.compile(
        r'(' + helper_alt + r'\(\s*"([^"]+)"\s*,\s*)(' + nested_default + r')(\))'
    )
    editable_keys = {param["key"] for param in EDITABLE_PARAMS}

    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith("#"):
            continue

        # These definitions do not use the standard helper-call form.
        if stripped.startswith("EMOTION_ENABLED =") and "EMOTION_ENABLED" in keys_in_values:
            new_val = "True" if values.get("EMOTION_ENABLED") else "False"
            match = re.match(r'^(\s*EMOTION_ENABLED\s*=\s*).*?(\r?\n)$', line)
            if match:
                new_line = f'{match.group(1)}{new_val}{match.group(2)}'
                if new_line != line:
                    lines[i] = new_line
                    changed += 1
                touched.add("EMOTION_ENABLED")
            continue

        if stripped.startswith("VOCAL_ISOLATION_SEGMENT_SECONDS =") and "VOCAL_ISOLATION_SEGMENT_SECONDS" in keys_in_values:
            raw_value = values.get("VOCAL_ISOLATION_SEGMENT_SECONDS", "")
            text = raw_value.strip() if isinstance(raw_value, str) else str(raw_value).strip()
            literal = "None" if text in ("", "0", "None", "none") else f'"{text}"'
            match = re.match(
                r'^(\s*VOCAL_ISOLATION_SEGMENT_SECONDS\s*=\s*).*?(\r?\n)?$',
                line,
            )
            if match:
                new_line = (
                    f'{match.group(1)}os.environ.get("VOCAL_ISOLATION_SEGMENT_SECONDS") '
                    f'or {literal}{match.group(2)}'
                )
                if new_line != line:
                    lines[i] = new_line
                    changed += 1
                touched.add("VOCAL_ISOLATION_SEGMENT_SECONDS")
            continue

        # The helper call may be wrapped in another expression.
        assignment = lhs_pat.match(line)
        if not assignment:
            continue
        var_name = assignment.group(2)
        if var_name not in editable_keys:
            continue
        if var_name not in keys_in_values:
            continue
        helper_match = helper_pat.search(line, assignment.end())
        if not helper_match:
            continue
        call_prefix, env_name, _, close_paren = helper_match.groups()
        param = env_to_param.get(env_name)
        if param is None or param["key"] != var_name:
            continue
        new_literal = _coerce_for_write(param["kind"], values.get(param["key"]))
        new_line = (
            line[:helper_match.start()]
            + call_prefix
            + new_literal
            + close_paren
            + line[helper_match.end():]
        )
        if new_line != line:
            lines[i] = new_line
            changed += 1
        touched.add(param["key"])

    # Report params the caller asked for but we couldn't find a line for.
    requested = keys_in_values & {param["key"] for param in EDITABLE_PARAMS}
    skipped = sorted(requested - touched)

    if changed == 0:
        if not requested:
            return True, "Nothing to do - no editable params in the request."
        if not touched:
            return False, f"Couldn't rewrite any of {len(skipped)} parameter(s): {', '.join(skipped)}. The config file structure may have changed."
        return True, "No changes needed - values already match the file."

    new_source = "".join(lines)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(new_source, encoding="utf-8")
    os.replace(temp_path, path)
    skipped_text = f" Skipped ({len(skipped)}): {', '.join(skipped)}." if skipped else ""
    return True, f"Updated {changed} parameter(s) in {path.name}.{skipped_text}"

