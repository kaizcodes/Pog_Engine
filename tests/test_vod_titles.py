"""VOD titles with any character must survive the .bat files.

Runs the generated Step 3 .bat for real, so it needs Windows but no ffmpeg.
Run: python -m unittest discover -s tests -p test_vod_titles.py
"""
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import OrganizeVODAndFixSRT_Emotion as organizer  # noqa: E402

TITLES = (
    "forgot to go live \uff5c !PogEngine !config [v2966574107]",
    "\u65e5\u672c\u8a9e \u0401\u043b\u043a\u0430 \U0001f3ae",
    "100% win 50% rate",
    "Duo & Friends (part 1)",
    "Duo&Friends",
    "plain title",
)


@unittest.skipUnless(os.name == "nt", "the steps are Windows .bat files")
class VodTitleTest(unittest.TestCase):
    def test_step_bat_runs_for_every_title(self):
        for title in TITLES:
            with self.subTest(title=ascii(title)), tempfile.TemporaryDirectory() as folder:
                video = Path(folder) / f"{title}.mp4"
                video.write_bytes(b"not a real video")
                with contextlib.redirect_stdout(io.StringIO()):
                    target = organizer.organize_video(video)
                srt = target / f"{title}_mic.srt"
                srt.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello there\n", encoding="utf-8")
                step = subprocess.run(
                    organizer.step_command(target / "3_FixSRT.bat", str(srt)),
                    env={**os.environ, "RUN_ALL": "1", "PYTHONIOENCODING": "utf-8"},
                    cwd=target, capture_output=True, encoding="utf-8", errors="replace", timeout=60,
                )
                self.assertEqual(step.returncode, 0, step.stdout + step.stderr)
                self.assertNotIn("is not recognized", step.stderr)
                self.assertTrue((target / f"{title}_mic_fixed.srt").exists())

    def test_plain_titles_keep_plain_bat_files(self):
        with tempfile.TemporaryDirectory() as folder:
            for text, expected in (("@echo off\necho hi\n", b"@echo off\r\necho hi\r\n"),
                                   ("@echo off\necho \uff5c\n",
                                    "@echo off\r\nchcp 65001 >nul\r\necho \uff5c\r\n".encode("utf-8"))):
                path = Path(folder) / "step.bat"
                organizer.write_bat(path, text)
                self.assertEqual(path.read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
