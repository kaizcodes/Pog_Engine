"""PipelineRun and the bridge to the HTML window, without opening a window."""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import OrganizeVODAndFixSRT_Emotion as organizer  # noqa: E402
import pog_engine_update  # noqa: E402
import run_all_web  # noqa: E402

COLORS = {"waiting": organizer.GUI_PROGRESS_RED, "background": organizer.GUI_BG}


class RunAllWindowTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def make_run(self):
        run = organizer.PipelineRun(self.folder, "vod")
        self.addCleanup(run.close)
        run.view = run_all_web.WebView(run, COLORS)
        return run

    def test_cells_follow_the_run(self):
        run = self.make_run()
        for event in (("status", (0, "Running")), ("status", (0, "Done")), ("status", (1, "Running"))):
            run.events.put(event)
        run.pump()
        cells = run.view.take()["cells"]
        self.assertEqual(cells["st:0"]["s"], "Done")
        self.assertEqual(cells["mini:0:1c"]["s"], "Done")
        self.assertEqual(cells["sync:0"]["s"], "Running")  # blinks along with step 2
        self.assertEqual(cells["mini:1:2a"]["s"], "Running")
        self.assertEqual(run.view.cell("finish")["s"], "Waiting")
        self.assertEqual(run.view.take(), {})
        run.events.put(("status", (1, "Done")))
        run.pump()
        self.assertEqual(run.view.take()["cells"]["sync:0"]["s"], "Done")

    def test_page_blinks_like_the_classic_window(self):
        source = Path(organizer.__file__).read_text(encoding="utf-8")
        page = run_all_web.PAGE.read_text(encoding="utf-8")
        for name, key in (("RUNNING", "work"), ("FAILED", "bad"), ("DEFAULT", "calm")):
            classic = re.search(rf"GLOW_PHASES_{name} = \(([^)]*)\)", source).group(1)
            ours = re.search(rf"\b{key}:\[([^]]*)\]", page).group(1)
            self.assertEqual([float(x) for x in ours.split(",")], [float(x) for x in classic.split(",")])

    def test_failure_reaches_the_window_and_the_exit_code(self):
        run = self.make_run()
        run.events.put(("status", (1, "Running")))
        run.events.put(("status", (1, "Failed")))
        run.events.put(("failed", "It broke"))
        run.pump()
        changes = run.view.take()
        self.assertEqual(changes["cells"]["mini:1:2a"]["s"], "Failed")
        self.assertEqual((changes["box"]["mode"], changes["box"]["github"]), ("failed", True))
        self.assertEqual(run.exit_code, 1)
        json.dumps(changes)

    def test_finish_lights_only_after_every_step(self):
        run = self.make_run()
        for index in range(len(run.steps)):
            self.assertEqual(run.view.cell("finish")["s"], "Waiting")
            run.events.put(("status", (index, "Done")))
            run.pump()
        self.assertEqual(run.view.cell("finish")["s"], "Done")

    def test_twitch_route_shows_its_own_mini_steps(self):
        (self.folder / "vod_audio_info.json").write_text('{"single_track_mode": true}', encoding="utf-8")
        info = organizer.run_all_page_info(self.make_run(), 0)
        self.assertIn("TWITCH VOD", info["title"])
        self.assertEqual([m["code"] for m in info["steps"][0]["minis"]], ["1A", "1B", "1C", "1D", "1E", "1F", "1G"])
        self.assertTrue(all(m["text"] for step in info["steps"] for m in step["minis"]))

    def test_classic_window_opens_when_the_new_one_cannot(self):
        with mock.patch.object(organizer, "RUN_ALL_WINDOW", "html"), \
                mock.patch.object(run_all_web, "problem", return_value="of a test"), \
                mock.patch.object(organizer.PipelineRun, "start") as start, \
                mock.patch.object(organizer, "run_all_tk", return_value=7) as classic:
            self.assertEqual(organizer.run_all_gui(self.folder, "vod"), 7)
        run = classic.call_args.args[0]
        self.addCleanup(run.close)
        start.assert_not_called()
        self.assertIn("of a test", run.events.get_nowait()[1])

    def test_review_reads_the_ranking_and_finds_the_vod(self):
        run = self.make_run()
        self.assertIsNone(organizer.run_all_review(run))
        results = Path(organizer.step_subdir(self.folder, 5))
        results.mkdir(parents=True, exist_ok=True)
        organizer.write_text_crlf(
            results / "top50_highlights.csv",
            "Rank,Score,Timestamp,Title,Reason,Category\n"
            '1,8,03:34:38,"Hello, chat",Why,Emotion\n2,7,00:00:05,Two,Because,Audio\n',
        )
        self.assertIsNone(organizer.run_all_review(run)["video"])
        for name in ("a_clip.mp4", "vod.mp4"):
            (self.folder / name).write_bytes(b"")
        review = organizer.run_all_review(run)
        self.assertEqual(review["video"].name, "vod.mp4")
        first = review["highlights"][0]
        self.assertEqual((first["rank"], first["at"], first["title"]), (1, 12878, "Hello, chat"))

    def test_only_kept_highlights_reach_the_picked_davinci_file(self):
        run = self.make_run()
        results = Path(organizer.step_subdir(self.folder, 5))
        results.mkdir(parents=True, exist_ok=True)
        header = "Rank,Score,Timestamp,Title,Reason,Category\n"
        ranking = results / "top50_highlights.csv"
        ranking.write_text(
            header + "1,8,00:01:00,One,,Emotion\n2,7,00:02:00,Two,,Audio\n3,6,00:03:00,Three,,Viral\n",
            encoding="utf-8",
        )
        original = self.folder / "top50_markers.edl"
        original.write_text("the full list", encoding="utf-8")
        picked = self.folder / organizer.PICKED_EDL_NAME

        organizer.save_review_choice(run, 1, "reject")
        self.assertFalse(picked.exists())
        organizer.save_review_choice(run, 3, "keep")
        self.assertEqual(organizer.save_review_choice(run, 2, "keep"), 2)
        text = picked.read_text(encoding="utf-8")
        self.assertNotIn("One", text)
        self.assertIn("|C:ResolveColorCyan |M:[Audio] Two (Score 7)", text)
        self.assertIn("|C:ResolveColorYellow |M:[Viral] Three (Score 6)", text)
        self.assertEqual(original.read_text(encoding="utf-8"), "the full list")

        # A new ranking that finds the same moments again keeps the choices.
        ranking.write_text(header + "1,9,00:03:00,Three,,Viral\n2,8,00:01:00,One,,Emotion\n", encoding="utf-8")
        choices = [h["choice"] for h in organizer.run_all_review(run)["highlights"]]
        self.assertEqual(choices, ["keep", "reject"])

        self.assertEqual(organizer.save_review_choice(run, 1, ""), 0)
        self.assertFalse(picked.exists())

    def test_missing_pywebview_is_reported(self):
        with mock.patch.dict(sys.modules, {"webview": None}):
            self.assertIn("pywebview", run_all_web.problem())

    def test_page_is_complete_and_shipped(self):
        page = run_all_web.load_page()
        self.assertIn("data:font/ttf;base64,", page)
        self.assertNotIn("http://", page)
        self.assertNotIn("https://", page)
        for path in (Path(run_all_web.__file__), run_all_web.PAGE, run_all_web.FONT):
            self.assertIn(path.name, pog_engine_update.MANAGED_FILES)


if __name__ == "__main__":
    unittest.main()
