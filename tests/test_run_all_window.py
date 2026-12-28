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
