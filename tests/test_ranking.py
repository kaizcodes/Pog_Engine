"""Judge ranking and audio-scan selection. No model, network or VOD needed.

Run from the repo root: python -m unittest tests.test_ranking
"""

import contextlib
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analyze_highlights_emotion as analyzer


def make_pool(size):
    """Candidates whose pre-judge score says nothing about their real quality."""
    pool = []
    for i in range(size):
        pool.append({
            "Timestamp": f"{i // 3600:02d}:{i // 60 % 60:02d}:{i % 60:02d}",
            "Title": f"candidate {i}", "Reason": "r", "Score": 5 + i % 4,
            "Quality": (i * 37) % size,
        })
    return pool


def perfect_judge(group, keep_n, *_args, **_kwargs):
    best_first = sorted(group, key=lambda h: h["Quality"], reverse=True)[:keep_n]
    return [dict(h, JudgeScore=7, Score=7) for h in best_first]


class JudgeRankingTest(unittest.TestCase):
    def rank(self, pool, judge, top_n=50, batch=20, rounds=3):
        self.groups = []

        def recording_judge(group, *args, **kwargs):
            self.groups.append([h["Timestamp"] for h in group])
            return judge(group, *args, **kwargs)

        self.printed = io.StringIO()
        with mock.patch.object(analyzer, "run_judge_batch", recording_judge), \
                mock.patch.object(analyzer, "JUDGE_ROUNDS", rounds, create=True), \
                contextlib.redirect_stdout(self.printed):
            return analyzer.run_judge_tournament(
                pool, "", top_n, judge_batch_size=batch, transcript_blocks_by_part={})

    def test_every_highlight_is_ranked_by_the_judge(self):
        result = self.rank(make_pool(100), perfect_judge)
        self.assertEqual(len(result), 50)
        self.assertEqual(sum("JudgeScore" in h for h in result), 50)

    def test_top_50_follows_the_judge_not_the_earlier_score(self):
        result = self.rank(make_pool(100), perfect_judge)
        self.assertGreaterEqual(sum(h["Quality"] >= 50 for h in result), 45)

    def test_groups_fit_the_batch_size_and_cover_the_pool_each_round(self):
        pool = make_pool(45)
        self.rank(pool, perfect_judge, batch=20)
        self.assertEqual([len(g) for g in self.groups], [15] * 9)
        everyone = sorted(h["Timestamp"] for h in pool)
        for start in (0, 3, 6):
            self.assertEqual(sorted(sum(self.groups[start:start + 3], [])), everyone)

    def test_same_candidates_give_the_same_result(self):
        self.assertEqual(self.rank(make_pool(100), perfect_judge), self.rank(make_pool(100), perfect_judge))

    def test_one_unreadable_reply_does_not_cost_the_group_its_ranking(self):
        calls = []

        def judge(group, *args, **kwargs):
            calls.append(1)
            return [] if len(calls) == 2 else perfect_judge(group, *args, **kwargs)

        result = self.rank(make_pool(100), judge)
        self.assertEqual(sum("JudgeScore" in h for h in result), 50)

    def test_error_keeps_the_verdicts_already_paid_for(self):
        calls = []

        def judge(group, *args, **kwargs):
            calls.append(1)
            if len(calls) > 7:
                raise RuntimeError("server went away")
            return perfect_judge(group, *args, **kwargs)

        result = self.rank(make_pool(100), judge)
        self.assertEqual(len(calls), 8)  # stops asking a dead server
        self.assertEqual(sum("JudgeScore" in h for h in result), 50)

    def test_without_any_verdict_the_earlier_score_decides(self):
        result = self.rank(make_pool(100), lambda *a, **k: [])
        scores = [h["Score"] for h in result]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertIn("50 got no readable verdict", self.printed.getvalue())

    def test_left_out_rows_rank_last(self):
        result = self.rank(make_pool(40), lambda g, n, *a, **k: perfect_judge(g, n)[:len(g) // 2], top_n=40)
        self.assertGreater(min(h["Quality"] for h in result[:10]), 20)
        self.assertEqual(len(result), 40)

    def test_small_and_odd_inputs(self):
        self.assertEqual(self.rank([], perfect_judge), [])
        self.assertEqual(len(self.rank(make_pool(1), perfect_judge)), 1)
        self.assertEqual(len(self.groups), 1)
        self.assertEqual(len(self.rank(make_pool(7), perfect_judge, batch=1)), 7)


class TakeBestTest(unittest.TestCase):
    def test_ties_at_the_cut_are_spread_over_the_stream(self):
        # Discovery first, then audio peaks, each in time order: as the pipeline builds it.
        pool = [{"Timestamp": f"{h:02d}:{m:02d}:00", "Score": 6} for h in range(5) for m in range(40)]
        pool += [{"Timestamp": f"04:{m:02d}:30", "Score": 9} for m in range(10)]
        best = analyzer.take_best(pool, 60)
        self.assertEqual([h["Score"] for h in best], [9] * 10 + [6] * 50)
        self.assertEqual([sum(h["Timestamp"].startswith(f"{hour:02d}") for h in best[10:]) for hour in range(5)], [10] * 5)

    def test_no_candidate_is_taken_twice_or_lost(self):
        pool = make_pool(37)
        for size in (0, 1, 5, 36, 37, 100):
            with self.subTest(size=size):
                best = analyzer.take_best(pool, size)
                self.assertEqual(len({h["Timestamp"] for h in best}), min(size, 37))
                self.assertEqual([h["Score"] for h in best], sorted((h["Score"] for h in pool), reverse=True)[:size])


class AudioScanTest(unittest.TestCase):
    HOP = 2.0

    def scan(self, peaks, existing=(), cap=10, hours=5):
        """peaks: {second: strength}. Returns the kept seconds, in output order."""
        hops = int(hours * 3600 / self.HOP)
        times = np.arange(hops) * self.HOP
        composite = np.zeros(hops)
        for second, strength in peaks.items():
            composite[int(second / self.HOP)] = strength
        series = (times, composite, composite, composite)
        librosa = types.SimpleNamespace(load=lambda *a, **k: (np.zeros(4), 16000))
        titled = []

        def keep_titles(raw, *_args):
            titled.extend(raw)
            return raw

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.dict(sys.modules, {"librosa": librosa}), \
                mock.patch.object(analyzer, "find_mic_wav", lambda f: "mic.wav"), \
                mock.patch.object(analyzer, "compute_audio_arousal_series", lambda *a: series), \
                mock.patch.object(analyzer, "title_audio_candidates", keep_titles), \
                mock.patch.object(analyzer, "AUDIO_SCAN_MAX_CANDIDATES", cap), \
                contextlib.redirect_stdout(io.StringIO()):
            analyzer.find_audio_scan_candidates(
                folder, [{"Timestamp": analyzer.format_plain_seconds(s)} for s in existing], {})
        return [analyzer.timestamp_to_seconds(c["Timestamp"]) for c in titled]

    def test_strong_peaks_late_in_the_stream_are_kept(self):
        early = {60 * i: 1.5 for i in range(1, 25)}
        late = {4 * 3600 + 60 * i: 4.0 for i in range(1, 11)}
        self.assertEqual(self.scan({**early, **late}), sorted(late))

    def test_output_stays_in_time_order(self):
        kept = self.scan({600 * i: 1.5 + (i * 7) % 5 for i in range(1, 25)})
        self.assertEqual(len(kept), 10)
        self.assertEqual(kept, sorted(kept))

    def test_peaks_next_to_a_known_highlight_do_not_use_up_the_cap(self):
        known = {600 * i: 9.0 for i in range(1, 9)}
        new = {600 * i + 300: 2.0 for i in range(1, 11)}
        self.assertEqual(self.scan({**known, **new}, existing=known), sorted(new))


if __name__ == "__main__":
    unittest.main()
