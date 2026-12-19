# SPDX-License-Identifier: MIT
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hidden_ink_reader import (DatasetBuilder, Sample, StreamingReader,
                               TemplateBank, evaluate, load_trajectory,
                               read_trajectory, recognize_character, replay_svg,
                               segment_strokes, synthesize)
from hidden_ink_reader.core import (correct_word, dtw, group_characters,
                                    infer_down, levenshtein, normalize,
                                    resample, smooth, trajectory_summary,
                                    velocities)
from hidden_ink_reader.openai_adapter import (ConsentRequired, build_payload,
                                              estimate_cost,
                                              estimate_request_cost,
                                              frame_to_data_url, parse_response,
                                              read_with_astra)


class TestLoading(unittest.TestCase):
    def test_list_dicts(self):
        s = load_trajectory([{"t": 0, "x": 1, "y": 2}, {"t": 1, "x": 3, "y": 4}])
        self.assertEqual(len(s), 2); self.assertEqual(s[1].x, 3)

    def test_json_text(self):
        s = load_trajectory('[{"x":0,"y":0},{"x":1,"y":1}]')
        self.assertEqual(len(s), 2)

    def test_csv_text(self):
        s = load_trajectory("t,x,y,pressure,down\n0,0,0,0.6,1\n1,1,1,0,0\n")
        self.assertTrue(s[0].down); self.assertFalse(s[1].down)

    def test_csv_missing_xy(self):
        with self.assertRaises(ValueError):
            load_trajectory("a,b\n1,2\n")

    def test_tuples(self):
        self.assertEqual(len(load_trajectory([(0, 0), (1, 1)])), 2)
        self.assertEqual(load_trajectory([(5, 1, 2)])[0].t, 5)

    def test_landmark_nested(self):
        s = load_trajectory([{"t": 0, "pen_tip": {"x": 0.5, "y": 0.5, "z": -0.1}}])
        self.assertEqual(s[0].x, 0.5); self.assertEqual(s[0].z, -0.1)

    def test_dict_wrapper(self):
        self.assertEqual(len(load_trajectory({"samples": [{"x": 0, "y": 0}]})), 1)

    def test_sorted_by_time(self):
        s = load_trajectory([{"t": 2, "x": 2, "y": 0}, {"t": 1, "x": 1, "y": 0}])
        self.assertEqual(s[0].t, 1)


class TestGeometry(unittest.TestCase):
    def test_resample_count(self):
        self.assertEqual(len(resample([(0, 0), (1, 1)], 32)), 32)

    def test_resample_single(self):
        self.assertEqual(len(resample([(1, 1)], 8)), 8)

    def test_normalize_unit_box(self):
        pts = normalize([(10, 10), (20, 30), (30, 10)])
        self.assertTrue(all(-0.01 <= x <= 1.01 and -0.01 <= y <= 1.01 for x, y in pts))

    def test_dtw_identical_zero(self):
        pts = normalize([(0, 0), (1, 1), (2, 0)])
        self.assertAlmostEqual(dtw(pts, pts), 0.0)

    def test_dtw_empty_inf(self):
        self.assertEqual(dtw([], [(0, 0)]), float("inf"))

    def test_smooth_reduces_jitter(self):
        samples = [Sample(i, i, 10 if i % 2 else -10) for i in range(9)]
        smoothed = smooth(samples, 3)
        self.assertLess(max(abs(s.y) for s in smoothed), 10)

    def test_velocities(self):
        v = velocities([Sample(0, 0, 0), Sample(1, 3, 4)])
        self.assertAlmostEqual(v[1], 5.0)


class TestSegmentation(unittest.TestCase):
    def test_pen_up_split(self):
        samples = synthesize("AB")
        self.assertEqual(len(segment_strokes(samples)), 2)

    def test_pressure_inference(self):
        samples = [Sample(0, 0, 0, pressure=0.9), Sample(1, 1, 0, pressure=0.0),
                   Sample(2, 2, 0, pressure=0.9), Sample(3, 3, 0, pressure=0.9)]
        self.assertEqual(infer_down(samples), [True, False, True, True])

    def test_time_gap_split(self):
        samples = [Sample(0, 0, 0), Sample(0.1, 0.1, 0),
                   Sample(2.0, 1, 0), Sample(2.1, 1.1, 0)]
        self.assertEqual(len(segment_strokes(samples)), 2)

    def test_group_characters(self):
        strokes = segment_strokes(synthesize("HELLO"))
        self.assertEqual(len(group_characters(strokes)), 5)

    def test_empty(self):
        self.assertEqual(segment_strokes([]), [])


class TestRecognition(unittest.TestCase):
    def test_hello(self):
        self.assertEqual(read_trajectory(synthesize("HELLO", jitter=0.01)).text, "HELLO")

    def test_two_words(self):
        self.assertEqual(read_trajectory(synthesize("TRUE NORTH", jitter=0.01)).text,
                         "TRUE NORTH")

    def test_digits(self):
        self.assertEqual(read_trajectory(synthesize("2026", jitter=0.01)).text, "2026")

    def test_bangla_digits(self):
        self.assertEqual(read_trajectory(synthesize("১২৩", jitter=0.01)).text, "১২৩")

    def test_bangla_letter(self):
        r = read_trajectory(synthesize("ক", jitter=0.005), charset="bn")
        self.assertEqual(r.text, "ক")

    def test_confidence_range(self):
        r = read_trajectory(synthesize("CODE", jitter=0.01))
        self.assertTrue(0 < r.mean_confidence <= 1)

    def test_alternatives_present(self):
        r = recognize_character([(0, 1), (0.5, 0), (1, 1)])
        self.assertTrue(r.alternatives)

    def test_unknown_scribble(self):
        import random
        rng = random.Random(1)
        pts = [(rng.random(), rng.random()) for _ in range(60)]
        r = recognize_character(pts, unknown_threshold=0.05)
        self.assertTrue(r.unknown); self.assertEqual(r.char, "?")

    def test_charset_en_excludes_bangla(self):
        bank = TemplateBank("en")
        self.assertNotIn("ক", bank.labels()); self.assertIn("A", bank.labels())

    def test_charset_digits(self):
        bank = TemplateBank("digits")
        self.assertIn("৫", bank.labels()); self.assertNotIn("A", bank.labels())

    def test_template_bank_roundtrip(self):
        bank = TemplateBank.from_json(TemplateBank("en").to_json())
        self.assertIn("Z", bank.labels())

    def test_hidden_mode_flag(self):
        self.assertTrue(read_trajectory(synthesize("YES")).hidden_mode)


class TestDictionary(unittest.TestCase):
    def test_levenshtein(self):
        self.assertEqual(levenshtein("HELLO", "HELLO"), 0)
        self.assertEqual(levenshtein("HELO", "HELLO"), 1)

    def test_correct_word(self):
        self.assertEqual(correct_word("HELO"), ("HELLO", True))

    def test_known_word_unchanged(self):
        self.assertEqual(correct_word("DHAKA"), ("DHAKA", False))

    def test_short_word_unchanged(self):
        self.assertEqual(correct_word("AB"), ("AB", False))


class TestStreamingReplay(unittest.TestCase):
    def test_streaming_dhaka(self):
        reader = StreamingReader()
        reader.feed_many(synthesize("DHAKA"))
        reader.flush()
        self.assertEqual(reader.text, "DHAKA")

    def test_streaming_empty_flush(self):
        self.assertIsNone(StreamingReader().flush())

    def test_replay_svg_animated(self):
        svg = replay_svg(synthesize("HI"), title="Hidden ink: HI")
        self.assertIn("<animate", svg); self.assertIn("#0A1F44", svg)
        self.assertIn("#C9A227", svg)

    def test_replay_escapes_title(self):
        self.assertIn("&lt;", replay_svg(synthesize("A"), title="<x>"))


class TestDatasetEval(unittest.TestCase):
    def test_consent_required(self):
        with self.assertRaises(PermissionError):
            DatasetBuilder().add("A", synthesize("A"))

    def test_jsonl_roundtrip(self):
        ds = DatasetBuilder()
        ds.add("A", synthesize("A"), consent=True)
        ds2 = DatasetBuilder.from_jsonl(ds.to_jsonl())
        self.assertEqual(ds2.rows[0]["label"], "A")

    def test_evaluate_accuracy(self):
        ds = DatasetBuilder()
        for ch in "ABCDEFGH0123":
            ds.add(ch, synthesize(ch, jitter=0.01, seed=ord(ch)), consent=True)
        report = evaluate(ds)
        self.assertGreaterEqual(report["accuracy"], 0.9)
        self.assertEqual(report["total"], 12)

    def test_train_bank(self):
        ds = DatasetBuilder()
        ds.add("A", synthesize("A"), consent=True)
        bank = ds.train_bank("en")
        self.assertGreater(len(bank.templates["A"]), 1)

    def test_trajectory_summary(self):
        s = trajectory_summary(synthesize("HI"))
        self.assertEqual(s["strokes"], 2); self.assertGreater(s["samples"], 10)


class TestAstraAdapter(unittest.TestCase):
    def test_consent_gate(self):
        with self.assertRaises(ConsentRequired):
            read_with_astra(synthesize("HI"))

    def test_dry_run_no_key(self):
        out = read_with_astra(synthesize("HI"), consent=True, dry_run=True)
        self.assertTrue(out["dry_run"]); self.assertEqual(out["model"], "gpt-6.3-astra")

    def test_mock_transport(self):
        def fake(payload, key):
            self.assertEqual(payload["model"], "gpt-6.3-astra")
            return {"output_text": json.dumps(
                        {"text": "HELLO", "confidence": 0.9, "alternatives": [],
                         "characters": []}),
                    "usage": {"input_tokens": 10000, "output_tokens": 200}}
        out = read_with_astra(synthesize("HELLO"), consent=True, transport=fake)
        self.assertEqual(out["text"], "HELLO")
        self.assertAlmostEqual(out["cost"]["usd"], 0.088, places=4)

    def test_missing_key_raises(self):
        import os
        old = os.environ.pop("OPENAI_API_KEY", None)
        try:
            with self.assertRaises(RuntimeError):
                read_with_astra(synthesize("HI"), consent=True)
        finally:
            if old:
                os.environ["OPENAI_API_KEY"] = old

    def test_cost_standard(self):
        c = estimate_cost(100_000, 100_000)  # $8/$40 per 1M standard tier
        self.assertAlmostEqual(c["usd"], 4.8)

    def test_cost_long_context(self):
        c = estimate_cost(300_000, 1000)
        self.assertTrue(c["long_context"]); self.assertEqual(c["rates_per_1m"]["input"], 16.0)

    def test_cost_cached(self):
        c = estimate_cost(100_000, 0, cached_tokens=100_000)
        self.assertAlmostEqual(c["usd"], 0.04)

    def test_estimate_request_cost(self):
        self.assertGreater(estimate_request_cost(12)["usd"], 0)

    def test_build_payload_frames(self):
        payload = build_payload(synthesize("HI"), frames=[b"\xff\xd8fakejpeg"])
        parts = payload["input"][0]["content"]
        self.assertEqual(parts[1]["type"], "input_image")
        self.assertTrue(parts[1]["image_url"].startswith("data:image/jpeg;base64,"))

    def test_frame_data_url_passthrough(self):
        self.assertEqual(frame_to_data_url("data:image/png;base64,AA"),
                         "data:image/png;base64,AA")

    def test_parse_non_json(self):
        out = parse_response({"output_text": "HELLO"})
        self.assertEqual(out["text"], "HELLO"); self.assertEqual(out["confidence"], 0.0)

    def test_parse_output_items(self):
        out = parse_response({"output": [{"content": [
            {"type": "output_text", "text": '{"text": "YES", "confidence": 0.8}'}]}]})
        self.assertEqual(out["text"], "YES")


if __name__ == "__main__":
    unittest.main()
