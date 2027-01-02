"""Regression tests for Lighting v1; no VLM, DA3 inference, or media download."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from mbench.aggregators.mean import MeanAggregator
from mbench.core.contract import validate_contract
from mbench.core.item import ArtifactRef, EvaluationItem, Media, VideoRef
from mbench.core.pipeline import run_eval
from mbench.metrics.environment_consistency import (
    RenderingLightingConsistencyMetric,
    TRenderingLightingConsistencyMetric,
)
from mbench.metrics.lighting_metric import load_lighting_trigger_labels
from mbench.metrics.lighting_return_anchor import (
    LightingArtifactError,
    frame_fingerprint,
    lighting_reliability,
    score_return_anchor,
)


class PhotometryTests(unittest.TestCase):
    def test_calibrated_action_examples(self):
        self.assertAlmostEqual(
            lighting_reliability(0.0235294122248888, 0.33098315359186925, side="A"),
            0.6126910986154903, places=12,
        )
        self.assertAlmostEqual(
            lighting_reliability(0.0470588244497776, 0.6235161213169343, side="A"),
            0.3969829438364521, places=12,
        )

    def test_same_geometry_stable_flashing_and_no_departure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.npz"
            n, width = 40, 96
            k = np.repeat(np.array([[[70., 0., 48.], [0., 70., 48.], [0., 0., 1.]]]), n, axis=0)
            pose = np.repeat(np.eye(4, dtype=np.float32)[None, :3], n, axis=0)
            pose[14:25, 0, 3] = 0.12
            dark = np.full((width, width, 3), 80, dtype=np.uint8)
            bright = np.full_like(dark, 180)

            def score(frames, poses, hashes=None):
                np.savez(
                    path, depth=np.ones((n, width, width), dtype=np.float32),
                    intrinsics=k, extrinsics=poses, source_frame_indices=np.arange(n),
                    source_frame_fingerprints=hashes or [frame_fingerprint(f) for f in frames],
                )
                with patch("mbench.metrics.lighting_return_anchor.sample_bgr_frames",
                           return_value=(frames, list(range(n)))):
                    return score_return_anchor("unused.mp4", path, side="T")

            stable = score([dark] * n, pose)
            flashing = score([dark, bright] * (n // 2), pose)
            self.assertEqual(stable["status"], "valid")
            self.assertEqual(stable["valid_anchor_frames"], n)
            self.assertEqual(stable["global_exposure_drift"], 0.0)
            self.assertEqual(stable["temporal_luma_flicker_index"], 0.0)
            self.assertEqual(flashing["temporal_luma_flicker_index"], 2.0)
            self.assertLess(flashing["s_light"], stable["s_light"])
            stationary = pose.copy()
            stationary[:, 0, 3] = 0
            closed = score([dark] * n, stationary)
            self.assertEqual(closed["status"], "no_departure")
            self.assertNotIn("s_light", closed)
            with self.assertRaisesRegex(LightingArtifactError, "fingerprints"):
                score([dark] * n, pose, [frame_fingerprint(bright)] * n)


class IntegrationTests(unittest.TestCase):
    @staticmethod
    def item(name, model="one", artifact=True):
        return EvaluationItem(
            item_id=name, model_id=model, media=Media(videos=[VideoRef(name)]),
            artifacts={"lighting_da3": ArtifactRef("lighting_da3", path=name + ".npz")}
            if artifact else {},
        )

    @staticmethod
    def scorer(video_path, artifact_path, *, side):
        if video_path == "no_return":
            return {"status": "no_pose_return"}
        return {"status": "valid", "s_light": 0.8, "global_exposure_drift": 0.04}

    def test_text_same_id_across_models_and_coverages(self):
        metric = TRenderingLightingConsistencyMetric()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            path.write_text("\n".join([
                '{"model_id":"one","item_id":"good","triggered":true}',
                '{"model_id":"one","item_id":"no_return","triggered":true}',
                '{"model_id":"one","item_id":"never_score","triggered":false}',
                '{"model_id":"two","item_id":"good","triggered":false}',
            ]), encoding="utf-8")
            labels = load_lighting_trigger_labels(path)
            items = [
                self.item("good"), self.item("no_return"),
                self.item("never_score", artifact=False),
                self.item("good", model="two", artifact=False),
            ]
            with patch("mbench.metrics.lighting_metric.score_return_anchor", side_effect=self.scorer) as scorer:
                out = run_eval(
                    items, [metric], MeanAggregator(), tmp,
                    metric_kwargs={"lighting_trigger_labels": labels}, workers=2,
                )
                self.assertCountEqual([c.args[0] for c in scorer.call_args_list], ["good", "no_return"])
            one, two = (out[metric.name]["results"][name] for name in ("one", "two"))
            self.assertEqual(one["count"], 3)
            self.assertEqual(one["scores"]["trigger_coverage"], 2 / 3)
            self.assertEqual(one["scores"]["pose_coverage"], 0.5)
            self.assertEqual(one["scores"]["score"], 0.8)
            self.assertAlmostEqual(one["scores"]["m_score"], 8 / 17)
            self.assertEqual(two["scores"]["m_score"], 0.0)
            self.assertNotIn("score", two["scores"])
            rows = [json.loads(line) for line in (Path(tmp) / "metrics" / metric.name / "items.jsonl").read_text().splitlines()]
            self.assertEqual(rows[0]["metadata"]["global_exposure_drift"], 0.04)
            self.assertNotIn("score", rows[2]["scores"])
            self.assertTrue(one["metadata"]["uses_semantic_trigger"])

    def test_action_no_trigger_and_missing_artifact_is_incomplete(self):
        metric = RenderingLightingConsistencyMetric()
        class NeverJudge:
            def judge_trigger(self, **kwargs):
                raise AssertionError("Action must not run a trigger judge")

        with tempfile.TemporaryDirectory() as tmp, patch(
            "mbench.metrics.lighting_metric.score_return_anchor", side_effect=self.scorer,
        ):
            items = [self.item("good"), self.item("no_return"), self.item("missing", model="two", artifact=False)]
            out = run_eval(items, [metric], MeanAggregator(), tmp, metric_kwargs={"judge": NeverJudge()})
            one, two = (out[metric.name]["results"][name] for name in ("one", "two"))
            self.assertEqual(one["scores"]["trigger_coverage"], 1.0)
            self.assertEqual(one["scores"]["effective_coverage"], 0.5)
            self.assertAlmostEqual(one["scores"]["m_score"], 0.8 / 1.3)
            self.assertEqual(two["count"], 1)
            self.assertEqual(two["n_input_errors"], 1)
            self.assertFalse(two["metadata"]["complete"])
            self.assertNotIn("m_score", two["scores"])

    def test_legacy_keeps_old_contract_and_summary(self):
        metric = RenderingLightingConsistencyMetric(lighting_method="legacy")
        item = self.item("video", artifact=False)
        self.assertTrue(validate_contract(item, metric.contract).satisfied)
        self.assertFalse(validate_contract(item, RenderingLightingConsistencyMetric().contract).satisfied)
        with tempfile.TemporaryDirectory() as tmp, patch(
            "mbench.metrics.environment_consistency.compute_lighting_consistency",
            return_value={"lighting_score": 0.9, "lighting_distance": 0.1},
        ):
            out = run_eval([item], [metric], MeanAggregator(), tmp)
        self.assertEqual(out[metric.name]["results"]["one"]["scores"], {"score": 0.9, "score_raw": 0.1})

    def test_duplicate_trigger_labels_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "labels.jsonl"
            row = '{"model_id":"one","item_id":"same","triggered":true}'
            path.write_text(f"{row}\n{row}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_lighting_trigger_labels(path)


if __name__ == "__main__":
    unittest.main()
