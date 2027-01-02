import json
import math
from unittest.mock import patch

import numpy as np
import pytest

from mbench.aggregators.mean import MeanAggregator
from mbench.core.item import ArtifactRef, EvaluationItem, Media, VideoRef
from mbench.core.pipeline import run_eval
from mbench.metrics.judge import TriggerJudgeResult
from mbench.metrics.lighting_return_anchor import frame_fingerprint
from mbench.metrics.spatial_3d_return import SpatialArtifactError, score_pair, score_video
from mbench.metrics.spatial_return_metric import Spatial3DReturnMetric, TSpatial3DReturnMetric


def test_return_pair_requires_bidirectional_visibility_and_spatial_support():
    depth = np.ones((96, 128), dtype=np.float32)
    k = np.array([[100., 0, 64], [0, 100, 48], [0, 0, 1]])
    pose = np.eye(4)[:3]
    points = np.array([[10., 10.], [60, 12], [30, 40], [80, 50], [105, 72]])
    same = score_pair(points, points, depth, depth, k, k, pose, pose)
    assert same["world3d_norm"] == pytest.approx(0)
    assert same["num_visible_3d"] == 5

    # One point behind the observed surface in either view invalidates this pair.
    behind = depth.copy()
    behind[10, 10] = 2
    occluded = score_pair(points, points, depth, behind, k, k, pose, pose)
    assert occluded["num_visible_3d"] == 4
    assert occluded["world3d_norm"] is None

    clustered = np.array([[1., 1.], [2, 2], [3, 3], [4, 4], [5, 5]])
    unsupported = score_pair(clustered, clustered, depth, depth, k, k, pose, pose)
    assert unsupported["num_visible_3d"] == 5
    assert unsupported["num_visible_grid_cells"] == 1
    assert unsupported["world3d_norm"] is None


def test_video_scores_mean_of_supported_pairs_and_rejects_a_misaligned_artifact(tmp_path):
    pytest.importorskip("cv2")
    frames = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(32)]
    indices = list(range(32))
    path = tmp_path / "geometry.npz"
    np.savez(
        path,
        depth=np.ones((32, 48, 64), dtype=np.float32),
        intrinsics=np.repeat(np.eye(3)[None], 32, axis=0),
        extrinsics=np.repeat(np.eye(4)[None, :3], 32, axis=0),
        source_frame_indices=indices,
        source_frame_fingerprints=[frame_fingerprint(frame) for frame in frames],
    )
    # Distinct pair errors distinguish the arithmetic mean from a percentile.
    values = [{"world3d_norm": v} for v in (0.1, 0.5, 0.9, None, 1.5)]
    with patch("mbench.metrics.spatial_3d_return.sample_bgr_frames", return_value=(frames, indices)):
        with patch("mbench.metrics.spatial_3d_return.score_pair", side_effect=values):
            result = score_video("dummy.mp4", str(path))
        assert result["mean_return_error"] == pytest.approx(0.75)
        assert result["num_valid_pairs"] == 4
        pairs = [(p["frame_a"], p["frame_b"]) for p in result["pair_details"]]
        assert len(pairs) == len({a for a, b in pairs}) == len({b for a, b in pairs}) == 5
        assert all(a < 8 and b >= 24 for a, b in pairs)
        frames[0][0, 0, 0] = 1
        with pytest.raises(SpatialArtifactError, match="do not match"):
            score_video("dummy.mp4", str(path))


def _item(item_id, *, model="model", artifact=True):
    return EvaluationItem(
        item_id=item_id, model_id=model, media=Media(videos=[VideoRef(f"{item_id}.mp4")]),
        artifacts={"spatial_3d_return_da3": ArtifactRef("spatial_3d_return_da3", f"{item_id}.npz")}
        if artifact else {},
    )


def _geometry(mean):
    return {"mean_return_error": mean, "num_valid_pairs": int(mean is not None),
            "num_candidate_pairs": 5, "pair_details": []}


def test_text_summary_counts_triggers_and_geometry_separately(tmp_path):
    metric = TSpatial3DReturnMetric()
    items = [_item("valid"), _item("no_pairs"), _item("not_triggered", artifact=False)]
    labels = {("model", item.item_id): TriggerJudgeResult(
        score=float(i < 2), triggered=i < 2, metadata={"trigger_mode": "cached"}
    ) for i, item in enumerate(items)}
    with patch("mbench.metrics.spatial_return_metric.score_video",
               side_effect=[_geometry(0.8), _geometry(None)]) as score:
        result = run_eval(items, [metric], MeanAggregator(), tmp_path,
                          metric_kwargs={"spatial_trigger_labels": labels})
    assert score.call_count == 2
    rows = (tmp_path / "metrics" / metric.name / "items.jsonl").read_text(encoding="utf-8").splitlines()
    valid, unsupported, untriggered = map(json.loads, rows)
    r = math.exp(-0.8)
    assert valid["scores"]["score"] == pytest.approx(r)
    assert valid["scores"]["score_raw"] == pytest.approx(0.8)
    assert "score" not in unsupported["scores"]
    assert "score" not in untriggered["scores"]
    summary = result[metric.name]["results"]["model"]
    assert summary["scores"] == pytest.approx({
        "score": r, "trigger_coverage": 2 / 3, "geometry_coverage": 1 / 2,
        "effective_coverage": 1 / 3, "m_score": 2 * r / 3 / (r + 1 / 3),
    })


def test_action_has_no_judge_and_technical_failures_do_not_publish_m_score(tmp_path):
    metric = Spatial3DReturnMetric()
    items = [_item("missing", artifact=False), _item("no_pairs", model="other")]
    with patch("mbench.metrics.trigger.judge_vlm_trigger_for_item", side_effect=AssertionError), \
         patch("mbench.metrics.spatial_return_metric.score_video", return_value=_geometry(None)):
        result = run_eval(items, [metric], MeanAggregator(), tmp_path)
    summary = result[metric.name]["results"]
    assert summary["model"]["n_input_errors"] == 1
    assert "m_score" not in summary["model"]["scores"]
    assert summary["other"]["scores"]["trigger_coverage"] == 1
    assert summary["other"]["scores"]["m_score"] == 0
