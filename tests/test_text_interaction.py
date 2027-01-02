"""Regression tests for Text Interaction without checkpoint weights or a GPU."""

import json

import pytest

from mbench.aggregators.mean import MeanAggregator
from mbench.core.item import Annotations, EvaluationItem, Media, PromptSegment, VideoRef
from mbench.core.pipeline import run_eval, validate_items
from mbench.metrics.causal_consistency import TPromptInteractionConsistencyMetric
from mbench.metrics.text_interaction_qwen import parse_stage_ratings


CAPTIONS = ("enter the room", "pan left", "stop", "turn around", "leave")


def _item(tmp_path, item_id, *, model="one", captions=CAPTIONS, subset="causal", video=True):
    path = tmp_path / f"{model}-{item_id}.mp4"
    if video:
        path.write_bytes(b"test input")
    return EvaluationItem(
        item_id=item_id,
        model_id=model,
        media=Media(videos=[VideoRef(str(path))] if video else []),
        annotations=Annotations(prompt_segments=[
            PromptSegment(i, i + 1, caption) for i, caption in enumerate(captions)
        ]),
        metadata={"subset": subset},
    )


class _Scorer:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def score(self, video_path, captions):
        self.calls.append((str(video_path), tuple(captions)))
        return next(self.outputs)


def _rows(tmp_path, metric, file_name):
    path = tmp_path / "metrics" / metric.name / file_name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_scores_each_video_independently_and_aggregates_the_mean(tmp_path):
    metric = TPromptInteractionConsistencyMetric()
    first = _item(tmp_path, "first")
    second = _item(tmp_path, "second")
    irrelevant = _item(tmp_path, "other-subset", subset="environment", video=False)
    scorer = _Scorer([2, 1, 0, 2, 1], [0, 0, 0, 0, 0])
    items = [first, irrelevant, second]
    assert validate_items(items, [metric]) == []
    summary = run_eval(
        items, [metric], MeanAggregator(), tmp_path,
        metric_kwargs={"text_interaction_scorer": scorer},
    )[metric.name]["results"]["one"]

    assert scorer.calls == [
        (first.media.videos[0].path, CAPTIONS),
        (second.media.videos[0].path, CAPTIONS),
    ]
    rows = _rows(tmp_path, metric, "items.jsonl")
    assert [row["item_id"] for row in rows] == ["first", "second"]
    assert len(_rows(tmp_path, metric, "units.jsonl")) == 2
    assert rows[0]["scores"] == {"score": 0.6, "score_raw": 6}
    assert rows[0]["metadata"]["stage_scores"] == [2, 1, 0, 2, 1]
    assert rows[1]["valid"] and rows[1]["scores"]["score"] == 0
    assert summary["scores"]["score"] == pytest.approx(0.3)
    assert summary["scores"]["effective_coverage"] == 1
    assert summary["scores"]["m_score"] == pytest.approx(2 * 0.3 / 1.3)
    assert summary["metadata"]["complete"]


def test_bad_inputs_are_incomplete_but_zero_is_a_publishable_score(tmp_path):
    metric = TPromptInteractionConsistencyMetric()
    scorer = _Scorer([0, 0, 0, 0, 0], [2, 2, 2, 2, 2])
    items = [
        _item(tmp_path, "same"),
        _item(tmp_path, "same", model="two"),
        _item(tmp_path, "no-video", model="two", video=False),
        _item(tmp_path, "blank-caption", model="two", captions=(*CAPTIONS[:-1], " ")),
    ]
    results = run_eval(
        items, [metric], MeanAggregator(), tmp_path,
        metric_kwargs={"text_interaction_scorer": scorer},
    )[metric.name]["results"]
    assert len(scorer.calls) == 2
    rows = _rows(tmp_path, metric, "items.jsonl")
    assert {row["item_id"] for row in rows if not row["valid"]} == {"no-video", "blank-caption"}
    assert results["one"]["metadata"]["complete"]
    assert results["one"]["scores"]["m_score"] == 0
    assert not results["two"]["metadata"]["complete"]
    assert "m_score" not in results["two"]["scores"]


def test_parser_requires_five_complete_stage_ratings():
    assert parse_stage_ratings("RATINGS: 2,0,1,1,2") == [2, 0, 1, 1, 2]
    for output in ("RATINGS: 2,0,1,1", "RATINGS: 2,0,1,1,2,0", "RATINGS: 2,0,1,1,20"):
        with pytest.raises(ValueError):
            parse_stage_ratings(output)
