# Copyright 2026 MBench community. All rights reserved.
# Licensed under the MIT License.

"""The MBench-T absolute Text Interaction metric and Table II aggregation."""

from __future__ import annotations

from collections import defaultdict
from math import fsum
from threading import Lock
from typing import Any

from mbench.core.contract import InputContract
from mbench.core.item import EvaluationItem
from mbench.core.registry import Aggregator, Metric
from mbench.core.result import ItemResult, SummaryResult, UnitResult
from mbench.io.sources import HF_PREFIX, materialize
from mbench.metrics.text_interaction_qwen import (
    ALGORITHM_VERSION,
    DEFAULT_CHECKPOINT,
    N_STAGES,
    QwenTextInteractionScorer,
    normalized_stage_score,
)

T_CAUSAL_PROMPT_INTERACTION_METRIC = "mbencht.causal.prompt_interaction"


class TPromptInteractionConsistencyMetric(Metric):
    name = T_CAUSAL_PROMPT_INTERACTION_METRIC
    description = "MBench-T Text Interaction via independent Qwen3-VL-4B video scores."
    unit_type = "video"
    score_keys = ("score", "score_raw")

    def __init__(self) -> None:
        self._inference_lock = Lock()
        self._scorer: QwenTextInteractionScorer | None = None
        self._scorer_config: tuple[str, str] | None = None

    @property
    def contract(self) -> InputContract:
        contract = InputContract.from_field_paths(required=["media.videos"])
        contract.required_any = [("annotations.prompt_segments", "metadata.caption_segments")]
        return contract

    @property
    def eval_contract(self) -> InputContract:
        # Missing inputs in loaded causal items must make the run incomplete.
        return InputContract()

    def applies_to(self, item: EvaluationItem) -> bool:
        return item.metadata.get("subset") in (None, "causal")

    def evaluate(self, item: EvaluationItem, **kwargs: Any) -> list[UnitResult]:
        checkpoint = str(kwargs.get("text_interaction_model", DEFAULT_CHECKPOINT))
        device = str(kwargs.get("text_interaction_device", "cuda:0"))
        metadata: dict[str, Any] = {
            "algorithm_version": ALGORITHM_VERSION,
            "checkpoint": checkpoint,
            "model_id": item.model_id,
            "sample_id": item.metadata.get("sample_id", item.item_id),
            "condition_id": item.metadata.get("condition_id"),
        }
        scores: dict[str, float] = {}

        def finish(error: str | None = None) -> list[UnitResult]:
            return [UnitResult(
                item_id=item.item_id, metric=self.name, unit_type=self.unit_type,
                unit_id=f"{item.item_id}__text_interaction", scores=scores,
                valid=error is None, error=error, metadata=metadata,
            )]

        segments = item.annotations.prompt_segments
        captions = [segment.text for segment in segments] if segments else item.metadata.get("caption_segments")
        if not isinstance(captions, (list, tuple)) or len(captions) != N_STAGES or any(
            not isinstance(caption, str) or not caption.strip() for caption in captions
        ):
            return finish(f"Text Interaction requires {N_STAGES} nonempty ordered captions")

        videos = [video.path for video in item.media.videos if video.role == "generated"]
        if len(videos) != 1 or not videos[0]:
            return finish("Text Interaction requires exactly one generated video")

        try:
            path = materialize(videos[0]) if videos[0].startswith(HF_PREFIX) else videos[0]
            scorer = kwargs.get("text_interaction_scorer")
            if scorer is None:
                # One model instance and one generation at a time per eval process,
                # including when other metrics use --workers.
                with self._inference_lock:
                    config = (checkpoint, device)
                    if self._scorer is None or self._scorer_config != config:
                        self._scorer = QwenTextInteractionScorer(model_path=checkpoint, device=device)
                        self._scorer_config = config
                    ratings = list(self._scorer.score(path, list(captions)))
            else:
                ratings = list(scorer.score(path, list(captions)))
            score = normalized_stage_score(ratings)
        except Exception as exc:
            return finish(f"{type(exc).__name__}: {exc}")

        scores.update(score=score, score_raw=float(sum(ratings)))
        metadata["stage_scores"] = ratings
        return finish()

    def aggregate_item(self, item: EvaluationItem, units: list[UnitResult]) -> ItemResult:
        unit = units[0]
        return ItemResult(
            item_id=item.item_id, model_id=item.model_id, metric=self.name,
            scores=dict(unit.scores), num_units=len(units), valid=unit.valid,
            error=unit.error, metadata=dict(unit.metadata),
        )

    def aggregate_summary(self, items: list[ItemResult], aggregator: Aggregator) -> SummaryResult:
        groups: dict[str, list[ItemResult]] = defaultdict(list)
        seen: set[tuple[str | None, str]] = set()
        for item in items:
            key = (item.model_id, item.item_id)
            if key in seen:
                raise ValueError(f"Duplicate Text Interaction result for {key!r}")
            seen.add(key)
            groups[item.model_id or "all"].append(item)

        results = {}
        for model_id, rows in groups.items():
            scores = [row.scores["score"] for row in rows if row.valid and "score" in row.scores]
            complete = len(scores) == len(rows)
            summary_scores = {"effective_coverage": len(scores) / len(rows)}
            if scores:
                reliability = fsum(scores) / len(scores)
                summary_scores["score"] = reliability
                if complete:
                    summary_scores["m_score"] = 2.0 * reliability / (1.0 + reliability)
            results[model_id] = {
                "count": len(rows),
                "n_scored": len(scores),
                "n_input_errors": len(rows) - len(scores),
                "scores": summary_scores,
                "metadata": {"algorithm_version": ALGORITHM_VERSION, "complete": complete},
            }
        return SummaryResult(metric=self.name, group_by="model_id", results=results)
