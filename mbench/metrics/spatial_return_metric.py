# Copyright 2026 MBench community. All rights reserved.
# Licensed under the MIT License.

"""Action and Text evaluation contracts for Spatial 3D Return."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any

from mbench.core.contract import InputContract
from mbench.core.item import EvaluationItem
from mbench.core.registry import Aggregator, Metric
from mbench.core.result import ItemResult, SummaryResult, UnitResult
from mbench.io.sources import HF_PREFIX, materialize
from mbench.metrics.spatial_3d_return import (
    ALGORITHM_VERSION,
    SpatialArtifactError,
    SpatialVideoError,
    score_video,
)

A_ENV_SPATIAL_3D_RETURN_METRIC = "mbencha.environment.spatial_3d_return"
T_ENV_SPATIAL_3D_RETURN_METRIC = "mbencht.environment.spatial_3d_return"
ARTIFACT_NAME = "spatial_3d_return_da3"
_COMPLETE = {"valid", "no_valid_pairs", "not_triggered"}


class Spatial3DReturnMetric(Metric):
    name = A_ENV_SPATIAL_3D_RETURN_METRIC
    description = "MBench-A spatial consistency via depth-normalized 3D return error."
    unit_type = "video"
    score_keys = ("score", "score_raw")
    side = "A"

    @property
    def contract(self) -> InputContract:
        contract = InputContract.from_field_paths(
            required=["media.videos"],
            optional=(["annotations.prompt", "annotations.prompt_segments",
                       "metadata.caption_segments"] if self.side == "T" else []),
        )
        contract.required_any = [(f"artifacts.{ARTIFACT_NAME}.path", "artifacts.da3.path")]
        return contract

    @property
    def eval_contract(self) -> InputContract:
        # Keep missing inputs in the run denominator and signal incompleteness.
        return InputContract()

    def evaluate(self, item: EvaluationItem, **kwargs: Any) -> list[UnitResult]:
        scores: dict[str, float] = {}
        metadata: dict[str, Any] = {"algorithm_version": ALGORITHM_VERSION}
        video_path = item.media.videos[0].path if item.media.videos else ""

        def finish(status: str, error: str | None = None) -> list[UnitResult]:
            return [UnitResult(
                item_id=item.item_id, metric=self.name, unit_type=self.unit_type,
                unit_id=f"{item.item_id}__3d_return", scores=scores,
                valid=status == "valid", error=error, metadata={**metadata, "status": status},
            )]

        if self.side == "T":
            from mbench.metrics.prompting import prompt_context_from_item
            from mbench.metrics.trigger import judge_vlm_trigger_for_item

            labels = kwargs.get("spatial_trigger_labels")
            if labels is not None:
                trigger = labels.get((item.model_id, item.item_id))
                if trigger is None:
                    return finish("trigger_error", "No cached environment decision for this model and item")
            else:
                try:
                    context = prompt_context_from_item(item)
                    judge_item = item
                    if kwargs.get("judge") is not None and not kwargs.get("ignore_trigger"):
                        if not video_path or not context.caption_segments:
                            return finish("trigger_error", "The Text environment judge requires a video and prompt")
                        if video_path.startswith(HF_PREFIX):
                            video_path = materialize(video_path)
                            video = replace(item.media.videos[0], path=video_path)
                            judge_item = replace(item, media=replace(item.media, videos=[video, *item.media.videos[1:]]))
                    trigger = judge_vlm_trigger_for_item(
                        judge_item, kwargs, context=context, metric_name=self.name, trigger_kind="environment",
                    )
                except Exception as exc:
                    return finish("trigger_error", f"Environment trigger failed: {type(exc).__name__}: {exc}")
            if not math.isfinite(trigger.score) or not 0 <= trigger.score <= 1:
                return finish("trigger_error", "Environment trigger score is outside [0, 1]")
            scores.update(triggered=float(trigger.triggered), trigger_score=trigger.score)
            metadata.update(trigger.metadata)
            metadata.update(trigger_reason=trigger.reason, trigger_confidence=trigger.confidence)
            if not trigger.triggered:
                return finish("not_triggered")
        else:
            metadata["trigger_mode"] = "fixed_action"

        if not video_path:
            return finish("video_error", "Missing generated video for 3D Return")
        artifact = item.artifacts.get(ARTIFACT_NAME) or item.artifacts.get("da3")
        if artifact is None or not artifact.path:
            return finish("artifact_error", "Missing aligned DA3 artifact for Spatial 3D Return")
        try:
            if video_path.startswith(HF_PREFIX):
                video_path = materialize(video_path)
        except (ImportError, OSError, ValueError) as exc:
            return finish("video_error", str(exc))
        artifact_path = artifact.path
        try:
            if artifact_path.startswith(HF_PREFIX):
                artifact_path = materialize(artifact_path)
        except (ImportError, OSError, ValueError) as exc:
            return finish("artifact_error", str(exc))
        try:
            result = score_video(video_path, artifact_path)
        except SpatialArtifactError as exc:
            return finish("artifact_error", str(exc))
        except SpatialVideoError as exc:
            return finish("video_error", str(exc))
        metadata.update({key: value for key, value in result.items() if key != "mean_return_error"})
        if result["mean_return_error"] is None:
            return finish("no_valid_pairs")
        error = result["mean_return_error"]
        scores.update(score_raw=error, score=math.exp(-error))
        return finish("valid")

    def aggregate_item(self, item: EvaluationItem, units: list[UnitResult]) -> ItemResult:
        unit = units[0]
        return ItemResult(
            item_id=item.item_id, model_id=item.model_id, metric=self.name, scores=dict(unit.scores),
            num_units=len(units), valid=unit.valid, error=unit.error,
            metadata={key: value for key, value in unit.metadata.items() if key != "pair_details"},
        )

    def aggregate_summary(self, items: list[ItemResult], aggregator: Aggregator) -> SummaryResult:
        groups: dict[str, list[ItemResult]] = defaultdict(list)
        keys: set[tuple[str, str]] = set()
        for row in items:
            key = (row.model_id, row.item_id)
            if key in keys:
                raise ValueError(f"Duplicate 3D Return result for {key!r}")
            keys.add(key)
            groups[row.model_id or "all"].append(row)

        results = {}
        for model, rows in groups.items():
            n_total = len(rows)
            n_triggered = sum(self.side == "A" or row.scores.get("triggered") == 1.0 for row in rows)
            n_unknown = sum(self.side == "T" and "triggered" not in row.scores for row in rows)
            values = [
                row.scores["score"] for row in rows
                if row.valid and "score" in row.scores
                and (self.side == "A" or row.scores.get("triggered") == 1.0)
            ]
            n_valid = len(values)
            statuses = Counter(row.metadata.get("status", "missing_status") for row in rows)
            modes = Counter(row.metadata.get("trigger_mode", "unknown") for row in rows)
            n_errors = sum(count for status, count in statuses.items() if status not in _COMPLETE)
            complete = not n_errors and not n_unknown
            effective = n_valid / n_total
            reliability = math.fsum(values) / n_valid if n_valid else 0.0
            scores = {
                "trigger_coverage": n_triggered / n_total,
                "geometry_coverage": n_valid / n_triggered if n_triggered else 0.0,
                "effective_coverage": effective,
            }
            if n_valid:
                scores["score"] = reliability
            if complete:
                scores["m_score"] = 2 * reliability * effective / (reliability + effective) if effective else 0.0
            results[model] = {
                "count": n_total,
                "n_triggered": n_triggered,
                "n_trigger_unknown": n_unknown,
                "n_geometry_valid": n_valid,
                "n_input_errors": n_errors,
                "scores": scores,
                "metadata": {
                    "algorithm_version": ALGORITHM_VERSION,
                    "complete": complete,
                    "uses_semantic_trigger": self.side == "T" and all(mode in {"cached", "vlm"} for mode in modes),
                    "trigger_modes": dict(modes),
                    "status_counts": dict(statuses),
                },
            }
        return SummaryResult(metric=self.name, group_by="model_id", results=results)


class TSpatial3DReturnMetric(Spatial3DReturnMetric):
    name = T_ENV_SPATIAL_3D_RETURN_METRIC
    description = "MBench-T spatial consistency via depth-normalized 3D return error and optional environment trigger."
    score_keys = ("triggered", "trigger_score", "score", "score_raw")
    side = "T"
