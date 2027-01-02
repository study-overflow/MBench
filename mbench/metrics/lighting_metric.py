# Copyright 2026 MBench community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").

"""Integrate the Table 2 lighting protocol with the item and run contracts."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any

from mbench.core.contract import InputContract
from mbench.core.item import EvaluationItem
from mbench.core.registry import Aggregator, Metric
from mbench.core.result import ItemResult, SummaryResult, UnitResult
from mbench.io.sources import HF_PREFIX, materialize
from mbench.metrics.judge import TriggerJudgeResult
from mbench.metrics.lighting_return_anchor import (
    ALGORITHM_VERSION,
    LightingArtifactError,
    LightingVideoError,
    score_return_anchor,
)

LightingLabels = dict[tuple[str, str], TriggerJudgeResult]
_UNSCORABLE = {"no_departure", "no_pose_return", "low_anchor_overlap", "too_few_frames"}
_COMPLETE_STATUSES = _UNSCORABLE | {"valid", "not_triggered"}


def load_lighting_trigger_labels(path: str | Path) -> LightingLabels:
    """Load explicit Text decisions, keyed by both model and item."""
    labels: LightingLabels = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                model, item, decision = (row[k] for k in ("model_id", "item_id", "triggered"))
                if not all(isinstance(key, str) and key.strip() for key in (model, item)):
                    raise ValueError("model_id and item_id must be nonempty strings")
                if type(decision) is not bool:
                    raise ValueError("triggered must be a JSON boolean")
                score = row.get("trigger_score", float(decision))
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError("trigger_score must be a number in [0, 1]")
                if (model, item) in labels:
                    raise ValueError(f"duplicate trigger label for {(model, item)!r}")
                labels[model, item] = TriggerJudgeResult(
                    score=float(score), triggered=decision, metadata={"trigger_mode": "cached"}
                )
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return labels


class ReturnAnchorLightingMetric(Metric):
    """Shared integration for the existing Action and Text Lighting IDs."""

    lighting_side: str

    def __init__(self, lighting_method: str = "return-anchor") -> None:
        if lighting_method not in {"return-anchor", "legacy"}:
            raise ValueError(f"unknown lighting method: {lighting_method}")
        self.lighting_method = lighting_method

    @property
    def contract(self) -> InputContract:
        optional = (
            ["annotations.prompt", "annotations.prompt_segments", "metadata.caption_segments"]
            if self.lighting_side == "T"
            else []
        )
        contract = InputContract.from_field_paths(required=["media.videos"], optional=optional)
        if self.lighting_method == "return-anchor":
            contract.required_any = [("artifacts.lighting_da3.path", "artifacts.da3.path")]
        return contract

    @property
    def eval_contract(self) -> InputContract:
        # The new evaluator emits an explicit row for missing inputs, so such
        # rows stay in the model denominator and can make the run incomplete.
        return InputContract() if self.lighting_method == "return-anchor" else self.contract

    def _evaluate_return_anchor(self, item: EvaluationItem, **kwargs: Any) -> list[UnitResult]:
        scores: dict[str, float] = {}
        metadata: dict[str, Any] = {"algorithm_version": ALGORITHM_VERSION}
        video_path = item.media.videos[0].path if item.media.videos else ""

        def finish(status: str, error: str | None = None) -> list[UnitResult]:
            return [UnitResult(
                item_id=item.item_id, metric=self.name, unit_type=self.unit_type,
                unit_id=f"{item.item_id}__lighting", scores=scores,
                valid=status == "valid", error=error, metadata={**metadata, "status": status},
            )]

        if self.lighting_side == "T":
            from mbench.metrics.prompting import prompt_context_from_item
            from mbench.metrics.trigger import judge_vlm_trigger_for_item

            labels = kwargs.get("lighting_trigger_labels")
            if labels is not None:
                trigger = labels.get((item.model_id, item.item_id))
                if trigger is None:
                    return finish("trigger_error", "No cached trigger decision for this model and item")
            else:
                try:
                    context = prompt_context_from_item(item)
                    judge_item = item
                    if kwargs.get("judge") is not None and not kwargs.get("ignore_trigger"):
                        if not context.caption_segments:
                            return finish("trigger_error", "Text Lighting judge requires a prompt or caption segments")
                        if video_path.startswith(HF_PREFIX):
                            video_path = materialize(video_path)
                            video = replace(item.media.videos[0], path=video_path)
                            judge_item = replace(item, media=replace(item.media, videos=[video, *item.media.videos[1:]]))
                    trigger = judge_vlm_trigger_for_item(
                        judge_item, kwargs, context=context, metric_name=self.name, trigger_kind="environment",
                    )
                except Exception as exc:
                    return finish("trigger_error", f"Lighting trigger failed: {type(exc).__name__}: {exc}")
            if not math.isfinite(trigger.score) or not 0 <= trigger.score <= 1:
                return finish("trigger_error", "Lighting trigger score is outside [0, 1]")
            metadata.update(trigger.metadata)
            metadata.update(
                trigger_reason=trigger.reason, trigger_confidence=trigger.confidence,
            )
            scores.update(triggered=float(trigger.triggered), trigger_score=trigger.score)
            if not trigger.triggered:
                return finish("not_triggered")
        else:
            metadata["trigger_mode"] = "fixed_action"

        if not video_path:
            return finish("video_error", "Missing generated video for Lighting")
        artifact = item.artifacts.get("lighting_da3") or item.artifacts.get("da3")
        if artifact is None or not artifact.path:
            return finish("artifact_error", "Missing DA3 Lighting artifact; prepare an aligned 40-frame artifact")
        artifact_path = artifact.path
        if video_path.startswith(HF_PREFIX):
            try:
                video_path = materialize(video_path)
            except (ImportError, OSError, ValueError) as exc:
                return finish("video_error", str(exc))
        if artifact_path.startswith(HF_PREFIX):
            try:
                artifact_path = materialize(artifact_path)
            except (ImportError, OSError, ValueError) as exc:
                return finish("artifact_error", str(exc))
        try:
            result = score_return_anchor(video_path, artifact_path, side=self.lighting_side)
        except LightingArtifactError as exc:
            return finish("artifact_error", str(exc))
        except LightingVideoError as exc:
            return finish("video_error", str(exc))
        status = result["status"]
        metadata.update({key: value for key, value in result.items() if key not in {"status", "s_light"}})
        if status == "valid":
            scores["lighting_score"] = result["s_light"]
        return finish(status)

    def _aggregate_return_anchor(self, item: EvaluationItem, units: list[UnitResult]) -> ItemResult:
        unit = units[0]
        return ItemResult(
            item_id=item.item_id, model_id=item.model_id, metric=self.name,
            scores=dict(unit.scores), num_units=len(units), valid=unit.valid, error=unit.error,
            metadata={key: value for key, value in unit.metadata.items() if key != "frame_metrics"},
        )

    def aggregate_summary(self, items: list[ItemResult], aggregator: Aggregator) -> SummaryResult:
        if self.lighting_method == "legacy":
            return super().aggregate_summary(items, aggregator)

        groups: dict[str, list[ItemResult]] = defaultdict(list)
        keys = set()
        for item in items:
            key = (item.model_id, item.item_id)
            if key in keys:
                raise ValueError(f"Duplicate Lighting result for {key!r}")
            keys.add(key)
            groups[item.model_id or "all"].append(item)

        results = {}
        for model_id, group in groups.items():
            n_total = len(group)
            n_triggered = sum(self.lighting_side == "A" or r.scores.get("triggered") == 1.0 for r in group)
            n_trigger_unknown = sum(self.lighting_side == "T" and "triggered" not in r.scores for r in group)
            statuses = Counter(r.metadata.get("status", "missing_status") for r in group)
            modes = Counter(r.metadata.get("trigger_mode", "unknown") for r in group)
            values = [
                r.scores["score"] for r in group
                if r.valid and "score" in r.scores
                and (self.lighting_side == "A" or r.scores.get("triggered") == 1.0)
            ]
            n_valid = len(values)
            n_errors = sum(count for status, count in statuses.items() if status not in _COMPLETE_STATUSES)
            complete = not n_errors and not n_trigger_unknown
            effective = n_valid / n_total
            reliability = math.fsum(values) / n_valid if n_valid else 0.0
            scores = {
                "trigger_coverage": n_triggered / n_total,
                "pose_coverage": n_valid / n_triggered if n_triggered else 0.0,
                "effective_coverage": effective,
            }
            if n_valid:
                scores["score"] = reliability
            if complete:
                scores["m_score"] = (
                    2 * reliability * effective / (reliability + effective) if effective else 0.0
                )
            results[model_id] = {
                "count": n_total,
                "n_triggered": n_triggered,
                "n_trigger_unknown": n_trigger_unknown,
                "n_anchor_valid": n_valid,
                "n_input_errors": n_errors,
                "scores": scores,
                "metadata": {
                    "algorithm_version": ALGORITHM_VERSION,
                    "complete": complete,
                    "uses_semantic_trigger": self.lighting_side == "T" and all(
                        mode in {"cached", "vlm"} for mode in modes
                    ),
                    "trigger_modes": dict(modes),
                    "status_counts": dict(statuses),
                },
            }
        return SummaryResult(metric=self.name, group_by="model_id", results=results)
