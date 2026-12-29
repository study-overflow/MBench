# Copyright 2026 MBench community. All rights reserved.
# Licensed under the MIT License.

"""Qwen3-VL stage ratings for one text-conditioned video at a time."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence


ALGORITHM_VERSION = "qwen3-vl-4b-stage-v1"
DEFAULT_CHECKPOINT = "Qwen/Qwen3-VL-4B-Thinking"
DEFAULT_REVISION = "1de27d8c51f12e819435303b9e84c4e25ba8401e"
MAX_FRAMES = 16
N_STAGES = 5
MAX_STAGE_RATING = 2
RATINGS_LINE = re.compile(
    r"\s*(?:RATINGS|SCORES)\s*:\s*([0-2])"
    + r"\s*[,;/ ]+\s*([0-2])" * (N_STAGES - 1)
    + r"\s*",
    re.IGNORECASE,
)

RUBRIC = (
    "Rate how well this single generated video realizes the five-part ordered interaction. "
    "Each caption corresponds to one equal fifth of the video, in the listed order. "
    "Rate each stage from 0 to 2: 0 means the event is absent or contradicted; "
    "1 means partial or ambiguous fulfillment, or that it occurs mainly in the wrong time interval; "
    "2 means the event is clearly visible in its expected interval and order. "
    "Judge only event and camera/environment interaction, not style or visual polish. "
    "Evaluate this video independently; do not compare it with another video. "
    "Do not narrate your analysis. Return exactly one line: "
    "RATINGS: d,d,d,d,d, where each d is 0, 1, or 2."
)


def parse_stage_ratings(text: str) -> list[int]:
    """Extract the last complete ratings line without accepting extra or partial values."""
    for line in reversed(text.splitlines()):
        match = RATINGS_LINE.fullmatch(line)
        if match:
            return [int(value) for value in match.groups()]
    raise ValueError("Qwen did not return a complete line of five stage ratings (0, 1, or 2)")


def normalized_stage_score(ratings: Sequence[int]) -> float:
    """Normalize the exactly five integer stage ratings to a video score in [0, 1]."""
    if len(ratings) != N_STAGES or any(
        type(value) is not int or not 0 <= value <= MAX_STAGE_RATING for value in ratings
    ):
        raise ValueError("Text Interaction requires exactly five integer stage ratings (0, 1, or 2)")
    return sum(ratings) / (N_STAGES * MAX_STAGE_RATING)


def direct_answer_prompt(text: str) -> str:
    """Close the checkpoint's prefilled thinking template to request a direct rating."""
    think_prefix = "<|im_start|>assistant\n<think>\n"
    return text + "</think>\n\n" if text.endswith(think_prefix) else text


def sample_video(path: str | Path, n_frames: int = MAX_FRAMES) -> tuple[Any, dict[str, Any]]:
    """Uniformly sample RGB frames while preserving their original indices and FPS."""
    import cv2
    import numpy as np

    if n_frames < 1:
        raise ValueError("Text Interaction requires a positive frame count")
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if total <= 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"invalid video metadata: {path}")

        count = min(n_frames, total)
        # Preserve the reference sampler's even frame count for short clips.
        if count > 2 and count % 2:
            count -= 1
        indices = np.linspace(0, total - 1, count, dtype=np.int64).tolist()
        wanted = set(indices)
        for frame_index in range(indices[-1] + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_index in wanted:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    if len(frames) != len(indices):
        raise ValueError(f"decoded {len(frames)} of {len(indices)} sampled frames: {path}")
    height, width = frames[0].shape[:2]
    return np.stack(frames), {
        "total_num_frames": total,
        "fps": fps,
        "duration": total / fps,
        "frames_indices": indices,
        "height": height,
        "width": width,
    }


class QwenTextInteractionScorer:
    """Load a Qwen checkpoint lazily and score a single video against five captions."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_CHECKPOINT,
        device: str = "cuda:0",
    ) -> None:
        self.model_path = str(model_path)
        self.device = device
        self._model: Any = None
        self._processor: Any = None

    def _load(self, torch: Any) -> None:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        config: dict[str, Any] = {}
        if Path(self.model_path).is_dir():
            config["local_files_only"] = True
        elif self.model_path == DEFAULT_CHECKPOINT:
            config["revision"] = DEFAULT_REVISION
        processor = AutoProcessor.from_pretrained(self.model_path, **config)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_path,
            dtype=torch.bfloat16,
            device_map={"": self.device},
            **config,
        )
        model.eval()
        self._model = model
        self._processor = processor

    def score(self, video_path: str | Path, captions: Sequence[str]) -> list[int]:
        if (
            isinstance(captions, (str, bytes))
            or len(captions) != N_STAGES
            or any(not isinstance(caption, str) or not caption.strip() for caption in captions)
        ):
            raise ValueError("Text Interaction requires exactly five nonempty ordered captions")

        import torch

        frames, metadata = sample_video(video_path)
        if self._model is None:
            self._load(torch)
        sequence = "\n".join(f"{i + 1}. {caption}" for i, caption in enumerate(captions))
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": f"{RUBRIC}\n\nOrdered captions:\n{sequence}"},
                {"type": "text", "text": "\nVideo to score:"},
                {"type": "video", "video": "video"},
            ],
        }]
        text = direct_answer_prompt(
            self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
        inputs = self._processor(
            text=[text],
            videos=[frames],
            video_metadata=[metadata],
            do_sample_frames=False,
            return_tensors="pt",
        ).to(self.device)
        input_length = int(inputs["input_ids"].shape[-1])
        with torch.inference_mode():
            generated = self._model.generate(**inputs, do_sample=False, max_new_tokens=96)
        output = self._processor.tokenizer.decode(
            generated[0, input_length:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return parse_stage_ratings(output)
