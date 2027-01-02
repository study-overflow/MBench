#!/usr/bin/env python3
"""Prepare a frame-aligned DA3 artifact for Spatial 3D Return Consistency.

Install MBench with `pip install -e .` and set up Depth Anything 3 at commit
41736238f5bced4debf3f2a12375d2466874866d in a CUDA environment. Use the same
OpenCV decoder for preparation and scoring so sampled frame bytes match.
The checkpoint revision is pinned below; inference may vary by GPU stack.

V1 processes up to 32 sampled frames in independent 16-frame chunks and
saves the native DA3 world-to-camera matrices unchanged. The scorer uses
the stored arrays as camera-to-world transforms to reproduce the historical
scores. This protocol does not align the coordinate systems of DA3 chunks.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path


CHECKPOINT = "depth-anything/DA3-GIANT-1.1"
CHECKPOINT_REVISION = "72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19"
NUM_SAMPLE_FRAMES = 32
CHUNK_FRAMES = 16
PROCESS_RES = 504
PROCESS_RES_METHOD = "upper_bound_resize"
REF_VIEW_STRATEGY = "saddle_balanced"
ALGORITHM_VERSION = "spatial_3d_return_v1"
CAMERA_CONVENTION = "da3_native_w2c_as_stored"


def prepare(video: Path, output: Path, *, device: str) -> None:
    if not video.is_file():
        raise FileNotFoundError(f"video not found: {video}")
    if output.suffix.lower() != ".npz" or output.parent.name.lower() in {"da3", "lighting_da3"}:
        raise ValueError("choose a separate .npz path such as spatial_3d_return_da3/results.npz")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to replace an existing artifact: {output}")

    import cv2
    import numpy as np

    from mbench.metrics.lighting_return_anchor import frame_fingerprint
    from mbench.metrics.video_io import sample_bgr_frames

    frames, indices = sample_bgr_frames(str(video), n_frames=NUM_SAMPLE_FRAMES)
    if not frames or len(frames) != len(indices):
        raise ValueError(f"could not decode all {len(indices)} requested frames: {video}")

    import torch
    from depth_anything_3.api import DepthAnything3

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the DA3 environment")
    model = DepthAnything3.from_pretrained(CHECKPOINT, revision=CHECKPOINT_REVISION)
    model = model.to(device=device).eval()

    depth_parts = []
    intrinsic_parts = []
    extrinsic_parts = []
    with tempfile.TemporaryDirectory(prefix="mbench-3d-return-frames-") as tmp:
        frame_paths = []
        for index, frame in zip(indices, frames):
            path = Path(tmp) / f"{index:08d}.png"
            if not cv2.imwrite(str(path), frame):
                raise OSError(f"cannot write sampled frame {path}")
            frame_paths.append(str(path))

        for start in range(0, len(frame_paths), CHUNK_FRAMES):
            chunk = frame_paths[start : start + CHUNK_FRAMES]
            with torch.inference_mode():
                prediction = model.inference(
                    image=chunk,
                    process_res=PROCESS_RES,
                    process_res_method=PROCESS_RES_METHOD,
                    ref_view_strategy=REF_VIEW_STRATEGY,
                    use_ray_pose=False,
                    export_dir=None,
                )
            depth = np.asarray(prediction.depth)
            intrinsics = np.asarray(prediction.intrinsics)
            extrinsics = np.asarray(prediction.extrinsics)
            n = len(chunk)
            if depth.ndim != 3 or depth.shape[0] != n or not all(depth.shape[1:]):
                raise ValueError(f"invalid DA3 depth shape: {depth.shape}")
            if intrinsics.shape != (n, 3, 3) or not np.isfinite(intrinsics).all():
                raise ValueError(f"invalid DA3 intrinsics for {n} frames")
            if extrinsics.shape != (n, 3, 4) or not np.isfinite(extrinsics).all():
                raise ValueError(f"invalid DA3 extrinsics for {n} frames")
            depth_parts.append(depth)
            intrinsic_parts.append(intrinsics)
            extrinsic_parts.append(extrinsics)
            del prediction
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mbench-3d-return-") as tmp:
        temporary_output = Path(tmp) / "results.npz"
        np.savez_compressed(
            temporary_output,
            depth=np.round(np.concatenate(depth_parts, axis=0), 8),
            intrinsics=np.concatenate(intrinsic_parts, axis=0),
            extrinsics=np.concatenate(extrinsic_parts, axis=0),
            source_frame_indices=np.asarray(indices, dtype=np.int64),
            source_frame_count=np.asarray([indices[-1] + 1], dtype=np.int64),
            source_frame_fingerprints=np.asarray([frame_fingerprint(frame) for frame in frames]),
            spatial_3d_return_algorithm_version=np.asarray(ALGORITHM_VERSION),
            camera_convention=np.asarray(CAMERA_CONVENTION),
            checkpoint=np.asarray(CHECKPOINT),
            checkpoint_revision=np.asarray(CHECKPOINT_REVISION),
            da3_chunk_frames=np.asarray(CHUNK_FRAMES, dtype=np.int64),
        )
        # Publish the finished file atomically without replacing a concurrent output.
        os.link(temporary_output, output)
    print(f"Wrote {output} with {len(frames)} aligned frames")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True, help="local video file")
    parser.add_argument("--output", type=Path, required=True, help="new spatial_3d_return_da3/results.npz path")
    parser.add_argument("--device", default="cuda", help="PyTorch inference device (default: cuda)")
    args = parser.parse_args()
    try:
        prepare(args.video, args.output, device=args.device)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"3D Return DA3 preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
