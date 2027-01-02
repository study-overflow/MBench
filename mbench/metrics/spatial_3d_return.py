# Copyright 2026 MBench community. All rights reserved.
# Licensed under the MIT License.

"""Geometry for the calibrated Spatial 3D Return protocol."""

from __future__ import annotations

import math
from typing import Any
from zipfile import BadZipFile

import numpy as np

from mbench.metrics.lighting_return_anchor import frame_fingerprint
from mbench.metrics.video_io import sample_bgr_frames

ALGORITHM_VERSION = "spatial_3d_return_v1"
CAMERA_CONVENTION = "da3_native_w2c_as_stored"
NUM_SAMPLE_FRAMES = 32
NUM_PAIRS = 5
MIN_DEPTH = 1e-5


class SpatialArtifactError(ValueError):
    """Missing, incompatible, or misaligned DA3 data."""


class SpatialVideoError(ValueError):
    """The video could not be decoded for geometric scoring."""


def select_return_pairs(extrinsics: np.ndarray) -> list[tuple[int, int]]:
    n = len(extrinsics)
    centers = extrinsics[:, :, 3]
    scale = max(float(np.percentile(np.linalg.norm(centers - centers[0], axis=1), 90)), 1e-6)
    candidates = []
    for a in range(max(1, n // 4)):
        for b in range(max(n - n // 4, n // 2), n):
            if b - a < n // 2:
                continue
            relative = extrinsics[a, :, :3] @ extrinsics[b, :, :3].T
            cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
            rotation = float(np.degrees(np.arccos(cosine))) / 180.0
            distance = float(np.linalg.norm(centers[a] - centers[b])) / scale + rotation
            candidates.append((distance, a, b))
    pairs: list[tuple[int, int]] = []
    early_used: set[int] = set()
    late_used: set[int] = set()
    for _, a, b in sorted(candidates):
        if a in early_used or b in late_used:
            continue
        pairs.append((a, b))
        early_used.add(a)
        late_used.add(b)
        if len(pairs) == NUM_PAIRS:
            break
    return pairs


def _mutual_sift_matches(features_a: Any, features_b: Any) -> tuple[np.ndarray, np.ndarray]:
    import cv2

    kp_a, desc_a = features_a
    kp_b, desc_b = features_b
    if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def passing(first: np.ndarray, second: np.ndarray) -> dict[int, int]:
        return {m.queryIdx: m.trainIdx for pair in matcher.knnMatch(first, second, k=2)
                if len(pair) == 2 for m, choice in [pair] if m.distance < 0.85 * choice.distance}

    forward, backward = passing(desc_a, desc_b), passing(desc_b, desc_a)
    mutual = [(a, b) for a, b in forward.items() if backward.get(b) == a]
    return (np.asarray([kp_a[a].pt for a, _ in mutual], dtype=np.float64).reshape(-1, 2),
            np.asarray([kp_b[b].pt for _, b in mutual], dtype=np.float64).reshape(-1, 2))


def _in_frame(points: np.ndarray, w: int, h: int) -> np.ndarray:
    x, y = points.T
    return (x >= 0) & (x < w) & (y >= 0) & (y < h)


def _depth_at(depth: np.ndarray, points: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    safe = np.where(np.isfinite(points), points, 0)
    x = np.rint(np.clip(safe[:, 0], 0, w - 1)).astype(int)
    y = np.rint(np.clip(safe[:, 1], 0, h - 1)).astype(int)
    return depth[y, x].astype(np.float64)


def _backproject(points: np.ndarray, depth: np.ndarray, inverse_k: np.ndarray,
                 pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = _depth_at(depth, points)
    pixels = np.column_stack([points, np.ones(len(points))]).T
    camera = (inverse_k @ pixels) * z[None, :]
    # Reproduce the archived calibration: this protocol uses the stored DA3
    # matrices directly in the C2W role, even for native W2C artifacts.
    world = pose[:, :3] @ camera + pose[:, 3:4]
    return world.T, (z > MIN_DEPTH) & np.isfinite(z) & np.isfinite(world).all(axis=0)


def _visible_in_target(world: np.ndarray, observed: np.ndarray, depth: np.ndarray,
                       k: np.ndarray, pose: np.ndarray, scale: float) -> np.ndarray:
    h, w = depth.shape
    camera = pose[:, :3].T @ (world.T - pose[:, 3:4])
    projected = k @ camera
    z = projected[2]
    xy = (projected[:2] / np.maximum(z[None, :], 1e-8)).T
    target = _depth_at(depth, xy)
    has_target = np.isfinite(target) & (target > MIN_DEPTH)
    tolerance = np.maximum(0.02 * scale, 0.03 * np.where(has_target, target, 0.0))
    occluded = has_target & (z > target + tolerance)
    return (z > MIN_DEPTH) & _in_frame(observed, w, h) & _in_frame(xy, w, h) & ~occluded


def score_pair(points_a: np.ndarray, points_b: np.ndarray, depth_a: np.ndarray,
               depth_b: np.ndarray, k_a: np.ndarray, k_b: np.ndarray,
               pose_a: np.ndarray, pose_b: np.ndarray) -> dict[str, Any]:
    """Measure depth-normalized match drift for one candidate return pair."""
    result: dict[str, Any] = {
        "num_matches": len(points_a), "num_visible_3d": 0, "num_visible_grid_cells": 0,
        "world3d_norm": None,
    }
    if len(points_a) < 5:
        return result
    h, w = depth_a.shape
    depths = np.concatenate([depth_a.ravel(), depth_b.ravel()])
    depths = depths[np.isfinite(depths) & (depths > MIN_DEPTH)]
    if not len(depths):
        return result
    scale = max(float(np.median(depths)), 1e-6)
    world_a, valid_a = _backproject(points_a, depth_a, np.linalg.inv(k_a), pose_a)
    world_b, valid_b = _backproject(points_b, depth_b, np.linalg.inv(k_b), pose_b)
    visible = (
        valid_a & valid_b
        & _visible_in_target(world_a, points_b, depth_b, k_b, pose_b, scale)
        & _visible_in_target(world_b, points_a, depth_a, k_a, pose_a, scale)
    )
    x, y = points_a[visible].T
    gx = np.clip((x / w * 8).astype(int), 0, 7)
    gy = np.clip((y / h * 6).astype(int), 0, 5)
    grid = gx * 6 + gy
    cells = np.unique(grid)
    result.update(num_visible_3d=int(visible.sum()), num_visible_grid_cells=int(len(cells)))
    if len(grid) >= 5 and len(cells) >= 3:
        errors = np.linalg.norm(world_a[visible] - world_b[visible], axis=1) / scale
        result["world3d_norm"] = float(np.median([np.median(errors[grid == cell]) for cell in cells]))
    return result


def _load_aligned_geometry(artifact_path: str, frames: list[np.ndarray], indices: list[int]):
    try:
        with np.load(artifact_path, allow_pickle=False) as data:
            depth = data["depth"].astype(np.float32)
            intrinsics = data["intrinsics"].astype(np.float64)
            extrinsics = data["extrinsics"].astype(np.float64)
            saved_indices = data["source_frame_indices"]
            fingerprints = data["source_frame_fingerprints"]
            convention = data["camera_convention"].item() if "camera_convention" in data else None
            version = (data["spatial_3d_return_algorithm_version"].item()
                       if "spatial_3d_return_algorithm_version" in data else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, BadZipFile) as exc:
        raise SpatialArtifactError(f"Cannot read aligned 3D Return DA3 artifact: {exc}") from exc
    n = len(frames)
    if convention not in (None, CAMERA_CONVENTION) or version not in (None, ALGORITHM_VERSION):
        raise SpatialArtifactError("Incompatible 3D Return DA3 artifact version or camera convention")
    if (saved_indices.dtype.kind not in "iu" or not np.array_equal(saved_indices, indices)
            or fingerprints.shape != (n,)
            or fingerprints.tolist() != [frame_fingerprint(frame) for frame in frames]):
        raise SpatialArtifactError("DA3 artifact frames do not match the sampled video frames")
    if (depth.ndim != 3 or depth.shape[0] != n or min(depth.shape[1:]) < 1
            or intrinsics.shape != (n, 3, 3) or extrinsics.shape != (n, 3, 4)
            or not np.isfinite(intrinsics).all() or not np.isfinite(extrinsics).all()
            or np.any(np.linalg.det(intrinsics) == 0)):
        raise SpatialArtifactError("Invalid DA3 depth or camera matrices for 3D Return")
    return depth, intrinsics, extrinsics


def score_video(video_path: str, artifact_path: str) -> dict[str, Any]:
    """Compute one video's mean over supported frame pairs; leave no-pair items unscored."""
    import cv2

    try:
        frames, indices = sample_bgr_frames(video_path, n_frames=NUM_SAMPLE_FRAMES)
    except (ValueError, OSError, cv2.error) as exc:
        raise SpatialVideoError(str(exc)) from exc
    if not frames or len(frames) != len(indices):
        raise SpatialVideoError("Could not decode all sampled frames for 3D Return")
    depth, intrinsics, extrinsics = _load_aligned_geometry(artifact_path, frames, indices)
    pairs = select_return_pairs(extrinsics) if len(frames) > 1 else []
    h, w = depth.shape[1:]
    sift = cv2.SIFT_create(nfeatures=1800, contrastThreshold=0.025)
    features = {}
    for i in sorted({i for pair in pairs for i in pair}):
        # The calibrated run read the saved lossless PNG in grayscale; use
        # the same conversion without needing to ship a second copy of the video.
        success, encoded = cv2.imencode(".png", frames[i])
        if not success:
            raise SpatialVideoError(f"Could not encode sampled frame {indices[i]}")
        gray = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise SpatialVideoError(f"Could not convert sampled frame {indices[i]} to grayscale")
        if gray.shape != (h, w):
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        features[i] = sift.detectAndCompute(gray, None)

    details = []
    for a, b in pairs:
        points_a, points_b = _mutual_sift_matches(features[a], features[b])
        entry = score_pair(points_a, points_b, depth[a], depth[b], intrinsics[a], intrinsics[b],
                           extrinsics[a], extrinsics[b])
        details.append({"frame_a": indices[a], "frame_b": indices[b], **entry})
    errors = [p["world3d_norm"] for p in details
              if p["world3d_norm"] is not None and math.isfinite(p["world3d_norm"])]
    return {
        "num_candidate_pairs": len(pairs),
        "num_valid_pairs": len(errors),
        "pair_details": details,
        "mean_return_error": math.fsum(errors) / len(errors) if errors else None,
    }
