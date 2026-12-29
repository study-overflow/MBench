# Copyright 2026 MBench community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License").

"""The return-anchor lighting metric used for the revised MBench Table 2."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any
from zipfile import BadZipFile
from zlib import error as DecompressionError

import numpy as np

from mbench.metrics.video_io import sample_bgr_frames

ALGORITHM_VERSION = "return_anchor_static_photometry_v1"
NUM_SAMPLE_FRAMES = 40
MIN_VALID_FRAMES = 12
WEIGHTS = MappingProxyType({"exposure": 0.3, "flicker": 0.7})

# Population means and standard deviations from valid, trigger-positive samples
# in the corrected Table 2 run. Never estimate these from the evaluation batch.
CALIBRATION = MappingProxyType({
    "T": MappingProxyType({
        "exposure": (0.05852778328719799, 0.05456740890250069),
        "flicker": (0.42732727262953796, 0.22219744565714597),
    }),
    "A": MappingProxyType({
        "exposure": (0.07629565051497136, 0.06347690739480026),
        "flicker": (0.4109517474394907, 0.26750676624811537),
    }),
})


class LightingArtifactError(ValueError):
    """The DA3 artifact is missing, unreadable, malformed, or for another video."""


class LightingVideoError(ValueError):
    """The video could not be decoded at all requested frame indices."""


def _normalizers(side: str) -> MappingProxyType:
    key = {"t": "T", "text": "T", "a": "A", "action": "A"}.get(side.lower())
    if key is None:
        raise ValueError(f"expected a Text or Action lighting side, got {side!r}")
    return CALIBRATION[key]


def lighting_reliability(exposure: float, flicker: float, *, side: str) -> float:
    """Map exposure drift and flicker to a higher-is-better per-video score."""
    normalizers = _normalizers(side)
    if not all(math.isfinite(value) and value >= 0 for value in (exposure, flicker)):
        raise ValueError("exposure drift and flicker must be finite and non-negative")
    exposure_mean, exposure_std = normalizers["exposure"]
    flicker_mean, flicker_std = normalizers["flicker"]
    distance = (
        WEIGHTS["exposure"] * (exposure - exposure_mean) / exposure_std
        + WEIGHTS["flicker"] * (flicker - flicker_mean) / flicker_std
    )
    if distance >= 0:
        exp_value = math.exp(-min(distance, 700.0))
        return exp_value / (1.0 + exp_value)
    return 1.0 / (1.0 + math.exp(max(distance, -700.0)))


def frame_fingerprint(frame: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(repr(tuple(int(value) for value in frame.shape)).encode("ascii"))
    digest.update(frame.tobytes(order="C"))
    return digest.hexdigest()


def _rotation_cosine(first: np.ndarray, second: np.ndarray) -> np.floating:
    trace = np.trace(first @ second.T)
    # Preserve DA3's pose precision, including under NumPy 1.x scalar promotion.
    one, two = trace.dtype.type(1), trace.dtype.type(2)
    return np.clip((trace - one) / two, -one, one)


def _rotation_distance_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(_rotation_cosine(first, second))))


def _median_depth_scale(depth: np.ndarray) -> float:
    values = depth[:, ::8, ::8].reshape(-1)
    values = values[np.isfinite(values) & (values > 1e-4)]
    if values.size == 0:
        raise ValueError("DA3 artifact has no valid depth values")
    return float(np.median(values))


def _select_pose_return_pairs(
    extrinsics: np.ndarray,
    depth: np.ndarray,
    *,
    num_pairs: int = 6,
    early_fraction: float = 0.35,
    late_fraction: float = 0.65,
    max_translation_ratio: float = 0.20,
    max_rotation_deg: float = 18.0,
    min_departure_translation_ratio: float = 0.10,
    min_departure_rotation_deg: float = 12.0,
) -> tuple[list[dict[str, Any]], str, dict[str, float | None]]:
    """Find temporally distant pose returns, requiring an intervening departure."""
    n_frames = len(extrinsics)
    if n_frames < 8 or depth.shape[0] != n_frames:
        return [], "too_few_frames", {}

    depth_scale = _median_depth_scale(depth)
    centers = extrinsics[:, :, 3]
    rotations = extrinsics[:, :, :3]
    early = sorted(set(np.linspace(0, int((n_frames - 1) * early_fraction), 6, dtype=int).tolist()))
    late = sorted(set(np.linspace(int((n_frames - 1) * late_fraction), n_frames - 1, 6, dtype=int).tolist()))
    candidates: list[dict[str, Any]] = []
    saw_departure = False

    for i in early:
        for j in late:
            if j - i < int(math.ceil(n_frames * 0.30)):
                continue
            between = range(i + 1, j)
            excursion_translation = max(
                (float(np.linalg.norm(centers[k] - centers[i])) / depth_scale for k in between),
                default=0.0,
            )
            excursion_rotation = max(
                (_rotation_distance_deg(rotations[i], rotations[k]) for k in between),
                default=0.0,
            )
            departed = (
                excursion_translation >= min_departure_translation_ratio
                or excursion_rotation >= min_departure_rotation_deg
            )
            saw_departure = saw_departure or departed
            if not departed:
                continue

            translation_ratio = float(np.linalg.norm(centers[i] - centers[j])) / depth_scale
            rotation_deg = _rotation_distance_deg(rotations[i], rotations[j])
            if translation_ratio > max_translation_ratio or rotation_deg > max_rotation_deg:
                continue
            candidates.append({
                "frame_out": int(i),
                "frame_return": int(j),
                "translation_ratio": translation_ratio,
                "rotation_deg": rotation_deg,
                "excursion_translation_ratio": excursion_translation,
                "excursion_rotation_deg": excursion_rotation,
                "pose_error": translation_ratio / max_translation_ratio
                    + rotation_deg / max_rotation_deg,
                "temporal_span": int(j - i),
            })

    candidates.sort(key=lambda p: (p["pose_error"], -p["temporal_span"]))
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        if any(
            abs(candidate["frame_out"] - prior["frame_out"]) < 2
            or abs(candidate["frame_return"] - prior["frame_return"]) < 2
            for prior in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) >= num_pairs:
            break

    diagnostics = {
        "depth_scale": depth_scale,
        "candidate_count": float(len(candidates)),
        "best_translation_ratio": candidates[0]["translation_ratio"] if candidates else None,
        "best_rotation_deg": candidates[0]["rotation_deg"] if candidates else None,
    }
    if selected:
        return selected, "ok", diagnostics
    if not saw_departure:
        return [], "no_departure", diagnostics
    return [], "no_pose_return", diagnostics


def _reproject_static_overlap(
    frame_src_bgr: np.ndarray,
    frame_dst_bgr: np.ndarray,
    depth_src: np.ndarray,
    depth_dst: np.ndarray,
    intrinsics_src: np.ndarray,
    extrinsics_src: np.ndarray,
    intrinsics_dst: np.ndarray,
    extrinsics_dst: np.ndarray,
    *,
    depth_relative_tolerance: float = 0.10,
    min_overlap_fraction: float = 0.03,
    min_valid_pixels: int = 1000,
    pixel_stride: int = 2,
) -> dict[str, float]:
    """Compare robust Lab changes on depth-consistent projected pixels."""
    import cv2

    h, w = depth_src.shape
    if depth_dst.shape != (h, w):
        raise ValueError("source and destination DA3 depth maps have different shapes")

    ys, xs = np.mgrid[0:h:pixel_stride, 0:w:pixel_stride]
    xs_flat, ys_flat = xs.reshape(-1), ys.reshape(-1)
    z_src = depth_src[ys_flat, xs_flat].astype(np.float64)
    valid = np.isfinite(z_src) & (z_src > 1e-4)
    if int(valid.sum()) < min_valid_pixels:
        return {"valid": 0.0, "overlap_fraction": 0.0, "valid_pixels": float(valid.sum())}

    pixels = np.stack([xs_flat, ys_flat, np.ones_like(xs_flat)], axis=0).astype(np.float64)
    cam_src = np.linalg.inv(intrinsics_src.astype(np.float64)) @ pixels[:, valid]
    cam_src *= z_src[valid][None, :]
    r_src = extrinsics_src[:, :3].astype(np.float64)
    t_src = extrinsics_src[:, 3].astype(np.float64)
    r_dst = extrinsics_dst[:, :3].astype(np.float64)
    t_dst = extrinsics_dst[:, 3].astype(np.float64)
    # Use the raw pose array in the calibrated Table 2 transform. Do not
    # reinterpret or invert the DA3 extrinsics before applying this transform.
    world = r_src @ cam_src + t_src[:, None]
    cam_dst = r_dst.T @ (world - t_dst[:, None])
    projected = intrinsics_dst.astype(np.float64) @ cam_dst
    z_proj = cam_dst[2]
    valid_idx = np.isfinite(z_proj) & (z_proj > 1e-6)
    u = np.zeros_like(z_proj)
    v = np.zeros_like(z_proj)
    u[valid_idx] = projected[0, valid_idx] / projected[2, valid_idx]
    v[valid_idx] = projected[1, valid_idx] / projected[2, valid_idx]
    valid_idx &= np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui = np.zeros(len(u), dtype=np.int64)
    vi = np.zeros(len(v), dtype=np.int64)
    ui[valid_idx] = np.rint(u[valid_idx]).astype(np.int64)
    vi[valid_idx] = np.rint(v[valid_idx]).astype(np.int64)
    valid_idx &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    if int(valid_idx.sum()) < min_valid_pixels:
        return {
            "valid": 0.0,
            "overlap_fraction": 0.0,
            "source_coverage": 0.0,
            "target_coverage": 0.0,
            "valid_pixels": float(valid_idx.sum()),
        }

    source_x = xs_flat[valid][valid_idx]
    source_y = ys_flat[valid][valid_idx]
    ui, vi, z_proj = ui[valid_idx], vi[valid_idx], z_proj[valid_idx]
    target_flat = vi * w + ui

    # Keep only the nearest projected source surface at each destination pixel.
    z_buffer = np.full(h * w, np.inf, dtype=np.float64)
    np.minimum.at(z_buffer, target_flat, z_proj)
    visible = z_proj <= z_buffer[target_flat] * 1.02
    source_x, source_y = source_x[visible], source_y[visible]
    ui, vi, z_proj, target_flat = ui[visible], vi[visible], z_proj[visible], target_flat[visible]

    z_dst = depth_dst[vi, ui].astype(np.float64)
    relative_depth_error = np.abs(z_proj - z_dst) / np.maximum(np.maximum(z_proj, z_dst), 1e-4)
    static = np.isfinite(z_dst) & (z_dst > 1e-4) & (relative_depth_error <= depth_relative_tolerance)
    source_x, source_y = source_x[static], source_y[static]
    ui, vi, target_flat = ui[static], vi[static], target_flat[static]

    # Multiple source samples may quantize to the same target pixel. Retain one.
    unique_flat, unique_indices = np.unique(target_flat, return_index=True)
    source_x, source_y = source_x[unique_indices], source_y[unique_indices]
    ui, vi = ui[unique_indices], vi[unique_indices]
    source_coverage = len(ui) / max(int(valid.sum()), 1)
    target_sampled = depth_dst[::pixel_stride, ::pixel_stride]
    target_valid_count = int(np.count_nonzero(np.isfinite(target_sampled) & (target_sampled > 1e-4)))
    target_coverage = len(unique_flat) / max(target_valid_count, 1)
    overlap = min(source_coverage, target_coverage)
    if len(ui) < min_valid_pixels or overlap < min_overlap_fraction:
        return {
            "valid": 0.0,
            "overlap_fraction": float(overlap),
            "source_coverage": float(source_coverage),
            "target_coverage": float(target_coverage),
            "valid_pixels": float(len(ui)),
        }

    src = cv2.resize(frame_src_bgr, (w, h), interpolation=cv2.INTER_AREA)
    dst = cv2.resize(frame_dst_bgr, (w, h), interpolation=cv2.INTER_AREA)
    lab_src = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)[source_y, source_x]
    lab_dst = cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32)[vi, ui]
    delta = lab_dst - lab_src
    median_delta = np.median(delta, axis=0)
    l_pattern_residual = np.abs(delta[:, 0] - median_delta[0])
    # Float32 is part of the reference computation. NumPy 1.x would promote
    # division of these scalars by a plain Python float to float64.
    lab_scale = np.float32(255.0)
    return {
        "valid": 1.0,
        "overlap_fraction": float(overlap),
        "source_coverage": float(source_coverage),
        "target_coverage": float(target_coverage),
        "valid_pixels": float(len(ui)),
        "luminance_pattern_residual": float(np.median(l_pattern_residual) / lab_scale),
        "global_delta_l_signed": float(median_delta[0] / lab_scale),
        "global_delta_a": float(median_delta[1] / lab_scale),
        "global_delta_b": float(median_delta[2] / lab_scale),
    }


def _pose_distance(first: np.ndarray, second: np.ndarray, depth_scale: float) -> float:
    cosine = float(_rotation_cosine(first[:, :3], second[:, :3]))
    rotation = math.degrees(math.acos(cosine))
    translation = float(np.linalg.norm(first[:, 3] - second[:, 3])) / max(depth_scale, 1e-8)
    return translation + rotation / 180.0


def _read_artifact(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    if path.is_dir() or (not path.is_file() and path.suffix.lower() != ".npz"):
        path = path / "results.npz"
    try:
        with np.load(path, allow_pickle=False) as arrays:
            depth = arrays["depth"]
            extrinsics = arrays["extrinsics"]
            intrinsics = arrays["intrinsics"]
            indices = arrays["source_frame_indices"]
            fingerprints = arrays["source_frame_fingerprints"]
    except FileNotFoundError as exc:
        raise LightingArtifactError(f"missing DA3 lighting artifact: {path}") from exc
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile, DecompressionError) as exc:
        raise LightingArtifactError(f"unreadable DA3 lighting artifact {path}: {exc}") from exc

    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise LightingArtifactError(f"DA3 source_frame_indices must be a vector of integers: {path}")
    n = len(indices)
    if not 1 <= n <= NUM_SAMPLE_FRAMES or indices[0] < 0 or np.any(indices[1:] <= indices[:-1]):
        raise LightingArtifactError(f"DA3 source_frame_indices must be in increasing order (1-40 indices): {path}")
    if fingerprints.shape != (n,) or fingerprints.dtype.kind not in "SU":
        raise LightingArtifactError(f"DA3 source_frame_fingerprints must be a vector of strings: {path}")
    try:
        frame_hashes = fingerprints.astype(str).tolist()
    except UnicodeDecodeError as exc:
        raise LightingArtifactError(f"invalid DA3 source_frame_fingerprints: {path}") from exc
    if any(len(value) != 64 or any(char not in "0123456789abcdef" for char in value) for value in frame_hashes):
        raise LightingArtifactError(f"DA3 source_frame_fingerprints must be lowercase SHA-256 digests: {path}")

    if depth.ndim != 3 or depth.shape[0] != n or min(depth.shape[1:]) < 1 or depth.dtype.kind not in "fiu":
        raise LightingArtifactError(f"DA3 depth must be a numeric array of shape (frames, height, width): {path}")
    for name, array, columns in (("extrinsics", extrinsics, 4), ("intrinsics", intrinsics, 3)):
        if array.shape != (n, 3, columns) or array.dtype.kind not in "fiu" or not np.all(np.isfinite(array)):
            raise LightingArtifactError(f"DA3 {name} must be finite with shape (frames, 3, {columns}): {path}")
        if np.any(np.linalg.det(array[:, :, :3].astype(np.float64)) == 0):
            raise LightingArtifactError(f"DA3 {name} contains a singular matrix: {path}")
    if extrinsics.dtype.kind != "f":
        extrinsics = extrinsics.astype(np.float64)
    return depth, extrinsics, intrinsics, indices, frame_hashes


def score_return_anchor(
    video_path: str | Path, artifact_path: str | Path, *, side: str,
) -> dict[str, Any]:
    """Score a decoded video using its aligned DA3 NPZ (or the directory containing it).

    Geometric failures return a status without a score. An invalid artifact or
    incomplete video decode raises a data error so it cannot count as a
    geometric failure. Per-video reliability is returned as s_light in [0, 1].
    """
    import cv2

    _normalizers(side)
    depth, extrinsics, intrinsics, stored_indices, fingerprints = _read_artifact(Path(artifact_path))
    try:
        frames, indices = sample_bgr_frames(str(video_path), n_frames=NUM_SAMPLE_FRAMES)
    except (ValueError, OSError, cv2.error) as exc:
        raise LightingVideoError(f"cannot read lighting video {video_path}: {exc}") from exc
    if not frames or len(frames) != len(indices):
        raise LightingVideoError(f"could not decode all sampled frames from lighting video {video_path}")
    if not np.array_equal(np.asarray(indices, dtype=np.int64), stored_indices):
        raise LightingArtifactError(f"sampled video indices do not match DA3 lighting artifact: {artifact_path}")
    if [frame_fingerprint(frame) for frame in frames] != fingerprints:
        raise LightingArtifactError(f"sampled video fingerprints do not match DA3 lighting artifact: {artifact_path}")
    try:
        depth_scale = _median_depth_scale(depth)
    except ValueError as exc:
        raise LightingArtifactError(f"{artifact_path}: {exc}") from exc

    return_pairs, status, pose_diagnostics = _select_pose_return_pairs(extrinsics, depth)
    result: dict[str, Any] = {
        "algorithm_version": ALGORITHM_VERSION,
        "status": status,
        "n_frames": len(frames),
        "return_pair_count": len(return_pairs),
        "return_pairs": return_pairs,
        "pose_diagnostics": pose_diagnostics,
        "valid_anchor_frames": 0,
        "frame_coverage": 0.0,
    }
    if not return_pairs:
        return result

    # Select the pose medoid of the endpoints of valid departure-return pairs.
    candidates = sorted(
        {pair["frame_out"] for pair in return_pairs}
        | {pair["frame_return"] for pair in return_pairs}
    )
    anchor = min(candidates, key=lambda candidate: sum(
        _pose_distance(extrinsics[candidate], extrinsics[other], depth_scale)
        for other in candidates
    ))
    records = []
    for frame_idx, frame in enumerate(frames):
        values = _reproject_static_overlap(
            frames[anchor], frame, depth[anchor], depth[frame_idx],
            intrinsics[anchor], extrinsics[anchor], intrinsics[frame_idx], extrinsics[frame_idx],
        )
        if values["valid"] == 1.0:
            records.append({"frame_idx": frame_idx, **values})

    valid_count = len(records)
    result.update({
        "anchor_frame": anchor,
        "valid_anchor_frames": valid_count,
        "frame_coverage": valid_count / len(frames),
    })
    if valid_count < MIN_VALID_FRAMES:
        result["status"] = "low_anchor_overlap"
        return result

    # The retained frames are already in temporal order. The calibrated
    # difference operates along this sequence, without interpolating gaps.
    exposure = np.asarray([row["global_delta_l_signed"] for row in records], dtype=np.float64)
    chroma_a = np.asarray([row["global_delta_a"] for row in records], dtype=np.float64)
    chroma_b = np.asarray([row["global_delta_b"] for row in records], dtype=np.float64)
    exposure_drift = float(np.median(np.abs(exposure)))
    p10, p50, p90 = (float(np.percentile(exposure, q)) for q in (10, 50, 90))
    second_diff = np.diff(exposure, n=2)
    flicker = float(np.mean(np.abs(second_diff)) / (p90 - p10)) if p90 - p10 > 1e-8 else 0.0
    result.update({
        "status": "valid",
        "s_light": lighting_reliability(exposure_drift, flicker, side=side),
        "global_exposure_drift": exposure_drift,
        "temporal_luma_flicker_index": flicker,
        "global_chroma_drift": float(np.median(np.hypot(chroma_a, chroma_b))),
        "spatial_luminance_residual": float(np.median([row["luminance_pattern_residual"] for row in records])),
        "median_static_overlap": float(np.median([row["overlap_fraction"] for row in records])),
        "temporal_luma_flicker_score": math.exp(-20.0 * flicker),
        "exposure_p10": p10,
        "exposure_p50": p50,
        "exposure_p90": p90,
        "frame_metrics": records,
    })
    return result
