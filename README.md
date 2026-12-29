![MBench](./assets/MBench-Logo.png)

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=red)](https://arxiv.org/abs/2606.00793)
[![HuggingFace Leaderboard](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Leaderboard-blue)](https://huggingface.co/spaces/study-overflow/MBench_Leaderboard)
[![HuggingFace Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-red)](https://huggingface.co/datasets/studyOverflow/MBench-Data)
[![Project Page](https://img.shields.io/badge/Project-Website-green?logo=googlechrome&logoColor=green)](https://peanutup.github.io/MBench-project/)
[![GitHub](https://img.shields.io/badge/GitHub-Code-black?logo=github)](https://github.com/study-overflow/MBench)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# MBench

[**English**](./README.md) | [**中文**](./README_zh.md)

**MBench** is a benchmark for the **memory capability** of long-video world models. Most existing benchmarks reward single-frame quality or short-horizon prompt following; MBench targets a harder question: when a subject leaves the frame and returns, when the camera departs from a viewpoint and comes back, or when an off-screen physical process keeps evolving, can the model maintain a consistent world state? We decompose this into three orthogonal capability axes — **Entity / Environment / Causal Consistency** — and evaluate them under two complementary settings: **MBench-A** (action-conditioned, for action-conditioned world models) and **MBench-T** (text-segment-conditioned, for long-video text continuation models).

This repository ships the full evaluation pipeline: a contract-driven, plugin-based CLI tool `mbench`, 12 official metric implementations spanning both settings, and an integrated VLM trigger judge for trigger-conditioned scoring.

If you run into problems, please open an [issue](https://github.com/study-overflow/MBench/issues).

## Table of Contents

- [Overview](#overview)
- [Updates](#updates)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Data Preparation](#data-preparation)
- [Evaluation Dimensions](#evaluation-dimensions)
- [Trigger-Conditioned Scoring](#trigger-conditioned-scoring)
- [Spatial 3D Return](#spatial-3d-return)
- [Lighting Consistency](#lighting-consistency)
- [Text Interaction](#text-interaction)
- [Score Schema](#score-schema)
- [Usage Reference](#usage-reference)
- [Output Layout](#output-layout)
- [Citation](#citation)
- [License](#license)

<a name="overview"></a>
## Overview

<img src="./assets/teaser.png" width="100%" alt="Teaser">

MBench formalises "long-video memory capability" as three orthogonal capability axes:

- **Entity Consistency** — does a subject's identity, appearance, geometry, and texture stay consistent after it exits the frame and returns?
- **Environment Consistency** — after the camera departs from a viewpoint and returns, does the 3D spatial layout, lighting, and rendering style recover?
- **Causal Consistency** — does an off-screen physical process continue plausibly? Does the model faithfully respond to external instructions (camera actions, segment-level captions)?

Each axis decomposes into 4 sub-dimensions for a total of **12 evaluation dimensions**. Each dimension is computed by a dedicated automatic metric and normalised to the `[0, 1]` range. Where the setting calls for it, the metric is gated by a Vision-Language Model trigger so that **samples that never enter the memory challenge (e.g. completely static videos) cannot inflate model rankings**. See the [Trigger-Conditioned Scoring](#trigger-conditioned-scoring) section below.

The two settings:

| Setting | `dataset_id` | Conditioning | Typical models |
|---|---|---|---|
| **MBench-A** | `mbencha` | Camera action + a single caption sentence | hy_worldplay, matrix_game_3, yume, infinite_world, lingbot_world, matrix_game_2 |
| **MBench-T** | `mbencht` | Five-segment text prompts (`condition_id=text`) | cosmos, longcat, skyreels, longlive, helios, memflow, self_forcing, causal_forcing |

Both settings share the same `samples/{subset}/{sample_id}/` directory layout; at run time only the metrics under the matching prefix are dispatched.

<a name="updates"></a>
## Updates

- **Spatial update** — [Spatial 3D Return](#spatial-3d-return) replaces Epipolar in the benchmark. The old metric IDs remain available for reproducing prior runs. Spatial Reprojection is unchanged.
- **Lighting update** — Both `environment.rendering_lighting` metrics now default to the [return-anchor method](#lighting-consistency). Use `--lighting-method legacy` to reproduce scores from the previous implementation.
- **Text Interaction update** — [MBench-T Text Interaction](#text-interaction) now uses Qwen3-VL-4B to assign an independent score to each video.
- **2026-06** — Initial public release: 12 metric implementations, MBench-A / MBench-T data adapter, canonical score schema, integrated VLM trigger judge, contract-validated CLI.

<a name="installation"></a>
## Installation

**Requirements**: Python ≥ 3.10.

```bash
git clone https://github.com/study-overflow/MBench.git
cd MBench
pip install -e .
```

**Additional dependencies**:

| Metric family | Required extras |
|---|---|
| Spatial 3D Return | `numpy`, `opencv-python`, and a [frame-aligned DA3 artifact](#spatial-3d-return) |
| Spatial reprojection / legacy epipolar, object geometry | `numpy`, `opencv-python`, plus a precomputed camera-pose artifact (you can produce it with [DepthAnything v3](https://github.com/bytedance-seed/depth-anything-3)) |
| Rendering style | `torch`, `torchvision`, `lpips`, `transformers` (DINOv2), VGG-19 weights |
| Rendering lighting | `numpy`, `opencv-python`, and a [frame-aligned DA3 artifact](#lighting-consistency) (return-anchor method) |
| Entity human (identity / appearance) | `insightface` (Buffalo_L), `torch`, `transformers` (DINOv2) |
| Entity object (texture / geometry) | `groundingdino`, `segment-anything-2`, `transformers` (DINOv2) |
| MBench-A Prompt Interaction | `open_clip_torch` |
| MBench-T Text Interaction | CUDA-enabled PyTorch and `pip install -e '.[text-interaction]'` |
| Causal self-evolution (state / correctness) | An OpenAI-compatible VLM endpoint |

A typical full setup:

```bash
pip install torch torchvision torchaudio   # match your CUDA
pip install -e '.[text-interaction]'
pip install lpips open_clip_torch insightface
pip install "segment-anything-2 @ git+https://github.com/facebookresearch/segment-anything-2.git"
pip install "groundingdino @ git+https://github.com/IDEA-Research/GroundingDINO.git"
```

Verify the install:

```bash
mbench list-metrics    # includes the two legacy Epipolar entries
```

<a name="quick-start"></a>
## Quick Start

Assuming your data is laid out under `data/MBench-A-Setup/` (see the next section) and you have prepared a [3D Return DA3 artifact](#spatial-3d-return) for each selected video:

```bash
# 1. Validate that the metric's required fields are present on a few samples.
mbench validate data/MBench-A-Setup \
    --metrics mbencha.environment.spatial_3d_return \
    --models my_model --subsets environment --limit 4

# 2. Run a real evaluation: one metric, one model.
mbench eval data/MBench-A-Setup \
    --metrics mbencha.environment.spatial_3d_return \
    --models my_model --subsets environment \
    --output runs/my_first_run
```

For an MBench-T run with a VLM trigger:

```bash
export MBENCH_VLM_BASE_URL="https://your-openai-compat-endpoint.example.com/v1"
export MBENCH_VLM_API_KEY="sk-..."
export MBENCH_VLM_MODEL="gpt-4o"

mbench eval data/MBench-T-Setup \
    --metrics mbencht.entity.human_identity_consistency \
    --models my_model --subsets human \
    --vlm-judge openai-compatible \
    --output runs/my_t_run_with_trigger
```

Without `--vlm-judge`, the same command still runs in **raw-consistency mode** (no API call); the metric still emits `score`, just without trigger gating.

<a name="data-preparation"></a>
## Data Preparation

You can follow this section to lay out the data your own model produces, and evaluate your own model:

```
data/MBench-{A|T}-Setup/
├── dataset.yaml
├── samples/{subset}/{sample_id}/
│   ├── sample.json                   # metadata (object_anchor, caption_segments, …)
│   └── reference.png / source_video.mp4         # optional ground-truth assets
└── models/{model_id}/
    ├── samples.jsonl                 # one line per (sample × condition) generation
    ├── outputs/{subset}/{sample_id}/{condition_id}/video.mp4
    └── artifacts/{subset}/{sample_id}/{condition_id}/da3/results.npz
                                      # used by spatial / object-geometry / causal-action metrics
```

The four subsets (`human`, `object`, `environment`, `causal`) match the metric subsets one-to-one. Currently `condition_id` is `{action}_{length}` for MBench-A (e.g. `left_then_right_25s`, `forward_then_backward_10s`) and the literal string `text` for MBench-T. You are free to add new conditions of your own (e.g. new camera-trajectory conditions).

A minimal `dataset.yaml`:

```yaml
dataset_id: mbencha           # or mbencht
dataset_name: My MBench-A Setup
version: '1.0'
path_mode: relative_to_dataset_root

subsets:
  environment: {description: Environment / spatial memory.}
  human:       {description: Human entity identity memory.}
  object:      {description: Object entity identity memory.}
  causal:      {description: Causal / interaction memory.}

condition_id:
  pattern: "{action}_{length}"

paths:
  output_video: models/{model_id}/outputs/{subset}/{sample_id}/{condition_id}/video.mp4
  artifact_da3: models/{model_id}/artifacts/{subset}/{sample_id}/{condition_id}/da3/results.npz
```

A `samples.jsonl` line per generated rollout:

```json
{"item_id": "human:my_sample_001:left_then_right_25s", "dataset_id": "mbencha", "subset": "human", "sample_id": "my_sample_001", "condition_id": "left_then_right_25s", "model_id": "my_model", "media": {"videos": [{"path": "outputs/human/my_sample_001/left_then_right_25s/video.mp4", "role": "generated"}]}, "artifacts": {"da3": {"path": "artifacts/human/my_sample_001/left_then_right_25s/da3/results.npz"}}}
```

**`sample.json` required fields by subset**:

- `object`: T side requires `metadata.object_card`, A side requires `metadata.object_anchor`, describing the target object.
- `causal`: T side requires `metadata.caption_segments`, A side requires `annotations.action` or `metadata.caption`.
- `environment` / `human`: only `media.videos` is required; segment-level captions help the T-side trigger judge.

DA3 camera-pose artifacts are produced externally — see [DA3](https://github.com/lemmingforever/DA3); MBench only consumes the resulting `results.npz`.
[Spatial 3D Return](#spatial-3d-return) and [return-anchor Lighting](#lighting-consistency) each require a dedicated DA3 artifact aligned to their respective frame samples.

<a name="evaluation-dimensions"></a>
## Evaluation Dimensions

The 12 dimensions and their registration names:

| Axis | Sub-dimension | MBench-A | MBench-T |
|---|---|---|---|
| **Entity** | Human Identity | `mbencha.entity.human_identity_consistency` | `mbencht.entity.human_identity_consistency` |
| | Human Appearance | `mbencha.entity.human_appearance_consistency` | `mbencht.entity.human_appearance_consistency` |
| | Object Texture | `mbencha.entity.object_texture_consistency` | `mbencht.entity.object_texture_consistency` |
| | Object Geometry | `mbencha.entity.object_geometry_consistency` | `mbencht.entity.object_geometry_consistency` |
| **Environment** | Spatial 3D Return | `mbencha.environment.spatial_3d_return` | `mbencht.environment.spatial_3d_return` |
| | Spatial Reprojection | `mbencha.environment.spatial_reprojection` | `mbencht.environment.spatial_reprojection` |
| | Rendering Style | `mbencha.environment.rendering_style` | `mbencht.environment.rendering_style` |
| | Rendering Lighting | `mbencha.environment.rendering_lighting` | `mbencht.environment.rendering_lighting` |
| **Causal** | Action Interaction | `mbencha.causal.camera_interaction` | – |
| | Text Interaction | `mbencha.causal.prompt_interaction` | `mbencht.causal.prompt_interaction` |
| | Self-Evolution: State | `mbencha.causal.state_progress` | `mbencht.causal.state_progress` |
| | Self-Evolution: Correctness | `mbencha.causal.progress_correctness` | `mbencht.causal.progress_correctness` |

`mbench list-metrics` prints the live registry with one-line descriptions per metric.

<a name="trigger-conditioned-scoring"></a>
## Trigger-Conditioned Scoring

A model can game a memory benchmark by generating static, overly conservative content — never engaging with the challenge — and walk away with an inflated consistency score. MBench prevents this by **decoupling reliability from coverage**:

- **Memory Reliability** $S^{\text{rel}}$ — average consistency, computed **only on samples that actually triggered the memory challenge**.
- **Trigger Coverage** $C^{\text{trig}}$ — fraction of samples that triggered the memory challenge.
- **M-Score** — the harmonic mean of the two: $\text{M-Score} = 2 \cdot S^{\text{rel}} \cdot C^{\text{trig}} / (S^{\text{rel}} + C^{\text{trig}})$.

**Where the trigger fires**:

| Setting | Trigger source | Default behaviour |
|---|---|---|
| **MBench-T metrics with a semantic trigger** | A VLM judge over 8 uniformly sampled frames + caption segments | OFF; opt in by passing `--vlm-judge openai-compatible` |
| **MBench-A** | Not used (action-conditioned rollouts deterministically actuate the memory challenge — paper §App) | Always OFF, even if `--vlm-judge` is passed |

Configure the VLM via CLI flags or environment variables:

```bash
export MBENCH_VLM_BASE_URL="..."     # OpenAI-compatible /v1 endpoint
export MBENCH_VLM_API_KEY="..."
export MBENCH_VLM_MODEL="..."        # any vision-capable model id

# or pass per-run:
mbench eval ... --vlm-judge openai-compatible \
    --vlm-base-url "$MBENCH_VLM_BASE_URL" \
    --vlm-api-key  "$MBENCH_VLM_API_KEY" \
    --vlm-model    "$MBENCH_VLM_MODEL"
```

For ablation runs, pass `--ignore-trigger` to force the trigger gate off even when `--vlm-judge` is set.

<a name="spatial-3d-return"></a>
## Spatial 3D Return

3D Return measures whether corresponding visible scene points occupy consistent 3D positions when the camera revisits a scene. From up to 32 uniformly sampled video frames, it chooses up to five non-overlapping early/late pairs from the first and last quarters, with at least half the sampled sequence between paired frames. It matches SIFT features in both directions (ratio test: 0.85), lifts them using depth and pose, and checks that both projected points are visible and within the image. A pair needs at least five such matches spanning at least three cells of an 8 × 6 grid. Each point's 3D distance is divided by the pair's median valid depth. The median within each cell and then the median across occupied cells gives the pair error. The arithmetic mean of valid pair errors is the video error $E$; video reliability is $\exp(-E)$.

Prepare a dedicated NPZ from the exact generated video before running `mbench eval`. To reproduce the benchmark, DA3-GIANT-1.1 processes the sampled frames in independent chunks of up to 16 (`process_res=504`, `upper_bound_resize`, `saddle_balanced`).

```bash
python scripts/prepare_3d_return_da3.py --video /path/to/video.mp4 \
    --output /path/to/spatial_3d_return_da3/results.npz
```

Place it at `models/{model_id}/artifacts/environment/{sample_id}/{condition_id}/spatial_3d_return_da3/results.npz` or set `artifacts.spatial_3d_return_da3.path` in the model's `samples.jsonl`. Evaluation decodes the video and verifies the NPZ's sampled frame indices and fingerprints. For compatibility with the historical benchmark, the scorer interprets DA3's native world-to-camera matrices as camera-to-world transforms and does not align the coordinate frames of independent chunks. Treat these scores as a spatial consistency proxy; the reconstructed points are not in a verified common physical coordinate system.

```bash
mbench eval data/MBench-A-Setup --metrics mbencha.environment.spatial_3d_return \
    --models my_model --subsets environment --output runs/3d_return_a

mbench eval data/MBench-T-Setup --metrics mbencht.environment.spatial_3d_return \
    --models my_model --subsets environment \
    --spatial-trigger-labels labels.jsonl --output runs/3d_return_t
```

Action uses the prescribed camera motion and has no semantic trigger. For Text, use `--spatial-trigger-labels` with the [Lighting label schema](#lighting-consistency) to replay recorded decisions, or pass `--vlm-judge openai-compatible` for new decisions. If no source is configured, all Text items are assumed triggered; use that mode only for smoke tests or ablations.

In `summary.json`, `scores.score` averages video reliability over videos that triggered and have at least one valid pair. `trigger_coverage` is the share of videos that triggered (1 on Action), `geometry_coverage` is the share of triggered videos with a valid pair, and `effective_coverage` is the share of all selected videos that meet both conditions. The model's Table 2 value is `100 * scores.m_score`, the harmonic mean of reliability and effective coverage, scaled to 100. Untriggered videos or videos with no valid pair have no item score and still count toward coverage. A run with missing or mismatched inputs is incomplete and does not report an M-Score for the affected model.

To reproduce older Epipolar scores, select `mbencha.environment.spatial_epipolar` or `mbencht.environment.spatial_epipolar` explicitly.

<a name="lighting-consistency"></a>
## Lighting Consistency

The existing `mbencha.environment.rendering_lighting` and `mbencht.environment.rendering_lighting` IDs use the same algorithm. It selects a common anchor view from a detected camera departure and return, then uses depth and pose to estimate which pixels correspond to the same visible surfaces. A frame needs at least 1,000 distinct pixel matches and 3% overlap; a video needs at least 12 valid frames. Using matched pixels reduces the effect of changes in scene content as the camera moves.

The video `score` is $\operatorname{sigmoid}(-0.3z_{\mathrm{exp}}-0.7z_{\mathrm{flicker}})$ on `[0, 1]` (higher is better). The two terms measure global CIELAB lightness drift and temporal flicker. They use the fixed mean and standard deviation for each setting from the revised Table 2 evaluation; evaluating a different batch does not refit these constants. The raw exposure, flicker, spatial residual, and chroma diagnostics are available in item metadata.

Prepare DA3 outside `mbench eval`. The Lighting NPZ must contain `depth`, `intrinsics`, `extrinsics`, `source_frame_indices`, and `source_frame_fingerprints` for MBench's uniform sampling of up to 40 frames. The indices and decoded-frame fingerprints must match the input video. Save the file at `models/{model_id}/artifacts/environment/{sample_id}/{condition_id}/lighting_da3/results.npz`, or set `artifacts.lighting_da3.path` in the model's `samples.jsonl` to use a different path. An existing file under `artifacts.da3` can also be used if it passes the same checks.

```bash
python scripts/prepare_lighting_da3.py --video /path/to/video.mp4 \
    --output /path/to/lighting_da3/results.npz
```

See `python scripts/prepare_lighting_da3.py --help` for the DA3 setup and options. To reproduce Table 2, v1 replays the historical DA3 preparation in independent 8-frame chunks and the reference scorer's convention of interpreting DA3's native world-to-camera matrices as camera-to-world. Keep the stored matrices as produced by DA3. Correcting the convention or the alignment between chunks changes the score and requires a new metric version and calibration.

```bash
# Action: no semantic trigger; the geometric return check still applies.
mbench eval data/MBench-A-Setup \
    --metrics mbencha.environment.rendering_lighting \
    --models my_model --subsets environment --output runs/lighting_a

# Text: use the recorded semantic trigger labels for a reproducible run.
mbench eval data/MBench-T-Setup \
    --metrics mbencht.environment.rendering_lighting \
    --models my_model --subsets environment \
    --lighting-trigger-labels labels.jsonl --output runs/lighting_t
```

The label file needs one record per selected Text item, keyed by `(model_id, item_id)` (e.g. `{"model_id":"my_model","item_id":"environment:scene_001:text","triggered":true}`). `trigger_score` is optional. Use `--vlm-judge openai-compatible` instead to generate new labels; a fresh run can differ from the recorded Table 2 labels. Without either source, or with `--ignore-trigger`, Text scores are for ablations only.

For each model, `summary.json` reports `scores.score` as mean reliability among the items that triggered and have valid anchor comparisons. `trigger_coverage` counts the fraction that triggered (`1` on Action); `pose_coverage` counts the fraction of triggered items with valid anchor comparisons; `effective_coverage` counts the fraction of all intended items that both triggered and are valid. The Table 2 Lighting column is `100 * scores.m_score`, where `m_score` is the harmonic mean of reliability and effective coverage. Items that fail the semantic trigger or have no valid anchor receive no video score. Missing or mismatched artifacts and judge errors are reported separately, and an incomplete model run has no `m_score`.

For Table 2 reproduction, use the original generated videos, matching DA3 artifacts and recorded Text labels with the same item selection. For earlier releases, use `--lighting-method legacy` on either setting.

<a name="text-interaction"></a>
## Text Interaction

`mbencht.causal.prompt_interaction` scores how well each generated video follows its five ordered captions. It passes up to 16 uniformly sampled RGB frames as a video input to [Qwen3-VL-4B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking), retaining the source frame indices and frame rate. Each caption corresponds to one fifth of the video. The judge rates whether the requested event is absent or contradicted, partially fulfilled or mistimed, or clearly present in the expected interval and order. Ratings cover the events and the requested camera or environment interactions; visual polish does not affect the rubric. The per-video `score` is the sum of the five ratings divided by their maximum possible total, in `[0, 1]`. Each video is judged independently, and there is no separate semantic trigger. The MBench-A Prompt Interaction implementation still uses OpenCLIP.

Install CUDA-enabled PyTorch for your GPU, then install the metric's extras:

```bash
pip install -e '.[text-interaction]'

mbench eval data/MBench-T-Setup --metrics mbencht.causal.prompt_interaction \
    --models my_model --subsets causal --output runs/text_interaction
```

The default checkpoint is `Qwen/Qwen3-VL-4B-Thinking` and the default device is `cuda:0`. Set `--text-interaction-model /path/to/Qwen3-VL-4B-Thinking` to use a local copy, or `--text-interaction-device cuda:1` to select another GPU. No VLM API is needed. Only causal items are scored, including when the same run evaluates other subsets.

The `score` in the metric's `items.jsonl` is per-video reliability. For a complete model run, `summary.json` reports `scores.score` as the arithmetic mean $S$ over the selected videos and `scores.m_score` as $2S/(1+S)$, the harmonic mean of $S$ and fixed coverage of 1. Both are in `[0, 1]`; Table II reports `100 * scores.m_score`. Missing inputs or inference failures are marked invalid, and the affected model's summary omits `m_score`.

<a name="text-interaction-results"></a>
### Table II results

The revised Text column uses 391 MBench-T causal samples for each of the eight continuation models. All 3,128 videos received a score.

| Continuation model | Text M-Score (0–100) |
|---|---:|
| MemFlow | 89.81 |
| Self Forcing | 88.17 |
| SkyReels V2 | 89.42 |
| LongLive | 91.16 |
| Longcat-Video | 93.07 |
| Cosmos-Predict 2.5 | 94.38 |
| Causal Forcing | 90.23 |
| Helios | 88.19 |

<a name="score-schema"></a>
## Score Schema

Metrics use the following canonical fields at the unit and item layers. Spatial 3D Return, Lighting, and MBench-T Text Interaction also report `m_score` in their model summaries:

| Key | Range | When present | Meaning |
|---|---|---|---|
| `score` | [0, 1] | Always (when valid) | The normalised score. |
| `score_raw` | native unit | Metrics with a distinct raw score | Raw signal before normalisation, such as a distance or the sum of Text Interaction stage ratings. |
| `triggered` | {0.0, 1.0} | T-side metrics with a semantic trigger | Whether the VLM trigger fired (0 → sample skipped from the reliability average). |
| `trigger_score` | [0, 1] | T-side metrics with a semantic trigger | Normalised VLM trigger confidence. |

Examples (after `mbench eval`):

```json
// mbencha.environment.spatial_3d_return  item scores
{"score": 0.7788, "score_raw": 0.25}

// mbencht.causal.progress_correctness  summary.json group
{"score": 0.74, "score_raw": 3.7, "triggered": 1.0, "trigger_score": 0.6}

// mbencht.* untriggered sample
{"triggered": 0.0, "trigger_score": 0.2}
```

<a name="usage-reference"></a>
## Usage Reference

### List registered metrics

```bash
mbench list-metrics
```

### Validate (strict)

```bash
mbench validate <source> --metrics <csv> [--models …] [--subsets …] [--limit N]
    [--lighting-method {return-anchor,legacy}]
```

Any contract violation exits non-zero.

### Eval (lenient — skips bad items, runs the rest)

```bash
mbench eval <source> --metrics <csv> --output runs/<run_name>
    [--models <csv>] [--subsets <csv>] [--conditions <csv>]
    [--sample-ids <csv>] [--limit N]
    [--vlm-judge openai-compatible
       --vlm-base-url <URL> --vlm-api-key <KEY> --vlm-model <ID>
       --vlm-n-frames 8 --vlm-max-retries 3]
    [--workers N]                 # parallel across items
    [--ignore-trigger]            # bypass VLM trigger gate (ablation only)
    [--lighting-method {return-anchor,legacy}]
    [--lighting-trigger-labels <JSONL>]
    [--spatial-trigger-labels <JSONL>]
    [--text-interaction-model <PATH_OR_HF_ID>] [--text-interaction-device <DEVICE>]
    [--no-progress-bar] [--quiet] [--no-log-file]
```

### Prepare auxiliary artifacts (never auto-invoked during eval)

```bash
mbench prepare <source> --producer <name> --output artifacts/
```

### Python API

```python
from mbench.core.pipeline import run_eval
from mbench.core.registry import metric_registry, adapter_registry, aggregator_registry
import mbench.cli; mbench.cli._bootstrap()    # register all built-in plugins

adapter = adapter_registry.get("mbench-dir")
items = adapter.load("data/MBench-A-Setup", subsets=["environment"], limit=4)
metric = metric_registry.get("mbencha.environment.spatial_3d_return")
aggregator = aggregator_registry.get("mean")

summary = run_eval(items, [metric], aggregator, "runs/python_api_demo")
```

<a name="output-layout"></a>
## Output Layout

```
runs/<run_name>/
├── items.jsonl              # one line per evaluated sample (item_id, model_id)
├── eval.log                 # per-item progress log (timestamps, scores, errors)
└── metrics/<metric_name>/
    ├── units.jsonl          # one UnitResult per evaluation unit (frame pair, track, segment, …)
    ├── items.jsonl          # one ItemResult per sample (aggregated from units)
    └── summary.json         # SummaryResult grouped by model_id
```

`UnitResult.metadata['raw_scores']` preserves the metric's original internal fields (the ones dropped by the canonical projection), useful for after-the-fact debugging or re-deriving alternative score keys offline.

<a name="citation"></a>
## Citation

If MBench helps your research, please cite us:

```bibtex
@article{zhang2026mbench,
  title         = {MBench: A Comprehensive Benchmark on Memory Capability for Video World Models},
  author        = {Zhang, Shengjun and Zhang, Zhang and Huang, Simin and Tang, Zhenyu and Wang, Hanyang and Dai, Chensheng and Chen, Min and Li, Yifan and Li, Yuxin and Chen, Yingjie and Liu, Hao and Li, Chen and Duan, Yueqi},
  year          = {2026},
  eprint        = {2606.00793},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2606.00793}
}
```

<a name="license"></a>
## License

The code is released under the [MIT License](LICENSE).
