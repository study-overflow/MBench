# MBench Demo

End-to-end smoke test that covers the current benchmark metrics on both sides:
8 real samples (4 MBench-A action-conditioned + 4 MBench-T text-conditioned),
spanning all four subsets (`causal` / `environment` / `human` / `object`),
and 23 benchmark metrics (12 on the A side + 11 on the T side).

`run_demo.sh` evaluates each metric independently and prints a categorized
summary so you can see at a glance which metrics produced real scores and
which were skipped, with the cause for every skip.

## What ships in this directory

```
demo/
├── README.md                  # this file
├── run_demo.sh                # one-shot 23-metric runner
└── dataset/
    ├── a/                     # MBench-A subset
    │   ├── dataset.yaml
    │   ├── samples/{causal,environment,human,object}/<sample_id>/
    │   │   ├── sample.json                   ← tracked
    │   │   ├── source_video.mp4              ← gitignored (heavy)
    │   │   ├── first_frame.png               ← gitignored
    │   │   └── reference.png  (object only)  ← gitignored
    │   └── models/matrix_game_2/
    │       ├── samples.jsonl                 ← tracked (4 items)
    │       ├── outputs/<subset>/<sid>/<cond>/video.mp4   ← gitignored
    │       └── artifacts/<subset>/<sid>/<cond>/
    │           ├── da3/results.npz          ← gitignored
    │           ├── spatial_3d_return_da3/results.npz ← prepare separately for 3D Return
    │           └── lighting_da3/results.npz ← prepare separately for Lighting
    └── t/                     # MBench-T subset (longcat, 4 items, same shape)
```

The directory tree, the `dataset.yaml`, all `sample.json` files, and the per-model
`samples.jsonl` are tracked. Videos, ground-truth media, and DA3 artifacts are
**gitignored** because they total >1 GB; on a fresh `git clone` you get the
metadata only and need to repopulate the heavy files (see *Heavy files* below).

## Sample coverage

|     | A — `matrix_game_2`                                                      | T — `longcat`                                       |
|-----|--------------------------------------------------------------------------|-----------------------------------------------------|
| causal      | `a00110_01560` / `left_then_right_25s` (DA3 ✓)                   | `a00786_00064_dimming` / `text` (DA3 ✗)             |
| environment | `sample_051_a5b4a90f` / `left_then_right_25s` (DA3 ✓)            | `mem_dl3dv_bd3da6c5…107ac3a959` / `text` (DA3 ✓)     |
| human       | `mem_openhumanvid_9da45b…1a6023` / `right_then_left_25s` (DA3 ✗) | `mem_openhumanvid_784aff…b91b733` / `text` (DA3 ✗)   |
| object      | `sample_115_b7816bd8` / `left_then_right_25s` (DA3 ✓)            | `vobj_sample_068_3f64c617` / `text` (DA3 ✓)          |

The sample table refers to the DA3 artifacts in the original demo bundle. The
three samples without them can skip spatial/geometry metrics. An existing artifact
may still lack the frame alignment required by 3D Return or Lighting.

## Running

From the repository root:

```bash
bash demo/run_demo.sh
```

Each metric prints `pass` / `skip <reason>` / `fail`, then a summary block.
Per-metric outputs land under `demo/output/<side>/<metric>/`, and the raw
stdout for each metric lands under `demo/output/logs/<side>__<metric>.log`.

## Testing Spatial 3D Return

Use `scripts/prepare_3d_return_da3.py` to prepare a separate, aligned NPZ for
the exact generated environment video. Save it as
`spatial_3d_return_da3/results.npz` under the corresponding artifact directory
shown above. See the [3D Return setup instructions](../README.md#spatial-3d-return).
The original demo DA3 artifacts were prepared for other metrics.

```bash
mbench eval demo/dataset/a --metrics mbencha.environment.spatial_3d_return \
    --subsets environment --output demo/output/3d_return_a

mbench eval demo/dataset/t --metrics mbencht.environment.spatial_3d_return \
    --subsets environment --output demo/output/3d_return_t
```

The Text command assumes triggered items for a smoke test. Use recorded labels
with `--spatial-trigger-labels` or configure the VLM judge for a trigger-conditioned run.
Videos with too few visible matches in every candidate frame pair receive no
individual score. For older results, the same commands can explicitly select
`mbencha.environment.spatial_epipolar` or `mbencht.environment.spatial_epipolar`.

## Testing Lighting

Both Lighting IDs now use the return-anchor method. To test it with the demo,
prepare a separate NPZ for each generated environment video using
`scripts/prepare_lighting_da3.py` and save it as `lighting_da3/results.npz`
under the corresponding artifact directory shown above. Follow the
[Lighting setup instructions](../README.md#lighting-consistency) for details.
Scoring can run on CPU once the artifacts have been prepared.

```bash
mbench eval demo/dataset/a --metrics mbencha.environment.rendering_lighting \
    --subsets environment --output demo/output/lighting_a

mbench eval demo/dataset/t --metrics mbencht.environment.rendering_lighting \
    --subsets environment --output demo/output/lighting_t \
    --lighting-trigger-labels labels.jsonl
```

Action has no semantic trigger; Text takes a complete label file for the selected
items or an explicitly configured `--vlm-judge openai-compatible`. For a
judge-free Text smoke test, omit `--lighting-trigger-labels`; those scores are
for debugging only. Without a valid camera return and sufficient overlap there
is no per-video score, which is an expected outcome. Add `--lighting-method
legacy` to either command to exercise the former metric, and omit the Lighting
label flag in legacy mode.

## Testing Text Interaction

The Text Interaction demo scores the causal sample's generated video with
Qwen3-VL-4B-Thinking. Install CUDA-enabled PyTorch first, then run the following
from the repository root:

```bash
pip install -e '.[text-interaction]'

mbench eval demo/dataset/t --metrics mbencht.causal.prompt_interaction \
    --subsets causal --output demo/output/text_interaction
```

The first run downloads the checkpoint if it is not cached. To use local weights,
add `--text-interaction-model /path/to/Qwen3-VL-4B-Thinking`. The default device is
`cuda:0`; select a different GPU with `--text-interaction-device`. The scorer
needs no DA3 artifact or VLM API.

The full demo skips this metric by default to avoid the download. Run
`MBENCH_DEMO_TEXT_INTERACTION=1 bash demo/run_demo.sh` to include it.
Set `MBENCH_TEXT_INTERACTION_MODEL` or `MBENCH_TEXT_INTERACTION_DEVICE` to
override the full demo's checkpoint or device.

## Interpreting skips

The number of metrics that pass depends on the installed extras, which artifacts
are present, and the evidence in the videos. There is no fixed pass/skip total.

| Skip reason                                  | Affected metrics | How to unlock |
|----------------------------------------------|---|---|
| `missing Python dep (insightface)`            | T-human × 2, A-human × 2 (silent) | `pip install insightface onnxruntime` and download the `buffalo_l` ArcFace pack |
| `missing Python dep (lpips)`                  | T-rendering_style                  | `pip install lpips` (downloads VGG weights on first call) |
| `Qwen Text Interaction disabled`              | T-prompt_interaction               | Install the Text Interaction extras on a CUDA host and run with `MBENCH_DEMO_TEXT_INTERACTION=1` |
| `no GPU / CUDA driver`                        | A-prompt_interaction, T-prompt_interaction | Run on a CUDA host |
| `VLM judge not configured (--vlm-judge)`      | state_progress × 2, progress_correctness × 2 | `export MBENCH_VLM_BASE_URL=… MBENCH_VLM_API_KEY=… MBENCH_VLM_MODEL=…` and add `--vlm-judge openai-compatible` to the eval command |
| `missing DA3 artifact`                        | object_geometry × 2                | Download the DA3 pack (see below) and copy `results.npz` into the matching `artifacts/<subset>/<sid>/<cond>/da3/` directory |
| Missing or mismatched 3D Return artifact      | A/T spatial_3d_return              | Prepare a frame-aligned NPZ from the exact generated video and set `artifacts.spatial_3d_return_da3.path` |
| No valid 3D Return pair                      | A/T spatial_3d_return              | Check the pair metadata for too few visible matches or too little grid coverage; keep these items in the coverage denominator |
| Missing or mismatched Lighting artifact       | A/T rendering_lighting            | Prepare a frame-aligned NPZ from the exact generated video and set `artifacts.lighting_da3.path` |
| No valid return anchor                        | A/T rendering_lighting            | Check the item status for no departure, no return, or insufficient overlap; keep these items in coverage |
| `SIFT/DA3: no valid frame-pair scores`        | A spatial_reprojection / rendering_style on `matrix_game_2` | A 25-second `left_then_right_25s` rollout has very little camera-direction overlap. Check a condition with more overlap. |
| `no valid items` (catch-all)                  | A-entity × 3, A/T-object_texture, A-prompt_interaction | Usually a downstream signal-not-found case (no face/object track recovered, or CLIP segment count mismatch). See the per-metric log under `demo/output/logs/`. |

## Heavy files (videos / DA3) — cloud-drive download

To keep the public repo small (<1 MB), every `video.mp4`, `source_video.mp4`,
`first_frame.png`, `reference.png`, and `da3/results.npz` is gitignored.
Download the demo bundle from the cloud drive and unpack it on top of
`demo/dataset/` so each path lines up with the existing tree:

```
https://drive.google.com/drive/folders/1Fpa21xpbfC8MN-GO86mMvJegGda8UDMK?usp=sharing
```

After unpacking you should have, e.g.:

```
demo/dataset/a/models/matrix_game_2/outputs/causal/a00110_01560/left_then_right_25s/video.mp4
demo/dataset/a/models/matrix_game_2/artifacts/causal/a00110_01560/left_then_right_25s/da3/results.npz
demo/dataset/a/samples/causal/a00110_01560/source_video.mp4
...
```

Then run `bash demo/run_demo.sh`. For Spatial 3D Return and return-anchor
Lighting, also prepare the frame-aligned NPZs described above.

## Output layout (per metric)

```
demo/output/
├── logs/<side>__<metric>.log        # raw mbench stdout/stderr
└── <side>/<metric>/
    ├── eval.log                     # mbench's own progress log
    ├── items.jsonl                  # per-item results (one row per sample)
    └── metrics/<metric>/
        ├── units.jsonl              # per-evaluation-unit raw scores
        ├── items.jsonl              # canonical item-level scores
        └── summary.json             # aggregated per-model
```

For [Spatial 3D Return](../README.md#spatial-3d-return), [return-anchor
Lighting](../README.md#lighting-consistency), and [MBench-T Text
Interaction](../README.md#text-interaction), `summary.json` includes the
model-level `m_score` for complete runs. The item `score` is per-video reliability.
