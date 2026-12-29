![MBench](./assets/MBench-Logo.png)

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?logo=arxiv&logoColor=red)](https://arxiv.org/abs/2606.00793)
[![HuggingFace Leaderboard](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Leaderboard-blue)](https://huggingface.co/spaces/study-overflow/MBench_Leaderboard)
[![HuggingFace Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-red)](https://huggingface.co/datasets/studyOverflow/MBench-Data)
[![Project Page](https://img.shields.io/badge/Project-Website-green?logo=googlechrome&logoColor=green)](https://peanutup.github.io/MBench-project/)
[![GitHub](https://img.shields.io/badge/GitHub-Code-black?logo=github)](https://github.com/study-overflow/MBench)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# MBench

[**English**](./README.md) | [**中文**](./README_zh.md)

**MBench** 是一套面向长视频世界模型的**记忆能力**评测基准。当前主流基准多以单帧画质或短时 prompt 跟随作为奖励信号，而 MBench 关注的是更难的问题：当主体离开画面后再出现、相机偏离视点后再回到原处、或者画面外有物理过程在持续演化时，模型能否维持一致的世界状态。我们将这一问题分解为三条正交的能力线 —— **Entity / Environment / Causal Consistency**，并在两种互补设定下评测：**MBench-A**（动作条件，针对 action-conditioned 世界模型）与 **MBench-T**（文本分段条件，针对长视频文本续写模型）。

本仓库提供完整的评测流水线：契约驱动、插件化的命令行工具 `mbench`、横跨两种设定的 12 个官方 metric 实现、与 metric 内嵌的 VLM trigger judge（用于 trigger-conditioned 打分）。

如有问题，请在 [GitHub Issues](https://github.com/study-overflow/MBench/issues) 中提出。

## 目录

- [概览](#overview)
- [更新日志](#updates)
- [安装](#installation)
- [快速开始](#quick-start)
- [数据准备](#data-preparation)
- [评测维度](#evaluation-dimensions)
- [Trigger-Conditioned 打分](#trigger-conditioned-scoring)
- [三维回访一致性](#spatial-3d-return)
- [光照一致性](#lighting-consistency)
- [文本交互](#text-interaction)
- [分数 Schema](#score-schema)
- [使用参考](#usage-reference)
- [输出结构](#output-layout)
- [引用](#citation)
- [许可证](#license)

<a name="overview"></a>
## 概览

<img src="./assets/teaser.png" width="100%" alt="Teaser">

MBench 把"长视频记忆能力"这件事形式化为三条正交的能力线：

- **Entity Consistency** —— 主体的身份、外观、几何、纹理在离开画面再出现后是否保持一致？
- **Environment Consistency** —— 相机偏离视点再回到原处后，3D 空间结构、光照、渲染风格是否能恢复？
- **Causal Consistency** —— 画面外的物理过程能否合乎逻辑地继续？模型能否忠实响应外部指令（相机动作、分段 caption）？

每条能力线再细分 4 个子维度，共 **12 个评测维度**。每个维度都用一个专门的自动指标计算，归一化到 `[0, 1]` 范围。在合适的设定下，metric 还会被一个视觉语言模型 trigger 门控住，**避免那些根本没进入记忆挑战的样本（例如完全静态的视频）拉高模型排名**。详见下方 [Trigger-Conditioned 打分](#trigger-conditioned-scoring) 章节。

两种设定：

| 设定 | `dataset_id` | 条件形式 | 典型模型 |
|---|---|---|---|
| **MBench-A** | `mbencha` | 相机动作 + 单句caption描述 | hy_worldplay、matrix_game_3、yume、infinite_world、lingbot_world、matrix_game_2 |
| **MBench-T** | `mbencht` | 五段文本 prompt（`condition_id=text`） | cosmos、longcat、skyreels、longlive、helios、memflow、self_forcing、causal_forcing |

两种设定共用同一份 `samples/{subset}/{sample_id}/` 目录结构；运行时只调度对应前缀下的 metric。

<a name="updates"></a>
## 更新日志

- **空间指标更新** — [三维回访一致性（Spatial 3D Return）](#spatial-3d-return)取代基准中的 Epipolar 指标。旧指标 ID 仍可用于复现此前结果，Spatial Reprojection 不变。
- **光照指标更新** — 两侧的 `environment.rendering_lighting` 默认使用[返回视角锚点法](#lighting-consistency)。复现旧版分数时传入 `--lighting-method legacy`。
- **文本交互指标更新** — [MBench-T 文本交互](#text-interaction)改用 Qwen3-VL-4B 对每条视频独立评分。
- **2026-06** — 首次公开发布：12 个 metric 实现、MBench-A / MBench-T 数据适配器、canonical 分数 schema、内嵌 VLM trigger judge、契约校验 CLI。

<a name="installation"></a>
## 安装

**环境要求**：Python ≥ 3.10。

```bash
git clone https://github.com/study-overflow/MBench.git
cd MBench
pip install -e .
```

**其他依赖**：

| Metric 类别 | 所需额外依赖 |
|---|---|
| 三维回访一致性 | `numpy`、`opencv-python`、[与视频帧对齐的 DA3 文件](#spatial-3d-return) |
| 空间 reprojection / 旧版 epipolar、物体几何 | `numpy`、`opencv-python`，以及预先算好的相机位姿文件（可用 [DepthAnything v3](https://github.com/bytedance-seed/depth-anything-3) 生成） |
| 渲染风格 | `torch`、`torchvision`、`lpips`、`transformers`（DINOv2）、VGG-19 权重 |
| 渲染光照 | `numpy`、`opencv-python`、[与视频帧对齐的 DA3 文件](#lighting-consistency)（返回视角锚点法） |
| Entity human（identity / appearance） | `insightface`（Buffalo_L）、`torch`、`transformers`（DINOv2） |
| Entity object（texture / geometry） | `groundingdino`、`segment-anything-2`、`transformers`（DINOv2） |
| MBench-A Prompt Interaction | `open_clip_torch` |
| MBench-T 文本交互 | 支持 CUDA 的 PyTorch，以及 `pip install -e '.[text-interaction]'` |
| Causal self-evolution（state / correctness） | OpenAI 兼容协议的 VLM endpoint |

典型完整安装：

```bash
pip install torch torchvision torchaudio   # 选择匹配你的 CUDA 版本
pip install -e '.[text-interaction]'
pip install lpips open_clip_torch insightface
pip install "segment-anything-2 @ git+https://github.com/facebookresearch/segment-anything-2.git"
pip install "groundingdino @ git+https://github.com/IDEA-Research/GroundingDINO.git"
```

验证安装：

```bash
mbench list-metrics    # 也会列出两项旧版 Epipolar 指标
```

<a name="quick-start"></a>
## 快速开始

假设你的数据已按 `data/MBench-A-Setup/` 组织（见下一节），且已为每段待评视频准备[三维回访所需的 DA3 文件](#spatial-3d-return)：

```bash
# 1. 校验该 metric 所需字段在若干样本上是否齐全
mbench validate data/MBench-A-Setup \
    --metrics mbencha.environment.spatial_3d_return \
    --models my_model --subsets environment --limit 4

# 2. 跑一次真实评测：单 metric、单 model
mbench eval data/MBench-A-Setup \
    --metrics mbencha.environment.spatial_3d_return \
    --models my_model --subsets environment \
    --output runs/my_first_run
```

带 VLM trigger 的 MBench-T 评测：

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

不传 `--vlm-judge` 时，相同命令也能跑通——以 **raw-consistency 模式**（不调任何 API），metric 仍然给出 `score`，只是不做 trigger 门控。

<a name="data-preparation"></a>
## 数据准备

你可以参考本节内容准备自己模型生成的数据对自己的模型进行评测：

```
data/MBench-{A|T}-Setup/
├── dataset.yaml
├── samples/{subset}/{sample_id}/
│   ├── sample.json                   # 元数据（object_anchor、caption_segments…）
│   └── reference.png / source_video.mp4         # 可选的真值素材
└── models/{model_id}/
    ├── samples.jsonl                 # 每条 (sample × condition) 一行
    ├── outputs/{subset}/{sample_id}/{condition_id}/video.mp4
    └── artifacts/{subset}/{sample_id}/{condition_id}/da3/results.npz
                                      # spatial / object-geometry / causal-action 类 metric 使用
```

四个 subset（`human`、`object`、`environment`、`causal`）与 metric 的子集一一对应。目前，`condition_id` 在 MBench-A 下是 `{action}_{length}`（如 `left_then_right_25s`、`forward_then_backward_10s`），在 MBench-T 下固定为字符串 `text`。你可以根据自己的要求补充新的条件（比如新的相机运动轨迹条件）。

最简 `dataset.yaml`：

```yaml
dataset_id: mbencha           # 或 mbencht
dataset_name: My MBench-A Setup
version: '1.0'
path_mode: relative_to_dataset_root

subsets:
  environment: {description: 环境/空间记忆。}
  human:       {description: 人物身份记忆。}
  object:      {description: 物体身份记忆。}
  causal:      {description: 因果/交互记忆。}

condition_id:
  pattern: "{action}_{length}"

paths:
  output_video: models/{model_id}/outputs/{subset}/{sample_id}/{condition_id}/video.mp4
  artifact_da3: models/{model_id}/artifacts/{subset}/{sample_id}/{condition_id}/da3/results.npz
```

每条生成视频对应的 `samples.jsonl` 行：

```json
{"item_id": "human:my_sample_001:left_then_right_25s", "dataset_id": "mbencha", "subset": "human", "sample_id": "my_sample_001", "condition_id": "left_then_right_25s", "model_id": "my_model", "media": {"videos": [{"path": "outputs/human/my_sample_001/left_then_right_25s/video.mp4", "role": "generated"}]}, "artifacts": {"da3": {"path": "artifacts/human/my_sample_001/left_then_right_25s/da3/results.npz"}}}
```

**`sample.json` 按 subset 必填字段**:

- `object`：T 侧需要 `metadata.object_card`，A 侧需要 `metadata.object_anchor`，描述目标物体。
- `causal`：T 侧需要 `metadata.caption_segments`，A 侧需要 `annotations.action` 或 `metadata.caption`。
- `environment` / `human`：仅 `media.videos` 必填；分段 caption 有助于 T 侧 trigger 判定。

DA3 相机位姿 artifact 在外部生成 —— 见 [DA3](https://github.com/lemmingforever/DA3)；MBench 只消费它产出的 `results.npz`。
[三维回访](#spatial-3d-return)和[光照一致性](#lighting-consistency)分别需要与各自采样帧对齐的 DA3 文件。

<a name="evaluation-dimensions"></a>
## 评测维度

12 个维度及其注册名：

| 能力线 | 子维度 | MBench-A | MBench-T |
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

`mbench list-metrics` 可输出实时注册表与每个 metric 的简要描述。

<a name="trigger-conditioned-scoring"></a>
## Trigger-Conditioned 打分

模型可以通过生成静态、过度保守的内容来"作弊"——根本不进入记忆挑战，从而拿到虚高的一致性分。MBench 通过**把可靠性与覆盖率解耦**来防止这种作弊：

- **Memory Reliability** $S^{\text{rel}}$ —— 平均一致性，**仅在真正触发了记忆挑战的样本上**计算。
- **Trigger Coverage** $C^{\text{trig}}$ —— 触发了记忆挑战的样本占比。
- **M-Score** —— 二者的调和平均：$\text{M-Score} = 2 \cdot S^{\text{rel}} \cdot C^{\text{trig}} / (S^{\text{rel}} + C^{\text{trig}})$。

**Trigger 在哪里生效**：

| 设定 | Trigger 来源 | 默认行为 |
|---|---|---|
| **使用语义触发的 MBench-T 指标** | VLM judge 对 8 帧均匀采样 + caption 分段做判定 | 默认关闭；通过 `--vlm-judge openai-compatible` 显式启用 |
| **MBench-A** | 不使用（动作条件 rollout 在物理上确定性地触发记忆挑战 —— 论文 §App） | 永远关闭，即使传 `--vlm-judge` 也不调 trigger |

通过命令行参数或环境变量配置 VLM：

```bash
export MBENCH_VLM_BASE_URL="..."     # OpenAI 兼容 /v1 endpoint
export MBENCH_VLM_API_KEY="..."
export MBENCH_VLM_MODEL="..."        # 任意带视觉能力的模型 id

# 或者每次运行单独传
mbench eval ... --vlm-judge openai-compatible \
    --vlm-base-url "$MBENCH_VLM_BASE_URL" \
    --vlm-api-key  "$MBENCH_VLM_API_KEY" \
    --vlm-model    "$MBENCH_VLM_MODEL"
```

消融场景下传 `--ignore-trigger`，可强制跳过 trigger 门控，即便 `--vlm-judge` 已传也照旁路。

<a name="spatial-3d-return"></a>
## 三维回访一致性

三维回访一致性衡量相机回到某个场景时，同一可见场景点的三维位置是否一致。对视频均匀采样最多 32 帧，在前后四分之一的帧中选择最多五组不复用帧、且帧间距至少为采样序列一半的帧对。对每组帧对进行双向 SIFT 匹配（比率阈值 0.85），再用深度和位姿进行反投影，并检查匹配点能否在两个视角中可见。每组至少要有五个此类匹配点，并覆盖 8 × 6 网格中的至少三个格子。先以帧对的有效深度中位数归一化各点的三维距离，再分别取格内中位数和各占用格的中位数，得到帧对误差。有效帧对误差的算术平均值为视频误差 $E$，视频可靠性为 $\exp(-E)$。

用实际待评的生成视频，在 `mbench eval` 之前单独准备 NPZ。为复现基准评测，DA3-GIANT-1.1 按每批最多 16 帧独立推理（`process_res=504`、`upper_bound_resize`、`saddle_balanced`）。

```bash
python scripts/prepare_3d_return_da3.py --video /path/to/video.mp4 \
    --output /path/to/spatial_3d_return_da3/results.npz
```

将文件放在 `models/{model_id}/artifacts/environment/{sample_id}/{condition_id}/spatial_3d_return_da3/results.npz`，或在模型的 `samples.jsonl` 里通过 `artifacts.spatial_3d_return_da3.path` 指定路径。评测时会解码视频，核对 NPZ 中记录的采样帧索引和指纹。为兼容基准原评测分数，计算时沿用参考实现，将 DA3 原生的 world-to-camera 矩阵按 camera-to-world 变换解释，也不对齐各批独立推理的坐标系。该分数是空间一致性的近似指标，不能将重建点视为经过验证的同一物理坐标系中的点。

```bash
mbench eval data/MBench-A-Setup --metrics mbencha.environment.spatial_3d_return \
    --models my_model --subsets environment --output runs/3d_return_a

mbench eval data/MBench-T-Setup --metrics mbencht.environment.spatial_3d_return \
    --models my_model --subsets environment \
    --spatial-trigger-labels labels.jsonl --output runs/3d_return_t
```

Action 使用预设相机动作，不做语义触发判定。Text 可用 `--spatial-trigger-labels` 读取记录好的触发结果，格式与[光照标签](#lighting-consistency)相同；也可通过 `--vlm-judge openai-compatible` 重新判定。不提供触发来源时，默认将所有 Text 样本视为已触发，仅适用于冒烟测试或消融。

在 `summary.json` 中，`scores.score` 为已触发且至少有一组有效帧对的视频的平均可靠性。`trigger_coverage` 是触发视频占比（Action 为 1），`geometry_coverage` 是已触发视频中具有有效帧对的比例，`effective_coverage` 则是所有待评视频中同时满足这两项条件的比例。Table 2 模型分数为 `100 * scores.m_score`，其中 `m_score` 是平均可靠性与有效覆盖率的调和平均。未触发或无有效帧对的视频没有单视频分数，但仍计入覆盖率的分母。若缺少输入或输入不匹配，则标记为不完整，不报告受影响模型的 M-Score。

复现旧版 Epipolar 分数时，可显式选择 `mbencha.environment.spatial_epipolar` 或 `mbencht.environment.spatial_epipolar`。

<a name="lighting-consistency"></a>
## 光照一致性

`mbencha.environment.rendering_lighting` 和 `mbencht.environment.rendering_lighting` 沿用原有 ID，使用同一套算法。检测相机离开和返回后，选出一个共同锚点视角，再用深度和相机位姿估计哪些像素对应同一处可见表面。每帧至少需要 1,000 个不同的像素匹配及 3% 的重叠面积，每段视频至少需要 12 个有效帧。基于匹配像素比较亮度，可以减少相机移动引起的构图变化对分数的影响。

视频 `score` 为 $\operatorname{sigmoid}(-0.3z_{\mathrm{exp}}-0.7z_{\mathrm{flicker}})$，范围为 `[0, 1]`，越高越好。两项分别度量 CIELAB 全局明度漂移和随时间变化的闪烁。标准化使用新版 Table 2 为 Text 和 Action 各自固定的均值和标准差，不会按当前评测批次重估。曝光、闪烁、空间亮度残差和色度偏移四项原始诊断值保存在样本元数据中。

请在 `mbench eval` 之前单独准备 DA3 文件。光照指标所用的 NPZ 必须包含 `depth`、`intrinsics`、`extrinsics`、`source_frame_indices` 和 `source_frame_fingerprints`；其中源帧索引和解码像素指纹必须与 MBench 对输入视频均匀采样得到的最多 40 帧一致。将文件保存至 `models/{model_id}/artifacts/environment/{sample_id}/{condition_id}/lighting_da3/results.npz`，或在模型的 `samples.jsonl` 中用 `artifacts.lighting_da3.path` 指定其他路径。若 `artifacts.da3` 指向的现有文件也通过相同检查，同样可用。

```bash
python scripts/prepare_lighting_da3.py --video /path/to/video.mp4 \
    --output /path/to/lighting_da3/results.npz
```

DA3 安装和制备参数见 `python scripts/prepare_lighting_da3.py --help`。为复现 Table 2，v1 沿用原评测的做法：DA3 按每 8 帧独立推理，评分器将 DA3 原生的 world-to-camera 矩阵按 camera-to-world 解释。请保留 DA3 输出的原始矩阵。修正外参约定或对齐不同分块会改变结果，需要另立指标版本并重新标定。

```bash
# Action：无语义 trigger，仍需通过几何返回检查。
mbench eval data/MBench-A-Setup \
    --metrics mbencha.environment.rendering_lighting \
    --models my_model --subsets environment --output runs/lighting_a

# Text：读取记录好的语义 trigger 标签以复现评测。
mbench eval data/MBench-T-Setup \
    --metrics mbencht.environment.rendering_lighting \
    --models my_model --subsets environment \
    --lighting-trigger-labels labels.jsonl --output runs/lighting_t
```

标签文件须覆盖所选的全部 Text 样本，按 `(model_id, item_id)` 匹配，例如 `{"model_id":"my_model","item_id":"environment:scene_001:text","triggered":true}`；`trigger_score` 可选。也可用 `--vlm-judge openai-compatible` 重新判定，但新判定结果可能与 Table 2 记录的标签不同。未提供任何标签或判定器，以及使用 `--ignore-trigger` 的运行，只适用于消融。

每个模型的 `summary.json` 中，`scores.score` 是通过语义触发并具备有效锚点比较的样本的平均可靠性。`trigger_coverage` 是触发样本占比（Action 固定为 `1`），`pose_coverage` 是已触发样本中具备有效锚点比较的比例，`effective_coverage` 是同时满足两项条件的样本在全部应评样本中的比例。Table 2 的光照分数是 `100 * scores.m_score`，其中 `m_score` 是平均可靠性和有效覆盖率的调和平均。语义未触发或者几何上无法评估的样本没有视频分数。文件缺失、文件不匹配或 judge 报错会单独记录；有这类错误的模型不输出 `m_score`。

复现 Table 2 时，请使用原评测生成视频、与之对应的 DA3 文件、记录好的 Text 标签和相同的样本范围。两侧都可以通过 `--lighting-method legacy` 复现旧算法。

<a name="text-interaction"></a>
## 文本交互

`mbencht.causal.prompt_interaction` 衡量生成视频是否按顺序实现五段文本指令。评测时从视频中均匀采样最多 16 帧 RGB 图像，保留原始帧索引和帧率，以视频形式输入 [Qwen3-VL-4B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-4B-Thinking)。每段指令对应视频时长的五分之一。评测器逐段区分事件缺失或与指令相反、部分实现或时间错位、以及在预期时段和顺序中清晰实现。评分关注事件和指令所要求的相机或环境交互，画面美观度不计入。将五段得分之和除以可能的最高总分，得到 `[0, 1]` 范围内的单视频 `score`。每条视频独立评分，无需单独做语义触发判定。MBench-A 的 Prompt Interaction 仍使用 OpenCLIP。

先安装支持 CUDA 的 PyTorch，再安装该指标所需的额外依赖：

```bash
pip install -e '.[text-interaction]'

mbench eval data/MBench-T-Setup --metrics mbencht.causal.prompt_interaction \
    --models my_model --subsets causal --output runs/text_interaction
```

默认使用 `Qwen/Qwen3-VL-4B-Thinking` 权重和 `cuda:0`。用 `--text-interaction-model /path/to/Qwen3-VL-4B-Thinking` 可指定本地权重，用 `--text-interaction-device cuda:1` 可选择另一块 GPU。该指标不需要 VLM API，即使同时评测其他子集，也只对 causal 样本打分。

指标目录下 `items.jsonl` 的 `score` 是单视频分数。一个模型的全部所选视频都成功评分时，`summary.json` 的 `scores.score` 为视频分数的算术平均值 $S$，`scores.m_score` 为 $S$ 和固定覆盖率 1 的调和平均 $2S/(1+S)$。两项均为 `[0, 1]`，Table II 报告 `100 * scores.m_score`。缺失输入或推理失败会标为无效，受影响的模型不报告 `m_score`。

新版 Table II 的 Text 列覆盖 8 个模型，每个模型 391 个 MBench-T causal 样本，3,128 条视频均成功评分。各模型得分见 [Table II 结果](./README.md#text-interaction-results)。

<a name="score-schema"></a>
## 分数 Schema

两侧的指标在 unit 和 item 层共用以下分数字段。三维回访、光照和 MBench-T 文本交互还会在模型汇总中报告 `m_score`。

| Key | 取值范围 | 何时存在 | 含义 |
|---|---|---|---|
| `score` | [0, 1] | 始终（valid 时） | 归一化后的分数。 |
| `score_raw` | 各自原始单位 | 有独立原始分数的指标 | 归一化前的原始分数，如距离或文本交互各阶段评分之和。 |
| `triggered` | {0.0, 1.0} | 使用语义触发的 T 侧指标 | VLM trigger 是否触发（0 → 该样本不参与 reliability 平均）。 |
| `trigger_score` | [0, 1] | 使用语义触发的 T 侧指标 | VLM trigger 置信度的归一化值。 |

实例（`mbench eval` 执行后）：

```json
// mbencha.environment.spatial_3d_return 的单视频分数
{"score": 0.7788, "score_raw": 0.25}

// mbencht.causal.progress_correctness  summary.json 中某一组
{"score": 0.74, "score_raw": 3.7, "triggered": 1.0, "trigger_score": 0.6}

// mbencht.* 中未触发的样本
{"triggered": 0.0, "trigger_score": 0.2}
```

<a name="usage-reference"></a>
## 使用参考

### 列出所有已注册 metric

```bash
mbench list-metrics
```

### 校验（严格模式）

```bash
mbench validate <source> --metrics <csv> [--models …] [--subsets …] [--limit N]
    [--lighting-method {return-anchor,legacy}]
```

任何契约不满足都会非零退出。

### 评测（宽松模式 —— 跳过有问题的样本，把其他都跑完）

```bash
mbench eval <source> --metrics <csv> --output runs/<run_name>
    [--models <csv>] [--subsets <csv>] [--conditions <csv>]
    [--sample-ids <csv>] [--limit N]
    [--vlm-judge openai-compatible
       --vlm-base-url <URL> --vlm-api-key <KEY> --vlm-model <ID>
       --vlm-n-frames 8 --vlm-max-retries 3]
    [--workers N]                 # item 维度并行
    [--ignore-trigger]            # 旁路 VLM trigger 门控（仅消融用）
    [--lighting-method {return-anchor,legacy}]
    [--lighting-trigger-labels <JSONL>]
    [--spatial-trigger-labels <JSONL>]
    [--text-interaction-model <PATH_OR_HF_ID>] [--text-interaction-device <DEVICE>]
    [--no-progress-bar] [--quiet] [--no-log-file]
```

### 制备 artifact（不会在 eval 中自动调用）

```bash
mbench prepare <source> --producer <name> --output artifacts/
```

### Python API

```python
from mbench.core.pipeline import run_eval
from mbench.core.registry import metric_registry, adapter_registry, aggregator_registry
import mbench.cli; mbench.cli._bootstrap()    # 注册所有内置插件

adapter = adapter_registry.get("mbench-dir")
items = adapter.load("data/MBench-A-Setup", subsets=["environment"], limit=4)
metric = metric_registry.get("mbencha.environment.spatial_3d_return")
aggregator = aggregator_registry.get("mean")

summary = run_eval(items, [metric], aggregator, "runs/python_api_demo")
```

<a name="output-layout"></a>
## 输出结构

```
runs/<run_name>/
├── items.jsonl              # 每条评测样本一行 (item_id, model_id)
├── eval.log                 # 逐样本进度日志（时间戳、分数、错误）
└── metrics/<metric_name>/
    ├── units.jsonl          # 每个 evaluation unit 一条 UnitResult（帧对、track、segment…）
    ├── items.jsonl          # 每条样本一条 ItemResult（由 unit 聚合）
    └── summary.json         # SummaryResult，按 model_id 分组
```

`UnitResult.metadata['raw_scores']` 保存了 metric 原始的内部字段（在 canonical 投影中被 drop 掉的那些），方便事后调试或离线重新计算其他备选 score key。

<a name="citation"></a>
## 引用

如果 MBench 对你的研究有帮助，欢迎引用：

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
## 许可证

代码采用 [MIT 许可证](LICENSE) 发布。
