# Live Speech & Storytelling Audio Denoise & Studio Enhancement Pipeline

**中文说明** | **[English Documentation](#english-documentation)**

一套面向剧场/现场评书、相声、播客与讲座录音的本地化 48kHz 音视频降噪、去混响、零错字高频带宽扩展与录音棚音色对齐工具。默认全流程 **100% 保留原始人声吐字（零错字、零幻听）**，同时将老旧剧场远场录音提升至清亮、干爽、贴耳的播客/录音棚听感。

---

## 目录（中文）

- [核心特性](#核心特性)
- [10 步处理流程图](#10-步处理流程图)
- [代码架构图与目录结构](#代码架构图与目录结构)
- [内置模型与权重清单](#内置模型与权重清单)
- [环境要求与快速开始](#环境要求与快速开始)
- [常用场景命令示例](#常用场景命令示例)
- [完整命令行参数说明](#完整命令行参数说明)
- [可选：Seed-VC 专属微调脚本](#可选seed-vc-专属微调脚本)

---

## 核心特性

- **多级神经网络净化（Stage 2~4）**：串联 `Mel-Band RoFormer Crowd`（剥离观众笑声/掌声）、`Mel-Band RoFormer De-Reverb (Mono)`（消除剧场大厅混响与早期反射）和 `MossFormer2_SE_48K`（48kHz 神经降噪），兼顾极低底噪与人声自然度。
- **零错字高频重建（AP-BWE, Stage 6a）**：采用相位感知带宽扩展模型 `AP-BWE (8k->48k / 12k->48k)`，**100% 原样保留 `0~4kHz`（或 `0~6kHz`）核心中文咬字波形与真实相位**，仅用双流 GAN 重建老旧剧场话筒物理缺失的高频幅度与相位，补回录音棚空气感与唇齿清晰度。
- **零错字录音棚频谱对齐（Studio Match-EQ, Stage 6b）**：自动统计参考录音棚音视频（如 `raw_data/ground_truth.mp4`）的 1/3 倍频程长期平均频谱（LTAS）并缓存，平滑对齐目标频响曲线并叠加 `5.5~9.5kHz` 动态去齿音。**换主讲人零训练成本**，只需 `--match-eq-ref` 换一份参考素材，2 秒自动重算。
- **艺术留白保护智能静音裁切（Stage 8）**：检测前按全片有效人声 RMS 归一化至 `-20 dB` 免疫单点爆音；结合 `De-Crowd` 分离出的观众轨能量侧链，**仅裁切片头/片尾空白以及观众大笑/掌声被消掉后的死寂空档**，主讲人故意停顿、卖关子和短促轻声包袱（`min_speech_sec = 0.05s`）100% 完整保留。
- **两遍线性响度标准化（Stage 9）**：播客级温和动态压缩 + `ffmpeg loudnorm (linear=true)`，精确校准至 `-16 LUFS`，全程增益平稳，绝不把安静底噪或停顿自动拉响。
- **按需可选模块（默认关闭）**：内置 `Seed-VC 44.1kHz F0` 局部/全片生成式音色重建（支持 `--vc-ranges` 精准修补个别受损小段，配合观众轨感知 `CAM++` 滞回二值路由与局部短时 RMS 对齐）以及 `CAM++` 持续笑声自动剪除（`--cut-laughter`）。

---

## 10 步处理流程图

```mermaid
flowchart TD
    IN["输入视频 MP4 (如 raw_data/original_06.mp4)"] --> S1["1. ffmpeg 抽取 48kHz 单声道 float32 WAV"]
    S1 --> M{"运行模式判断"}

    M -->|"--trim-silence-only"| S8
    M -->|"--vc-only"| S7
    M -->|"默认完整 10 步流程"| S2["2. Mel-Band RoFormer Crowd\n剥离现场观众笑声/掌声"]

    S2 -->|"人声主轨 y_cur"| S3["3. Mel-Band RoFormer De-Reverb (Mono)\n消除大厅混响与早期反射"]
    S2 -.->|"观众侧链 y_crowd"| S5
    S2 -.->|"观众侧链 y_crowd"| S7
    S2 -.->|"观众侧链 y_crowd"| S8

    S3 --> S4["4. MossFormer2_SE_48K\n48kHz 神经网络降噪"]
    S4 --> S5{"5. 是否开启 --cut-laughter?\n(默认关闭)"}
    S5 -->|"是"| S5A["CAM++ 声纹识别\n平滑剪除持续非主讲人笑声段"]
    S5 -->|"否 (默认)"| S6A
    S5A --> S6A

    S6A["6a. AP-BWE (8k->48k / 12k->48k)\n保留 0~4kHz 原声相位, 重建高频空气感"] --> S6B["6b. Studio Match-EQ + 动态去齿音\n对齐参考录音棚 LTAS 频响曲线"]
    REF["录音棚参考素材\n(默认 raw_data/ground_truth.mp4)\n2s 自动提取并缓存 LTAS"] -.-> S6B

    S6B --> S7{"7. 是否开启 --enable-vc\n或 --vc-ranges?\n(默认关闭, 100% 零错字)"}
    S7 -->|"是"| S7A["Seed-VC 44.1kHz F0 局部/全片重建\n观众感知 CAM++ 滞回路由 + 局部 RMS 对齐"]
    S7 -->|"否 (默认)"| S8
    S7A --> S8

    S8["8. 智能静音裁切 (trim_long_silence)\n仅裁切片头尾及掌声消掉后的死寂\n100% 保护主讲人艺术留白"] --> S9["9. 播客动态压限 + 两遍线性 loudnorm\n(linear=true, 目标 -16 LUFS)"]
    S9 --> S10["10. ffmpeg 无损复制视频流 + 256k AAC 封装"]
    S10 --> OUT["输出成品 MP4\n(默认 output/原文件名_clean_bright.mp4)"]
```

---

## 代码架构图与目录结构

```mermaid
flowchart LR
    CLI["denoise.py\nCLI 入口与分组参数解析"] --> CFG["pipeline/config.py\n路径常量 & PipelineConfig"]
    CLI --> RUN["pipeline/runner.py\n10 步主流程编排器"]

    RUN --> IO["pipeline/io_utils.py\n权重下载 / ONNX / ffmpeg"]
    RUN --> SEP["pipeline/separation.py\nDe-Crowd / De-Reverb / SE_48K"]
    RUN --> ENH["pipeline/enhancement.py\nAP-BWE / Match-EQ / De-ess"]
    RUN --> SPK["pipeline/speaker.py\nCAM++ 注册 / 路由 / 剪笑声"]
    RUN --> VC["pipeline/voice_conversion.py\nSeed-VC 44.1kHz / 局部 RMS"]
    RUN --> POST["pipeline/postprocess.py\n静音裁切 / 两遍线性 Loudnorm"]

    SEP --> M1["models/bs_roformer/"]
    VC --> M2["models/seed_vc/"]
    VC --> SPK
    IO --> CKPT["checkpoints/\n离线本地权重缓存"]
```

```text
denoise/
├── denoise.py                  # 主命令行入口（惰性导入，--help 秒开，兼容旧 API 再导出）
├── finetune_vc.py              # [可选] Seed-VC 44.1kHz F0 轻量 Few-Shot 微调工具
├── README.md                   # 中英文说明文档
├── pipeline/                   # 核心模块化处理子包
│   ├── __init__.py             # 公共 API 导出
│   ├── config.py               # 全局路径常量与 PipelineConfig 数据类
│   ├── io_utils.py             # HuggingFace 缓存下载、ONNX GPU/CPU 会话、ffmpeg 读写
│   ├── separation.py           # Stage 2~4: RoFormer Crowd / De-Reverb + MossFormer2_SE_48K
│   ├── enhancement.py          # Stage 6: AP-BWE + Studio Match-EQ + 固定 EQ + 动态齿音控制
│   ├── speaker.py              # Stage 5 & 声纹路由: 中文 CAM++ 自动聚类注册、笑声剪除、滞回路由
│   ├── voice_conversion.py     # Stage 7 (可选): Seed-VC 44.1kHz F0 重建与局部响度包络对齐
│   ├── postprocess.py          # Stage 8~9: 留白保护静音裁切与两遍线性响度标准化
│   └── runner.py               # 10 步主流水线编排与临时文件自动清理
├── models/                     # 本地模型定义代码
│   ├── bs_roformer/            # Mel-Band RoFormer 网络实现
│   └── seed_vc/                # Seed-VC 44.1kHz F0 / BigVGAN / RMVPE / CAMPPlus 代码
├── checkpoints/                # 自动下载与本地缓存的模型权重
│   ├── roformer_crowd/         # De-Crowd 权重与配置
│   ├── roformer_dereverb/      # De-Reverb (Mono) 权重与配置
│   ├── MossFormer2_SE_48K/     # ClearVoice 48kHz 降噪权重
│   ├── ap_bwe/                 # AP-BWE ONNX 权重 (8k->48k / 12k->48k)
│   ├── match_eq/               # Studio Match-EQ LTAS 频谱缓存 (.npz)
│   ├── campplus/               # 中文 CAM++ ONNX 声纹模型
│   └── seed_vc/                # Seed-VC / BigVGAN / Whisper / RMVPE / 微调权重缓存
├── raw_data/                   # 原始输入视频与录音棚参考素材 (如 ground_truth.mp4)
└── output/                     # 默认成品输出目录（运行前自动创建）
```

---

## 内置模型与权重清单

首次运行若本地 `checkpoints/` 缺少对应权重，脚本会自动从 HuggingFace 下载并持久化缓存，之后完全支持离线运行：

| 阶段 | 模型 | HuggingFace 来源 | 本地缓存目录 | 默认状态 |
| :--- | :--- | :--- | :--- | :---: |
| Stage 2 | Mel-Band RoFormer Crowd | `oulianov/mel_band_roformer_crowd_aufr33_viperx` | `checkpoints/roformer_crowd/` | 开启 |
| Stage 3 | Mel-Band RoFormer De-Reverb (Mono) | `anvuew/dereverb_mel_band_roformer` | `checkpoints/roformer_dereverb/` | 开启 |
| Stage 4 | MossFormer2_SE_48K | ClearVoice (`MossFormer2_SE_48K`) | `checkpoints/MossFormer2_SE_48K/` | 开启 |
| Stage 6a | AP-BWE ONNX (`8k/12k->48k`) | `mhavo/ap-bwe-onnx` | `checkpoints/ap_bwe/` | 开启 (`8k`) |
| Stage 6b | Studio Match-EQ LTAS | 自动提取自参考音频 (`ground_truth.mp4`) | `checkpoints/match_eq/` | 开启 |
| Stage 5/7 | 中文 CAM++ 声纹模型 | `welcomyou/campplus-3dspeaker-200k-onnx` | `checkpoints/campplus/` | 按需启用 |
| Stage 7 | Seed-VC 44.1kHz F0 + BigVGAN v2 | `Plachta/Seed-VC` + `nvidia/bigvgan_v2_44khz_128band_512x` | `checkpoints/seed_vc/` | 默认关闭 |

---

## 环境要求与快速开始

### 环境要求
- **操作系统**：Linux（推荐配备 NVIDIA GPU + CUDA，实测 RTX 4090 上处理 60 分钟视频约 4~6 分钟；亦支持 CPU 回退）
- **系统依赖**：`ffmpeg` 与 `ffprobe` 需在 `PATH` 中可用
- **Python 环境**：项目根目录 `.venv`（含 `torch`, `torchaudio`, `onnxruntime-gpu`, `clearvoice`, `librosa`, `soundfile`, `huggingface_hub`, `pyyaml`, `tqdm`；使用可选 Seed-VC 时另需 `transformers`, `munch`）

### 一键运行
```bash
# 查看分组帮助说明
.venv/bin/python denoise.py --help

# 处理单个视频（默认输出至 output/<原文件名>_clean_bright.mp4）
.venv/bin/python denoise.py raw_data/original_06.mp4

# 一次批量处理多个视频
.venv/bin/python denoise.py raw_data/ep01.mp4 raw_data/ep02.mp4 raw_data/ep03.mp4
```

---

## 常用场景命令示例

```bash
# 1. 指定自定义输出目录与文件名后缀
.venv/bin/python denoise.py raw_data/original_06.mp4 -o ./final_exports -s _studio

# 2. 换主讲人：指定新主讲人的高清参考音频做 Studio Match-EQ（2 秒自动重算，零训练）
.venv/bin/python denoise.py raw_data/speaker_b_live.mp4 --match-eq-ref raw_data/speaker_b_studio.mp4

# 3. 提速约一倍（将 RoFormer 重叠倍数从 4 降为 2）
.venv/bin/python denoise.py raw_data/original_06.mp4 --roformer-overlap 2

# 4. 较高质量的现场录音（高频截断在 6kHz 以上）改用 AP-BWE 12k->48k 模式
.venv/bin/python denoise.py raw_data/live_hd.mp4 --bwe-mode 12k

# 5. 仅对已降噪的旧成品快速裁切长静音（跳过降噪/EQ/响度重处理）
.venv/bin/python denoise.py raw_data/old_clean.mp4 --trim-silence-only -s _trimmed

# 6. 仅对成品中极个别受损小段做 Seed-VC 局部修补（其余 99% 保持零错字原轨）
.venv/bin/python denoise.py output/original_06_clean_bright.mp4 --vc-only --vc-ranges "2:00-2:15,15:05-15:12" -s _patched

# 7. 开启可选 CAM++ 持续笑声剪除（默认关闭以防误剪原声）
.venv/bin/python denoise.py raw_data/original_06.mp4 --cut-laughter --enroll-start 0 --enroll-end 30
```

---

## 完整命令行参数说明

| 分组 | 参数 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| **输出设置** | `-o, --output-dir` | `output/` | 输出成品 MP4 目录（不存在时自动创建） |
| | `-s, --output-suffix` | `_clean_bright` | 输出文件名后缀 |
| **分离与去混响** | `--no-decrowd` | `False` | 关闭 Mel-Band RoFormer Crowd 观众笑声/掌声剥离 |
| | `--no-dereverb` | `False` | 关闭 Mel-Band RoFormer De-Reverb (Mono) 去混响 |
| | `--roformer-overlap` | `4` | RoFormer 滑窗重叠倍数（设 `2` 可提速一倍） |
| | `--roformer-batch-size` | `2` | RoFormer GPU 批大小 |
| **高频与音色** | `--no-bwe` | `False` | 关闭 AP-BWE 高频带宽扩展 |
| | `--bwe-mode` | `8k` | AP-BWE 模式：`8k`（重建 `>4kHz`）或 `12k`（重建 `>6kHz`） |
| | `--no-match-eq` | `False` | 关闭 Studio Match-EQ，回退为固定 6 段近讲 EQ |
| | `--match-eq-ref` | `ground_truth.mp4` | Studio Match-EQ 录音棚参考音视频路径 |
| | `--match-eq-strength` | `0.80` | Studio Match-EQ 对齐强度（`0.0~1.0`） |
| | `--no-de-ess` | `False` | 关闭 `5.5~9.5kHz` 动态齿音控制 |
| | `--de-ess-percentile` / `--de-ess-ratio` | `75` / `0.6` | 动态齿音触发分位数与压缩强度 |
| **可选 Seed-VC** | `--enable-vc` | `False` | 手动开启全片 Seed-VC 44.1kHz + CAM++ 重建 |
| | `--vc-ranges` | `None` | 仅对指定局部区间重建，如 `"120-135,540-560"` 或 `"2:00-2:15"` |
| | `--vc-only` | `False` | 跳过前级降噪，仅执行 Seed-VC + 响度标准化 |
| | `--vc-ref` / `--vc-ref-start` / `--vc-ref-end` | 自动 / `60s~78s` | Seed-VC 录音棚参考音色文件及截取秒数 |
| | `--vc-checkpoint` / `--vc-pretrained` | 自动检测微调 | 指定专属微调 `.pth` 或强制使用预训练零样本底座 |
| | `--vc-sim-low` / `--vc-sim-high` | `0.35` / `0.46` | CAM++ 观众感知滞回路由阈值 |
| | `--vc-diffusion-steps` / `--vc-cfg-rate` | `30` / `0.7` | 扩散推理步数与语义/音色引导强度 |
| | `--vc-soft-laugh-db` | `0.0` | 非主讲笑声回退段柔和衰减 dB（如设 `-5.0`） |
| **可选剪笑声** | `--cut-laughter` | `False` | 开启 CAM++ 自动剪除持续非主讲人笑声/掌声 |
| | `--enroll-start` / `--enroll-end` / `--enroll-wav` | `0.0` / `30.0` / `None` | 声纹注册参考区间或外部参考音频 |
| | `--cut-sim-thresh` / `--cut-min-sec` / `--cut-pad-sec` / `--cut-pause-sec` | `0.305` / `1.5` / `0.25` / `0.30` | 判定阈值、最短触发时长、切口余量与插入停顿 |
| **静音与响度** | `--no-trim-silence` | `False` | 关闭智能静音裁切 |
| | `--trim-silence-only` | `False` | 仅裁切长静音（跳过降噪、EQ 与响度重处理） |
| | `--trim-all-silence` | `False` | 关闭艺术留白保护，裁切所有超阈值静音 |
| | `--silence-min-sec` / `--silence-keep-sec` | `2.0` / `0.8` | 触发裁切的最短空白时长与保留呼吸停顿总时长 |
| | `--silence-thresh-db` / `--silence-crowd-thresh-db` | 自动 | 手动覆盖静音死寂阈值 / 观众轨触发阈值 |
| | `--silence-ref-start` / `--silence-ref-end` / `--silence-ref-margin-db` | `None` / `None` / `3.0` | 指定参考空白段自动标定底噪阈值 |
| | `--target-lufs` | `-16.0` | 最终目标集成响度（LUFS） |

---

## 可选：Seed-VC 专属微调脚本

如果你希望针对特定主讲人在局部修补场景下获得更贴近真人的 Seed-VC 音色，可使用 [finetune_vc.py](finetune_vc.py) 从高清录音棚素材自动切片并完成 Few-Shot 微调（RTX 4090 上 2000 步约 2.2 分钟）：

```bash
.venv/bin/python finetune_vc.py \
  --source-media raw_data/ground_truth.mp4 \
  --dataset-dir /tmp/ft_dataset \
  --output-dir checkpoints/seed_vc/ft_default \
  --max-steps 2000 --save-every 1000 --batch-size 2 --lr 2e-5
```

---
---

<a id="english-documentation"></a>

# English Documentation

**[返回中文说明](#live-speech--storytelling-audio-denoise--studio-enhancement-pipeline)**

A local, GPU-accelerated 48 kHz audio/video denoising, de-reverberation, zero-hallucination bandwidth extension, and studio timbre matching pipeline built for live theater storytelling, crosstalk, podcasts, and lectures. The default pipeline guarantees **100% original speech intelligibility (zero word distortion or hallucination)** while transforming distant, reverberant hall recordings into crisp, intimate, broadcast-ready audio.

---

## Key Features

- **Multi-Stage Neural Cleanup (Stages 2–4)**: Cascades `Mel-Band RoFormer Crowd` (separates audience applause/laughter), `Mel-Band RoFormer De-Reverb (Mono)` (removes theater hall reverb & early reflections), and `MossFormer2_SE_48K` (48 kHz neural speech enhancement).
- **Zero-Hallucination Bandwidth Extension (`AP-BWE`, Stage 6a)**: Uses dual-stream amplitude-phase GAN extension (`ap_bwe_8k_48k.onnx` / `ap_bwe_12k_48k.onnx`) with strict low-band merging—preserving **`0–4 kHz` (or `0–6 kHz`) of the real human waveform and phase 100% untouched** while synthesizing missing high-frequency air and crisp sibilants up to 24 kHz.
- **Studio Spectral Envelope Alignment (`Studio Match-EQ`, Stage 6b)**: Computes and caches the 1/3-octave active-speech Long-Term Average Spectrum (LTAS) of a clean studio reference (e.g., `raw_data/ground_truth.mp4`), smoothly aligning the denoised speech to studio mic balance plus `5.5–9.5 kHz` dynamic de-essing. **Switching speakers takes ~2 seconds with zero model training** via `--match-eq-ref`.
- **Artistic-Pause-Preserving Silence Trimming (Stage 8)**: Normalizes detection gain to `-20 dB` active-speech RMS (immune to single loud spikes) and uses the separated `y_crowd` stem as a sidechain so **only leading/trailing dead air and long gaps left by removed applause/laughter are trimmed**, preserving deliberate dramatic pauses and short quiet punchlines (`min_speech_sec = 0.05s`).
- **Two-Pass Linear Loudness Normalization (Stage 9)**: Gentle podcast compression paired with two-pass `ffmpeg loudnorm (linear=true)` targeting `-16 LUFS` without pumping background noise during quiet pauses.
- **Optional Modules (Off by Default)**: Selective or full-track `Seed-VC 44.1 kHz F0` voice conversion (`--enable-vc` / `--vc-ranges`) with crowd-aware `CAM++` binary hysteresis routing and local RMS envelope matching, plus optional `CAM++` sustained-laughter cutting (`--cut-laughter`).

---

## 10-Stage Processing Flowchart

```mermaid
flowchart TD
    IN["Input Video MP4 (e.g. raw_data/original_06.mp4)"] --> S1["1. ffmpeg Extract 48kHz Mono float32 WAV"]
    S1 --> M{"Execution Mode"}

    M -->|"--trim-silence-only"| S8
    M -->|"--vc-only"| S7
    M -->|"Default 10-Stage Pipeline"| S2["2. Mel-Band RoFormer Crowd\nSeparate Audience Laughter & Applause"]

    S2 -->|"Speech Stem y_cur"| S3["3. Mel-Band RoFormer De-Reverb (Mono)\nRemove Theater Hall Reverb"]
    S2 -.->|"Crowd Sidechain y_crowd"| S5
    S2 -.->|"Crowd Sidechain y_crowd"| S7
    S2 -.->|"Crowd Sidechain y_crowd"| S8

    S3 --> S4["4. MossFormer2_SE_48K\n48kHz Neural Speech Enhancement"]
    S4 --> S5{"5. --cut-laughter enabled?\n(Default: Off)"}
    S5 -->|"Yes"| S5A["CAM++ Speaker Verification\nSmoothly Cut Sustained Non-Speaker Laughter"]
    S5 -->|"No (Default)"| S6A
    S5A --> S6A

    S6A["6a. AP-BWE (8k->48k / 12k->48k)\nPreserve 0-4kHz Original Phase, Extend Highs"] --> S6B["6b. Studio Match-EQ + Dynamic De-essing\nAlign Spectrum to Studio Reference LTAS"]
    REF["Studio Reference Media\n(Default: raw_data/ground_truth.mp4)\nAuto-Cached LTAS in ~2s"] -.-> S6B

    S6B --> S7{"7. --enable-vc or --vc-ranges?\n(Default: Off, 100% Zero-Hallucination)"}
    S7 -->|"Yes"| S7A["Seed-VC 44.1kHz F0 Reconstruction\nCrowd-Aware CAM++ Hysteresis + Local RMS Match"]
    S7 -->|"No (Default)"| S8
    S7A --> S8

    S8["8. Smart Silence Trimming (trim_long_silence)\nTrim Edge & Crowd-Caused Dead Air Only\nPreserve Deliberate Artistic Pauses"] --> S9["9. Podcast Compressor + Two-Pass Linear Loudnorm\n(linear=true, Target -16 LUFS)"]
    S9 --> S10["10. ffmpeg Copy Video Stream + 256k AAC Remux"]
    S10 --> OUT["Output MP4\n(Default: output/stem_clean_bright.mp4)"]
```

---

## Modular Architecture

The codebase separates CLI parsing, configuration, I/O, and each audio processing stage into focused modules under `pipeline/`:

- **`denoise.py`**: Lightweight CLI entrypoint with grouped `argparse` options, lazy heavy-dependency imports, and backward-compatible re-exports.
- **`pipeline/config.py`**: Path constants (`PROJECT_DIR`, `CHECKPOINTS_DIR`, `DEFAULT_OUTPUT_DIR`) and the `PipelineConfig` dataclass.
- **`pipeline/io_utils.py`**: HuggingFace checkpoint auto-download, GPU/CPU ONNX session factory, `ffmpeg` extraction/remuxing, and time-range parsing.
- **`pipeline/separation.py`**: Stage 2–4 neural separation (`run_roformer_decrowd`, `run_roformer_dereverb`, `run_mossformer_denoise`).
- **`pipeline/enhancement.py`**: Stage 6 audio enhancement (`run_ap_bwe_48k`, `apply_studio_match_eq_chunked` with LTAS caching, `apply_eq_and_deess_chunked`, shared chunked STFT + dynamic de-essing).
- **`pipeline/speaker.py`**: Chinese `CAM++` speaker verification utilities (`compute_fbank_16k`, domain-matched `auto_enroll_campp_embedding`, `detect_and_cut_laughter`, and crowd-aware hysteresis `compute_campp_routing_weights`).
- **`pipeline/voice_conversion.py`**: Optional Stage 7 `Seed-VC 44.1 kHz F0` chunked reconstruction (`<= 28s` segments for constant VRAM on multi-hour videos) and short-term local RMS envelope matching.
- **`pipeline/postprocess.py`**: Stage 8–9 smart crowd-aware silence trimming (`trim_long_silence`) and two-pass linear loudness normalization (`run_two_pass_loudnorm`).
- **`pipeline/runner.py`**: Top-level 10-stage orchestrator (`process_video_audio_pipeline`) with guaranteed temporary file cleanup.
- **`finetune_vc.py`**: Optional standalone Few-Shot fine-tuning script for adapting `Seed-VC 44.1 kHz F0` DiT weights to a new studio speaker (~2 min on RTX 4090).

---

## Quick Start & Common Workflows

### Prerequisites
- Linux with Python virtual environment (`.venv`), `ffmpeg` / `ffprobe` in `PATH`, and an NVIDIA GPU with CUDA (CPU fallback is supported automatically).
- Model checkpoints are automatically downloaded from HuggingFace on first run and cached under `checkpoints/` for offline reuse.

### Common Commands

```bash
# Default zero-hallucination 10-stage pipeline (writes to output/<stem>_clean_bright.mp4)
.venv/bin/python denoise.py raw_data/original_06.mp4

# Batch process multiple videos into a custom output folder
.venv/bin/python denoise.py raw_data/*.mp4 -o ./exports -s _studio

# Adapt instantly to a different speaker (2-second LTAS computation, no training needed)
.venv/bin/python denoise.py raw_data/guest_live.mp4 --match-eq-ref raw_data/guest_studio.mp4

# ~2x faster RoFormer inference (overlap 4 -> 2)
.venv/bin/python denoise.py raw_data/original_06.mp4 --roformer-overlap 2

# Use AP-BWE 12k->48k mode for higher-bandwidth sources (preserves 0-6kHz untouched)
.venv/bin/python denoise.py raw_data/live_hd.mp4 --bwe-mode 12k

# Trim long silence only on an already-denoised video
.venv/bin/python denoise.py raw_data/existing_clean.mp4 --trim-silence-only -s _trimmed

# Patch only specific damaged time ranges with optional Seed-VC (keeps remaining 99% untouched)
.venv/bin/python denoise.py output/original_06_clean_bright.mp4 --vc-only --vc-ranges "2:00-2:15,15:05-15:12" -s _patched

# Optional: Few-Shot fine-tune Seed-VC 44.1kHz DiT on a speaker's clean studio recording
.venv/bin/python finetune_vc.py \
  --source-media raw_data/ground_truth.mp4 \
  --dataset-dir /tmp/ft_dataset \
  --output-dir checkpoints/seed_vc/ft_default \
  --max-steps 2000 --save-every 1000 --batch-size 2 --lr 2e-5
```

Run `.venv/bin/python denoise.py --help` to view all grouped CLI flags and defaults.
