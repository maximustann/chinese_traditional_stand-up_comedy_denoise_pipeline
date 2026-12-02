# Live Speech & Storytelling Audio Denoise & Studio Enhancement Pipeline

**中文说明** | **[English Documentation](#english-documentation)**

一套面向剧场/现场评书、相声、播客与讲座录音的本地化 48 kHz 音视频降噪、去混响、近场笑声抑制、自适应高频扩展、专属 48 kHz RVC 音色重建与广播级立体声暖声母带处理管线。能够将远场、混响重、4 kHz 截断且夹杂台下近场大笑的老旧现场录音，一键还原为**饱满、润泽、贴耳、立体声微棚质感**的广播/有声书级成品；未配置本地专属 RVC 权重（或传入 `--no-rvc`）时，自动无缝回退为**纯 AP-BWE + Studio Match-EQ 零错字原轨**。

---

## 目录（中文）

- [核心特性](#核心特性)
- [端到端处理流程图](#端到端处理流程图)
- [代码架构图与目录结构](#代码架构图与目录结构)
- [内置模型与权重清单](#内置模型与权重清单)
- [环境要求与快速开始](#环境要求与快速开始)
- [常用场景命令示例](#常用场景命令示例)
- [完整命令行参数说明](#完整命令行参数说明)
- [专属 48 kHz RVC 模型训练参考](#专属-48-khz-rvc-模型训练参考)
- [备选：Seed-VC 局部微调脚本](#备选seed-vc-局部微调脚本)

---

## 核心特性

- **多级神经网络净化（Stage 2~4）**：串联 `Mel-Band RoFormer Crowd`（剥离观众笑声/掌声）、`Mel-Band RoFormer De-Reverb (Mono)`（消除剧场大厅混响与早期反射）和 `MossFormer2_SE_48K`（48 kHz 神经降噪），兼顾极低底噪与人声自然度。
- **台下近场漏网笑声抑制（Stage 4.5）**：专治“台下观众席录音”中贴着录音设备的单个近场大笑漏过 Stage 2 的难题——仅在 120 ms 瞬时观众/人声比（`y_crowd / y_clean`）骤升窗口触发，结合同场自动聚类注册的中文 `CAM++` 声纹保护主讲人叠声，平滑压低贴麦非主讲笑声（默认 `-42 dB`，支持 `--nearfield-att-db` 调节或 `--no-suppress-nearfield` 关闭）；纯独白段与棚录音频自动 100% 跳过。
- **自适应高频带宽扩展（AP-BWE, Stage 6a）**：前置自动检测有效人声频谱滚降（`--bwe-mode auto`，默认）：对老旧剧场窄带录音（`4~6 kHz < -24 dB`）自动启用 `8k->48k`，对中宽带录音（`6~9 kHz < -28 dB`）启用 `12k->48k`，**对高频原本完整的录音自动跳过 BWE 避免无谓合成**；既可直接作为零错字成品，也能为后级 RVC 提供更清晰的中文辅音特征。
- **宽缓录音棚频谱对齐（Studio Match-EQ, Stage 6b）**：自动统计参考录音棚音视频（如 `raw_data/ground_truth.mp4`）的 1/3 倍频程长期平均频谱（LTAS）并缓存，经 5 点宽缓平滑与安全限幅（`-5.5 ~ +6.5 dB`）平滑对齐频响并叠加 `5.5~9.5 kHz` 动态去齿音。**换主讲人零训练成本**，只需 `--match-eq-ref` 换一份参考素材，2 秒自动重算。
- **专属 48 kHz RVC 录音室音色重建（Stage 7，存在本地权重时自动启用）**：采用 `chinese-hubert-base`（万小时中文普通话音素特征）+ `RMVPE` 基频跟踪 + `NSF-HiFiGAN` 48 kHz 声码器 + `FAISS` 特征检索（默认 `index_rate=0.30, protect=0.50, volume_envelope=0.0`），100% 保留原始语速、停顿、声调与评书节奏，彻底消除远场剧场 PA 喇叭盒感并重建贴麦录音室音色（实测 `CAM++` 声纹相似度达 `0.88`，50 Hz 谐波 `-90~-98 dB` 零电流声，约 40 倍实时）。内置**响度无关平滑停顿门控**（相对整轨 RMS `-28 dB`，前开 60 ms / 后延 220 ms），100% 保护轻声细语同时杜绝气口残余笑声哼气；无本地 `checkpoints/rvc/*.pth` 或传入 `--no-rvc` 时自动回退纯 AP-BWE 零错字原轨。
- **艺术留白保护智能静音裁切（Stage 8）**：检测前按全片有效人声 RMS 归一化至 `-20 dB` 免疫单点爆音；结合 `De-Crowd` 分离出的观众轨能量侧链，**仅裁切片头/片尾空白以及观众大笑/掌声被消掉后的死寂空档**，主讲人故意停顿、卖关子和短促轻声包袱（`min_speech_sec = 0.05s`）100% 完整保留。
- **广播级饱满暖声与立体声微棚母带（Stage 8.5，默认开启）**：在静音裁切之后、响度标准化之前执行，补齐胸腔厚度与人声临场度（`145 Hz +2.8 dB / 320 Hz +1.8 dB / 2.8 kHz +2.4 dB / 7.5 kHz +2.2 dB`），叠加温和偶次谐波暖声饱和、`< 1.8 kHz` 并行胸腔增厚压缩、居中人声 + 去相关立体声木质录音棚微反射（`RT60=0.26s, 140 Hz~4.3 kHz, -19.5 dB`）与相对有效人声 `-41 dB` 的温暖棚底微空气感，彻底消除深度降噪/RVC 后的“干瘪真空感”（支持 `--warmth-booth-wet-db`、`--warmth-mono`、`--no-studio-warmth` 灵活调节）。
- **两遍线性响度标准化（Stage 9）**：播客级温和动态压缩 + `ffmpeg loudnorm (linear=true)`，支持 2 声道立体声与单声道直通并精确校准至 `-16 LUFS`，全程增益平稳，绝不把安静底噪或停顿自动拉响。
- **结构化 JSON 处理报告**：每次运行自动生成 `output/<原文件名><后缀>.report.json`（可用 `--no-report` 关闭），完整记录带宽检测、近场抑制、BWE 决策、Match-EQ 增益、RVC 门控占比、静音裁切、暖声母带参数、响度指标与总耗时。
- **备选模块（默认关闭）**：内置 `Seed-VC 44.1 kHz F0` 局部/全片重建（`--enable-vc` / `--vc-ranges`）与 `CAM++` 持续笑声自动剪除（`--cut-laughter`）。

---

## 端到端处理流程图

```mermaid
flowchart TD
    IN["输入视频 MP4 (如 raw_data/original_06.mp4)"] --> S1["Stage 1: ffmpeg 抽取 48kHz 单声道 float32 WAV"]
    S1 --> MODE{"运行模式分发"}

    MODE -->|"--trim-silence-only"| S8
    MODE -->|"--vc-only"| S7A
    MODE -->|"默认完整流水线"| S2

    subgraph CLEANUP["前级净化 (Stage 2 ~ 5)"]
        S2["Stage 2: Mel-Band RoFormer Crowd\n剥离现场观众笑声与掌声"]
        S3["Stage 3: Mel-Band RoFormer De-Reverb (Mono)\n消除剧场大厅混响与早期反射"]
        S4["Stage 4: MossFormer2_SE_48K\n48kHz 神经网络降噪"]
        S45["Stage 4.5: 台下近场漏网笑声抑制\n120ms 观众/人声比 + 同场 CAM++ 声纹保护 (-42 dB)"]
        S5{"Stage 5: 是否开启 --cut-laughter?\n(默认关闭)"}
        S5A["CAM++ 声纹剪除持续非主讲笑声"]
        S2 -->|"人声主轨 y_cur"| S3 --> S4 --> S45 --> S5
        S5 -->|"是"| S5A
    end

    subgraph RESTORE["高频扩展与专属音色重建 (Stage 6 ~ 7)"]
        S6A["Stage 6a: 有效带宽检测 + 条件化 AP-BWE\n(--bwe-mode auto: 8k / 12k / 高清原声跳过)"]
        S6B["Stage 6b: Studio Match-EQ + 动态去齿音\n宽缓对齐参考录音棚 LTAS (-5.5 ~ +6.5 dB)"]
        S7{"Stage 7: 音色重建分支"}
        S7R["Stage 7 (默认有权重): RVC 48kHz 专属重建\nchinese-hubert-base + RMVPE + FAISS (idx=0.30)\n响度无关停顿门控 (-28 dB) + 原声动态包络"]
        S7A["Stage 7 (备选): Seed-VC 44.1kHz F0 局部重建\n观众感知 CAM++ 滞回路由 + 局部 RMS 对齐"]
        S6A --> S6B --> S7
        S7 -->|"存在 checkpoints/rvc/*.pth"| S7R
        S7 -->|"--enable-vc / --vc-ranges"| S7A
    end

    subgraph MASTER["后级母带与封装 (Stage 8 ~ 10)"]
        S8["Stage 8: 智能静音裁切 (trim_long_silence)\n仅裁切片头尾及掌声消掉后的死寂\n100% 保留主讲人艺术留白"]
        S8M{"是否 --trim-silence-only?"}
        S85{"Stage 8.5: 饱满暖声与立体声微棚母带?\n(默认开启, --no-studio-warmth 可关)"}
        S85A["Stage 8.5: 方案 4 广播级立体声母带\n胸腔 EQ + 偶次暖声饱和 + 并行增厚\n居中干声 + 立体声木质微反射 (-19.5 dB) + 棚底空气感"]
        S9["Stage 9: 播客压限 + 两遍线性 loudnorm\n(linear=true, 立体声/单声道直通, 目标 -16 LUFS)"]
        S10["Stage 10: ffmpeg 无损复制视频流 + 256k AAC 封装"]
        S8 --> S8M
        S8M -->|"否"| S85
        S8M -->|"是 (跳过母带与响度)"| S10
        S85 -->|"开启 (默认)"| S85A --> S9
        S85 -->|"--no-studio-warmth"| S9
        S9 --> S10
    end

    REF["录音棚参考音频\n(默认 raw_data/ground_truth.mp4)\n2s 自动提取并缓存 LTAS"] -.-> S6B
    RVCCKPT["专属 RVC 权重与索引\n(checkpoints/rvc/*.pth & *.index)"] -.-> S7R

    S2 -.->|"观众侧链 y_crowd"| S45
    S2 -.->|"观众侧链 y_crowd"| S5
    S2 -.->|"观众侧链 y_crowd"| S7A
    S2 -.->|"观众侧链 y_crowd"| S8

    S5 -->|"否 (默认)"| S6A
    S5A --> S6A
    S7 -->|"--no-rvc / 无本地权重"| S8
    S7R --> S8
    S7A --> S8
    S10 --> OUT["输出成品 MP4 + .report.json\n(默认 output/原文件名_clean_bright.mp4)"]
```

---

## 代码架构图与目录结构

```mermaid
flowchart LR
    CLI["denoise.py\nCLI 入口与分组参数解析"] --> CFG["pipeline/config.py\n路径常量 & PipelineConfig"]
    CLI --> RUN["pipeline/runner.py\n端到端主流程编排器"]

    RUN --> IO["pipeline/io_utils.py\n权重缓存下载 / ONNX / ffmpeg"]
    RUN --> SEP["pipeline/separation.py\nStage 2~4: De-Crowd / De-Reverb / SE_48K"]
    RUN --> SPK["pipeline/speaker.py\nStage 4.5 & 5: CAM++ / 近场抑制 / 剪笑声"]
    RUN --> ENH["pipeline/enhancement.py\nStage 6: AP-BWE / Match-EQ / De-ess"]
    RUN --> RVC["pipeline/rvc_restore.py\nStage 7: RVC 48kHz + 停顿门控"]
    RUN --> VC["pipeline/voice_conversion.py\nStage 7 (备选): Seed-VC 44.1kHz"]
    RUN --> POST["pipeline/postprocess.py\nStage 8~9: 静音裁切 / 立体声暖声母带 / Loudnorm"]

    SEP --> M1["models/bs_roformer/\nMel-Band RoFormer"]
    RVC --> M3["models/rvc/\n精简 NSF-HiFiGAN + RMVPE"]
    VC --> M2["models/seed_vc/\nSeed-VC / BigVGAN"]
    VC --> SPK
    IO --> CKPT["checkpoints/\n本地权重缓存 (gitignored)"]
    RVC --> CKPT
```

```text
denoise/
├── denoise.py                  # 主命令行入口（惰性导入，--help 秒开，兼容旧 API 再导出）
├── finetune_vc.py              # [备选] Seed-VC 44.1kHz F0 轻量 Few-Shot 微调工具
├── requirements.txt            # Python 依赖清单
├── README.md                   # 中英文说明文档与架构流程图
├── pipeline/                   # 核心模块化处理子包
│   ├── __init__.py             # 公共 API 导出
│   ├── config.py               # 全局路径常量与 PipelineConfig 数据类
│   ├── io_utils.py             # HuggingFace 缓存下载、ONNX GPU/CPU 会话、ffmpeg 读写与无损封装
│   ├── separation.py           # Stage 2~4: RoFormer Crowd / De-Reverb + MossFormer2_SE_48K
│   ├── speaker.py              # Stage 4.5 & 5: 中文 CAM++ 自动聚类注册、近场漏网笑声抑制、笑声剪除
│   ├── enhancement.py          # Stage 6: 带宽检测 + AP-BWE + Studio Match-EQ + 动态齿音控制
│   ├── rvc_restore.py          # Stage 7: 专属 48kHz RVC 推理引擎 (chinese-hubert-base + RMVPE + FAISS + 响度无关停顿门控)
│   ├── voice_conversion.py     # Stage 7 (备选): Seed-VC 44.1kHz F0 局部重建与局部 RMS 对齐
│   ├── postprocess.py          # Stage 8~9: 留白保护静音裁切、Stage 8.5 广播级立体声暖声微棚母带与两遍线性响度标准化
│   └── runner.py               # 端到端主流水线编排、JSON 报告生成与临时文件自动清理
├── models/                     # 本地精简纯 PyTorch 模型定义
│   ├── bs_roformer/            # Mel-Band RoFormer 网络实现
│   ├── rvc/                    # 精简 RVC 48kHz 推理核心 (Synthesizer / NSF-HiFiGAN / RMVPE)
│   └── seed_vc/                # Seed-VC 44.1kHz F0 / BigVGAN / RMVPE / CAMPPlus 代码
├── checkpoints/                # 自动下载与本地缓存的模型权重 (gitignored，不入库)
│   ├── roformer_crowd/         # De-Crowd 权重与配置
│   ├── roformer_dereverb/      # De-Reverb (Mono) 权重与配置
│   ├── MossFormer2_SE_48K/     # ClearVoice 48kHz 降噪权重
│   ├── ap_bwe/                 # AP-BWE ONNX 权重 (8k->48k / 12k->48k)
│   ├── match_eq/               # Studio Match-EQ LTAS 频谱缓存 (.npz)
│   ├── campplus/               # 中文 CAM++ ONNX 声纹模型
│   ├── rvc/                    # 专属 RVC 权重 (.pth/.index) + rmvpe.pt + chinese_hubert_base
│   └── seed_vc/                # Seed-VC / BigVGAN / Whisper / RMVPE / 微调权重缓存
├── raw_data/                   # 原始输入视频与录音棚参考素材 (gitignored)
└── output/                     # 默认成品输出目录与 .report.json (gitignored)
```

---

## 内置模型与权重清单

首次运行若本地 `checkpoints/` 缺少对应公共权重，脚本会自动从 HuggingFace 下载并持久化缓存，之后完全支持离线运行：

| 阶段 | 模型 / 模块 | 来源 | 本地缓存目录 | 默认状态 |
| :--- | :--- | :--- | :--- | :---: |
| Stage 2 | Mel-Band RoFormer Crowd | `oulianov/mel_band_roformer_crowd_aufr33_viperx` | `checkpoints/roformer_crowd/` | 开启 |
| Stage 3 | Mel-Band RoFormer De-Reverb (Mono) | `anvuew/dereverb_mel_band_roformer` | `checkpoints/roformer_dereverb/` | 开启 |
| Stage 4 | MossFormer2_SE_48K | ClearVoice (`MossFormer2_SE_48K`) | `checkpoints/MossFormer2_SE_48K/` | 开启 |
| Stage 4.5 / 5 | 中文 CAM++ 声纹模型 | `welcomyou/campplus-3dspeaker-200k-onnx` | `checkpoints/campplus/` | 开启 (Stage 4.5) |
| Stage 6a | AP-BWE ONNX (`8k/12k->48k`) | `mhavo/ap-bwe-onnx` | `checkpoints/ap_bwe/` | 开启 (`auto`) |
| Stage 6b | Studio Match-EQ LTAS | 自动提取自参考音频 (`ground_truth.mp4`) | `checkpoints/match_eq/` | 开启 |
| Stage 7 | RVC 48kHz (`chinese-hubert-base` + RMVPE + FAISS) | 本地专属 `.pth`/`.index` + `IAHispano/Applio` 资源 | `checkpoints/rvc/` | 有本地权重自动开启 |
| Stage 7 (备选) | Seed-VC 44.1kHz F0 + BigVGAN v2 | `Plachta/Seed-VC` + `nvidia/bigvgan_v2_44khz_128band_512x` | `checkpoints/seed_vc/` | 默认关闭 |
| Stage 8.5 | 广播级饱满暖声与立体声微棚母带 | 纯 DSP（零外部权重，全片 70 分钟仅耗时 ~15s） | 无需权重 | 开启 |

---

## 环境要求与快速开始

### 环境要求
- **操作系统**：Linux（推荐 NVIDIA GPU + CUDA；实测 RTX 4090 上处理 69 分钟完整 10 步含 RVC + 暖声母带约 14~15 分钟，设 `--roformer-overlap 2` 可缩短至约 8~9 分钟；亦支持 CPU 回退）
- **系统依赖**：`ffmpeg` 与 `ffprobe` 需在 `PATH` 中可用
- **Python 环境**：项目根目录 `.venv`，核心依赖见 [requirements.txt](requirements.txt)（含 `torch`, `torchaudio`, `onnxruntime-gpu`, `clearvoice`, `librosa`, `soundfile`, `scipy`, `soxr`, `transformers`, `faiss-cpu`, `huggingface-hub`, `PyYAML`, `tqdm`）

### 一键运行
```bash
# 查看分组帮助说明
.venv/bin/python denoise.py --help

# 处理单个视频（本地存在 checkpoints/rvc/*.pth 时自动启用 48k RVC + 方案 4 立体声暖声母带）
.venv/bin/python denoise.py raw_data/original_06.mp4

# 一次批量处理多个视频
.venv/bin/python denoise.py raw_data/ep01.mp4 raw_data/ep02.mp4 raw_data/ep03.mp4
```

---

## 常用场景命令示例

```bash
# 1. 指定自定义输出目录与文件名后缀
.venv/bin/python denoise.py raw_data/original_06.mp4 -o ./final_exports -s _studio

# 2. 纯 AP-BWE + Studio Match-EQ 零错字原轨（显式关闭 RVC，同时保留立体声暖声母带）
.venv/bin/python denoise.py raw_data/original_06.mp4 --no-rvc -s _apbwe_warm

# 3. 使用指定的专属 RVC 模型，并微调检索比例与微棚空间感（如略收干至 -22 dB 或单声道输出）
.venv/bin/python denoise.py raw_data/original_06.mp4 \
  --rvc-model checkpoints/rvc/gdg_48k_zh.pth \
  --rvc-index-rate 0.30 --rvc-protect 0.50 \
  --warmth-booth-wet-db -21.5

# 4. 输出纯干单声道（关闭 Stage 8.5 暖声与微棚母带）
.venv/bin/python denoise.py raw_data/original_06.mp4 --no-studio-warmth -s _dry_mono

# 5. 换主讲人（无专属 RVC 时）：指定新主讲人录音棚参考做 Studio Match-EQ（2 秒自动重算）
.venv/bin/python denoise.py raw_data/speaker_b_live.mp4 --no-rvc --match-eq-ref raw_data/speaker_b_studio.mp4

# 6. 提速约一倍（将 RoFormer 滑窗重叠从 4 降为 2）
.venv/bin/python denoise.py raw_data/original_06.mp4 --roformer-overlap 2

# 7. 仅对已降噪的旧成品快速裁切长静音（跳过降噪/RVC/母带/响度重处理）
.venv/bin/python denoise.py raw_data/old_clean.mp4 --trim-silence-only -s _trimmed

# 8. 备选：仅对成品中极个别受损小段做 Seed-VC 局部修补
.venv/bin/python denoise.py output/original_06_clean_bright.mp4 --vc-only --vc-ranges "2:00-2:15,15:05-15:12" -s _patched
```

---

## 完整命令行参数说明

| 分组 | 参数 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| **输出设置** | `-o, --output-dir` | `output/` | 输出成品 MP4 目录（不存在时自动创建） |
| | `-s, --output-suffix` | `_clean_bright` | 输出文件名后缀 |
| | `--no-report` | `False` | 关闭输出结构化处理摘要 JSON 报告 |
| **分离与去混响** | `--no-decrowd` | `False` | 关闭 Mel-Band RoFormer Crowd 观众笑声/掌声剥离 |
| | `--no-dereverb` | `False` | 关闭 Mel-Band RoFormer De-Reverb (Mono) 去混响 |
| | `--no-suppress-nearfield` | `False` | 关闭 Stage 4.5 台下近场漏网笑声抑制（默认开启） |
| | `--nearfield-att-db` | `-42.0` | 近场漏网观众笑声最大压制衰减 dB（如设 `-20.0` 保留轻微氛围） |
| | `--roformer-overlap` | `4` | RoFormer 滑窗重叠倍数（设 `2` 可提速一倍） |
| | `--roformer-batch-size` | `2` | RoFormer GPU 批大小 |
| **高频与音色** | `--no-bwe` | `False` | 关闭 AP-BWE 高频带宽扩展 |
| | `--bwe-mode` | `auto` | AP-BWE 模式：`auto`（自动检测滚降选 `8k`/`12k`/跳过）、`8k` 或 `12k` |
| | `--no-match-eq` | `False` | 关闭 Studio Match-EQ，回退为固定 6 段近讲 EQ |
| | `--match-eq-ref` | `ground_truth.mp4` | Studio Match-EQ 录音棚参考音视频路径 |
| | `--match-eq-strength` | `0.75` | Studio Match-EQ 宽缓对齐强度（`0.0~1.0`，限幅 `-5.5~+6.5 dB`） |
| | `--no-de-ess` | `False` | 关闭 `5.5~9.5 kHz` 动态齿音控制 |
| | `--de-ess-percentile` / `--de-ess-ratio` | `75` / `0.6` | 动态齿音触发分位数与压缩强度 |
| **RVC 48kHz 重建** | `--no-rvc` | `False` | 关闭 RVC 48 kHz 专属重建，回退纯 AP-BWE + Studio Match-EQ |
| | `--rvc-model` / `--rvc-index` | 自动检测 | 指定专属 `.pth` 与 `.index` 路径（默认自动使用 `checkpoints/rvc/gdg_48k_zh.pth`） |
| | `--rvc-embedder` | 自动读取元数据 | 覆盖音素特征器（`chinese-hubert-base` / `contentvec` / `spin` / `spin-v2`） |
| | `--rvc-index-rate` / `--rvc-protect` | `0.30` / `0.50` | FAISS 检索融合比例与清辅音/气口保护系数 |
| | `--rvc-volume-envelope` / `--rvc-pause-gate-db` | `0.0` / `-28.0` | 原声动态包络混合比与响度无关停顿门控相对阈值（dB） |
| **备选 Seed-VC** | `--enable-vc` | `False` | 手动开启全片 Seed-VC 44.1 kHz + CAM++ 重建 |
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
| **静音裁切** | `--no-trim-silence` | `False` | 关闭智能静音裁切 |
| | `--trim-silence-only` | `False` | 仅裁切长静音（跳过降噪、RVC、暖声母带与响度重处理） |
| | `--trim-all-silence` | `False` | 关闭艺术留白保护，裁切所有超阈值静音 |
| | `--silence-min-sec` / `--silence-keep-sec` | `2.0` / `0.8` | 触发裁切的最短空白时长与保留呼吸停顿总时长 |
| | `--silence-thresh-db` / `--silence-crowd-thresh-db` | 自动 | 手动覆盖静音死寂阈值 / 观众轨触发阈值 |
| | `--silence-ref-start` / `--silence-ref-end` / `--silence-ref-margin-db` | `None` / `None` / `3.0` | 指定参考空白段自动标定底噪阈值 |
| **暖声母带与响度** | `--no-studio-warmth` | `False` | 关闭 Stage 8.5 广播级饱满暖声与立体声微棚母带（输出纯干单声道） |
| | `--warmth-booth-wet-db` | `-19.5` | 木质录音棚微反射湿声电平 dB（越小越干，设 `-99` 关闭空间反射） |
| | `--warmth-mono` | `False` | 饱满暖声母带强制输出单声道（默认输出居中人声 + 立体声微反射） |
| | `--target-lufs` | `-16.0` | 最终目标集成响度（LUFS） |

---

## 专属 48 kHz RVC 模型训练参考

本仓库已内置精简纯 PyTorch 推理引擎（`models/rvc/` + [pipeline/rvc_restore.py](pipeline/rvc_restore.py)），不包含私有声学权重。如需为任意目标主讲人训练专属 48 kHz 中文模型，推荐使用 [IAHispano/Applio](https://github.com/IAHispano/Applio) 准备 20~60 分钟干净录音室独白语料，按以下经验证的稳定配置训练：

1. **切片预处理**：`48000 Hz` 自动切片（`chunk_len=3.0s, overlap=0.3s, normalization_mode=none` 以保留自然轻重音动态）。
2. **特征提取**：`--f0-method rmvpe --embedder-model chinese-hubert-base`（相比英文 `contentvec`，中文普通话唇齿声母咬字清晰度显著更优）。
3. **关键训练技巧**：务必使用 **FP32（开启 TF32，切勿用 BF16 以免 NSF `SineGen` 相位量化导致判别器坍缩）**，搭配 `f0G48k.pth` / `f0D48k.pth` 预训练底模，并在前 2 个 epoch 冻结判别器 `net_d` 让编码器平滑对齐 `chinese-hubert-base`，随后联合训练至 40 epoch 并生成 FAISS `.index`。
4. **一键部署**：将产出的 `<name>.pth` 与 `<name>.index` 复制到 `checkpoints/rvc/`，再次运行 `denoise.py` 即可自动识别并启用（`rmvpe.pt` 与 `chinese_hubert_base` 会自动缓存到 `checkpoints/rvc/`）。

---

## 备选：Seed-VC 局部微调脚本

如果你希望仅在局部修补场景下使用 Seed-VC，可使用 [finetune_vc.py](finetune_vc.py) 从高清录音棚素材自动切片并完成 Few-Shot 微调（RTX 4090 上 2000 步约 2.2 分钟）：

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

A local, GPU-accelerated 48 kHz audio/video denoising, de-reverberation, near-field laughter suppression, adaptive bandwidth extension, dedicated 48 kHz RVC studio voice restoration, and broadcast stereo warmth mastering pipeline built for live theater storytelling, crosstalk, podcasts, and lectures. It transforms distant, reverberant, 4 kHz band-limited audience recordings into **warm, full-bodied, intimate studio stereo** while preserving 100% of original pacing and Mandarin articulation—and gracefully falls back to a **non-generative `AP-BWE + Studio Match-EQ` zero-hallucination path** whenever no local RVC checkpoint is present (or when `--no-rvc` is passed).

---

## Key Features

- **Multi-Stage Neural Cleanup (Stages 2–4)**: Cascades `Mel-Band RoFormer Crowd` (separates audience applause/laughter), `Mel-Band RoFormer De-Reverb (Mono)` (removes theater hall reverb & early reflections), and `MossFormer2_SE_48K` (48 kHz neural speech enhancement).
- **Near-Field Audience Laughter Suppression (Stage 4.5)**: Solves audience-recorded bootlegs where close-mic laughter next to the recorder leaks past Stage 2—triggers strictly on sharp 120 ms `y_crowd / y_clean` spikes and uses same-recording auto-enrolled Chinese `CAM++` voiceprint verification to protect overlapping speaker lines while suppressing leaked near-field laughter (default `-42 dB`; configurable via `--nearfield-att-db` / `--no-suppress-nearfield`). Automatically skips solo monologues and studio recordings.
- **Adaptive Bandwidth Extension (`AP-BWE`, Stage 6a)**: Automatically analyzes active-speech high-frequency roll-off (`--bwe-mode auto`, default)—selecting `8k->48k` for narrowband hall recordings (`4–6 kHz < -24 dB`), `12k->48k` for mid-bandwidth sources (`6–9 kHz < -28 dB`), and **skipping synthesis completely when high frequencies are already intact**.
- **Broad Studio Spectral Alignment (`Studio Match-EQ`, Stage 6b)**: Computes and caches the 1/3-octave active-speech LTAS of a clean studio reference (`raw_data/ground_truth.mp4`), applies broad 5-point smoothing with conservative bounds (`-5.5 to +6.5 dB`, default strength `0.75`), and adds `5.5–9.5 kHz` dynamic de-essing. **Switching speakers takes ~2 seconds with zero training** via `--match-eq-ref`.
- **Dedicated 48 kHz RVC Studio Voice Restoration (Stage 7, Auto-Enabled When Checkpoint Present)**: Uses `chinese-hubert-base` Mandarin phonetic embeddings + `RMVPE` pitch tracking + 48 kHz `NSF-HiFiGAN` + `FAISS` retrieval (`index_rate=0.30, protect=0.50, volume_envelope=0.0`) to eliminate far-field theater PA horn coloration and reconstruct close-mic studio presence while preserving 100% of original rhythm, pacing, and Mandarin articulation (~40x real-time on RTX 4090, `-90 to -98 dB` 50 Hz floor with zero electric buzz, `0.88` CAM++ speaker similarity). Includes a **loudness-invariant speech-activity pause gate** (`-28 dB` relative to track RMS, 60 ms pre-open / 220 ms hangover) that preserves quiet whispers while keeping pauses dead clean. Gracefully falls back to pure `AP-BWE + Studio Match-EQ` when no local `.pth` exists or `--no-rvc` is passed.
- **Artistic-Pause-Preserving Silence Trimming (Stage 8)**: Normalizes detection gain to `-20 dB` active-speech RMS (immune to single loud spikes) and uses the separated `y_crowd` stem as a sidechain so **only leading/trailing dead air and long gaps left by removed applause/laughter are trimmed**, preserving deliberate dramatic pauses and short quiet punchlines (`min_speech_sec = 0.05s`).
- **Broadcast Studio Warmth & Stereo Micro-Booth Mastering (Stage 8.5, On by Default)**: Applied cleanly after silence trimming and before loudness normalization—combines chest/presence EQ (`145 Hz +2.8 dB`, `320 Hz +1.8 dB`, `2.8 kHz +2.4 dB`, `7.5 kHz +2.2 dB`), subtle 2nd-order warm harmonic saturation, parallel `< 1.8 kHz` vocal body thickening, centered voice + decorrelated stereo wooden vocal-booth reflections (`RT60=0.26s`, `140 Hz–4.3 kHz`, `-19.5 dB`), and a loudness-invariant `-41 dB` warm studio air floor to eliminate bone-dry gated artifacts (configurable via `--no-studio-warmth`, `--warmth-booth-wet-db`, `--warmth-mono`).
- **Two-Pass Linear Loudness Normalization (Stage 9)**: Gentle podcast compression paired with two-pass `ffmpeg loudnorm (linear=true)` preserving stereo/mono channels and targeting `-16 LUFS` without pumping background noise during quiet pauses.
- **Structured JSON Processing Reports**: Writes `output/<stem><suffix>.report.json` on every run (disable via `--no-report`) capturing bandwidth measurements, near-field suppression stats, BWE decision, Match-EQ gains, RVC gate ratio, silence trims, studio warmth mastering settings, loudness stats, and runtime.
- **Optional Fallback Modules (Off by Default)**: Selective or full-track `Seed-VC 44.1 kHz F0` voice conversion (`--enable-vc` / `--vc-ranges`) with crowd-aware `CAM++` hysteresis routing, plus optional `CAM++` sustained-laughter cutting (`--cut-laughter`).

---

## End-to-End Processing Flowchart

```mermaid
flowchart TD
    IN["Input Video MP4 (e.g. raw_data/original_06.mp4)"] --> S1["Stage 1: ffmpeg Extract 48kHz Mono float32 WAV"]
    S1 --> MODE{"Execution Mode"}

    MODE -->|"--trim-silence-only"| S8
    MODE -->|"--vc-only"| S7A
    MODE -->|"Default Full Pipeline"| S2

    subgraph CLEANUP["Front-End Neural Cleanup (Stages 2 - 5)"]
        S2["Stage 2: Mel-Band RoFormer Crowd\nSeparate Audience Laughter & Applause"]
        S3["Stage 3: Mel-Band RoFormer De-Reverb (Mono)\nRemove Theater Hall Reverb & Early Reflections"]
        S4["Stage 4: MossFormer2_SE_48K\n48kHz Neural Speech Enhancement"]
        S45["Stage 4.5: Near-Field Audience Suppressor\n120ms Crowd/Clean Ratio + CAM++ Protection (-42 dB)"]
        S5{"Stage 5: --cut-laughter enabled?\n(Default: Off)"}
        S5A["CAM++ Verification\nSmoothly Cut Sustained Non-Speaker Laughter"]
        S2 -->|"Speech Stem y_cur"| S3 --> S4 --> S45 --> S5
        S5 -->|"Yes"| S5A
    end

    subgraph RESTORE["Bandwidth Extension & Voice Restoration (Stages 6 - 7)"]
        S6A["Stage 6a: Bandwidth Analysis + Conditional AP-BWE\n(--bwe-mode auto: 8k / 12k / Skip Fullband)"]
        S6B["Stage 6b: Studio Match-EQ + Dynamic De-essing\nBroad 5-Point Alignment (-5.5 to +6.5 dB)"]
        S7{"Stage 7: Voice Restoration Branch"}
        S7R["Stage 7 (Auto w/ ckpt): Dedicated RVC 48kHz\nchinese-hubert-base + RMVPE + FAISS (idx=0.30)\nLoudness-Invariant Pause Gate (-28 dB)"]
        S7A["Stage 7 (Fallback): Seed-VC 44.1kHz F0\nCrowd-Aware CAM++ Hysteresis + Local RMS Match"]
        S6A --> S6B --> S7
        S7 -->|"checkpoints/rvc/*.pth present"| S7R
        S7 -->|"--enable-vc / --vc-ranges"| S7A
    end

    subgraph MASTER["Mastering & Remux (Stages 8 - 10)"]
        S8["Stage 8: Smart Silence Trimming (trim_long_silence)\nTrim Edge & Crowd-Caused Dead Air Only\nPreserve Deliberate Artistic Pauses"]
        S8M{"--trim-silence-only?"}
        S85{"Stage 8.5: Studio Warmth & Stereo Booth?\n(Default: On, --no-studio-warmth to disable)"}
        S85A["Stage 8.5: Broadcast Stereo Warmth Mastering\nChest EQ + 2nd-Order Warm Sat + Parallel Body\nCentered Voice + Stereo Wooden Booth (-19.5 dB) + Air Floor"]
        S9["Stage 9: Podcast Compressor + Two-Pass Linear Loudnorm\n(linear=true, Stereo/Mono Pass-Through, Target -16 LUFS)"]
        S10["Stage 10: ffmpeg Copy Video Stream + 256k AAC Remux"]
        S8 --> S8M
        S8M -->|"No"| S85
        S8M -->|"Yes (Skip Mastering & Loudnorm)"| S10
        S85 -->|"On (Default)"| S85A --> S9
        S85 -->|"--no-studio-warmth"| S9
        S9 --> S10
    end

    REF["Studio Reference Media\n(Default: raw_data/ground_truth.mp4)\nAuto-Cached LTAS in ~2s"] -.-> S6B
    RVCCKPT["Dedicated RVC Model & Index\n(checkpoints/rvc/*.pth & *.index)"] -.-> S7R

    S2 -.->|"Crowd Sidechain y_crowd"| S45
    S2 -.->|"Crowd Sidechain y_crowd"| S5
    S2 -.->|"Crowd Sidechain y_crowd"| S7A
    S2 -.->|"Crowd Sidechain y_crowd"| S8

    S5 -->|"No (Default)"| S6A
    S5A --> S6A
    S7 -->|"--no-rvc / No Local Ckpt"| S8
    S7R --> S8
    S7A --> S8
    S10 --> OUT["Output MP4 + .report.json\n(Default: output/stem_clean_bright.mp4)"]
```

---

## Modular Architecture

```mermaid
flowchart LR
    CLI["denoise.py\nCLI Entrypoint & Grouped Options"] --> CFG["pipeline/config.py\nPath Constants & PipelineConfig"]
    CLI --> RUN["pipeline/runner.py\nEnd-to-End Pipeline Orchestrator"]

    RUN --> IO["pipeline/io_utils.py\nHF Cache / ONNX / ffmpeg"]
    RUN --> SEP["pipeline/separation.py\nStages 2-4: De-Crowd / De-Reverb / SE_48K"]
    RUN --> SPK["pipeline/speaker.py\nStages 4.5 & 5: CAM++ / Near-Field / Laugh Cut"]
    RUN --> ENH["pipeline/enhancement.py\nStage 6: AP-BWE / Match-EQ / De-ess"]
    RUN --> RVC["pipeline/rvc_restore.py\nStage 7: RVC 48kHz + Pause Gate"]
    RUN --> VC["pipeline/voice_conversion.py\nStage 7 (Fallback): Seed-VC 44.1kHz"]
    RUN --> POST["pipeline/postprocess.py\nStages 8-9: Trim / Stereo Warmth / Loudnorm"]

    SEP --> M1["models/bs_roformer/\nMel-Band RoFormer"]
    RVC --> M3["models/rvc/\nMinimal NSF-HiFiGAN + RMVPE"]
    VC --> M2["models/seed_vc/\nSeed-VC / BigVGAN"]
    VC --> SPK
    IO --> CKPT["checkpoints/\nLocal Weight Cache (gitignored)"]
    RVC --> CKPT
```

- **`denoise.py`**: Lightweight CLI entrypoint with grouped `argparse` options, lazy heavy-dependency imports, and backward-compatible re-exports.
- **`pipeline/config.py`**: Path constants (`PROJECT_DIR`, `CHECKPOINTS_DIR`, `DEFAULT_OUTPUT_DIR`) and the `PipelineConfig` dataclass.
- **`pipeline/io_utils.py`**: HuggingFace checkpoint auto-download, GPU/CPU ONNX session factory, `ffmpeg` extraction/remuxing, and time-range parsing.
- **`pipeline/separation.py`**: Stage 2–4 neural separation (`run_roformer_decrowd`, `run_roformer_dereverb`, `run_mossformer_denoise`).
- **`pipeline/speaker.py`**: Chinese `CAM++` speaker verification utilities (`compute_fbank_16k`, domain-matched `auto_enroll_campp_embedding`, `suppress_nearfield_audience`, `detect_and_cut_laughter`, and crowd-aware hysteresis `compute_campp_routing_weights`).
- **`pipeline/enhancement.py`**: Stage 6 audio enhancement (`analyze_bandwidth_48k`, `run_ap_bwe_48k`, `apply_studio_match_eq_chunked` with LTAS caching, `apply_eq_and_deess_chunked`).
- **`pipeline/rvc_restore.py`**: Stage 7 dedicated 48 kHz RVC studio restoration (`run_rvc_48k_restore`, `resolve_rvc_model_paths`, loudness-invariant `build_speech_activity_gate`) backed by vendored minimal pure-PyTorch inference modules in `models/rvc/`.
- **`pipeline/voice_conversion.py`**: Optional fallback Stage 7 `Seed-VC 44.1 kHz F0` chunked reconstruction (`<= 28s` segments) and short-term local RMS envelope matching.
- **`pipeline/postprocess.py`**: Stage 8 smart crowd-aware silence trimming (`trim_long_silence`), Stage 8.5 broadcast studio warmth & stereo micro-booth mastering (`apply_studio_warmth_mastering`), and Stage 9 stereo/mono two-pass linear loudness normalization (`run_two_pass_loudnorm`).
- **`pipeline/runner.py`**: Top-level orchestrator (`process_video_audio_pipeline`) with JSON reporting and guaranteed temporary file cleanup.
- **`finetune_vc.py`**: Optional standalone Few-Shot fine-tuning script for `Seed-VC 44.1 kHz F0`.

---

## Quick Start & Common Workflows

### Prerequisites
- Linux with Python virtual environment (`.venv`), `ffmpeg` / `ffprobe` in `PATH`, and an NVIDIA GPU with CUDA (CPU fallback is supported automatically; ~14–15 min on RTX 4090 for a 69-min full run with RVC + warmth, or ~8–9 min with `--roformer-overlap 2`).
- Public checkpoints are automatically downloaded from HuggingFace on first run and cached under `checkpoints/` for offline reuse.

### Common Commands

```bash
# Default full pipeline (auto-enables RVC 48kHz if checkpoints/rvc/*.pth exists + Stage 8.5 stereo warmth)
.venv/bin/python denoise.py raw_data/original_06.mp4

# Pure non-generative AP-BWE + Studio Match-EQ + stereo warmth (explicitly disable RVC)
.venv/bin/python denoise.py raw_data/original_06.mp4 --no-rvc -s _apbwe_warm

# Specify a custom RVC model and tune retrieval / booth ambience
.venv/bin/python denoise.py raw_data/original_06.mp4 \
  --rvc-model checkpoints/rvc/gdg_48k_zh.pth \
  --rvc-index-rate 0.30 --rvc-protect 0.50 \
  --warmth-booth-wet-db -21.5

# Disable Stage 8.5 stereo warmth mastering for pure dry mono output
.venv/bin/python denoise.py raw_data/original_06.mp4 --no-studio-warmth -s _dry_mono

# Batch process multiple videos into a custom output folder
.venv/bin/python denoise.py raw_data/*.mp4 -o ./exports -s _studio

# Adapt instantly to a different speaker without RVC training (2-second Studio Match-EQ LTAS)
.venv/bin/python denoise.py raw_data/guest_live.mp4 --no-rvc --match-eq-ref raw_data/guest_studio.mp4

# ~2x faster RoFormer inference (overlap 4 -> 2)
.venv/bin/python denoise.py raw_data/original_06.mp4 --roformer-overlap 2

# Trim long silence only on an already-denoised video
.venv/bin/python denoise.py raw_data/existing_clean.mp4 --trim-silence-only -s _trimmed
```

Run `.venv/bin/python denoise.py --help` to view all grouped CLI flags and defaults.
