#!/usr/bin/env python3
"""
本地音视频降噪、高频带宽扩展与录音棚频谱对齐 CLI 入口。

核心流水线实现已按职责拆分至 `pipeline/` 子包：
  - pipeline.config           全局路径与 PipelineConfig 配置类
  - pipeline.io_utils         模型缓存下载、ONNX 会话、ffmpeg 读写与时间解析
  - pipeline.separation       De-Crowd / De-Reverb (Mel-Band RoFormer) 与 MossFormer2_SE_48K
  - pipeline.enhancement      AP-BWE (8k/12k->48k)、Studio Match-EQ 与动态齿音控制
  - pipeline.speaker          中文 CAM++ 声纹识别、笑声剪除与观众感知滞回路由
  - pipeline.voice_conversion [可选] Seed-VC 44.1kHz F0 局部/全片音色重建
  - pipeline.postprocess      艺术留白保护智能静音裁切与两遍线性响度标准化
  - pipeline.runner           10 步主流程编排器
"""
import argparse
import sys

# 兼容旧脚本直接 `from denoise import ...`（均采用惰性重依赖加载，不拖慢 --help 启动）
from pipeline import (
    CHECKPOINTS_DIR,
    DEFAULT_OUTPUT_DIR,
    PROJECT_DIR,
    PipelineConfig,
    apply_eq_and_deess_chunked,
    apply_studio_match_eq_chunked,
    compute_campp_routing_weights,
    compute_fbank_16k as _compute_fbank_16k,
    create_onnx_session as _create_campp_session,
    detect_and_cut_laughter,
    ensure_checkpoint,
    process_video_audio_pipeline,
    run_ap_bwe_48k,
    run_roformer_decrowd,
    run_roformer_dereverb,
    run_seedvc_campp_reconstruct,
    run_two_pass_loudnorm,
    trim_long_silence,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "本地音视频降噪、AP-BWE 高频扩展与 Studio Match-EQ 音色对齐工具 "
            "(De-Crowd + De-Reverb + MossFormer2_SE_48K + AP-BWE + Studio Match-EQ + 播客压限)"
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="输入视频文件路径（支持一次传入多个文件）",
    )

    g_out = parser.add_argument_group("输出设置")
    g_out.add_argument(
        "-o", "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"输出视频目录 (默认: {DEFAULT_OUTPUT_DIR})",
    )
    g_out.add_argument(
        "-s", "--output-suffix",
        default="_clean_bright",
        help="输出视频文件名后缀 (默认: _clean_bright)",
    )
    g_out.add_argument(
        "--no-report",
        action="store_true",
        help="关闭输出处理摘要 JSON 报告 (<stem><suffix>.report.json)",
    )

    g_sep = parser.add_argument_group("前级分离与去混响 (Stage 2~4)")
    g_sep.add_argument(
        "--no-decrowd",
        action="store_true",
        help="关闭 Mel-Band RoFormer Crowd 观众笑声/掌声剥离",
    )
    g_sep.add_argument(
        "--no-dereverb",
        action="store_true",
        help="关闭 Mel-Band RoFormer De-Reverb (Mono) 去大厅混响",
    )
    g_sep.add_argument(
        "--no-suppress-nearfield",
        action="store_true",
        help="关闭台下观众近场漏网笑声抑制（默认开启，通过观众轨+CAM++声纹精准压低贴麦笑声）",
    )
    g_sep.add_argument(
        "--nearfield-att-db",
        type=float,
        default=-42.0,
        help="近场漏网观众笑声最大压制衰减 dB (默认: -42.0，可设 -20.0 保留轻微笑声氛围)",
    )
    g_sep.add_argument(
        "--roformer-overlap",
        type=int,
        default=4,
        help="De-Crowd / De-Reverb 滑窗重叠倍数，越大衔接越平滑但耗时略增 (默认: 4，可设为 2 提速一倍)",
    )
    g_sep.add_argument(
        "--roformer-batch-size",
        type=int,
        default=2,
        help="De-Crowd / De-Reverb GPU 推理批大小 (默认: 2)",
    )

    g_enh = parser.add_argument_group("高频扩展、音色对齐与齿音控制 (Stage 6)")
    g_enh.add_argument(
        "--no-bwe",
        action="store_true",
        help="关闭 AP-BWE 高频带宽扩展",
    )
    g_enh.add_argument(
        "--bwe-mode",
        choices=["auto", "8k", "12k"],
        default="auto",
        help="AP-BWE 模式：auto (默认，按频谱滚降自动选 8k/12k 或高清原声跳过)、8k (重建 >4kHz) 或 12k (重建 >6kHz)",
    )
    g_enh.add_argument(
        "--no-match-eq",
        action="store_true",
        help="关闭基于参考录音棚的 Studio Match-EQ 频谱对齐（回退为固定 6 段 EQ）",
    )
    g_enh.add_argument(
        "--match-eq-ref",
        type=str,
        default=None,
        help="Studio Match-EQ 录音棚参考音视频路径（默认自动使用 raw_data/ground_truth.mp4，换主讲人仅需 2 秒自动重算）",
    )
    g_enh.add_argument(
        "--match-eq-strength",
        type=float,
        default=0.75,
        help="Studio Match-EQ 宽缓对齐强度 0.0~1.0 (默认: 0.75，限幅 -5.5~+6.5 dB)",
    )
    g_enh.add_argument(
        "--no-de-ess",
        action="store_true",
        help="关闭动态齿音控制 (De-essing)",
    )
    g_enh.add_argument(
        "--de-ess-percentile",
        type=float,
        default=75.0,
        help="齿音动态触发基线分位数 (默认: 75)",
    )
    g_enh.add_argument(
        "--de-ess-ratio",
        type=float,
        default=0.6,
        help="齿音压缩强度，越小压缩越强 (默认: 0.6)",
    )

    g_rvc = parser.add_argument_group("RVC 48kHz 专属声学音色重建 (Stage 7, 存在专属权重时自动启用)")
    g_rvc.add_argument(
        "--no-rvc",
        action="store_true",
        help="关闭 RVC 48kHz 专属音色重建，回退为纯 AP-BWE + Studio Match-EQ",
    )
    g_rvc.add_argument(
        "--rvc-model",
        type=str,
        default=None,
        help="专属 RVC 模型 .pth 路径（默认自动使用 checkpoints/rvc/gdg_48k_zh.pth）",
    )
    g_rvc.add_argument(
        "--rvc-index",
        type=str,
        default=None,
        help="FAISS 检索索引 .index 路径（默认自动匹配与 .pth 同名的 .index）",
    )
    g_rvc.add_argument(
        "--rvc-embedder",
        type=str,
        default=None,
        choices=["chinese-hubert-base", "contentvec", "spin", "spin-v2"],
        help="覆盖模型内置音素特征提取器（默认自动读取 .pth 元数据，如 chinese-hubert-base）",
    )
    g_rvc.add_argument(
        "--rvc-index-rate",
        type=float,
        default=0.30,
        help="FAISS 特征检索融合比例 0.0~1.0 (默认: 0.30，越高越贴近录音室音色，过高可能略软化辅音)",
    )
    g_rvc.add_argument(
        "--rvc-protect",
        type=float,
        default=0.50,
        help="清辅音/气口保护系数 0.0~0.5 (默认: 0.50，最大限度保护中文声母与吐字)",
    )
    g_rvc.add_argument(
        "--rvc-volume-envelope",
        type=float,
        default=0.0,
        help="音量包络混合比例 0.0~1.0 (默认: 0.0，100%% 保留原讲者轻重音与停顿动态)",
    )
    g_rvc.add_argument(
        "--rvc-pause-gate-db",
        type=float,
        default=-28.0,
        help="RVC 停顿门控相对整轨 RMS 阈值 dB (默认: -28.0，响度无关，保护轻声细语同时消除气口残余哼声)",
    )

    g_vc = parser.add_argument_group("[可选] Seed-VC 44.1kHz 局部/全片音色重建 (Stage 7 备选, 默认关闭)")
    g_vc.add_argument(
        "--enable-vc",
        action="store_true",
        help="手动开启全片 Seed-VC 44.1kHz + CAM++ 生成式音色重建（默认关闭以保证中文评书 100%% 零错字）",
    )
    g_vc.add_argument(
        "--no-vc",
        action="store_true",
        help="[兼容保留] 显式关闭 Seed-VC（现已默认关闭）",
    )
    g_vc.add_argument(
        "--vc-ranges",
        type=str,
        default=None,
        help="仅对指定局部时间段启用 Seed-VC 重建（如 '120-135,540-560' 或 '2:00-2:15'），其余段落 100%% 保字原轨",
    )
    g_vc.add_argument(
        "--vc-only",
        action="store_true",
        help="仅执行 Seed-VC 44.1kHz 音色重建与响度标准化（跳过降噪/去混响/静音裁切，适合搭配 --vc-ranges 局部修补成品）",
    )
    g_vc.add_argument(
        "--vc-ref",
        type=str,
        default=None,
        help="Seed-VC 录音棚参考音色文件（支持 mp4/wav；默认自动使用 raw_data/ground_truth.mp4 或内置参考）",
    )
    g_vc.add_argument(
        "--vc-ref-start",
        type=float,
        default=None,
        help="参考音色文件截取起始秒数（长文件默认 60.0s）",
    )
    g_vc.add_argument(
        "--vc-ref-end",
        type=float,
        default=None,
        help="参考音色文件截取结束秒数（长文件默认 78.0s）",
    )
    g_vc.add_argument(
        "--vc-checkpoint",
        type=str,
        default=None,
        help="指定微调后的 Seed-VC DiT 权重 (.pth)；不传时自动优先使用 checkpoints/seed_vc/ft_default/dit_ft_latest.pth",
    )
    g_vc.add_argument(
        "--vc-pretrained",
        action="store_true",
        help="强制使用 Seed-VC 预训练零样本底座（忽略本地微调权重）",
    )
    g_vc.add_argument(
        "--vc-sim-low",
        type=float,
        default=0.35,
        help="CAM++ 路由参考下限阈值 (默认: 0.35)",
    )
    g_vc.add_argument(
        "--vc-sim-high",
        type=float,
        default=0.46,
        help="CAM++ 观众笑声段严格切回阈值 (默认: 0.46)",
    )
    g_vc.add_argument(
        "--vc-diffusion-steps",
        type=int,
        default=30,
        help="Seed-VC 扩散推理步数，越小越快、越大细节越稳 (默认: 30)",
    )
    g_vc.add_argument(
        "--vc-cfg-rate",
        type=float,
        default=0.7,
        help="Seed-VC 语义与音色引导强度 CFG rate (默认: 0.7，较高值有助于保持清晰吐字)",
    )
    g_vc.add_argument(
        "--vc-soft-laugh-db",
        type=float,
        default=0.0,
        help="非主讲人笑声/回退段柔化衰减 dB（默认 0.0 原样保留，可设 -5.0 轻微压低笑声）",
    )

    g_cut = parser.add_argument_group("[可选] CAM++ 自动笑声剪除 (Stage 5, 默认关闭)")
    g_cut.add_argument(
        "--cut-laughter",
        action="store_true",
        help="开启中文 CAM++ 声纹自动剪除持续笑声/掌声段（默认关闭，以防误剪原声）",
    )
    g_cut.add_argument("--enroll-start", type=float, default=0.0, help="参考干净独白起始秒数 (默认: 0.0)")
    g_cut.add_argument("--enroll-end", type=float, default=30.0, help="参考干净独白结束秒数 (默认: 30.0)")
    g_cut.add_argument("--enroll-wav", type=str, default=None, help="指定外部主讲人干净参考音频文件")
    g_cut.add_argument("--cut-sim-thresh", type=float, default=0.305, help="CAM++ 声纹判定阈值 (默认: 0.305)")
    g_cut.add_argument("--cut-min-sec", type=float, default=1.5, help="触发剪除的最短连续笑声时长（秒）(默认: 1.5)")
    g_cut.add_argument("--cut-pad-sec", type=float, default=0.25, help="切口两端保留的保护余量（秒）(默认: 0.25)")
    g_cut.add_argument("--cut-pause-sec", type=float, default=0.30, help="剪除后插入的自然停顿时长（秒）(默认: 0.30)")

    g_post = parser.add_argument_group("智能静音裁切与响度标准化 (Stage 8~9)")
    g_post.add_argument("--no-trim-silence", action="store_true", help="关闭长静音段自动裁切（默认开启）")
    g_post.add_argument(
        "--trim-silence-only",
        action="store_true",
        help="仅裁切长静音段（跳过降噪/去混响/EQ，适合对已降噪的成品视频快速去静音）",
    )
    g_post.add_argument(
        "--trim-all-silence",
        action="store_true",
        help="关闭艺术留白保护，裁切所有超过阈值的静音段（默认仅裁切掌声/大笑消掉后的死寂和片头尾空白）",
    )
    g_post.add_argument(
        "--silence-crowd-thresh-db",
        type=float,
        default=None,
        help="观众轨掌声/哄笑判定阈值 dBFS；不传时自动根据观众轨分布计算",
    )
    g_post.add_argument(
        "--silence-thresh-db",
        type=float,
        default=None,
        help="固定静音判定阈值 dBFS；不传时自动根据人声电平或参考空白段计算",
    )
    g_post.add_argument(
        "--silence-ref-start",
        type=float,
        default=None,
        help="空白/背景音参考段起始秒数（例如 0），用于自动标定空白阈值",
    )
    g_post.add_argument(
        "--silence-ref-end",
        type=float,
        default=None,
        help="空白/背景音参考段结束秒数（例如 10），用于自动标定空白阈值",
    )
    g_post.add_argument(
        "--silence-ref-margin-db",
        type=float,
        default=3.0,
        help="在参考空白段 P90 之上增加的安全余量 dB (默认: 3.0)",
    )
    g_post.add_argument(
        "--silence-min-sec",
        type=float,
        default=2.0,
        help="触发裁切的最短连续空白时长（秒）(默认: 2.0)",
    )
    g_post.add_argument(
        "--silence-keep-sec",
        type=float,
        default=0.8,
        help="裁切长空白后保留的自然呼吸停顿总时长（秒）(默认: 0.8)",
    )
    g_post.add_argument(
        "--no-studio-warmth",
        action="store_true",
        help="关闭 Stage 8.5 广播级饱满暖声与立体声木质微棚母带（输出纯干单声道）",
    )
    g_post.add_argument(
        "--warmth-booth-wet-db",
        type=float,
        default=-19.5,
        help="木质录音棚微空间反射湿声电平 dB (默认: -19.5，越小越干，设 -99 关闭空间反射)",
    )
    g_post.add_argument(
        "--warmth-mono",
        action="store_true",
        help="饱满暖声母带强制输出单声道（默认输出居中人声 + 极轻立体声微棚反射）",
    )
    g_post.add_argument(
        "--target-lufs",
        type=float,
        default=-16.0,
        help="最终目标响度 LUFS (默认: -16.0，播客/视频通用标准)",
    )
    return parser.parse_args()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    args = parse_args()
    cfg = PipelineConfig.from_args(args)
    failed = False

    for mp4_in in args.inputs:
        print(f"\n========== 开始处理: {mp4_in} ==========", flush=True)
        try:
            out_path = process_video_audio_pipeline(mp4_in=mp4_in, config=cfg)
            print(f"输出文件: {out_path}", flush=True)
        except Exception as e:
            failed = True
            print(f"❌ 处理失败 ({mp4_in}): {e}", file=sys.stderr, flush=True)

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
