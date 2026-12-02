"""10 步主流程编排器：串联分离、去混响、降噪、自适应高频扩展、音色对齐、可选重建、报告与封装。"""
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from .config import DEFAULT_OUTPUT_DIR, PipelineConfig
from .enhancement import (
    analyze_bandwidth_48k,
    apply_eq_and_deess_chunked,
    apply_studio_match_eq_chunked,
    run_ap_bwe_48k,
)
from .io_utils import (
    extract_wav_48k,
    parse_time_ranges,
    remux_mp4,
    resolve_studio_ref_path,
)
from .postprocess import (
    apply_studio_warmth_mastering,
    run_two_pass_loudnorm,
    trim_long_silence,
)
from .rvc_restore import resolve_rvc_model_paths, run_rvc_48k_restore
from .separation import (
    run_mossformer_denoise,
    run_roformer_decrowd,
    run_roformer_dereverb,
)
from .speaker import detect_and_cut_laughter, suppress_nearfield_audience
from .voice_conversion import resolve_vc_dit_checkpoint, run_seedvc_campp_reconstruct


def process_video_audio_pipeline(
    mp4_in: str,
    config: PipelineConfig | None = None,
    **overrides,
) -> str:
    """
    执行完整的音视频降噪、高频扩展、录音棚频谱对齐与智能静音裁切流程。

    默认流程:
      1. ffmpeg 抽取 48kHz 单声道 WAV
      2. Mel-Band RoFormer Crowd 剥离现场观众笑声/掌声
      3. Mel-Band RoFormer De-Reverb (Mono) 去除大厅混响
      4. MossFormer2_SE_48K 神经网络降噪
      5. [默认关闭，--cut-laughter 开启] 中文 CAM++ 声纹剪除持续笑声段
      6. AP-BWE (8k->48k) 零错字高频带宽扩展 + Studio Match-EQ 频谱对齐 + 动态去齿音
      7. [默认关闭，--enable-vc / --vc-ranges 开启] Seed-VC 44.1kHz 局部/全片音色重建
      8. 智能裁切掌声/大笑消掉后的死寂空档（保留主讲人艺术留白）
      9. 播客级动态压缩 + 两遍线性 -16 LUFS 响度标准化
     10. 重新封装 MP4 至输出目录（默认 output/）并清理临时文件
    """
    cfg = config if config is not None else PipelineConfig()
    if overrides:
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise TypeError(f"未知配置项: {k}")
            setattr(cfg, k, v)

    if not os.path.exists(mp4_in):
        raise FileNotFoundError(f"找不到视频文件: {mp4_in}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("未找到 ffmpeg，请先安装 ffmpeg 并确保其在 PATH 中。")

    print("==> [0/10] 正在加载音频处理与降噪依赖...", flush=True)
    import numpy as np
    import soundfile as sf

    out_dir = Path(cfg.output_dir).expanduser() if cfg.output_dir else DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(mp4_in).stem
    base_name = str(out_dir / stem)
    work_dir = str(out_dir.resolve())
    stem_tag = stem[-8:]

    extracted_wav = f"{base_name}_extracted_48k.wav"
    pre_norm_wav = f"{base_name}_pre_norm_48k.wav"
    final_wav = f"{base_name}_final_processed.wav"
    temp_files = [extracted_wav, pre_norm_wav, final_wav]

    t_start = time.time()
    report = {
        "input_path": str(Path(mp4_in).resolve()),
        "output_path": None,
        "input_duration_sec": None,
        "output_duration_sec": None,
        "bandwidth_analysis": None,
        "nearfield_suppress": None,
        "bwe_applied": None,
        "match_eq": None,
        "vc_ratio": 0.0,
        "laughter_cuts": 0,
        "silence_trim": None,
        "loudnorm": None,
        "elapsed_sec": None,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(cfg).items()},
    }

    try:
        # 1. 提取 48kHz 单声道 WAV
        print("==> [1/10] 正在从视频中抽取 48kHz 单声道音频...", flush=True)
        extract_wav_48k(mp4_in, extracted_wav)

        if cfg.trim_silence_only or cfg.vc_only:
            mode_label = "仅静音裁切模式" if cfg.trim_silence_only else "仅 Seed-VC 音色重建模式"
            print(f"==> [2~6/10] {mode_label}（跳过降噪/去混响/EQ）...", flush=True)
            y_bright, sr = sf.read(extracted_wav)
            y_bright = y_bright.astype(np.float32)
            report["input_duration_sec"] = round(len(y_bright) / sr, 2)
            y_crowd = None
        else:
            y_cur, sr = sf.read(extracted_wav)
            y_cur = y_cur.astype(np.float32)
            report["input_duration_sec"] = round(len(y_cur) / sr, 2)
            y_crowd = None

            # 2. Mel-Band RoFormer Crowd 去观众笑声/掌声
            if cfg.enable_decrowd:
                print("==> [2/10] 正在运行 Mel-Band RoFormer Crowd 剥离观众笑声与掌声...", flush=True)
                y_cur, y_crowd = run_roformer_decrowd(
                    y_cur, sr=sr, num_overlap=cfg.roformer_overlap, batch_size=cfg.roformer_batch_size
                )
            else:
                print("==> [2/10] 已跳过 De-Crowd...", flush=True)

            # 3. Mel-Band RoFormer De-Reverb (Mono) 去大厅混响
            if cfg.enable_dereverb:
                print("==> [3/10] 正在运行 Mel-Band RoFormer De-Reverb (Mono) 去除房间混响...", flush=True)
                y_cur = run_roformer_dereverb(
                    y_cur, sr=sr, num_overlap=cfg.roformer_overlap, batch_size=cfg.roformer_batch_size
                )
            else:
                print("==> [3/10] 已跳过 De-Reverb...", flush=True)

            # 4. MossFormer2_SE_48K 神经网络降噪
            print("==> [4/10] 正在运行 MossFormer2_SE_48K 神经网络降噪...", flush=True)
            y_den, y_enr_den = run_mossformer_denoise(
                y_cur,
                sr=sr,
                work_dir=work_dir,
                stem_tag=stem_tag,
                enroll_wav=cfg.enroll_wav if cfg.enable_cut_laughter else None,
            )
            del y_cur

            # 4.5 近场观众漏网笑声抑制（观众轨比例 + 中文 CAM++ 声纹保护）
            if cfg.enable_suppress_nearfield and y_crowd is not None:
                print("==> [4.5/10] 正在检测并抑制台下近场漏网笑声（观众轨 + CAM++ 声纹保护）...", flush=True)
                y_den, nf_info = suppress_nearfield_audience(
                    y_den,
                    y_crowd,
                    sr=sr,
                    max_attenuation_db=cfg.nearfield_att_db,
                )
                report["nearfield_suppress"] = nf_info
            else:
                report["nearfield_suppress"] = {"applied": False, "reason": "disabled_or_no_crowd"}

            # 5. [默认关闭] 中文 CAM++ 声纹剪除持续笑声/掌声段
            if cfg.enable_cut_laughter:
                print("==> [5/10] 正在运行中文 CAM++ 声纹检测并平滑剪除持续笑声/掌声段...", flush=True)
                if y_enr_den is not None:
                    y_enr = y_enr_den
                else:
                    i0 = max(0, int(cfg.enroll_start * sr))
                    i1 = min(len(y_den), int(cfg.enroll_end * sr))
                    if i1 <= i0:
                        raise ValueError(f"无效的参考独白时间范围: {cfg.enroll_start}s ~ {cfg.enroll_end}s")
                    y_enr = y_den[i0:i1]

                orig_dur = len(y_den) / sr
                y_den, cuts = detect_and_cut_laughter(
                    y_den,
                    y_crowd,
                    y_enr,
                    sim_thresh=cfg.cut_sim_thresh,
                    min_cut_sec=cfg.cut_min_sec,
                    pad_sec=cfg.cut_pad_sec,
                    pause_sec=cfg.cut_pause_sec,
                )
                cut_total = sum(b - a for a, b in cuts)
                print(
                    f"    已剪除 {len(cuts)} 段非主讲人笑声/掌声（共 {cut_total:.1f}s，"
                    f"音频时长 {orig_dur:.1f}s -> {len(y_den) / sr:.1f}s）",
                    flush=True,
                )
                report["laughter_cuts"] = len(cuts)
                y_crowd = None  # 时间轴已改变，不再对齐
            else:
                print("==> [5/10] 保留完整原声时间轴（未开启笑声剪除）...", flush=True)

            # 6. 条件化 AP-BWE 高频带宽扩展 + Studio Match-EQ 频谱对齐 + 动态去齿音
            bw_info = analyze_bandwidth_48k(y_den, sr=sr)
            report["bandwidth_analysis"] = bw_info
            if cfg.enable_bwe:
                eff_bwe = bw_info["recommended_bwe"] if cfg.bwe_mode == "auto" else cfg.bwe_mode
                if cfg.bwe_mode == "auto":
                    print(
                        f"==> [6/10] 有效带宽检测: 4~6kHz={bw_info['band_4_6k_db']:+.1f}dB, "
                        f"6~9kHz={bw_info['band_6_9k_db']:+.1f}dB -> 自动决策: {eff_bwe}",
                        flush=True,
                    )
                if eff_bwe in ("8k", "12k"):
                    print(f"==> [6/10] 正在运行 AP-BWE ({eff_bwe}->48k) 高频带宽扩展...", flush=True)
                    y_den = run_ap_bwe_48k(y_den, sr=sr, mode=eff_bwe)
                    report["bwe_applied"] = eff_bwe
                else:
                    print("==> [6/10] 源音频高频完整，自动跳过 AP-BWE（100% 保留原始高频）...", flush=True)
                    report["bwe_applied"] = "skipped_fullband"
            else:
                report["bwe_applied"] = "disabled"

            resolved_meq_ref = resolve_studio_ref_path(cfg.match_eq_ref or cfg.vc_ref) if cfg.enable_match_eq else None
            if cfg.enable_match_eq and resolved_meq_ref is not None and cfg.eq_gains is None:
                print("==> [6/10] 正在应用 Studio Match-EQ 宽缓频谱对齐与动态齿音控制...", flush=True)
                y_bright, eq_info = apply_studio_match_eq_chunked(
                    y_den,
                    sr=sr,
                    ref_path=resolved_meq_ref,
                    strength=cfg.match_eq_strength,
                    enable_de_ess=cfg.enable_de_ess,
                    de_ess_threshold_percentile=cfg.de_ess_threshold_percentile,
                    de_ess_compress_ratio=cfg.de_ess_compress_ratio,
                    return_info=True,
                )
                report["match_eq"] = eq_info
            else:
                print("==> [6/10] 正在应用近讲感频域 EQ 美化与动态齿音控制...", flush=True)
                y_bright = apply_eq_and_deess_chunked(
                    y_den,
                    sr=sr,
                    eq_gains=cfg.eq_gains,
                    enable_de_ess=cfg.enable_de_ess,
                    de_ess_threshold_percentile=cfg.de_ess_threshold_percentile,
                    de_ess_compress_ratio=cfg.de_ess_compress_ratio,
                )
                report["match_eq"] = {"mode": "fixed_6band"}
            del y_den

            peak_b = float(np.max(np.abs(y_bright))) + 1e-8
            if peak_b > 0.95:
                y_bright = y_bright * (0.95 / peak_b)

        # 7. RVC 48kHz 专属声学音色重建（本地存在 checkpoints/rvc/*.pth 时自动启用；或按需启用 Seed-VC）
        parsed_vc_ranges = parse_time_ranges(cfg.vc_ranges) if isinstance(cfg.vc_ranges, str) else cfg.vc_ranges
        run_vc = (cfg.enable_vc or cfg.vc_only or bool(parsed_vc_ranges)) and not cfg.trim_silence_only
        resolved_rvc_pth, resolved_rvc_idx = (
            resolve_rvc_model_paths(cfg.rvc_model, cfg.rvc_index)
            if (cfg.enable_rvc and not cfg.trim_silence_only and not run_vc)
            else (None, None)
        )
        if resolved_rvc_pth is not None:
            print(
                f"==> [7/10] 正在运行 RVC 48kHz 专属录音室音色重建 "
                f"({os.path.basename(resolved_rvc_pth)}, index_rate={cfg.rvc_index_rate:.2f}, protect={cfg.rvc_protect:.2f})...",
                flush=True,
            )
            y_bright, rvc_info = run_rvc_48k_restore(
                y_bright,
                sr=sr,
                model_path=resolved_rvc_pth,
                index_path=resolved_rvc_idx,
                embedder_model=cfg.rvc_embedder,
                index_rate=cfg.rvc_index_rate,
                protect=cfg.rvc_protect,
                volume_envelope=cfg.rvc_volume_envelope,
                pause_gate_thresh_db=cfg.rvc_pause_gate_db,
            )
            report["rvc"] = rvc_info
            peak_r = float(np.max(np.abs(y_bright))) + 1e-8
            if peak_r > 0.95:
                y_bright = y_bright * (0.95 / peak_r)
            print(
                f"    RVC 48k 重建完成: embedder={rvc_info['embedder']} | "
                f"有效人声门控={rvc_info['active_speech_ratio'] * 100:.1f}% | "
                f"共 {rvc_info['chunks']} 段",
                flush=True,
            )
        elif run_vc:
            resolved_ref = resolve_studio_ref_path(cfg.vc_ref)
            resolved_ckpt = resolve_vc_dit_checkpoint(cfg.vc_checkpoint, use_pretrained=cfg.vc_use_pretrained)
            if resolved_ref is not None:
                ckpt_tag = "微调专属模型" if resolved_ckpt is not None else "预训练零样本底座"
                print(
                    f"==> [7/10] 正在运行 Seed-VC 44.1kHz ({ckpt_tag}) 音色重建 (CFG={cfg.vc_cfg_rate:.2f})...",
                    flush=True,
                )
                y_bright, vc_ratio = run_seedvc_campp_reconstruct(
                    y_bright,
                    sr=sr,
                    vc_ref_path=resolved_ref,
                    vc_ref_start=cfg.vc_ref_start,
                    vc_ref_end=cfg.vc_ref_end,
                    vc_checkpoint=resolved_ckpt,
                    vc_ranges=parsed_vc_ranges,
                    crowd_48k=y_crowd,
                    sim_low=cfg.vc_sim_low,
                    sim_high=cfg.vc_sim_high,
                    diffusion_steps=cfg.vc_diffusion_steps,
                    inference_cfg_rate=cfg.vc_cfg_rate,
                    soft_laugh_db=cfg.vc_soft_laugh_db,
                )
                report["vc_ratio"] = round(vc_ratio, 4)
                print(
                    f"    音色重建完成: {vc_ratio * 100:.1f}% 已应用 Seed-VC / "
                    f"{(1.0 - vc_ratio) * 100:.1f}% 保留原降噪轨",
                    flush=True,
                )
            else:
                print("==> [7/10] 未找到参考音色文件（请通过 --vc-ref 指定），跳过 Seed-VC 重建...", flush=True)
        else:
            if not cfg.enable_rvc:
                print("==> [7/10] 已关闭 RVC (--no-rvc)，保持纯 AP-BWE + Match-EQ 零错字原轨...", flush=True)
            else:
                print("==> [7/10] 未检测到本地 RVC 专属权重 (checkpoints/rvc/*.pth)，保持 AP-BWE + Match-EQ 原轨...", flush=True)
            report["rvc"] = {"applied": False}

        # 8. 智能裁切空白（默认保护主讲人艺术留白）
        run_trim = cfg.trim_silence_only or (cfg.enable_trim_silence and not cfg.vc_only)
        if run_trim:
            print("==> [8/10] 正在检测并智能裁切长掌声/大笑空档（保留主讲人艺术留白）...", flush=True)
            orig_dur = len(y_bright) / sr
            y_bright, sil_cuts, eff_thresh, preserved_art = trim_long_silence(
                y_bright,
                sr=sr,
                crowd_48k=y_crowd,
                crowd_only=cfg.silence_crowd_only,
                crowd_thresh_db=cfg.silence_crowd_thresh_db,
                thresh_db=cfg.silence_thresh_db,
                ref_start=cfg.silence_ref_start,
                ref_end=cfg.silence_ref_end,
                ref_margin_db=cfg.silence_ref_margin_db,
                min_silence_sec=cfg.silence_min_sec,
                keep_silence_sec=cfg.silence_keep_sec,
            )
            new_dur = len(y_bright) / sr
            report["silence_trim"] = {
                "cuts": len(sil_cuts),
                "preserved_artistic_pauses": preserved_art,
                "threshold_db": round(eff_thresh, 2),
                "saved_sec": round(orig_dur - new_dur, 2),
            }
            print(
                f"    已裁切 {len(sil_cuts)} 段长空白，完整保留 {preserved_art} 段主讲人艺术留白 "
                f"(阈值 {eff_thresh:.1f} dB，共节省 {orig_dur - new_dur:.1f}s，时长 {orig_dur:.1f}s -> {new_dur:.1f}s)",
                flush=True,
            )
        else:
            print("==> [8/10] 已跳过静音裁切...", flush=True)

        del y_crowd
        report["output_duration_sec"] = round(len(y_bright) / sr, 2)

        # 8.5 & 9. 广播级饱满暖声与立体声微棚母带 + 两遍线性响度标准化
        if cfg.trim_silence_only:
            print("==> [9/10] 仅静音裁切模式，跳过母带暖声与响度重处理...", flush=True)
            sf.write(final_wav, y_bright.astype(np.float32), sr, subtype="PCM_16")
            del y_bright
        else:
            out_channels = 1
            if cfg.enable_studio_warmth:
                mode_tag = "单声道" if cfg.warmth_mono else "立体声微棚"
                print(
                    f"==> [8.5/10] 正在应用广播级饱满暖声与{mode_tag}母带 "
                    f"(booth_wet={cfg.warmth_booth_wet_db:.1f} dB)...",
                    flush=True,
                )
                y_bright, warmth_info = apply_studio_warmth_mastering(
                    y_bright,
                    sr=sr,
                    stereo=not cfg.warmth_mono,
                    booth_wet_db=cfg.warmth_booth_wet_db,
                )
                report["studio_warmth"] = warmth_info
                out_channels = warmth_info["channels"]
            else:
                report["studio_warmth"] = {"applied": False}

            sf.write(pre_norm_wav, y_bright.astype(np.float32), sr)
            del y_bright
            print(
                f"==> [9/10] 正在进行播客级动态压缩与两遍线性响度标准化 "
                f"({cfg.target_lufs} LUFS, {out_channels}ch)...",
                flush=True,
            )
            report["loudnorm"] = run_two_pass_loudnorm(
                pre_norm_wav, final_wav, target_lufs=cfg.target_lufs, channels=out_channels
            )

        # 10. 音视频重新封装
        mp4_final = f"{base_name}{cfg.output_suffix}.mp4"
        print(f"==> [10/10] 正在封装视频轨道至: {mp4_final}...", flush=True)
        remux_mp4(mp4_in, final_wav, mp4_final)

        report["output_path"] = str(Path(mp4_final).resolve())
        report["elapsed_sec"] = round(time.time() - t_start, 2)
        if cfg.enable_report:
            report_path = f"{base_name}{cfg.output_suffix}.report.json"
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"    处理摘要报告已保存: {report_path}", flush=True)

        print("🎉 完整处理流程成功结束！", flush=True)
        return mp4_final
    finally:
        for temp_f in temp_files:
            if os.path.exists(temp_f):
                os.remove(temp_f)
