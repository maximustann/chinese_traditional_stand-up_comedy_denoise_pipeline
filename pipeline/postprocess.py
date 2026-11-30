"""后处理模块：艺术留白保护智能静音裁切与两遍线性响度标准化 (Stage 8~9)。"""
import json
import re
import subprocess


def trim_long_silence(
    y,
    sr: int,
    crowd_48k=None,
    crowd_only: bool = True,
    crowd_thresh_db: float | None = None,
    thresh_db: float | None = None,
    ref_start: float | None = None,
    ref_end: float | None = None,
    ref_margin_db: float = 3.0,
    min_silence_sec: float = 2.0,
    keep_silence_sec: float = 0.8,
    min_speech_sec: float = 0.05,
    crossfade_ms: float = 40.0,
):
    """
    智能检测并裁切无声空档，保护主讲人艺术留白与轻声短包袱：
    - 检测前先按全片有效人声 RMS 归一化到 -20 dB（仅用于检测，不改原波形），
      彻底消除 70 分钟长音频中单次极大峰值拉低整体电平导致的误切；
    - 默认死寂阈值设为 -48 dB（安全封顶 <= -42 dB），min_speech_sec=0.05s，
      绝不误切任何轻声字头或短包袱；
    - 当 crowd_only=True 且提供 De-Crowd 分离出的 crowd_48k 时，中间段只有原音频观众轨
      确实持续存在掌声/大笑才会被裁切，主讲人故意停顿/卖关子 100% 原样保留。
    """
    import numpy as np

    y = y.astype(np.float32, copy=False)
    total = len(y)
    hop = max(1, int(round(sr * 0.01)))   # 10ms
    win = max(hop, int(round(sr * 0.02))) # 20ms
    if total < win:
        return y, [], -48.0, 0

    def _frame_db(arr: np.ndarray) -> np.ndarray:
        n_f = 1 + (len(arr) - win) // hop
        sq = np.empty(len(arr) + 1, dtype=np.float64)
        sq[0] = 0.0
        np.cumsum(arr.astype(np.float64) ** 2, out=sq[1:])
        st = np.arange(n_f, dtype=np.int64) * hop
        rms = np.sqrt(np.maximum((sq[st + win] - sq[st]) / win, 0.0))
        return 20.0 * np.log10(rms + 1e-12)

    raw_db = _frame_db(y)
    n_frames = len(raw_db)

    p60 = float(np.percentile(raw_db, 60))
    speech_mask = raw_db >= max(p60, -70.0)
    speech_median_db = float(np.median(raw_db[speech_mask])) if np.any(speech_mask) else -20.0
    frame_db = raw_db + (-20.0 - speech_median_db)

    max_safe_thresh = -42.0
    if ref_start is not None and ref_end is not None and ref_end > ref_start:
        f_r0 = max(0, int(round(ref_start * sr / hop)))
        f_r1 = min(n_frames, int(round(ref_end * sr / hop)))
        if f_r1 > f_r0:
            ref_p90 = float(np.percentile(frame_db[f_r0:f_r1], 90))
            eff_thresh = min(ref_p90 + ref_margin_db, max_safe_thresh)
            print(
                f"    参考空白段 ({ref_start:.1f}s~{ref_end:.1f}s) 归一化P90={ref_p90:.1f} dB -> "
                f"标定阈值={eff_thresh:.1f} dB (安全上限 {max_safe_thresh:.1f} dB)",
                flush=True,
            )
        else:
            eff_thresh = float(thresh_db) if thresh_db is not None else -48.0
    elif thresh_db is not None:
        eff_thresh = float(thresh_db)
    else:
        eff_thresh = -48.0

    use_crowd_filter = crowd_only and (crowd_48k is not None) and (len(crowd_48k) >= total)
    crowd_db = None
    eff_crowd_thresh = None
    if use_crowd_filter:
        crowd_db = _frame_db(crowd_48k[:total].astype(np.float32, copy=False))
        cr_p50 = float(np.percentile(crowd_db, 50))
        cr_p95 = float(np.percentile(crowd_db, 95))
        eff_crowd_thresh = (
            float(crowd_thresh_db)
            if crowd_thresh_db is not None
            else max(cr_p50 + 22.0, cr_p95 - 10.0, -46.0)
        )
        print(
            f"    艺术留白保护已开启: 观众轨中位={cr_p50:.1f} dB / P95={cr_p95:.1f} dB -> "
            f"掌声/哄笑判定阈值={eff_crowd_thresh:.1f} dB",
            flush=True,
        )

    is_silent = frame_db < eff_thresh

    min_speech_frames = max(1, int(round(min_speech_sec * sr / hop)))
    padded_sp = np.concatenate(([False], ~is_silent, [False]))
    diff_sp = np.diff(padded_sp.astype(np.int8))
    for s0, s1 in zip(np.where(diff_sp == 1)[0], np.where(diff_sp == -1)[0]):
        if (s1 - s0) < min_speech_frames:
            is_silent[s0:s1] = True

    padded = np.concatenate(([False], is_silent, [False]))
    diff = np.diff(padded.astype(np.int8))
    run_starts = np.where(diff == 1)[0]
    run_ends = np.where(diff == -1)[0]

    keep_each = max(0.0, keep_silence_sec / 2.0)
    cuts = []
    preserved_artistic = 0
    for f0, f1 in zip(run_starts, run_ends):
        t0 = float(f0 * hop) / sr
        t1 = float(min(total, f1 * hop + win)) / sr
        if (t1 - t0) < min_silence_sec:
            continue

        is_edge = (f0 == 0) or (f1 >= n_frames)
        if use_crowd_filter and not is_edge:
            if float(np.percentile(crowd_db[f0:f1], 80)) < eff_crowd_thresh:
                preserved_artistic += 1
                continue

        if f0 == 0:
            c0 = 0.0
            c1 = max(0.0, t1 - min(keep_each, 0.3))
        elif f1 >= n_frames:
            c0 = min(total / sr, t0 + max(keep_each, 0.4))
            c1 = total / sr
        else:
            c0 = t0 + keep_each
            c1 = t1 - keep_each

        if (c1 - c0) >= 0.2:
            cuts.append((c0, c1))

    if not cuts:
        return y, [], eff_thresh, preserved_artistic

    keep_ranges = []
    prev = 0
    for c0, c1 in cuts:
        s0 = max(prev, int(round(c0 * sr)))
        s1 = min(total, int(round(c1 * sr)))
        if s0 > prev:
            keep_ranges.append((prev, s0))
        prev = max(prev, s1)
    if prev < total:
        keep_ranges.append((prev, total))

    if not keep_ranges:
        return y[:min(total, int(sr * max(keep_silence_sec, 0.5)))].copy(), cuts, eff_thresh, preserved_artistic

    xfade = max(0, int(round(sr * crossfade_ms / 1000.0)))
    out_parts = []
    for idx, (s0, s1) in enumerate(keep_ranges):
        seg = y[s0:s1].copy()
        if idx == 0 or xfade == 0 or len(seg) <= xfade or len(out_parts[-1]) <= xfade:
            out_parts.append(seg)
            continue
        fade_out = np.linspace(1.0, 0.0, xfade, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, xfade, dtype=np.float32)
        prev_seg = out_parts[-1]
        overlap = prev_seg[-xfade:] * fade_out + seg[:xfade] * fade_in
        out_parts[-1] = prev_seg[:-xfade]
        out_parts.append(overlap)
        out_parts.append(seg[xfade:])

    return np.concatenate(out_parts).astype(np.float32), cuts, eff_thresh, preserved_artistic


def run_two_pass_loudnorm(in_wav: str, out_wav: str, target_lufs: float = -16.0):
    """
    播客级温和动态压缩 + 两遍线性 LUFS 响度标准化（linear=true），
    保证全程增益平稳、绝不把安静底噪/停顿自动拉响。
    """
    comp = "acompressor=threshold=-24dB:ratio=3.0:attack=6:release=90:makeup=2"
    pass1_af = f"{comp},loudnorm=I={target_lufs}:TP=-1.5:LRA=9:print_format=json"
    res = subprocess.run(
        ["ffmpeg", "-y", "-i", in_wav, "-af", pass1_af, "-f", "null", "-"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    m = re.search(r"\{\s*\"input_i\".*?\}", res.stderr, flags=re.S)
    stats = None
    if m:
        stats = json.loads(m.group(0))
        pass2_af = (
            f"{comp},loudnorm=I={target_lufs}:TP=-1.5:LRA=9:linear=true:"
            f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
            f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
            f"offset={stats['target_offset']}"
        )
    else:
        pass2_af = f"{comp},loudnorm=I={target_lufs}:TP=-1.5:LRA=9"

    subprocess.run(
        [
            "ffmpeg", "-y", "-i", in_wav,
            "-af", pass2_af,
            "-ar", "48000", "-ac", "1", "-c:a", "pcm_s16le", out_wav,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {
        "target_lufs": target_lufs,
        "measured_input_lufs": float(stats["input_i"]) if stats else None,
        "measured_input_tp_dbtp": float(stats["input_tp"]) if stats else None,
        "measured_input_lra_lu": float(stats["input_lra"]) if stats else None,
    }
