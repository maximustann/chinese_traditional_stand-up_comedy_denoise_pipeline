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


def _make_studio_booth_ir(
    sr: int = 48000,
    rt60: float = 0.26,
    predelay_ms: float = 11.0,
    lpf_hz: float = 4300.0,
    hpf_hz: float = 140.0,
    seed: int = 101,
):
    """合成紧凑、顺滑、无金属感的木质录音棚早期反射脉冲响应（单位能量归一化）。"""
    import numpy as np
    from scipy import signal

    rng = np.random.default_rng(seed)
    ir_len = int(sr * (rt60 * 1.4 + predelay_ms / 1000.0))
    pre = int(sr * predelay_ms / 1000.0)
    t = np.arange(ir_len - pre, dtype=np.float64) / sr
    decay = np.exp(-6.907755 * t / max(rt60, 0.05))
    onset = 1.0 - np.exp(-t / 0.008)
    tail = rng.standard_normal(len(t)) * decay * onset

    for delay_ms, amp in (
        (11.3, 0.35),
        (15.7, -0.28),
        (19.4, 0.24),
        (24.1, -0.19),
        (28.8, 0.15),
        (33.5, -0.11),
    ):
        idx = int(sr * delay_ms / 1000.0)
        if idx < len(tail):
            tail[idx] += amp

    sos_hp = signal.butter(2, hpf_hz, btype="high", fs=sr, output="sos")
    sos_lp = signal.butter(3, lpf_hz, btype="low", fs=sr, output="sos")
    tail = signal.sosfilt(sos_lp, signal.sosfilt(sos_hp, tail))

    ir = np.zeros(ir_len, dtype=np.float64)
    ir[pre:] = tail
    ir /= np.sqrt(np.sum(ir * ir)) + 1e-12
    return ir.astype(np.float32)


def _peaking_biquad(f0: float, gain_db: float, q: float, sr: int):
    import numpy as np

    if abs(gain_db) < 1e-3:
        return np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * np.cos(w0)
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * np.cos(w0)
    a2 = 1.0 - alpha / a_amp
    return (
        np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64),
        np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64),
    )


def apply_studio_warmth_mastering(
    y,
    sr: int = 48000,
    stereo: bool = True,
    booth_wet_db: float = -19.5,
    booth_rt60: float = 0.26,
    bass_db: float = 2.8,
    body_db: float = 1.8,
    presence_db: float = 2.4,
    air_db: float = 2.2,
    sat_drive: float = 1.42,
    sat_mix: float = 0.26,
    body_comp_blend: float = 0.28,
    room_floor_rel_db: float = -41.0,
):
    """
    广播/有声书级饱满暖声与立体声木质微棚母带处理（Stage 8.5，方案 4）：
      1. 胸腔与临场 EQ（145 Hz 胸腔厚度、320 Hz 中低频肉感、2.8 kHz 临场度、7.5 kHz 空气感）
      2. 偶次谐波微暖声饱和（以有效语音 RMS 归一化，响度无关）
      3. 1.8 kHz 以下并行胸腔增厚压缩（增强声音密度与圆润感）
      4. 居中干声 + 去相关立体声木质录音棚微反射（RT60=0.26s, 140Hz-4.3kHz, -19.5 dB）
      5. 相对有效人声 -41 dB 的温暖低频棚底微空气感（响度标准化后精准落于约 -57 dBFS，消除 -240 dB 真空干感）

    Returns:
        (y_out, info_dict) — stereo=True 时 y_out 形状为 (N, 2) float32；stereo=False 时为 (N,) float32。
    """
    import numpy as np
    from scipy import signal
    from scipy.ndimage import uniform_filter1d

    x = np.asarray(y, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1).astype(np.float32)
    n = len(x)
    if n == 0:
        return (np.zeros((0, 2), dtype=np.float32) if stereo else x), {"applied": False}

    # 1. 胸腔与临场均衡（四段平滑二阶钟形滤波器）
    eq = x.astype(np.float64)
    for f0, g, q in (
        (145.0, bass_db, 0.9),
        (320.0, body_db, 0.8),
        (2800.0, presence_db, 0.8),
        (7500.0, air_db, 0.7),
    ):
        b, a = _peaking_biquad(f0, g, q, sr)
        eq = signal.lfilter(b, a, eq)
    base = eq.astype(np.float32)
    del eq

    # 以有效语音样本 RMS 为锚点，确保长视频静音比例与增益变化不影响饱和/压缩/空气底强度
    active_mask = np.abs(base) > 1e-4
    active_rms = float(np.sqrt(np.mean(base[active_mask].astype(np.float64) ** 2) + 1e-12)) if np.any(active_mask) else 0.05

    # 2. 温和偶次谐波暖声饱和（模拟电子管/变压器话放质感）
    if sat_mix > 0.0 and active_rms > 1e-6:
        scale = active_rms * 4.0 + 1e-9
        xn = base / scale
        c_bias = np.float32(0.12)
        t0 = float(np.tanh(sat_drive * 0.12))
        denom = float(sat_drive * (1.0 - t0 * t0))
        sat = ((np.tanh(sat_drive * (xn + c_bias)) - t0) / denom) * scale
        sat -= float(np.mean(sat))
        base = ((1.0 - sat_mix) * base + sat_mix * sat).astype(np.float32)
        del xn, sat

    # 3. 并行低中频胸腔增厚压缩（< 1.8 kHz）
    if body_comp_blend > 0.0:
        sos_lp = signal.butter(2, 1800.0, btype="low", fs=sr, output="sos")
        body = signal.sosfilt(sos_lp, base).astype(np.float32)
        win_rel = max(1, int(sr * 0.08))
        env_sm = uniform_filter1d(np.abs(body), size=win_rel, mode="nearest")
        body_act = body[active_mask] if np.any(active_mask) else body
        body_rms = float(np.sqrt(np.mean(body_act.astype(np.float64) ** 2) + 1e-12))
        thresh = body_rms * 0.55
        gain = np.where(env_sm > thresh, np.power(thresh / (env_sm + 1e-9), 0.65), 1.0).astype(np.float32)
        comp_body = body * gain
        cb_act = comp_body[active_mask] if np.any(active_mask) else comp_body
        cb_rms = float(np.sqrt(np.mean(cb_act.astype(np.float64) ** 2) + 1e-12))
        comp_body *= np.float32(body_rms / (cb_rms + 1e-12))
        base = (base + np.float32(body_comp_blend) * (comp_body - np.float32(0.5) * body)).astype(np.float32)
        del body, env_sm, gain, comp_body

    # 4. 木质录音棚微空间感 + 温暖棚底微空气感
    wet_lin = np.float32(10.0 ** (booth_wet_db / 20.0)) if booth_wet_db > -80.0 else np.float32(0.0)
    floor_rms = float(active_rms * (10.0 ** (room_floor_rel_db / 20.0)))

    def _add_air(ch: np.ndarray, seed: int) -> np.ndarray:
        if floor_rms <= 0.0:
            return ch
        rng = np.random.default_rng(seed)
        white = rng.standard_normal(n).astype(np.float32)
        sos_hp = signal.butter(2, 80.0, btype="high", fs=sr, output="sos")
        sos_lp = signal.butter(2, 650.0, btype="low", fs=sr, output="sos")
        air = signal.sosfilt(sos_lp, signal.sosfilt(sos_hp, white)).astype(np.float32)
        air_rms = float(np.sqrt(np.mean(air.astype(np.float64) ** 2) + 1e-12))
        return (ch + air * np.float32(floor_rms / air_rms)).astype(np.float32)

    if stereo:
        ir_l = _make_studio_booth_ir(sr=sr, rt60=booth_rt60, predelay_ms=11.0, lpf_hz=4300.0, seed=101)
        ir_r = _make_studio_booth_ir(sr=sr, rt60=booth_rt60, predelay_ms=12.5, lpf_hz=4300.0, seed=202)
        if wet_lin > 0.0:
            wet_l = signal.oaconvolve(base, ir_l, mode="full")[:n].astype(np.float32) * wet_lin
            wet_r = signal.oaconvolve(base, ir_r, mode="full")[:n].astype(np.float32) * wet_lin
            ch_l = _add_air(base + wet_l, seed=11)
            ch_r = _add_air(base + wet_r, seed=22)
            del wet_l, wet_r
        else:
            ch_l = _add_air(base.copy(), seed=11)
            ch_r = _add_air(base.copy(), seed=22)
        out = np.stack([ch_l, ch_r], axis=1)
        del ch_l, ch_r
    else:
        if wet_lin > 0.0:
            ir_m = _make_studio_booth_ir(sr=sr, rt60=booth_rt60, predelay_ms=11.0, lpf_hz=4300.0, seed=101)
            wet_m = signal.oaconvolve(base, ir_m, mode="full")[:n].astype(np.float32) * wet_lin
            out = _add_air(base + wet_m, seed=11)
            del wet_m
        else:
            out = _add_air(base, seed=11)

    peak = float(np.max(np.abs(out))) + 1e-8
    if peak > 0.95:
        out *= np.float32(0.95 / peak)

    info = {
        "applied": True,
        "channels": 2 if stereo else 1,
        "booth_wet_db": round(float(booth_wet_db), 2),
        "booth_rt60_sec": round(float(booth_rt60), 2),
        "eq_db": {
            "145Hz": bass_db,
            "320Hz": body_db,
            "2.8kHz": presence_db,
            "7.5kHz": air_db,
        },
        "sat_mix": sat_mix,
        "body_comp_blend": body_comp_blend,
        "room_floor_rel_db": room_floor_rel_db,
    }
    return out, info


def run_two_pass_loudnorm(in_wav: str, out_wav: str, target_lufs: float = -16.0, channels: int = 1):
    """
    播客级温和动态压缩 + 两遍线性 LUFS 响度标准化（linear=true），
    保证全程增益平稳、绝不把安静底噪/停顿自动拉响（支持单声道与立体声微棚输出）。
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
            "-ar", "48000", "-ac", str(int(channels)), "-c:a", "pcm_s16le", out_wav,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return {
        "target_lufs": target_lufs,
        "channels": int(channels),
        "measured_input_lufs": float(stats["input_i"]) if stats else None,
        "measured_input_tp_dbtp": float(stats["input_tp"]) if stats else None,
        "measured_input_lra_lu": float(stats["input_lra"]) if stats else None,
    }
