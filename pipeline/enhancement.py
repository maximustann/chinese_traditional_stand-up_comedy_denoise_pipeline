"""人声增强模块：AP-BWE 高频带宽扩展、Studio Match-EQ 频谱对齐、固定近讲 EQ 与动态齿音控制 (Stage 6)。"""
import hashlib
import subprocess
from pathlib import Path

from .config import CHECKPOINTS_DIR
from .io_utils import clear_cuda_cache, create_onnx_session, ensure_checkpoint


def _apply_stft_eq_deess_chunked(
    y,
    sr: int,
    gain_lin,
    freqs,
    n_fft: int,
    hop_length: int,
    enable_de_ess: bool = True,
    de_ess_threshold_percentile: float = 75.0,
    de_ess_compress_ratio: float = 0.6,
    chunk_sec: float = 120.0,
    overlap_sec: float = 1.0,
):
    """通用分段 STFT 线性增益 EQ + 5.5~9.5kHz 动态齿音控制（避免长音频 STFT 峰值内存过高）。"""
    import librosa
    import numpy as np

    sibilance_band = (freqs >= 5500.0) & (freqs <= 9500.0)
    sib_mask_2d = sibilance_band[:, None].astype(np.float32)

    def _process_seg(seg: np.ndarray) -> np.ndarray:
        S = librosa.stft(seg, n_fft=n_fft, hop_length=hop_length)
        mag = np.abs(S)
        phase = np.angle(S)
        mag_eq = mag * gain_lin

        if enable_de_ess:
            sib_energy = np.mean(mag_eq[sibilance_band, :], axis=0)
            baseline = float(np.percentile(sib_energy, de_ess_threshold_percentile)) + 1e-8
            ratio = np.clip(sib_energy / baseline, 1.0, 3.0)
            de_ess_gain_1d = 1.0 / (ratio ** de_ess_compress_ratio)
            de_ess_gain_1d = np.convolve(de_ess_gain_1d, np.ones(5) / 5.0, mode="same")
            dyn_mult = 1.0 - sib_mask_2d * (1.0 - de_ess_gain_1d[None, :])
            mag_final = mag_eq * dyn_mult
        else:
            mag_final = mag_eq

        return librosa.istft(mag_final * np.exp(1j * phase), hop_length=hop_length, length=len(seg)).astype(np.float32)

    total = len(y)
    chunk_n = int(chunk_sec * sr)
    overlap_n = int(overlap_sec * sr)
    if total <= chunk_n:
        return _process_seg(y)

    hop_n = chunk_n - overlap_n
    out_acc = np.zeros(total, dtype=np.float64)
    win_acc = np.zeros(total, dtype=np.float64)

    pos = 0
    while pos < total:
        end = min(pos + chunk_n, total)
        seg_out = _process_seg(y[pos:end])
        seg_len = len(seg_out)

        win = np.ones(seg_len, dtype=np.float64)
        fade = min(overlap_n, seg_len // 2)
        if pos > 0 and fade > 0:
            win[:fade] = np.linspace(0.0, 1.0, fade)
        if end < total and fade > 0:
            win[-fade:] = np.linspace(1.0, 0.0, fade)

        out_acc[pos:end] += seg_out * win
        win_acc[pos:end] += win
        if end == total:
            break
        pos += hop_n

    return (out_acc / np.maximum(win_acc, 1e-8)).astype(np.float32)


def apply_eq_and_deess_chunked(
    y,
    sr: int,
    eq_gains=None,
    enable_de_ess: bool = True,
    de_ess_threshold_percentile: float = 75.0,
    de_ess_compress_ratio: float = 0.6,
    chunk_sec: float = 120.0,
    overlap_sec: float = 1.0,
):
    """分段频域近讲感固定 6 段 EQ 美化与动态齿音控制（--no-match-eq 或无参考音频时回退使用）。"""
    import librosa
    import numpy as np

    n_fft = 2048
    hop_length = 512
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    if eq_gains is None:
        eq_gains = {
            "hp_75": -6.0,
            "warm_100_175": 3.5,
            "mud_240_420": -2.5,
            "voice_2.2k_5k": 2.8,
            "air_5k_9k": 2.5,
            "lp_9.5k": -2.5,
        }

    gain_db = np.zeros_like(freqs)
    gain_db[freqs < 75] = eq_gains.get("hp_75", -6.0)
    gain_db[(freqs >= 100) & (freqs <= 175)] = eq_gains.get("warm_100_175", 3.5)
    gain_db[(freqs >= 240) & (freqs <= 420)] = eq_gains.get("mud_240_420", -2.5)
    gain_db[(freqs >= 2200) & (freqs < 5000)] = eq_gains.get("voice_2.2k_5k", 2.8)
    gain_db[(freqs >= 5000) & (freqs <= 9000)] = eq_gains.get("air_5k_9k", 2.5)
    gain_db[freqs > 9500] = eq_gains.get("lp_9.5k", -2.5)

    gain_db_smooth = np.convolve(gain_db, np.ones(9) / 9.0, mode="same")
    gain_lin = (10.0 ** (gain_db_smooth / 20.0))[:, None].astype(np.float32)

    return _apply_stft_eq_deess_chunked(
        y=y,
        sr=sr,
        gain_lin=gain_lin,
        freqs=freqs,
        n_fft=n_fft,
        hop_length=hop_length,
        enable_de_ess=enable_de_ess,
        de_ess_threshold_percentile=de_ess_threshold_percentile,
        de_ess_compress_ratio=de_ess_compress_ratio,
        chunk_sec=chunk_sec,
        overlap_sec=overlap_sec,
    )


def run_ap_bwe_48k(y_48k, sr: int = 48000, mode: str = "8k"):
    """
    零错字相位感知高频带宽扩展 (AP-BWE ONNX, 8k->48k 或 12k->48k)：
    - 100% 原样保留低中频核心吐字波形与相位（8k 模式保留 0~4kHz，12k 模式保留 0~6kHz）；
    - 用 GAN 双流 CNN 并行重建老旧剧场话筒物理缺失的高频幅度与相位，恢复录音棚空气感与唇齿清晰度；
    - 21s 固定窗分块滑窗拼接 + 2s 重叠，长视频显存与内存占用恒定极低。
    """
    import numpy as np
    import torch
    import torchaudio
    from tqdm import tqdm

    if sr != 48000:
        raise ValueError(f"AP-BWE 仅支持 48kHz 音频，当前 sr={sr}")

    if mode == "12k":
        onnx_name, nb_sr = "ap_bwe_12k_48k.onnx", 12000
    else:
        onnx_name, nb_sr = "ap_bwe_8k_48k.onnx", 8000

    onnx_path = ensure_checkpoint("mhavo/ap-bwe-onnx", CHECKPOINTS_DIR / "ap_bwe", [onnx_name])
    sess, use_cuda = create_onnx_session(onnx_path, label="AP-BWE")
    print(f"    AP-BWE ({onnx_name}) 推理设备: {'CUDA (GPU)' if use_cuda else 'CPU'}", flush=True)

    y_48k = y_48k.astype(np.float32, copy=False)
    total = len(y_48k)
    if total < sr // 2:
        del sess
        return y_48k

    peak_999 = float(np.percentile(np.abs(y_48k), 99.9)) + 1e-8
    rms_all = float(np.sqrt(np.mean(y_48k.astype(np.float64) ** 2)) + 1e-8)
    scale = min(0.85 / peak_999, 0.10 / rms_all)
    y_scaled = np.clip(y_48k * scale, -0.95, 0.95).astype(np.float32)

    n_fft, hop, win_len = 1024, 80, 320
    chunk_samples = 21 * sr  # 1,008,000 -> 12601 frames (center=True)
    ovlp = 2 * sr
    step = chunk_samples - ovlp
    pad_resamp = int(0.25 * sr)

    window = torch.hann_window(win_len)
    cutoff_hz = nb_sr / 2.0
    freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=np.float32)
    blend_hi = np.clip((freqs - (cutoff_hz - 200.0)) / 400.0, 0.0, 1.0).astype(np.float32)[:, None]

    out_acc = np.zeros(total, dtype=np.float64)
    w_acc = np.zeros(total, dtype=np.float64)

    positions = []
    p = 0
    while p < total:
        positions.append(p)
        if p + chunk_samples >= total:
            break
        p += step

    for pos in tqdm(positions, desc=f"AP-BWE ({mode}->48k)", unit="seg"):
        end = min(pos + chunk_samples, total)
        valid_len = end - pos
        seg_orig = y_scaled[pos:end]

        r0 = max(0, pos - pad_resamp)
        r1 = min(total, end + pad_resamp)
        left_cut = pos - r0
        seg_ctx = torch.from_numpy(y_scaled[r0:r1]).unsqueeze(0)
        seg_nb_ctx = torchaudio.functional.resample(
            torchaudio.functional.resample(seg_ctx, sr, nb_sr), nb_sr, sr
        )[0].numpy().astype(np.float32)
        seg_nb = seg_nb_ctx[left_cut:left_cut + valid_len]
        if len(seg_nb) < valid_len:
            seg_nb = np.pad(seg_nb, (0, valid_len - len(seg_nb)))

        if valid_len < chunk_samples:
            seg_nb_pad = np.pad(seg_nb, (0, chunk_samples - valid_len))
            seg_orig_pad = np.pad(seg_orig, (0, chunk_samples - valid_len))
        else:
            seg_nb_pad = seg_nb
            seg_orig_pad = seg_orig

        Z_nb = torch.stft(
            torch.from_numpy(seg_nb_pad), n_fft=n_fft, hop_length=hop, win_length=win_len,
            window=window, center=True, return_complex=True
        )
        mag_nb = torch.log(torch.abs(Z_nb) + 1e-4).unsqueeze(0).numpy().astype(np.float32)
        pha_nb = torch.angle(Z_nb).unsqueeze(0).numpy().astype(np.float32)

        mag_wb, pha_wb = sess.run(None, {"mag_nb": mag_nb, "pha_nb": pha_nb})
        Z_wb = np.maximum(np.exp(mag_wb[0]) - 1e-4, 0.0) * np.exp(1j * pha_wb[0])

        Z_orig = torch.stft(
            torch.from_numpy(seg_orig_pad), n_fft=n_fft, hop_length=hop, win_length=win_len,
            window=window, center=True, return_complex=True
        ).numpy()
        Z_merged = (1.0 - blend_hi) * Z_orig + blend_hi * Z_wb

        seg_out = torch.istft(
            torch.from_numpy(Z_merged.astype(np.complex64)),
            n_fft=n_fft, hop_length=hop, win_length=win_len,
            window=window, center=True, length=chunk_samples
        ).numpy()[:valid_len]

        win = np.ones(valid_len, dtype=np.float64)
        fade = min(ovlp, valid_len // 2)
        if pos > 0 and fade > 0:
            win[:fade] = np.linspace(0.0, 1.0, fade)
        if end < total and fade > 0:
            win[-fade:] = np.linspace(1.0, 0.0, fade)

        out_acc[pos:end] += seg_out * win
        w_acc[pos:end] += win

    del sess
    clear_cuda_cache()

    return ((out_acc / np.maximum(w_acc, 1e-8)) / scale).astype(np.float32)


def _compute_speech_ltas_48k(y, sr: int = 48000, n_fft: int = 4096, hop_length: int = 1024):
    """计算有效人声段的长期平均频谱 (LTAS, dB)，以 300~3000Hz 核心人声带均值归零。"""
    import librosa
    import numpy as np

    y = y.astype(np.float32, copy=False)
    if len(y) > 8 * 60 * sr:
        starts = np.linspace(sr * 30, max(sr * 31, len(y) - sr * 60), 10, dtype=int)
        y_use = np.concatenate([y[s:s + 30 * sr] for s in starts])
    else:
        y_use = y

    S = np.abs(librosa.stft(y_use, n_fft=n_fft, hop_length=hop_length))
    frame_db = 10.0 * np.log10(np.mean(S ** 2, axis=0) + 1e-12)
    p60 = float(np.percentile(frame_db, 60))
    active = frame_db >= max(p60 - 8.0, -55.0)
    if int(np.sum(active)) < 10:
        active = np.ones_like(frame_db, dtype=bool)
    ltas_db = 10.0 * np.log10(np.mean(S[:, active] ** 2, axis=1) + 1e-12)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    core = (freqs >= 300.0) & (freqs <= 3000.0)
    ltas_db = ltas_db - float(np.mean(ltas_db[core]))
    return freqs.astype(np.float32), ltas_db.astype(np.float32)


def _load_or_cache_studio_ltas(ref_path: Path, sr: int = 48000, n_fft: int = 4096):
    """提取并缓存参考录音棚音频的 LTAS 频谱分布（换主讲人仅需约 2 秒自动重算）。"""
    import numpy as np

    cache_dir = CHECKPOINTS_DIR / "match_eq"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stat = ref_path.stat()
    sig = f"{ref_path.resolve()}|{stat.st_size}|{int(stat.st_mtime)}|{sr}|{n_fft}"
    key = hashlib.md5(sig.encode("utf-8")).hexdigest()[:12]
    cache_file = cache_dir / f"{ref_path.stem}_{key}_ltas.npz"

    if cache_file.exists():
        data = np.load(cache_file)
        return data["freqs"].astype(np.float32), data["ltas_db"].astype(np.float32)

    cmd = ["ffmpeg", "-y", "-i", str(ref_path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    y_ref = np.frombuffer(
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout,
        dtype=np.float32,
    ).copy()
    freqs, ltas_db = _compute_speech_ltas_48k(y_ref, sr=sr, n_fft=n_fft)
    np.savez(cache_file, freqs=freqs, ltas_db=ltas_db)
    return freqs, ltas_db


def analyze_bandwidth_48k(y, sr: int = 48000) -> dict:
    """
    分析 48kHz 有效人声高频滚降，自动判断是否需要 AP-BWE 带宽扩展：
    - 4~6kHz 相对核心语带(0.3~3kHz)低于 -24 dB -> 典型老旧剧场窄带录音，推荐 '8k' (重建 >4kHz)
    - 4~6kHz 尚可但 6~9kHz 低于 -28 dB -> 中宽带录音，推荐 '12k' (重建 >6kHz)
    - 6~9kHz 能量充足 (>= -28 dB) -> 高频本身完整（如高清棚录），推荐 'none' 跳过合成重建
    """
    import numpy as np

    freqs, rel = _compute_speech_ltas_48k(y, sr=sr, n_fft=4096, hop_length=1024)
    b4_6 = float(np.mean(rel[(freqs >= 4000.0) & (freqs <= 6000.0)]))
    b6_9 = float(np.mean(rel[(freqs >= 6000.0) & (freqs <= 9000.0)]))
    b9_13 = float(np.mean(rel[(freqs >= 9000.0) & (freqs <= 13000.0)]))

    if b4_6 < -24.0:
        rec = "8k"
    elif b6_9 < -28.0:
        rec = "12k"
    else:
        rec = "none"

    return {
        "band_4_6k_db": round(b4_6, 2),
        "band_6_9k_db": round(b6_9, 2),
        "band_9_13k_db": round(b9_13, 2),
        "recommended_bwe": rec,
    }


def apply_studio_match_eq_chunked(
    y,
    sr: int,
    ref_path: Path,
    strength: float = 0.75,
    max_boost_db: float = 6.5,
    max_cut_db: float = -5.5,
    enable_de_ess: bool = True,
    de_ess_threshold_percentile: float = 75.0,
    de_ess_compress_ratio: float = 0.6,
    chunk_sec: float = 120.0,
    overlap_sec: float = 1.0,
    return_info: bool = False,
):
    """
    录音棚宽缓频谱包络对齐 (Studio Match-EQ) + 动态齿音控制：
    - 保留原始人声相位与时序，不改字、不生成伪词；
    - 按 1/3 倍频程对数频带做 5 点宽缓平滑并限制最大增益/衰减 (-5.5 ~ +6.5 dB)，避免把房间共振或嘶声拉过头。
    """
    import numpy as np

    n_fft = 4096
    hop_length = 1024
    freqs, ref_ltas = _load_or_cache_studio_ltas(ref_path, sr=sr, n_fft=n_fft)
    _, src_ltas = _compute_speech_ltas_48k(y, sr=sr, n_fft=n_fft, hop_length=hop_length)

    anchors = np.geomspace(75.0, 13000.0, 36)
    diff_raw = ref_ltas - src_ltas
    anchor_diff = np.zeros_like(anchors)
    for i, fc in enumerate(anchors):
        m = (freqs >= fc / (2 ** (1 / 6))) & (freqs <= fc * (2 ** (1 / 6)))
        if np.any(m):
            anchor_diff[i] = float(np.median(diff_raw[m]))

    # 5 点宽缓平滑，避免窄带峰谷与过度拟合单个参考片段的房间共振
    anchor_smooth = np.convolve(
        np.pad(anchor_diff, 2, mode="edge"),
        [0.10, 0.20, 0.40, 0.20, 0.10],
        mode="valid",
    )
    hf_taper = np.clip(1.0 - (anchors - 9000.0) / 4500.0, 0.15, 1.0)
    anchor_smooth = np.where(anchor_smooth > 0, anchor_smooth * hf_taper, anchor_smooth)
    anchor_smooth = np.clip(anchor_smooth * strength, max_cut_db, max_boost_db)

    gain_db = np.interp(np.log2(np.maximum(freqs, 20.0)), np.log2(anchors), anchor_smooth)
    gain_db[freqs < 70.0] = -8.0
    gain_db[freqs > 14000.0] = np.minimum(gain_db[freqs > 14000.0], -3.0)
    gain_lin = (10.0 ** (gain_db / 20.0))[:, None].astype(np.float32)

    def _g_at(hz: float) -> float:
        return round(float(gain_db[int(np.argmin(np.abs(freqs - hz)))]), 2)

    eq_summary = {
        "ref_name": ref_path.name,
        "strength": strength,
        "gains_db": {
            "120Hz": _g_at(120),
            "300Hz": _g_at(300),
            "1kHz": _g_at(1000),
            "3.5kHz": _g_at(3500),
            "7kHz": _g_at(7000),
        },
    }
    g = eq_summary["gains_db"]
    print(
        f"    Studio Match-EQ 已对齐 ({ref_path.name}, 强度 {strength:.2f}): "
        f"120Hz={g['120Hz']:+.1f}dB, 300Hz={g['300Hz']:+.1f}dB, "
        f"1kHz={g['1kHz']:+.1f}dB, 3.5kHz={g['3.5kHz']:+.1f}dB, 7kHz={g['7kHz']:+.1f}dB",
        flush=True,
    )

    y_out = _apply_stft_eq_deess_chunked(
        y=y,
        sr=sr,
        gain_lin=gain_lin,
        freqs=freqs,
        n_fft=n_fft,
        hop_length=hop_length,
        enable_de_ess=enable_de_ess,
        de_ess_threshold_percentile=de_ess_threshold_percentile,
        de_ess_compress_ratio=de_ess_compress_ratio,
        chunk_sec=chunk_sec,
        overlap_sec=overlap_sec,
    )
    if return_info:
        return y_out, eq_summary
    return y_out
