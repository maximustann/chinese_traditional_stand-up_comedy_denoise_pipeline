"""中文 CAM++ 声纹识别模块：Kaldi Fbank、同域自动聚类注册、笑声剪除与观众感知滞回路由。"""
from .config import CHECKPOINTS_DIR
from .io_utils import clear_cuda_cache, create_onnx_session, ensure_checkpoint


def compute_fbank_16k(wav_16k, device=None, chunk_frames: int = 30000):
    """计算 16kHz 单声道音频的 80 维 Kaldi Fbank（精确按 10ms 帧移分段，支持 GPU 加速）。"""
    import numpy as np
    import torch
    import torchaudio

    sr = 16000
    win_len = 400   # 25ms
    hop_len = 160   # 10ms
    total = len(wav_16k)
    if total < win_len:
        wav_16k = np.pad(wav_16k, (0, win_len - total))
        total = len(wav_16k)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    total_frames = 1 + (total - win_len) // hop_len
    parts = []
    f_pos = 0
    with torch.no_grad():
        while f_pos < total_frames:
            n_f = min(chunk_frames, total_frames - f_pos)
            s0 = f_pos * hop_len
            s1 = s0 + (n_f - 1) * hop_len + win_len
            seg = torch.from_numpy(wav_16k[s0:s1].astype(np.float32)).unsqueeze(0).to(device) * 32768.0
            fb = torchaudio.compliance.kaldi.fbank(
                seg, num_mel_bins=80, sample_frequency=sr, dither=0.0
            )
            parts.append(fb.cpu().numpy().astype(np.float32))
            f_pos += n_f

    return np.concatenate(parts, axis=0)


def _open_campp_session():
    onnx_path = ensure_checkpoint(
        "welcomyou/campplus-3dspeaker-200k-onnx",
        CHECKPOINTS_DIR / "campplus",
        ["campplus_cn_en_common_200k.onnx"],
    )
    return create_onnx_session(onnx_path, label="CAM++")


def auto_enroll_campp_embedding(
    wav_16k,
    full_fb,
    sess,
    in_name: str,
    crowd_48k=None,
    batch_size: int = 256,
):
    """
    全自动在当前录音内部聚类提取主讲人独白声纹模板（同域对齐，免疫片头静音与笑声段）：
    - 均匀采样最多 240 个 2.5s 有效人声窗口（若提供 crowd_48k，同时过滤高观众噪音窗口）；
    - 计算窗口两两余弦相似度矩阵，按高共识度挑选最纯净的主讲人独白簇求均值。
    """
    import numpy as np

    sr16 = 16000
    win_n = int(round(2.5 * sr16))
    win_frames = 1 + (win_n - 400) // 160
    if len(full_fb) < win_frames:
        fb = full_fb - full_fb.mean(axis=0, keepdims=True)
        emb = sess.run(None, {in_name: fb[np.newaxis, :, :]})[0][0]
        return emb / (np.linalg.norm(emb) + 1e-8)

    total_sec = len(wav_16k) / sr16
    stride_sec = max(0.5, total_sec / 240.0)
    hop_frames = max(1, int(round(stride_sec * 100)))

    cand_starts = list(range(0, len(full_fb) - win_frames + 1, hop_frames))
    cand_rms = np.zeros(len(cand_starts), dtype=np.float32)
    cand_crowd = np.zeros(len(cand_starts), dtype=np.float32)
    sr48 = 48000

    for i, fs in enumerate(cand_starts):
        s0 = fs * 160
        seg = wav_16k[s0:s0 + win_n]
        cand_rms[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-12)
        if crowd_48k is not None:
            c0 = min(len(crowd_48k), int(round((s0 / sr16) * sr48)))
            c1 = min(len(crowd_48k), int(round(((s0 + win_n) / sr16) * sr48)))
            if c1 > c0:
                cand_crowd[i] = float(np.sqrt(np.mean(crowd_48k[c0:c1].astype(np.float64) ** 2)) + 1e-12)

    active_rms = cand_rms[cand_rms > 5e-4]
    if len(active_rms) == 0:
        return None
    rms_floor = max(float(np.percentile(active_rms, 40)) * 0.45, 1e-3)

    valid_idxs = [i for i, r in enumerate(cand_rms) if r >= rms_floor]
    if crowd_48k is not None and len(valid_idxs) >= 12:
        crowd_cap = float(np.percentile(cand_crowd[valid_idxs], 70))
        low_crowd = [i for i in valid_idxs if cand_crowd[i] <= crowd_cap]
        if len(low_crowd) >= 6:
            valid_idxs = low_crowd

    if not valid_idxs:
        valid_idxs = [int(np.argmax(cand_rms))]

    embs_list = []
    for b in range(0, len(valid_idxs), batch_size):
        b_idxs = valid_idxs[b:b + batch_size]
        arr = np.stack([full_fb[cand_starts[i]:cand_starts[i] + win_frames] for i in b_idxs], axis=0)
        arr = arr - arr.mean(axis=1, keepdims=True)
        e = sess.run(None, {in_name: arr})[0]
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        embs_list.append(e)
    embs = np.concatenate(embs_list, axis=0)

    k = len(embs)
    if k <= 3:
        enroll = np.mean(embs, axis=0)
    else:
        sim_mat = embs @ embs.T
        top_m = max(2, int(round(k * 0.40)))
        consensus = np.sort(sim_mat, axis=1)[:, -top_m:].mean(axis=1)
        n_pick = min(30, max(3, int(round(k * 0.25))))
        best_idxs = np.argsort(consensus)[-n_pick:]
        enroll = np.mean(embs[best_idxs], axis=0)

    enroll = enroll / (np.linalg.norm(enroll) + 1e-8)
    return enroll.astype(np.float32)


def _cleanup_binary_mask(mask, min_on_frames: int, min_off_frames: int, protect_off_mask=None):
    """清除极短抖动毛刺，防止主讲人独白中出现半秒级来回横跳。"""
    import numpy as np

    out = mask.astype(bool).copy()
    if len(out) == 0:
        return out

    if min_off_frames > 1:
        padded = np.concatenate(([True], out, [True]))
        diff = np.diff(padded.astype(np.int8))
        for a, b in zip(np.where(diff == -1)[0], np.where(diff == 1)[0]):
            if (b - a) < min_off_frames:
                if protect_off_mask is None or not bool(np.any(protect_off_mask[a:b])):
                    out[a:b] = True

    if min_on_frames > 1:
        padded = np.concatenate(([False], out, [False]))
        diff = np.diff(padded.astype(np.int8))
        for a, b in zip(np.where(diff == 1)[0], np.where(diff == -1)[0]):
            if (b - a) < min_on_frames:
                out[a:b] = False

    return out


def compute_campp_routing_weights(
    y_48k,
    crowd_48k=None,
    sim_low: float = 0.35,
    sim_high: float = 0.46,
    win_sec: float = 0.8,
    hop_sec: float = 0.05,
    fade_ms: float = 60.0,
    batch_size: int | None = None,
):
    """
    观众轨感知 + 中文 CAM++ 滞回二值路由状态机（彻底消灭半混合双声重影与独白飙戏误切）：
    - 纯独白段（观众轨安静）极宽容，主讲人压低/喊话/模仿人物 100% 锁死重建轨；
    - 观众笑声/掌声段严格切回原声，仅在 0<->1 边界做 60ms 平滑淡变。
    """
    import librosa
    import numpy as np
    import torch
    from tqdm import tqdm

    sess, use_cuda = _open_campp_session()
    in_name = sess.get_inputs()[0].name
    if batch_size is None:
        batch_size = 256 if use_cuda else 64
    print(f"    CAM++ 路由推理设备: {'CUDA (GPU)' if use_cuda else 'CPU'} (batch_size={batch_size})", flush=True)

    sr16 = 16000
    wav_16k = librosa.resample(y_48k.astype(np.float32, copy=False), orig_sr=48000, target_sr=sr16)
    fb_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_fb = compute_fbank_16k(wav_16k, device=fb_device)

    win_n = int(round(win_sec * sr16))
    hop_n = int(round(hop_sec * sr16))
    win_frames = 1 + (win_n - 400) // 160
    hop_frames = max(1, hop_n // 160)

    if len(full_fb) < win_frames:
        del sess, full_fb
        return np.zeros(len(y_48k), dtype=np.float32)

    enroll_emb = auto_enroll_campp_embedding(
        wav_16k, full_fb, sess, in_name, crowd_48k=crowd_48k, batch_size=batch_size
    )
    if enroll_emb is None:
        del sess, full_fb
        return np.zeros(len(y_48k), dtype=np.float32)

    frame_starts = list(range(0, len(full_fb) - win_frames + 1, hop_frames))
    n_f = len(frame_starts)
    centers = np.array([(fs * 160 + win_n / 2.0) / sr16 for fs in frame_starts], dtype=np.float64)
    sims = np.full(n_f, np.nan, dtype=np.float32)

    sq = np.empty(len(wav_16k) + 1, dtype=np.float64)
    sq[0] = 0.0
    np.cumsum(wav_16k.astype(np.float64) ** 2, out=sq[1:])
    starts_s = np.array([fs * 160 for fs in frame_starts], dtype=np.int64)
    ends_s = np.minimum(starts_s + win_n, len(wav_16k))
    win_rms = np.sqrt(np.maximum((sq[ends_s] - sq[starts_s]) / np.maximum(ends_s - starts_s, 1), 0.0))

    active_vals = win_rms[win_rms > 5e-4]
    speech_p50 = float(np.percentile(active_vals, 50)) if len(active_vals) > 0 else 0.02
    silence_floor = max(speech_p50 * 0.03, 5e-4)
    is_silent = win_rms < silence_floor
    active_indices = np.where(~is_silent)[0].tolist()

    for b_start in tqdm(range(0, len(active_indices), batch_size), desc="CAM++ 声纹路由扫描", unit="batch"):
        batch_idxs = active_indices[b_start:b_start + batch_size]
        batch_arr = np.stack(
            [full_fb[frame_starts[idx]:frame_starts[idx] + win_frames] for idx in batch_idxs],
            axis=0,
        )
        batch_arr = batch_arr - batch_arr.mean(axis=1, keepdims=True)
        embs = sess.run(None, {in_name: batch_arr})[0]
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        bsims = embs @ enroll_emb
        for idx, val in zip(batch_idxs, bsims):
            sims[idx] = float(val)

    del sess, full_fb, wav_16k
    clear_cuda_cache()

    if not active_indices:
        return np.zeros(len(y_48k), dtype=np.float32)

    valid_mask = ~np.isnan(sims)
    sims_filled = np.interp(
        np.arange(n_f, dtype=np.float64),
        np.where(valid_mask)[0].astype(np.float64),
        sims[valid_mask].astype(np.float64),
    ).astype(np.float32)
    sims_smooth = np.convolve(sims_filled, np.ones(3) / 3.0, mode="same")

    has_crowd = (crowd_48k is not None) and (len(crowd_48k) >= len(y_48k))
    is_crowd_active = np.zeros(n_f, dtype=bool)
    if has_crowd:
        sr48 = 48000
        sq_c = np.empty(len(y_48k) + 1, dtype=np.float64)
        sq_c[0] = 0.0
        np.cumsum(crowd_48k[:len(y_48k)].astype(np.float64) ** 2, out=sq_c[1:])
        half_c = int(round(0.20 * sr48))
        c_idx = np.clip(np.round(centers * sr48).astype(np.int64), 0, len(y_48k))
        c0 = np.maximum(0, c_idx - half_c)
        c1 = np.minimum(len(y_48k), c_idx + half_c)
        crowd_rms = np.sqrt(np.maximum((sq_c[c1] - sq_c[c0]) / np.maximum(c1 - c0, 1), 0.0))
        crowd_db = 20.0 * np.log10(crowd_rms + 1e-12)
        cr_p50 = float(np.percentile(crowd_db, 50))
        cr_p95 = float(np.percentile(crowd_db, 95))
        crowd_thresh = max(cr_p50 + 22.0, cr_p95 - 14.0, -36.0)
        is_crowd_active = np.convolve((crowd_db >= crowd_thresh).astype(np.int32), np.ones(9, dtype=np.int32), mode="same") > 0
        print(
            f"    观众轨协同路由已开启: 观众中位={cr_p50:.1f} dB / P95={cr_p95:.1f} dB -> "
            f"笑声触发={crowd_thresh:.1f} dB (活跃占比 {float(np.mean(is_crowd_active))*100:.1f}%)",
            flush=True,
        )

    state = np.zeros(n_f, dtype=bool)
    if has_crowd:
        solo_exit, solo_enter = min(0.22, sim_low * 0.65), min(0.32, sim_low)
        crowd_exit, crowd_enter = sim_high, min(0.62, sim_high + 0.08)
    else:
        solo_exit, solo_enter = min(0.28, sim_low), sim_high
        crowd_exit, crowd_enter = sim_high, sim_high + 0.06

    cur = bool(sims_smooth[0] >= solo_enter and not is_crowd_active[0])
    for i in range(n_f):
        s_val = float(sims_smooth[i])
        if is_crowd_active[i]:
            cur = (s_val >= crowd_exit) if cur else (s_val >= crowd_enter)
        else:
            cur = (s_val >= solo_exit) if cur else (s_val >= solo_enter)
        state[i] = cur

    long_sil_frames = max(1, int(round(1.5 / hop_sec)))
    padded_sil = np.concatenate(([False], is_silent, [False]))
    diff_sil = np.diff(padded_sil.astype(np.int8))
    long_sil_mask = np.zeros(n_f, dtype=bool)
    for a, b in zip(np.where(diff_sil == 1)[0], np.where(diff_sil == -1)[0]):
        if (b - a) >= long_sil_frames:
            a_in = min(b, a + 3)
            b_in = max(a_in, b - 3)
            long_sil_mask[a_in:b_in] = True
            state[a_in:b_in] = False

    state = _cleanup_binary_mask(
        state,
        min_on_frames=max(1, int(round(0.45 / hop_sec))),
        min_off_frames=max(1, int(round(0.60 / hop_sec))),
        protect_off_mask=(is_crowd_active | long_sil_mask),
    )

    t_samples = np.arange(len(y_48k), dtype=np.float64) / 48000.0
    nearest_idx = np.clip(np.searchsorted(centers, t_samples, side="left"), 0, n_f - 1)
    w_bin = state[nearest_idx].astype(np.float32)

    fade_n = max(1, int(round(48000.0 * fade_ms / 1000.0)))
    if fade_n > 1 and len(w_bin) > fade_n:
        pad_l = fade_n // 2
        pad_r = fade_n - 1 - pad_l
        w_pad = np.pad(w_bin, (pad_l, pad_r), mode="edge")
        csum = np.empty(len(w_pad) + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(w_pad, out=csum[1:])
        w_lin = ((csum[fade_n:] - csum[:-fade_n]) / fade_n).astype(np.float32)
        w_48k = (0.5 - 0.5 * np.cos(np.pi * np.clip(w_lin, 0.0, 1.0))).astype(np.float32)
    else:
        w_48k = w_bin

    n_switches = int(np.sum(np.abs(np.diff(state.astype(np.int8)))))
    print(f"    路由状态机: 切换次数={n_switches} 次 | VC 覆盖率={float(np.mean(state))*100:.1f}%", flush=True)
    return w_48k


def detect_and_cut_laughter(
    wav_48k,
    crowd_48k,
    enroll_48k,
    sim_thresh: float = 0.305,
    min_cut_sec: float = 1.5,
    pad_sec: float = 0.25,
    pause_sec: float = 0.30,
    fade_ms: float = 40.0,
    win_sec: float = 0.8,
    hop_sec: float = 0.1,
    batch_size: int | None = None,
):
    """[可选] 使用中文 CAM++ 声纹模型 + 能量检测，平滑剪除持续非主讲人笑声/掌声段。"""
    import librosa
    import numpy as np
    import torch
    from tqdm import tqdm

    sess, use_cuda = _open_campp_session()
    in_name = sess.get_inputs()[0].name
    if batch_size is None:
        batch_size = 256 if use_cuda else 64
    print(f"    CAM++ 推理设备: {'CUDA (GPU)' if use_cuda else 'CPU'} (batch_size={batch_size})", flush=True)

    wav_16k = librosa.resample(wav_48k.astype(np.float32), orig_sr=48000, target_sr=16000)
    enr_16k = librosa.resample(enroll_48k.astype(np.float32), orig_sr=48000, target_sr=16000)
    fb_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    enr_embs = []
    sr16 = 16000
    chunk_5s = 5 * sr16
    if len(enr_16k) < chunk_5s:
        fb = compute_fbank_16k(enr_16k, device=fb_device)
        fb = fb - fb.mean(axis=0, keepdims=True)
        emb = sess.run(None, {in_name: fb[np.newaxis, :, :]})[0][0]
        enr_embs.append(emb / (np.linalg.norm(emb) + 1e-8))
    else:
        for s in range(0, len(enr_16k) - chunk_5s + 1, chunk_5s):
            seg = enr_16k[s:s + chunk_5s]
            if float(np.sqrt(np.mean(seg ** 2))) > 1e-3:
                fb = compute_fbank_16k(seg, device=fb_device)
                fb = fb - fb.mean(axis=0, keepdims=True)
                emb = sess.run(None, {in_name: fb[np.newaxis, :, :]})[0][0]
                enr_embs.append(emb / (np.linalg.norm(emb) + 1e-8))
    if not enr_embs:
        print("⚠️ 参考片段能量过低，跳过笑声剪除。", flush=True)
        del sess
        return wav_48k, []

    enroll_emb = np.mean(enr_embs, axis=0)
    enroll_emb = enroll_emb / (np.linalg.norm(enroll_emb) + 1e-8)

    win_n = int(round(win_sec * sr16))
    hop_n = int(round(hop_sec * sr16))
    win_frames = 1 + (win_n - 400) // 160
    hop_frames = max(1, hop_n // 160)

    full_fb = compute_fbank_16k(wav_16k, device=fb_device)
    if len(full_fb) < win_frames:
        del sess, full_fb
        return wav_48k, []

    frame_starts = list(range(0, len(full_fb) - win_frames + 1, hop_frames))
    centers = np.array([(fs * 160 + win_n / 2.0) / sr16 for fs in frame_starts], dtype=np.float64)
    sims = np.zeros(len(frame_starts), dtype=np.float32)
    clean_rms = np.zeros(len(frame_starts), dtype=np.float32)

    active_indices = []
    for idx, fs in enumerate(frame_starts):
        pos = fs * 160
        seg = wav_16k[pos:pos + win_n]
        r = float(np.sqrt(np.mean(seg ** 2)) + 1e-12)
        clean_rms[idx] = r
        if r >= 1e-4:
            active_indices.append(idx)

    for b_start in tqdm(range(0, len(active_indices), batch_size), desc="CAM++ 声纹扫描", unit="batch"):
        batch_idxs = active_indices[b_start:b_start + batch_size]
        batch_arr = np.stack(
            [full_fb[frame_starts[idx]:frame_starts[idx] + win_frames] for idx in batch_idxs],
            axis=0,
        )
        batch_arr = batch_arr - batch_arr.mean(axis=1, keepdims=True)
        embs = sess.run(None, {in_name: batch_arr})[0]
        embs = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-8)
        batch_sims = embs @ enroll_emb
        for idx, val in zip(batch_idxs, batch_sims):
            sims[idx] = float(val)

    del sess, full_fb
    clear_cuda_cache()

    sr48 = 48000
    crowd_rms = np.zeros(len(frame_starts), dtype=np.float32)
    if crowd_48k is not None:
        for idx, c in enumerate(centers):
            i0 = max(0, int((c - 0.4) * sr48))
            i1 = min(len(crowd_48k), int((c + 0.4) * sr48))
            if i1 > i0:
                crowd_rms[idx] = float(np.sqrt(np.mean(crowd_48k[i0:i1].astype(np.float64) ** 2)) + 1e-12)

    speech_ref_rms = (
        float(np.percentile(clean_rms[sims >= sim_thresh], 50))
        if np.any(sims >= sim_thresh)
        else float(np.percentile(clean_rms, 75))
    )
    clean_active_floor = max(speech_ref_rms * 0.10, 1e-3)
    crowd_active_floor = max(float(np.percentile(crowd_rms, 30)) * 1.5, 0.005) if crowd_48k is not None else 1e9

    smooth_k = max(1, int(round(0.5 / hop_sec)))
    sims_s = np.convolve(sims, np.ones(smooth_k) / smooth_k, mode="same")
    is_non_target = sims_s < sim_thresh

    raw_runs = []
    n = len(is_non_target)
    i = 0
    while i < n:
        if is_non_target[i]:
            j = i
            while j < n and is_non_target[j]:
                j += 1
            raw_runs.append([i, j])
            i = j
        else:
            i += 1

    def _has_interference(a: int, b: int) -> bool:
        if b <= a:
            return True
        c_hit = (crowd_48k is not None) and (float(np.mean(crowd_rms[a:b])) > crowd_active_floor)
        s_hit = float(np.mean(clean_rms[a:b])) > clean_active_floor
        return c_hit or s_hit

    merged = []
    for run in raw_runs:
        if merged:
            gap_sec = float(centers[run[0]] - centers[merged[-1][1] - 1])
            if gap_sec < 1.2 and _has_interference(merged[-1][1], run[0]):
                merged[-1][1] = run[1]
                continue
        merged.append(run)

    cuts = []
    for a, b in merged:
        t0, t1 = float(centers[a]), float(centers[b - 1])
        if (t1 - t0) >= min_cut_sec and _has_interference(a, b):
            c0, c1 = t0 + pad_sec, t1 - pad_sec
            if (c1 - c0) >= 0.8:
                cuts.append((c0, c1))

    if not cuts:
        return wav_48k, []

    fade_n = int(sr48 * fade_ms / 1000.0)
    pause = np.zeros(int(sr48 * pause_sec), dtype=np.float32)

    pieces = []
    prev = 0
    total = len(wav_48k)
    for t0, t1 in cuts:
        s0 = max(prev, int(t0 * sr48))
        s1 = min(total, int(t1 * sr48))
        seg = wav_48k[prev:s0].copy()
        if len(seg) > fade_n:
            seg[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        pieces.append(seg)
        pieces.append(pause)
        prev = s1

    tail = wav_48k[prev:].copy()
    if len(tail) > fade_n and prev > 0:
        tail[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    for idx in range(2, len(pieces), 2):
        if len(pieces[idx]) > fade_n:
            pieces[idx][:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    pieces.append(tail)

    return np.concatenate(pieces).astype(np.float32), cuts


def suppress_nearfield_audience(
    y_clean,
    y_crowd,
    sr: int = 48000,
    ratio_lo_db: float = -26.0,
    ratio_hi_db: float = -17.0,
    max_attenuation_db: float = -42.0,
    batch_size: int | None = None,
):
    """
    针对“台下观众席录音（近场观众笑声 + 远场舞台主讲人）”场景的近场漏网笑声抑制器：
    - 仅在 RoFormer Crowd 观众轨检测到全场哄笑/掌声活跃、且 120ms 瞬时观众/人声比
      (y_crowd / y_clean) 显著抬升的窗口触发；
    - 结合同场自动聚类注册的中文 CAM++ 声纹校验：确认为主讲人叠声则放行保护，
      确认为非主讲人近场漏网笑声/咳嗽则平滑压低至 max_attenuation_db；
    - 纯独白段及演播室高清录音自动 100% 跳过，零采样率损失、零错字、不伤人物变声表演。
    返回 (y_suppressed_48k, stats_dict)。
    """
    import librosa
    import numpy as np
    import torch

    if (
        y_crowd is None
        or len(y_crowd) < len(y_clean)
        or max_attenuation_db >= -1.0
    ):
        return y_clean, {"applied": False, "reason": "disabled_or_no_crowd", "suppressed_pct": 0.0, "regions": 0}

    hop_sec = 0.04  # 40ms 精细帧网格，保证主讲人字头字尾边界锐利
    n_frames = int(len(y_clean) / (sr * hop_sec))
    if n_frames < 10:
        return y_clean, {"applied": False, "reason": "too_short", "suppressed_pct": 0.0, "regions": 0}

    centers = (np.arange(n_frames, dtype=np.float64) + 0.5) * hop_sec

    # 1. 120ms 锐利短窗 RMS 包络（不做宽幅前后膨胀，避免伤及相邻词尾/词头）
    half_n = int(round(0.06 * sr))
    sq_cl = np.empty(len(y_clean) + 1, dtype=np.float64)
    sq_cl[0] = 0.0
    np.cumsum(y_clean.astype(np.float64) ** 2, out=sq_cl[1:])

    sq_cr = np.empty(len(y_clean) + 1, dtype=np.float64)
    sq_cr[0] = 0.0
    np.cumsum(y_crowd[:len(y_clean)].astype(np.float64) ** 2, out=sq_cr[1:])

    idx = np.clip(np.round(centers * sr).astype(np.int64), 0, len(y_clean))
    i0 = np.maximum(0, idx - half_n)
    i1 = np.minimum(len(y_clean), idx + half_n)
    cl_rms = np.sqrt(np.maximum((sq_cl[i1] - sq_cl[i0]) / np.maximum(i1 - i0, 1), 0.0))
    cr_rms = np.sqrt(np.maximum((sq_cr[i1] - sq_cr[i0]) / np.maximum(i1 - i0, 1), 0.0))

    cl_db = 20.0 * np.log10(cl_rms + 1e-12)
    cr_db = 20.0 * np.log10(cr_rms + 1e-12)
    ratio_db = cr_db - cl_db

    cr_p50 = float(np.percentile(cr_db, 50))
    cr_p95 = float(np.percentile(cr_db, 95))
    if (cr_p95 - cr_p50) < 12.0 or cr_p95 < -48.0:
        print(
            f"    未检测到显著现场观众爆发 (中位={cr_p50:.1f} dB / P95={cr_p95:.1f} dB)，自动跳过近场笑声抑制。",
            flush=True,
        )
        return y_clean, {
            "applied": False,
            "reason": "no_crowd_bursts",
            "crowd_p50_db": round(cr_p50, 2),
            "crowd_p95_db": round(cr_p95, 2),
            "suppressed_pct": 0.0,
            "regions": 0,
        }

    cr_abs_floor = max(cr_p50 + 10.0, -56.0)
    ratio_s = np.convolve(ratio_db, np.ones(3) / 3.0, mode="same")
    cr_s = np.convolve(cr_db, np.ones(3) / 3.0, mode="same")

    # 2. 同场独白自动注册主讲人中文 CAM++ 声纹
    sess, use_cuda = _open_campp_session()
    in_name = sess.get_inputs()[0].name
    if batch_size is None:
        batch_size = 256 if use_cuda else 64

    sr16 = 16000
    y16 = librosa.resample(y_clean.astype(np.float32, copy=False), orig_sr=sr, target_sr=sr16)
    fb_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_fb = compute_fbank_16k(y16, device=fb_dev)

    enroll = auto_enroll_campp_embedding(
        y16, full_fb, sess, in_name, crowd_48k=y_crowd[:len(y_clean)], batch_size=batch_size
    )
    if enroll is None:
        del sess, full_fb, y16
        clear_cuda_cache()
        return y_clean, {"applied": False, "reason": "enroll_failed", "suppressed_pct": 0.0, "regions": 0}

    # 3. 仅在观众候选帧 + 独白标定采样帧上运行 CAM++（只占全片 ~10% 算力）
    win_n = int(round(0.45 * sr16))
    win_f = 1 + (win_n - 400) // 160

    cand_mask = (ratio_s > (ratio_lo_db - 4.0)) & (cr_s > (cr_abs_floor - 4.0))
    active_cl = cl_db[cl_db > -60.0]
    cl_speech_floor = float(np.percentile(active_cl, 45)) if len(active_cl) else -40.0
    solo_mask = (ratio_s < -32.0) & (cl_db > cl_speech_floor)
    cl_speech_p50 = float(np.percentile(cl_db[solo_mask], 50)) if np.any(solo_mask) else -22.0
    solo_idxs = np.where(solo_mask)[0]
    if len(solo_idxs) > 160:
        solo_idxs = solo_idxs[np.linspace(0, len(solo_idxs) - 1, 160, dtype=int)]
    eval_idxs = np.unique(np.concatenate([np.where(cand_mask)[0], solo_idxs]))

    sims = np.full(n_frames, 1.0, dtype=np.float32)
    valid_eval, f_starts = [], []
    for k in eval_idxs:
        s0_16 = int(round(centers[k] * sr16)) - win_n // 2
        fs = int(round(s0_16 / 160.0))
        if 0 <= fs and fs + win_f <= len(full_fb):
            valid_eval.append(k)
            f_starts.append(fs)

    for b in range(0, len(valid_eval), batch_size):
        b_ks = valid_eval[b:b + batch_size]
        b_fs = f_starts[b:b + batch_size]
        arr = np.stack([full_fb[fs:fs + win_f] for fs in b_fs], axis=0)
        arr = arr - arr.mean(axis=1, keepdims=True)
        e = sess.run(None, {in_name: arr})[0]
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
        bs = e @ enroll
        for k, v in zip(b_ks, bs):
            sims[k] = float(v)

    del sess, full_fb, y16
    clear_cuda_cache()

    solo_sims = sims[solo_idxs] if len(solo_idxs) else np.array([0.48], dtype=np.float32)
    solo_p50 = float(np.percentile(solo_sims, 50))
    sim_hi = max(solo_p50 + 0.02, 0.48)
    sim_lo = max(sim_hi - 0.07, 0.40)

    # 4. 计算平滑抑制概率（仅在候选窗口内平滑声纹，防止非候选区 1.0 污染边界）
    p_crowd = np.clip((ratio_s - ratio_lo_db) / max(ratio_hi_db - ratio_lo_db, 1.0), 0.0, 1.0)
    p_abs = np.clip((cr_s - (cr_abs_floor - 3.0)) / 6.0, 0.0, 1.0)
    p_crowd = p_crowd * p_abs

    sims_s = sims.copy()
    cand_idx = np.where(cand_mask)[0]
    for k in cand_idx:
        nbrs = [sims[m] for m in (k - 1, k, k + 1) if 0 <= m < n_frames and cand_mask[m]]
        if nbrs:
            sims_s[k] = float(np.mean(nbrs))

    p_non_spk = np.clip((sim_hi - sims_s) / max(sim_hi - sim_lo, 0.02), 0.0, 1.0)
    p_sup = p_crowd * p_non_spk
    p_sup = p_sup * p_sup * (3.0 - 2.0 * p_sup)

    # 5. 安全形态学桥接：仅填补被连续强抑制段夹在中间的极短低能量喘气/轻笑毛刺（<= 0.48s）
    sup_strong = p_sup >= 0.5
    max_bridge_frames = max(1, int(round(0.48 / hop_sec)))
    padded_s = np.concatenate(([False], sup_strong, [False]))
    diff_s = np.diff(padded_s.astype(np.int8))
    on_starts = np.where(diff_s == 1)[0]
    on_ends = np.where(diff_s == -1)[0]
    for g_idx in range(len(on_starts) - 1):
        ga, gb = int(on_ends[g_idx]), int(on_starts[g_idx + 1])
        if 0 < (gb - ga) <= max_bridge_frames:
            # 仅当间隙内观众仍在活跃且并非主讲人响亮台词时才桥接
            if (
                float(np.mean(cr_s[ga:gb])) >= (cr_abs_floor - 4.0)
                and float(np.max(cl_db[ga:gb])) < (cl_speech_p50 - 4.0)
            ):
                p_sup[ga:gb] = np.maximum(p_sup[ga:gb], 0.95)

    att_db = max_attenuation_db * p_sup
    gain_f = (10.0 ** (att_db / 20.0)).astype(np.float32)

    sup_bin = p_sup > 0.35
    padded_b = np.concatenate(([False], sup_bin, [False]))
    diff_b = np.diff(padded_b.astype(np.int8))
    n_regions = 0
    for a, b in zip(np.where(diff_b == 1)[0], np.where(diff_b == -1)[0]):
        if (float(centers[b - 1]) - float(centers[a])) >= 0.12:
            n_regions += 1

    # 35ms 平滑插值到 48kHz（无咔哒声、字边界锐利）
    t_48 = np.arange(len(y_clean), dtype=np.float64) / sr
    gain_48 = np.interp(t_48, centers, gain_f).astype(np.float32)
    win_sm = int(round(0.035 * sr))
    if win_sm > 1 and len(gain_48) > win_sm:
        pad_l = win_sm // 2
        pad_r = win_sm - 1 - pad_l
        g_pad = np.pad(gain_48, (pad_l, pad_r), mode="edge")
        cs = np.empty(len(g_pad) + 1, dtype=np.float64)
        cs[0] = 0.0
        np.cumsum(g_pad, out=cs[1:])
        gain_48 = ((cs[win_sm:] - cs[:-win_sm]) / win_sm).astype(np.float32)

    sup_pct = float(np.mean(sup_bin)) * 100.0
    print(
        f"    近场观众笑声抑制完成: 标定独白声纹中位={solo_p50:.3f} (保护阈值 {sim_lo:.3f}~{sim_hi:.3f}) | "
        f"压制 {n_regions} 段漏网近场笑声 ({sup_pct:.1f}%, 最大衰减 {max_attenuation_db:.0f} dB)",
        flush=True,
    )
    return (y_clean * gain_48).astype(np.float32), {
        "applied": True,
        "crowd_p50_db": round(cr_p50, 2),
        "crowd_p95_db": round(cr_p95, 2),
        "solo_sim_p50": round(solo_p50, 3),
        "sim_thresholds": [round(sim_lo, 3), round(sim_hi, 3)],
        "max_attenuation_db": round(max_attenuation_db, 1),
        "regions": n_regions,
        "suppressed_pct": round(sup_pct, 2),
    }
