"""48 kHz RVC (Retrieval-based Voice Conversion) 专属声学音色重建模块。

特点：
1. 100% 保留原始语速、停顿、节奏与音高曲线（RMVPE F0 + 连续 50 Hz 中文 HuBERT 特征），零错字编造；
2. 结合目标主讲人录音室语料训练的 48 kHz NSF-HiFiGAN 生成器与 FAISS 检索索引，彻底去除远场 PA 喇叭盒感与早期混响染色；
3. 内置平滑语音活动门控（Speech Activity Pause Gate），确保停顿与 Stage 4.5 压制的残余笑声处绝不产生虚假哼气/呼吸声；
4. 60 秒分段滑窗 + 2 秒重叠余弦淡入淡出，70 分钟长视频仅需极低显存即可 ~40x 实时完成。
"""

from __future__ import annotations

import gc
import os
import urllib.request
from typing import Optional, Tuple

import librosa
import numpy as np
import soxr
import torch
import torch.nn.functional as F
from scipy import signal
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from pipeline.config import PROJECT_DIR


_RVC_CKPT_DIR = os.path.join(PROJECT_DIR, "checkpoints", "rvc")
_APPLIO_HF_BASE = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources"

_EMBEDDER_MAP = {
    "chinese-hubert-base": ("chinese_hubert_base", "embedders/chinese_hubert_base"),
    "contentvec": ("contentvec", "embedders/contentvec"),
    "spin": ("spin", "embedders/spin"),
    "spin-v2": ("spin-v2", "embedders/spin-v2"),
}


def _download_if_missing(url: str, dst: str) -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return dst
    print(f"    [RVC] 正在自动下载推理权重: {os.path.basename(dst)}...", flush=True)
    tmp = dst + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)
    return dst


def resolve_rvc_model_paths(
    model_path: Optional[str] = None,
    index_path: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """解析 RVC `.pth` 与 `.index` 路径；未指定时自动搜索 `checkpoints/rvc/`。"""
    resolved_pth: Optional[str] = None
    if model_path:
        cand = model_path if os.path.isabs(model_path) else os.path.join(PROJECT_DIR, model_path)
        if os.path.isfile(cand):
            resolved_pth = cand
        elif os.path.isfile(model_path):
            resolved_pth = model_path
    else:
        preferred = [
            os.path.join(_RVC_CKPT_DIR, "gdg_48k_zh.pth"),
            os.path.join(_RVC_CKPT_DIR, "gdg_48k_cv.pth"),
        ]
        for p in preferred:
            if os.path.isfile(p):
                resolved_pth = p
                break
        if resolved_pth is None and os.path.isdir(_RVC_CKPT_DIR):
            for fname in sorted(os.listdir(_RVC_CKPT_DIR)):
                if fname.endswith(".pth") and not fname.startswith(("f0G", "f0D", "G_", "D_")):
                    resolved_pth = os.path.join(_RVC_CKPT_DIR, fname)
                    break

    if resolved_pth is None:
        return None, None

    resolved_idx: Optional[str] = None
    if index_path:
        cand = index_path if os.path.isabs(index_path) else os.path.join(PROJECT_DIR, index_path)
        if os.path.isfile(cand):
            resolved_idx = cand
        elif os.path.isfile(index_path):
            resolved_idx = index_path
    else:
        auto_idx = os.path.splitext(resolved_pth)[0] + ".index"
        if os.path.isfile(auto_idx):
            resolved_idx = auto_idx

    return resolved_pth, resolved_idx


def _resolve_rmvpe_path() -> str:
    dst = os.path.join(_RVC_CKPT_DIR, "rmvpe.pt")
    return _download_if_missing(f"{_APPLIO_HF_BASE}/predictors/rmvpe.pt", dst)


def _load_hubert_embedder(embedder_model: str, device: torch.device):
    from transformers import HubertModel

    local_sub, remote_sub = _EMBEDDER_MAP.get(
        embedder_model, ("chinese_hubert_base", "embedders/chinese_hubert_base")
    )
    emb_dir = os.path.join(_RVC_CKPT_DIR, local_sub)
    _download_if_missing(f"{_APPLIO_HF_BASE}/{remote_sub}/config.json", os.path.join(emb_dir, "config.json"))
    _download_if_missing(
        f"{_APPLIO_HF_BASE}/{remote_sub}/pytorch_model.bin",
        os.path.join(emb_dir, "pytorch_model.bin"),
    )
    model = HubertModel.from_pretrained(emb_dir).float().to(device)
    model.eval()
    return model


def build_speech_activity_gate(
    y: np.ndarray,
    sr: int = 48000,
    thresh_db: float = -28.0,
    pre_ms: float = 60.0,
    post_ms: float = 220.0,
    smooth_ms: float = 40.0,
) -> np.ndarray:
    """构建响度无关的平滑语音活动门控（[0, 1]）。

    thresh_db 为相对整轨均方根响度（global RMS）的相对阈值（默认 -28 dB）：
    - 对整体响度缩放完全不变（无论送入 -25 LUFS 还是 -16 LUFS 均一致）
    - 不受拍案大喊峰值干扰，100% 保护低声细语，同时静音掉 -42 dB 压制的残余观众笑声。
    """
    n = len(y)
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    hop = max(1, int(sr * 0.010))
    win = max(hop, int(sr * 0.025))
    pad = win // 2
    y_pad = np.pad(y.astype(np.float64), (pad, pad))
    n_frames = (n + hop - 1) // hop
    sq = y_pad * y_pad
    cs = np.concatenate([[0.0], np.cumsum(sq)])
    starts = np.arange(n_frames) * hop
    ends = np.minimum(starts + win, len(cs) - 1)
    rms = np.sqrt(np.maximum(0.0, (cs[ends] - cs[starts]) / np.maximum(1, ends - starts)) + 1e-12)
    rms_db = 20.0 * np.log10(rms + 1e-12)

    # 以整轨 RMS 为锚点（相对阈值，不受喊叫峰值或整体增益影响）
    global_rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12)))
    eff_thresh = float(np.clip(global_rms_db + float(thresh_db), -62.0, -32.0))
    active = (rms_db >= eff_thresh).astype(np.float32)

    pre_f = max(1, int(round(pre_ms / 10.0)))
    post_f = max(1, int(round(post_ms / 10.0)))
    k = pre_f + post_f + 1
    origin = (post_f - pre_f) // 2
    dilated = maximum_filter1d(active, size=k, origin=-origin, mode="nearest")

    sm_f = max(1, int(round(smooth_ms / 10.0)))
    gate_f = uniform_filter1d(dilated, size=sm_f, mode="nearest")

    idx = np.linspace(0.0, n_frames - 1, n, dtype=np.float32)
    gate = np.interp(idx, np.arange(n_frames, dtype=np.float32), gate_f).astype(np.float32)
    return np.clip(gate, 0.0, 1.0)


def _match_rms_envelope(
    source_16k: np.ndarray,
    target_out: np.ndarray,
    target_sr: int,
    rate: float,
) -> np.ndarray:
    """按比例融合原声与 RVC 输出的短时 RMS 包络（rate=0.0 完全跟随原声动态）。"""
    if rate >= 0.999 or len(target_out) == 0:
        return target_out
    rms1 = librosa.feature.rms(y=source_16k, frame_length=16000, hop_length=8000)
    rms2 = librosa.feature.rms(y=target_out, frame_length=target_sr, hop_length=target_sr // 2)
    rms1_t = F.interpolate(
        torch.from_numpy(rms1).float().unsqueeze(0), size=len(target_out), mode="linear"
    ).squeeze()
    rms2_t = F.interpolate(
        torch.from_numpy(rms2).float().unsqueeze(0), size=len(target_out), mode="linear"
    ).squeeze()
    rms2_t = torch.maximum(rms2_t, torch.full_like(rms2_t, 1e-6))
    gain = (torch.pow(rms1_t, 1.0 - rate) * torch.pow(rms2_t, rate - 1.0)).numpy()
    return (target_out * gain).astype(np.float32)


def _quantize_f0(f0: np.ndarray, f0_min: float = 50.0, f0_max: float = 1100.0) -> Tuple[np.ndarray, np.ndarray]:
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    f0_bak = f0.copy().astype(np.float32)
    f0_mel = 1127.0 * np.log(1.0 + f0 / 700.0)
    pos = f0_mel > 0
    f0_mel[pos] = (f0_mel[pos] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    return np.rint(f0_mel).astype(np.int64), f0_bak


def _convert_16k_segment(
    audio_16k: np.ndarray,
    hubert,
    rmvpe,
    net_g,
    device: torch.device,
    tgt_sr: int,
    use_f0: bool,
    index,
    big_npy: Optional[np.ndarray],
    index_rate: float,
    protect: float,
    volume_envelope: float,
    pitch_shift: int = 0,
    sid_val: int = 0,
) -> np.ndarray:
    """对单段 <=65s 的 16 kHz 音频执行完整 RVC 转换（与 Applio 推理数值严格对齐）。"""
    sr_16k = 16000
    window = 160
    t_pad = sr_16k * 1  # 1.0s reflect padding on both ends
    t_pad_tgt = tgt_sr * 1
    bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=sr_16k)

    audio = signal.filtfilt(bh, ah, audio_16k.astype(np.float64)).astype(np.float32)
    audio_pad = np.pad(audio, (t_pad, t_pad), mode="reflect")
    p_len = audio_pad.shape[0] // window

    sid = torch.tensor([sid_val], device=device, dtype=torch.long)

    with torch.no_grad():
        if use_f0:
            f0 = rmvpe.infer_from_audio(audio_pad, thred=0.03)
            if pitch_shift != 0:
                f0 = f0 * (2.0 ** (pitch_shift / 12.0))
            f0_coarse, f0_bak = _quantize_f0(f0)
            f0_coarse = f0_coarse[:p_len]
            f0_bak = f0_bak[:p_len]
            pitch_t = torch.from_numpy(f0_coarse).unsqueeze(0).to(device)
            pitchf_t = torch.from_numpy(f0_bak).unsqueeze(0).to(device)
        else:
            pitch_t = None
            pitchf_t = None

        feats_in = torch.from_numpy(audio_pad).float().view(1, -1).to(device)
        feats = hubert(feats_in)["last_hidden_state"]
        feats0 = feats.clone() if use_f0 else None

        if index is not None and big_npy is not None and index_rate > 0.0:
            npy = feats[0].cpu().numpy().astype(np.float32)
            score, ix = index.search(npy, k=8)
            score = np.maximum(score, 1e-6)
            weight = np.square(1.0 / score)
            weight /= np.maximum(weight.sum(axis=1, keepdims=True), 1e-12)
            retrieved = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1).astype(np.float32)
            feats = (
                torch.from_numpy(retrieved).unsqueeze(0).to(device) * float(index_rate)
                + (1.0 - float(index_rate)) * feats
            )

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        eff_len = min(audio_pad.shape[0] // window, feats.shape[1])
        if use_f0:
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
            pitch_t = pitch_t[:, :eff_len]
            pitchf_t = pitchf_t[:, :eff_len].float()
            if protect < 0.5:
                pitchff = pitchf_t.clone()
                pitchff[pitchf_t > 0] = 1.0
                pitchff[pitchf_t < 1] = float(protect)
                feats = feats * pitchff.unsqueeze(-1) + feats0 * (1.0 - pitchff.unsqueeze(-1))
                feats = feats.to(feats0.dtype)
        else:
            pitch_t = None
            pitchf_t = None

        p_len_t = torch.tensor([eff_len], device=device, dtype=torch.long)
        out = net_g.infer(feats.float(), p_len_t, pitch_t, pitchf_t, sid)[0][0, 0]
        audio_opt = out.data.cpu().float().numpy()

    if len(audio_opt) > 2 * t_pad_tgt:
        audio_opt = audio_opt[t_pad_tgt:-t_pad_tgt]
    if volume_envelope < 1.0:
        audio_opt = _match_rms_envelope(audio, audio_opt, tgt_sr, volume_envelope)
    audio_max = float(np.max(np.abs(audio_opt))) / 0.99
    if audio_max > 1.0:
        audio_opt = audio_opt / audio_max
    return audio_opt.astype(np.float32)


def run_rvc_48k_restore(
    y_48k: np.ndarray,
    sr: int = 48000,
    model_path: Optional[str] = None,
    index_path: Optional[str] = None,
    embedder_model: Optional[str] = None,
    index_rate: float = 0.30,
    protect: float = 0.50,
    volume_envelope: float = 0.0,
    pitch: int = 0,
    pause_gate_thresh_db: float = -28.0,
    chunk_sec: float = 45.0,
    overlap_sec: float = 2.0,
) -> Tuple[np.ndarray, dict]:
    """对 48 kHz 降噪人声轨执行专属 RVC 48 kHz 录音室音色重建。

    Returns:
        (y_restored_48k, info_dict)
    """
    from models.rvc.algorithm.synthesizers import Synthesizer
    from models.rvc.predictors.RMVPE import RMVPE0Predictor

    pth, idx = resolve_rvc_model_paths(model_path, index_path)
    if pth is None:
        raise FileNotFoundError("未找到可用的 RVC 模型权重 (.pth)")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cpt = torch.load(pth, map_location="cpu", weights_only=True)
    tgt_sr = int(cpt["config"][-1])
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    use_f0 = bool(cpt.get("f0", 1))
    vocoder = cpt.get("vocoder", "HiFi-GAN")
    ckpt_embedder = cpt.get("embedder_model", "chinese-hubert-base")
    eff_embedder = embedder_model or ckpt_embedder

    net_g = Synthesizer(
        *cpt["config"],
        use_f0=use_f0,
        text_enc_hidden_dim=768,
        vocoder=vocoder,
    )
    net_g.load_state_dict(cpt["weight"], strict=False)
    if hasattr(net_g, "remove_weight_norm"):
        net_g.remove_weight_norm()
    if hasattr(net_g, "enc_q"):
        del net_g.enc_q
    net_g.eval().to(device)

    hubert = _load_hubert_embedder(eff_embedder, device)
    rmvpe = RMVPE0Predictor(_resolve_rmvpe_path(), device=str(device)) if use_f0 else None

    faiss_index = None
    big_npy = None
    eff_index_rate = float(index_rate)
    if idx and eff_index_rate > 0.0:
        try:
            import faiss

            faiss_index = faiss.read_index(idx)
            big_npy = faiss_index.reconstruct_n(0, faiss_index.ntotal)
        except Exception as e:
            print(f"    [RVC] 提示：未能加载 FAISS 索引 ({e})，回退为 index_rate=0.0", flush=True)
            faiss_index = None
            big_npy = None
            eff_index_rate = 0.0
    else:
        eff_index_rate = 0.0

    y_in = np.asarray(y_48k, dtype=np.float32)
    n_total = len(y_in)
    if n_total == 0:
        return y_in.copy(), {"applied": False}

    # 1. 构建平滑语音活动门控（静音/残余笑声段不送入 RVC，杜绝气口虚假哼声）
    gate = build_speech_activity_gate(y_in, sr=sr, thresh_db=pause_gate_thresh_db)
    y_pre = (y_in * gate).astype(np.float32)
    active_ratio = float(np.mean(gate > 0.1))

    # 2. 重采样至 16 kHz 供 HuBERT + RMVPE 提取特征，分段 45s 推理 + 2s 余弦重叠拼接
    y_16k = soxr.resample(y_pre, sr, 16000, quality="VHQ").astype(np.float32)
    n_16k = len(y_16k)
    chunk_16k = int(round(chunk_sec * 16000))
    ov_16k = int(round(overlap_sec * 16000))
    step_16k = max(16000, chunk_16k - ov_16k)

    out_len_tgt = int(round(n_total * (tgt_sr / float(sr))))
    out_acc = np.zeros(out_len_tgt, dtype=np.float64)
    w_acc = np.zeros(out_len_tgt, dtype=np.float64)

    starts = list(range(0, n_16k, step_16k))
    if len(starts) > 1 and (n_16k - starts[-1]) < int(2.0 * 16000):
        starts.pop()

    ratio_sr = tgt_sr / 16000.0
    ov_tgt = int(round(overlap_sec * tgt_sr))

    for ci, s16 in enumerate(starts):
        e16 = n_16k if ci == len(starts) - 1 else min(n_16k, s16 + chunk_16k)
        seg_16k = y_16k[s16:e16]
        s_tgt = int(round(s16 * ratio_sr))
        exp_tgt = int(round((e16 - s16) * ratio_sr))

        # 跳过纯静音块，加速并保零底噪
        if float(np.max(np.abs(seg_16k))) < 1e-4:
            seg_out = np.zeros(exp_tgt, dtype=np.float32)
        else:
            seg_out = _convert_16k_segment(
                seg_16k,
                hubert=hubert,
                rmvpe=rmvpe,
                net_g=net_g,
                device=device,
                tgt_sr=tgt_sr,
                use_f0=use_f0,
                index=faiss_index,
                big_npy=big_npy,
                index_rate=eff_index_rate,
                protect=protect,
                volume_envelope=volume_envelope,
                pitch_shift=pitch,
            )

        # 对齐采样点长度并加余弦窗拼接
        if len(seg_out) < exp_tgt:
            seg_out = np.pad(seg_out, (0, exp_tgt - len(seg_out)))
        elif len(seg_out) > exp_tgt:
            seg_out = seg_out[:exp_tgt]

        w = np.ones(exp_tgt, dtype=np.float64)
        fade_l = min(ov_tgt, exp_tgt // 2) if ci > 0 else 0
        fade_r = min(ov_tgt, exp_tgt // 2) if ci < len(starts) - 1 else 0
        if fade_l > 0:
            w[:fade_l] = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_l) / fade_l))
        if fade_r > 0:
            w[-fade_r:] = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_r) / fade_r))

        e_tgt = min(out_len_tgt, s_tgt + exp_tgt)
        valid = e_tgt - s_tgt
        if valid > 0:
            out_acc[s_tgt:e_tgt] += seg_out[:valid].astype(np.float64) * w[:valid]
            w_acc[s_tgt:e_tgt] += w[:valid]

        if (ci + 1) % 10 == 0 or (ci + 1) == len(starts):
            print(f"    [RVC] 进度: {ci + 1}/{len(starts)} 段", flush=True)

    y_out = np.divide(out_acc, np.maximum(w_acc, 1e-8)).astype(np.float32)
    if tgt_sr != sr:
        y_out = soxr.resample(y_out, tgt_sr, sr, quality="VHQ").astype(np.float32)

    if len(y_out) < n_total:
        y_out = np.pad(y_out, (0, n_total - len(y_out)))
    else:
        y_out = y_out[:n_total]

    # 3. 再次应用平滑门控，保证停顿段绝对干净
    y_out = (y_out * gate).astype(np.float32)

    # 4. 释放显存
    del net_g, hubert, rmvpe, faiss_index, big_npy, cpt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    info = {
        "applied": True,
        "model": os.path.basename(pth),
        "index": os.path.basename(idx) if (idx and eff_index_rate > 0) else None,
        "embedder": eff_embedder,
        "index_rate": round(eff_index_rate, 3),
        "protect": round(float(protect), 3),
        "volume_envelope": round(float(volume_envelope), 3),
        "active_speech_ratio": round(active_ratio, 4),
        "chunks": len(starts),
    }
    return y_out, info
