"""[可选] Seed-VC 44.1kHz F0 音色重建与局部响度包络对齐模块 (Stage 7)。"""
import os
import sys
from pathlib import Path

from .config import CHECKPOINTS_DIR, PROJECT_DIR
from .io_utils import clear_cuda_cache, load_audio_mono_ffmpeg
from .speaker import compute_campp_routing_weights


def resolve_vc_dit_checkpoint(vc_checkpoint: str | None, use_pretrained: bool = False) -> Path | None:
    """解析 Seed-VC DiT 权重：优先手动指定，其次本地微调权重，否则预训练底座。"""
    if vc_checkpoint:
        p = Path(vc_checkpoint).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"找不到指定的 Seed-VC 微调权重: {p}")
        return p
    if not use_pretrained:
        ft_default = CHECKPOINTS_DIR / "seed_vc" / "ft_default" / "dit_ft_latest.pth"
        if ft_default.exists():
            return ft_default
    return None


def _load_seedvc_44k_models(device, vc_checkpoint: Path | None = None):
    """加载 Seed-VC 44.1kHz F0 音色重建模型套件（优先命中本地 checkpoints/seed_vc 缓存）。"""
    import warnings
    import torch
    import yaml

    seed_vc_code = PROJECT_DIR / "models" / "seed_vc"
    seed_vc_ckpt = CHECKPOINTS_DIR / "seed_vc"
    hf_cache_dir = seed_vc_ckpt / "hf_cache"
    seed_vc_ckpt.mkdir(parents=True, exist_ok=True)
    hf_cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SEED_VC_CACHE_DIR"] = str(seed_vc_ckpt)
    os.environ["HF_HUB_CACHE"] = str(hf_cache_dir)

    if str(seed_vc_code) not in sys.path:
        sys.path.insert(0, str(seed_vc_code))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from hf_utils import load_custom_model_from_hf
        from modules.audio import mel_spectrogram
        from modules.bigvgan import bigvgan
        from modules.campplus.DTDNN import CAMPPlus
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.rmvpe import RMVPE
        from transformers import AutoFeatureExtractor, WhisperModel

        dit_ckpt, dit_cfg = load_custom_model_from_hf(
            "Plachta/Seed-VC",
            "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
            "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
            cache_dir=str(seed_vc_ckpt),
        )
        if vc_checkpoint is not None:
            dit_ckpt = str(vc_checkpoint)
            print(f"    使用微调专属 DiT 权重: {dit_ckpt}", flush=True)
        rmvpe_path = load_custom_model_from_hf(
            "lj1995/VoiceConversionWebUI", "rmvpe.pt", None, cache_dir=str(seed_vc_ckpt)
        )
        campplus_path = load_custom_model_from_hf(
            "funasr/campplus", "campplus_cn_common.bin", None, cache_dir=str(seed_vc_ckpt)
        )

        with open(dit_cfg, "r") as f:
            config = yaml.safe_load(f)
        model_params = recursive_munch(config["model_params"])
        model_params.dit_type = "DiT"
        model = build_model(model_params, stage="DiT")
        model, _, _, _ = load_checkpoint(
            model, None, dit_ckpt, load_only_params=True, ignore_modules=[], is_distributed=False
        )
        for k in model:
            model[k].eval().to(device)
        model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        f0_extractor = RMVPE(rmvpe_path, is_half=False, device=device)

        campplus_model = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus_model.load_state_dict(torch.load(campplus_path, map_location="cpu", weights_only=False))
        campplus_model.eval().to(device)

        bigvgan_name = model_params.vocoder.name
        try:
            vocoder = bigvgan.BigVGAN.from_pretrained(
                bigvgan_name, use_cuda_kernel=False, cache_dir=str(hf_cache_dir), local_files_only=True
            )
        except Exception:
            vocoder = bigvgan.BigVGAN.from_pretrained(
                bigvgan_name, use_cuda_kernel=False, cache_dir=str(hf_cache_dir)
            )
        vocoder.remove_weight_norm()
        vocoder = vocoder.eval().to(device)

        whisper_name = model_params.speech_tokenizer.name
        whisper_dtype = torch.float16 if device.type == "cuda" else torch.float32
        try:
            whisper_model = WhisperModel.from_pretrained(
                whisper_name, torch_dtype=whisper_dtype, cache_dir=str(hf_cache_dir), local_files_only=True
            ).to(device)
            whisper_fe = AutoFeatureExtractor.from_pretrained(
                whisper_name, cache_dir=str(hf_cache_dir), local_files_only=True
            )
        except Exception:
            whisper_model = WhisperModel.from_pretrained(
                whisper_name, torch_dtype=whisper_dtype, cache_dir=str(hf_cache_dir)
            ).to(device)
            whisper_fe = AutoFeatureExtractor.from_pretrained(
                whisper_name, cache_dir=str(hf_cache_dir)
            )
        del whisper_model.decoder
        whisper_model.eval()

    sr = config["preprocess_params"]["sr"]
    hop_length = config["preprocess_params"]["spect_params"]["hop_length"]
    mel_fn_args = {
        "n_fft": config["preprocess_params"]["spect_params"]["n_fft"],
        "win_size": config["preprocess_params"]["spect_params"]["win_length"],
        "hop_size": hop_length,
        "num_mels": config["preprocess_params"]["spect_params"]["n_mels"],
        "sampling_rate": sr,
        "fmin": config["preprocess_params"]["spect_params"].get("fmin", 0),
        "fmax": None if config["preprocess_params"]["spect_params"].get("fmax", "None") == "None" else 8000,
        "center": False,
    }

    def semantic_fn(waves_16k):
        ori_inputs = whisper_fe(
            [waves_16k.squeeze(0).cpu().numpy()],
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        ori_feat = whisper_model._mask_input_features(
            ori_inputs.input_features, attention_mask=ori_inputs.attention_mask
        ).to(device)
        with torch.no_grad():
            ori_out = whisper_model.encoder(
                ori_feat.to(whisper_model.encoder.dtype),
                head_mask=None,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        s_ori = ori_out.last_hidden_state.to(torch.float32)
        return s_ori[:, :waves_16k.size(-1) // 320 + 1]

    return {
        "model": model,
        "semantic_fn": semantic_fn,
        "whisper_model": whisper_model,
        "f0_extractor": f0_extractor,
        "vocoder": vocoder,
        "campplus": campplus_model,
        "to_mel": lambda x: mel_spectrogram(x, **mel_fn_args),
        "sr": sr,
        "hop_length": hop_length,
    }


def _seedvc_crossfade(chunk1, chunk2, overlap: int):
    import numpy as np

    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap, dtype=np.float32)) ** 2
    out = chunk2.copy()
    if len(out) < overlap:
        out[:] = out * fade_in[:len(out)] + (chunk1[-overlap:] * fade_out)[:len(out)]
    else:
        out[:overlap] = out[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return out


def _match_local_rms_envelope(y_src, y_vc, has_vc_mask, sr: int = 48000, smooth_sec: float = 1.6):
    """短时局部响度包络对齐，消除长音频切换点音量突变并保留主讲人轻重抑扬动态。"""
    import numpy as np

    n = len(y_src)
    hop = int(round(0.05 * sr))
    win = int(round(0.40 * sr))
    if n < win:
        return y_vc

    n_f = 1 + (n - win) // hop
    st = np.arange(n_f, dtype=np.int64) * hop
    centers = (st + win / 2.0) / sr

    def _win_rms(arr):
        sq = np.empty(len(arr) + 1, dtype=np.float64)
        sq[0] = 0.0
        np.cumsum(arr.astype(np.float64) ** 2, out=sq[1:])
        return np.sqrt(np.maximum((sq[st + win] - sq[st]) / win, 0.0))

    r_src = _win_rms(y_src)
    r_vc = _win_rms(y_vc)
    has_f = has_vc_mask[np.minimum(st + win // 2, n - 1)]

    active_src = r_src[r_src > 5e-4]
    floor_src = max(float(np.percentile(active_src, 25)) * 0.25, 1e-3) if len(active_src) > 0 else 1e-3
    active_vc = r_vc[has_f & (r_vc > 5e-4)]
    floor_vc = max(float(np.percentile(active_vc, 25)) * 0.25, 1e-3) if len(active_vc) > 0 else 1e-3

    valid = has_f & (r_src >= floor_src) & (r_vc >= floor_vc)
    if int(np.sum(valid)) < 3:
        return y_vc

    raw_log_g = np.log((r_src[valid] + 1e-8) / (r_vc[valid] + 1e-8))
    global_log_g = float(np.median(raw_log_g))
    max_dev = float(np.log(10.0 ** (8.0 / 20.0)))
    clamped_log_g = np.clip(raw_log_g, global_log_g - max_dev, global_log_g + max_dev)

    valid_x = np.where(valid)[0].astype(np.float64)
    log_g_frames = np.interp(
        np.arange(n_f, dtype=np.float64),
        valid_x,
        clamped_log_g.astype(np.float64),
        left=float(clamped_log_g[0]),
        right=float(clamped_log_g[-1]),
    )
    k_len = max(3, int(round(smooth_sec / 0.05)) | 1)
    ker = np.hanning(k_len + 2)[1:-1]
    ker /= np.sum(ker)
    log_g_smooth = np.convolve(np.pad(log_g_frames, (k_len // 2, k_len // 2), mode="edge"), ker, mode="valid")[:n_f]

    t_samples = np.arange(n, dtype=np.float64) / sr
    gain_48k = np.exp(np.interp(t_samples, centers, log_g_smooth)).astype(np.float32)
    return (y_vc * gain_48k).astype(np.float32)


def run_seedvc_campp_reconstruct(
    y_48k,
    sr: int = 48000,
    vc_ref_path: Path | None = None,
    vc_ref_start: float | None = None,
    vc_ref_end: float | None = None,
    vc_checkpoint: Path | None = None,
    vc_ranges: list[tuple[float, float]] | None = None,
    crowd_48k=None,
    sim_low: float = 0.35,
    sim_high: float = 0.46,
    diffusion_steps: int = 30,
    inference_cfg_rate: float = 0.7,
    soft_laugh_db: float = 0.0,
):
    """
    [可选] Seed-VC 44.1kHz F0 音色重建 + 观众感知 CAM++ 滞回路由混合：
    - 若指定 vc_ranges，仅对用户指定的时间段重建，其余音频 100% 保持原降噪轨；
    - 仅对主讲人独白活跃片段分段运行 Seed-VC（<= 28s），笑声/捧哏/静音段回退原轨。
    """
    import librosa
    import numpy as np
    import torch
    import torchaudio
    from tqdm import tqdm

    if vc_ref_path is None or not Path(vc_ref_path).exists():
        print("⚠️ 未找到 Seed-VC 录音棚参考音色文件，跳过音色重建。", flush=True)
        return y_48k, 0.0

    y_48k = y_48k.astype(np.float32, copy=False)
    total_48 = len(y_48k)

    if vc_ranges:
        w_bin = np.zeros(total_48, dtype=np.float32)
        for t0, t1 in vc_ranges:
            i0 = max(0, int(round(t0 * sr)))
            i1 = min(total_48, int(round(t1 * sr)))
            if i1 > i0:
                w_bin[i0:i1] = 1.0
        fade_n = max(1, int(round(sr * 0.06)))
        pad_l = fade_n // 2
        pad_r = fade_n - 1 - pad_l
        w_pad = np.pad(w_bin, (pad_l, pad_r), mode="edge")
        csum = np.empty(len(w_pad) + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(w_pad, out=csum[1:])
        w_lin = ((csum[fade_n:] - csum[:-fade_n]) / fade_n).astype(np.float32)
        w_48k = (0.5 - 0.5 * np.cos(np.pi * np.clip(w_lin, 0.0, 1.0))).astype(np.float32)
        print(f"    局部重建模式: 仅作用于指定的 {len(vc_ranges)} 个时间段 (占比 {float(np.mean(w_48k))*100:.2f}%)", flush=True)
    else:
        w_48k = compute_campp_routing_weights(
            y_48k, crowd_48k=crowd_48k, sim_low=sim_low, sim_high=sim_high
        )

    if float(np.max(w_48k)) < 0.05:
        print("⚠️ 未检测到高置信度主讲人独白段，跳过 Seed-VC 重建。", flush=True)
        return y_48k, 0.0

    # 提取活跃区间（合并 < 1.0s 短间隔，两端补 0.5s 上下文，长段切片 <= 28s）
    active = w_48k > 1e-3
    padded = np.concatenate(([False], active, [False]))
    diff = np.diff(padded.astype(np.int8))
    raw_spans = list(zip(np.where(diff == 1)[0].tolist(), np.where(diff == -1)[0].tolist()))

    merge_gap = int(round(1.0 * sr))
    pad_n = int(round(0.5 * sr))
    spans = []
    for s0, s1 in raw_spans:
        p0 = max(0, s0 - pad_n)
        p1 = min(total_48, s1 + pad_n)
        if spans and (p0 - spans[-1][1]) <= merge_gap:
            spans[-1][1] = max(spans[-1][1], p1)
        else:
            spans.append([p0, p1])

    max_chunk_48 = int(round(28.0 * sr))
    ovlp_48 = int(round(2.0 * sr))
    sub_tasks = []
    for s0, s1 in spans:
        if (s1 - s0) <= max_chunk_48:
            sub_tasks.append((s0, s1, 0, 0))
        else:
            pos = s0
            while pos < s1:
                end = min(pos + max_chunk_48, s1)
                sub_tasks.append((pos, end, ovlp_48 if pos > s0 else 0, ovlp_48 if end < s1 else 0))
                if end >= s1:
                    break
                pos = end - ovlp_48

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    print(f"    加载 Seed-VC 44.1kHz 模型 (参考音色: {vc_ref_path}, 共 {len(sub_tasks)} 个分段)...", flush=True)
    bundle = _load_seedvc_44k_models(device, vc_checkpoint=vc_checkpoint)
    vc_sr, hop_len = bundle["sr"], bundle["hop_length"]
    model = bundle["model"]
    semantic_fn = bundle["semantic_fn"]
    f0_fn = bundle["f0_extractor"].infer_from_audio
    vocoder_fn = bundle["vocoder"]
    campplus_model = bundle["campplus"]
    mel_fn = bundle["to_mel"]

    ref_44 = load_audio_mono_ffmpeg(
        Path(vc_ref_path), sr=vc_sr, start_sec=vc_ref_start, end_sec=vc_ref_end, max_sec=22.0
    )
    ref_peak = float(np.max(np.abs(ref_44))) + 1e-8
    if ref_peak > 0.95:
        ref_44 = ref_44 * (0.95 / ref_peak)

    with torch.no_grad():
        ref_t = torch.from_numpy(ref_44).unsqueeze(0).float().to(device)
        ori_16k = torchaudio.functional.resample(ref_t, vc_sr, 16000)
        s_ori = semantic_fn(ori_16k)
        mel2 = mel_fn(ref_t)
        target2_len = torch.LongTensor([mel2.size(2)]).to(device)

        feat2 = torchaudio.compliance.kaldi.fbank(
            ori_16k, num_mel_bins=80, dither=0.0, sample_frequency=16000
        )
        feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
        style2 = campplus_model(feat2.unsqueeze(0))

        f0_ori = torch.from_numpy(f0_fn(ori_16k[0], thred=0.03)).to(device)[None]
        prompt_cond, _, _, _, _ = model.length_regulator(s_ori, ylens=target2_len, n_quantizers=3, f0=f0_ori)

    max_context_window = vc_sr // hop_len * 30
    max_source_window = max(256, max_context_window - mel2.size(2))
    overlap_frame_len = 16
    overlap_wave_len = overlap_frame_len * hop_len

    vc_acc = np.zeros(total_48, dtype=np.float64)
    vc_w_acc = np.zeros(total_48, dtype=np.float64)

    with torch.no_grad():
        for s0, s1, fade_l, fade_r in tqdm(sub_tasks, desc="Seed-VC 44.1kHz 重建", unit="seg"):
            seg_48 = y_48k[s0:s1]
            seg_len_48 = len(seg_48)
            if seg_len_48 < int(0.15 * sr):
                continue

            seg_44 = librosa.resample(seg_48, orig_sr=sr, target_sr=vc_sr).astype(np.float32)
            seg_peak = float(np.max(np.abs(seg_44))) + 1e-8
            if seg_peak > 0.98:
                seg_44 = seg_44 * (0.98 / seg_peak)

            src_t = torch.from_numpy(seg_44).unsqueeze(0).float().to(device)
            src_16k = torchaudio.functional.resample(src_t, vc_sr, 16000)

            s_alt = semantic_fn(src_16k)
            mel = mel_fn(src_t)
            target_len = torch.LongTensor([mel.size(2)]).to(device)
            f0_alt = torch.from_numpy(f0_fn(src_16k[0], thred=0.03)).to(device)[None].clamp_min(1e-5)
            cond, _, _, _, _ = model.length_regulator(s_alt, ylens=target_len, n_quantizers=3, f0=f0_alt)

            processed = 0
            gen_chunks = []
            prev_tail = None
            while processed < cond.size(1):
                chunk_cond = cond[:, processed:processed + max_source_window]
                is_last = (processed + max_source_window) >= cond.size(1)
                cat_cond = torch.cat([prompt_cond, chunk_cond], dim=1)
                with torch.autocast(device_type=device.type, dtype=torch.float16 if use_fp16 else torch.float32):
                    vc_target = model.cfm.inference(
                        cat_cond,
                        torch.LongTensor([cat_cond.size(1)]).to(device),
                        mel2, style2, None, diffusion_steps,
                        inference_cfg_rate=inference_cfg_rate,
                    )[:, :, mel2.size(-1):]
                vc_wave = vocoder_fn(vc_target.float()).squeeze()
                if vc_wave.ndim == 1:
                    vc_wave = vc_wave[None, :]

                w_np = vc_wave[0].cpu().numpy().astype(np.float32)
                if processed == 0:
                    if is_last or len(w_np) <= overlap_wave_len:
                        gen_chunks.append(w_np)
                        break
                    gen_chunks.append(w_np[:-overlap_wave_len])
                    prev_tail = w_np[-overlap_wave_len:]
                    processed += max(1, vc_target.size(2) - overlap_frame_len)
                elif is_last:
                    gen_chunks.append(_seedvc_crossfade(prev_tail, w_np, overlap_wave_len))
                    break
                else:
                    gen_chunks.append(_seedvc_crossfade(prev_tail, w_np[:-overlap_wave_len], overlap_wave_len))
                    prev_tail = w_np[-overlap_wave_len:]
                    processed += max(1, vc_target.size(2) - overlap_frame_len)

            seg_vc_44 = np.concatenate(gen_chunks).astype(np.float32)
            seg_vc_48 = librosa.resample(seg_vc_44, orig_sr=vc_sr, target_sr=sr).astype(np.float32)
            if len(seg_vc_48) >= seg_len_48:
                seg_vc_48 = seg_vc_48[:seg_len_48]
            else:
                seg_vc_48 = np.pad(seg_vc_48, (0, seg_len_48 - len(seg_vc_48)))

            win = np.ones(seg_len_48, dtype=np.float64)
            if 0 < fade_l < seg_len_48:
                win[:fade_l] = 0.5 - 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fade_l))
            if 0 < fade_r < seg_len_48:
                win[-fade_r:] = 0.5 + 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fade_r))

            vc_acc[s0:s1] += seg_vc_48 * win
            vc_w_acc[s0:s1] += win

    del bundle, model, vocoder_fn, campplus_model, prompt_cond, mel2, style2, s_ori, f0_ori
    clear_cuda_cache()

    has_vc = vc_w_acc > 1e-6
    y_vc_48 = np.zeros(total_48, dtype=np.float32)
    y_vc_48[has_vc] = (vc_acc[has_vc] / vc_w_acc[has_vc]).astype(np.float32)
    y_vc_48 = _match_local_rms_envelope(y_48k, y_vc_48, has_vc, sr=sr, smooth_sec=1.6)

    w_eff = np.where(has_vc, w_48k, 0.0).astype(np.float32)
    if soft_laugh_db < 0.0:
        min_gain = float(10.0 ** (soft_laugh_db / 20.0))
        src_gain = min_gain + (1.0 - min_gain) * w_eff
        y_out = (w_eff * y_vc_48 + (1.0 - w_eff) * (y_48k * src_gain)).astype(np.float32)
    else:
        y_out = (w_eff * y_vc_48 + (1.0 - w_eff) * y_48k).astype(np.float32)

    peak = float(np.max(np.abs(y_out))) + 1e-8
    if peak > 0.95:
        y_out = (y_out * (0.95 / peak)).astype(np.float32)

    return y_out, float(np.mean(w_eff))
