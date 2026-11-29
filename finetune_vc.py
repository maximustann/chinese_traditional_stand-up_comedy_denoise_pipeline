#!/usr/bin/env python3
"""
Seed-VC 44.1kHz F0 轻量 Few-Shot 微调工具（面向剧场/现场音频恢复到录音棚质感）。
- 自动从高清视频/音频切片或读取已有切片目录；
- 预缓存干净 mel / RMVPE F0 / CAM++ style / Whisper S_ori；
- 每步对输入施加贴近剧场/降噪域的随机声学退化（多频段 EQ、频带限幅、轻度厅堂反射与底噪），
  让 DiT 专门学会把退化语音稳定还原为目标主讲人的清晰吐字与录音棚音色；
- 100% 复用本地 checkpoints/seed_vc 离线缓存，RTX 4090 上 800 步仅需数分钟。
"""
import argparse
import gc
import math
import os
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import yaml
from tqdm import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
SEED_VC_CODE = PROJECT_DIR / "models" / "seed_vc"
SEED_VC_CKPT = CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints" / "seed_vc"
HF_CACHE_DIR = SEED_VC_CKPT / "hf_cache"

os.environ["SEED_VC_CACHE_DIR"] = str(SEED_VC_CKPT)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE_DIR)
if str(SEED_VC_CODE) not in sys.path:
    sys.path.insert(0, str(SEED_VC_CODE))


def slice_media_to_dataset(media_path: Path, out_dir: Path, max_clips: int = 140, sr: int = 44100):
    """按自然换气停顿把高清录音棚长音视频切分为 5~12s 纯净训练切片。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.wav"):
        f.unlink()

    cmd = ["ffmpeg", "-i", str(media_path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"]
    y = np.frombuffer(
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout,
        dtype=np.float32,
    )
    hop = int(sr * 0.01)
    win = int(sr * 0.02)
    n_f = 1 + (len(y) - win) // hop
    sq = np.empty(len(y) + 1, dtype=np.float64)
    sq[0] = 0.0
    np.cumsum(y.astype(np.float64) ** 2, out=sq[1:])
    st = np.arange(n_f) * hop
    rms_db = 20.0 * np.log10(np.sqrt(np.maximum((sq[st + win] - sq[st]) / win, 0.0)) + 1e-12)

    p60 = float(np.percentile(rms_db, 60))
    sil_thresh = p60 - 22.0
    is_sil = rms_db < sil_thresh

    padded = np.concatenate(([False], is_sil, [False]))
    diff = np.diff(padded.astype(np.int8))
    split_pts = [0]
    for a, b in zip(np.where(diff == 1)[0], np.where(diff == -1)[0]):
        if (b - a) >= 25:
            split_pts.append(int(((a + b) / 2.0) * hop))
    split_pts.append(len(y))

    clips = []
    cur = split_pts[0]
    for sp in split_pts[1:]:
        dur = (sp - cur) / sr
        if dur >= 6.0:
            if dur <= 13.0:
                seg = y[cur:sp]
                seg_rms = rms_db[cur // hop : min(n_f, sp // hop)]
                act = np.where(seg_rms >= sil_thresh)[0]
                if len(act) > 0:
                    a0 = max(0, (act[0] - 10) * hop)
                    a1 = min(len(seg), (act[-1] + 10) * hop)
                    sub = seg[a0:a1]
                    if 4.5 <= len(sub) / sr <= 13.0 and float(np.mean(seg_rms >= sil_thresh)) >= 0.45:
                        clips.append((cur / sr, sub))
            cur = sp

    target_n = min(max_clips, len(clips))
    if target_n == 0:
        raise RuntimeError(f"未能从 {media_path} 切出有效训练片段")
    idxs = np.linspace(0, len(clips) - 1, target_n, dtype=int)
    total_sec = 0.0
    for k, idx in enumerate(idxs):
        t0, sub = clips[idx]
        pk = float(np.max(np.abs(sub))) + 1e-8
        if pk > 0.95:
            sub = sub * (0.95 / pk)
        sf.write(out_dir / f"clip_{k:04d}_{int(t0)}s.wav", sub.astype(np.float32), sr, subtype="PCM_16")
        total_sec += len(sub) / sr
    print(f"==> 已切片 {target_n} 条纯净素材（共 {total_sec / 60:.1f} 分钟）至 {out_dir}", flush=True)


def perturb_wave_16k(w_np: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    模拟现场剧场话筒 + De-Crowd/De-Reverb/SE_48K 处理后的频谱与通道退化：
    随机平滑多频段 EQ、随机高低通限幅、轻度早期反射与轻微底噪。
    不改变语速和真实音素时序，迫使 DiT 学会从退化 Whisper 特征稳定恢复清晰吐字与录音棚音色。
    """
    sr = 16000
    n = len(w_np)
    # 1. 频域随机平滑 EQ + 频带限幅
    n_fft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(w_np.astype(np.float32), n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # 6 个对数频带随机 ±9 dB 增益
    anchor_f = np.array([0.0, 120.0, 350.0, 1000.0, 2600.0, 5000.0, 8000.0], dtype=np.float32)
    anchor_db = rng.uniform(-9.0, 9.0, size=len(anchor_f)).astype(np.float32)
    eq_db = np.interp(freqs, anchor_f, anchor_db)

    # 随机高通 (80~240Hz) 与低通 (3600~7600Hz)
    if rng.random() < 0.75:
        hp = float(rng.uniform(80.0, 240.0))
        eq_db -= 18.0 * np.clip((hp - freqs) / max(hp, 1.0), 0.0, 1.0)
    if rng.random() < 0.75:
        lp = float(rng.uniform(3600.0, 7600.0))
        eq_db -= 24.0 * np.clip((freqs - lp) / max(8000.0 - lp, 200.0), 0.0, 1.0)

    spec *= (10.0 ** (eq_db / 20.0)).astype(np.float32)
    out = np.fft.irfft(spec, n=n_fft)[:n].astype(np.float32)

    # 2. 45% 概率施加轻度厅堂反射（早期梳状回声）
    if rng.random() < 0.45:
        wet = float(rng.uniform(0.06, 0.22))
        delay1 = int(rng.uniform(0.012, 0.045) * sr)
        delay2 = int(rng.uniform(0.050, 0.110) * sr)
        rev = out.copy()
        if delay1 < n:
            rev[delay1:] += wet * out[:-delay1]
        if delay2 < n:
            rev[delay2:] += (wet * 0.55) * out[:-delay2]
        out = rev

    # 3. 35% 概率叠加轻微带限底噪 (SNR 20~36 dB)
    if rng.random() < 0.35:
        rms = float(np.sqrt(np.mean(out ** 2)) + 1e-8)
        snr_db = float(rng.uniform(20.0, 36.0))
        noise_rms = rms * (10.0 ** (-snr_db / 20.0))
        noise = rng.normal(0.0, noise_rms, size=n).astype(np.float32)
        out = out + noise

    # 归一化回原 RMS，防削波
    orig_rms = float(np.sqrt(np.mean(w_np ** 2)) + 1e-8)
    new_rms = float(np.sqrt(np.mean(out ** 2)) + 1e-8)
    out = out * (orig_rms / new_rms) * float(rng.uniform(0.75, 1.25))
    return np.clip(out, -0.98, 0.98).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Seed-VC 44.1kHz F0 轻量 Few-Shot 微调工具")
    parser.add_argument("--dataset-dir", type=str, required=True, help="训练 WAV 切片目录")
    parser.add_argument("--source-media", type=str, default=None, help="可选：先从长高清视频/音频自动切片到 dataset-dir")
    parser.add_argument("--output-dir", type=str, required=True, help="微调权重保存目录")
    parser.add_argument("--max-steps", type=int, default=800, help="微调总步数 (推荐 600~1000, 默认 800)")
    parser.add_argument("--save-every", type=int, default=400, help="每隔多少步保存一个中间权重 (默认 400)")
    parser.add_argument("--batch-size", type=int, default=2, help="微调 batch size (4090 推荐 2)")
    parser.add_argument("--lr", type=float, default=1e-5, help="学习率 (默认 1e-5)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dataset_dir = Path(args.dataset_dir)
    if args.source_media:
        slice_media_to_dataset(Path(args.source_media), dataset_dir)

    wav_files = sorted(dataset_dir.glob("*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"训练目录中未找到 WAV 文件: {dataset_dir}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"==> 设备: {device} (bf16={use_bf16}), 切片数: {len(wav_files)}, 目标步数: {args.max_steps}", flush=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from hf_utils import load_custom_model_from_hf
        from modules.audio import mel_spectrogram
        from modules.campplus.DTDNN import CAMPPlus
        from modules.commons import build_model, load_checkpoint, recursive_munch
        from modules.rmvpe import RMVPE
        from transformers import AutoFeatureExtractor, WhisperModel

        dit_ckpt, dit_cfg = load_custom_model_from_hf(
            "Plachta/Seed-VC",
            "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
            "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
            cache_dir=str(SEED_VC_CKPT),
        )
        rmvpe_path = load_custom_model_from_hf(
            "lj1995/VoiceConversionWebUI", "rmvpe.pt", None, cache_dir=str(SEED_VC_CKPT)
        )
        campplus_path = load_custom_model_from_hf(
            "funasr/campplus", "campplus_cn_common.bin", None, cache_dir=str(SEED_VC_CKPT)
        )

        with open(dit_cfg, "r") as f:
            config = yaml.safe_load(f)

        sr = config["preprocess_params"]["sr"]  # 44100
        sp = config["preprocess_params"]["spect_params"]
        mel_fn_args = {
            "n_fft": sp["n_fft"],
            "win_size": sp["win_length"],
            "hop_size": sp["hop_length"],
            "num_mels": sp["n_mels"],
            "sampling_rate": sr,
            "fmin": sp.get("fmin", 0),
            "fmax": None if sp.get("fmax", "None") == "None" else 8000,
            "center": False,
        }

        # 1. 加载冻结特征提取器并预缓存干净 mel / F0 / style / S_ori
        print("==> [1/3] 预提取训练集 Mel / F0 / CAM++ 声纹 / 干净 Whisper 特征...", flush=True)
        rmvpe = RMVPE(rmvpe_path, is_half=False, device=device)
        campplus = CAMPPlus(feat_dim=80, embedding_size=192)
        campplus.load_state_dict(torch.load(campplus_path, map_location="cpu", weights_only=False))
        campplus.eval().to(device)

        whisper_name = config["model_params"]["speech_tokenizer"]["name"]
        w_dtype = torch.float16 if device.type == "cuda" else torch.float32
        whisper = WhisperModel.from_pretrained(
            whisper_name, torch_dtype=w_dtype, cache_dir=str(HF_CACHE_DIR), local_files_only=True
        ).to(device)
        whisper_fe = AutoFeatureExtractor.from_pretrained(
            whisper_name, cache_dir=str(HF_CACHE_DIR), local_files_only=True
        )
        del whisper.decoder
        whisper.eval()

    def extract_whisper_batch(waves_16k_list):
        inp = whisper_fe(
            waves_16k_list,
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
        )
        feats = whisper._mask_input_features(
            inp.input_features, attention_mask=inp.attention_mask
        ).to(device)
        with torch.no_grad():
            out = whisper.encoder(
                feats.to(whisper.encoder.dtype),
                head_mask=None,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        max_len = max(len(w) for w in waves_16k_list) // 320 + 1
        return out.last_hidden_state[:, :max_len].to(torch.float32)

    cached_items = []
    with torch.no_grad():
        for wf in tqdm(wav_files, desc="特征预缓存", unit="clip"):
            wav_np, orig_sr = sf.read(wf, dtype="float32")
            if wav_np.ndim > 1:
                wav_np = wav_np.mean(axis=1)
            wav_t = torch.from_numpy(wav_np).unsqueeze(0).to(device)
            if orig_sr != sr:
                wav_t = torchaudio.functional.resample(wav_t, orig_sr, sr)
            if wav_t.size(-1) < sr * 2 or wav_t.size(-1) > sr * 15:
                continue

            mel = mel_spectrogram(wav_t, **mel_fn_args).squeeze(0).cpu()  # (128, L)
            wav_16k_t = torchaudio.functional.resample(wav_t, sr, 16000)
            wav_16k_np = wav_16k_t[0].cpu().numpy().astype(np.float32)

            f0_np = rmvpe.infer_from_audio(wav_16k_t[0], thred=0.03)
            f0_t = torch.from_numpy(f0_np).float().clamp_min(1e-5)  # (T_f0,)

            feat = torchaudio.compliance.kaldi.fbank(
                wav_16k_t, num_mel_bins=80, dither=0.0, sample_frequency=16000
            )
            feat = feat - feat.mean(dim=0, keepdim=True)
            style = campplus(feat.unsqueeze(0)).squeeze(0).cpu()  # (192,)

            s_ori = extract_whisper_batch([wav_16k_np]).squeeze(0).cpu()  # (T_w, 768)

            cached_items.append({
                "wav_16k": wav_16k_np,
                "mel": mel,
                "f0": f0_t,
                "style": style,
                "s_ori": s_ori,
            })

    # 释放 RMVPE 与 CAMPPlus 显存（仅保留轻量 Whisper Encoder）
    del rmvpe, campplus
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"==> 有效缓存片段: {len(cached_items)} 条", flush=True)

    # 2. 构建并加载预训练 DiT + LengthRegulator
    print("==> [2/3] 加载预训练 Seed-VC 44.1kHz DiT 权重...", flush=True)
    model_params = recursive_munch(config["model_params"])
    model_params.dit_type = "DiT"
    model = build_model(model_params, stage="DiT")
    model, _, _, _ = load_checkpoint(
        model, None, dit_ckpt, load_only_params=True, ignore_modules=[], is_distributed=False
    )
    for k in model:
        model[k].to(device).train()
    model.cfm.estimator.setup_caches(max_batch_size=args.batch_size, max_seq_length=8192)

    trainable_params = []
    for k in ("cfm", "length_regulator"):
        if k in model:
            trainable_params += list(model[k].parameters())
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.01
    )

    # 3. 微调训练循环
    print(f"==> [3/3] 开始微调 ({args.max_steps} steps, batch_size={args.batch_size}, lr={args.lr})...", flush=True)
    rng = np.random.default_rng(args.seed)
    t_start = time.time()
    ema_loss = None

    def save_ckpt(tag: str):
        path = out_dir / f"{tag}.pth"
        state = {"net": {k: model[k].state_dict() for k in model}}
        torch.save(state, path)
        print(f"    [已保存权重] {path}", flush=True)

    pbar = tqdm(range(1, args.max_steps + 1), desc="Seed-VC 微调", unit="step")
    for step in pbar:
        batch = random.sample(cached_items, min(args.batch_size, len(cached_items)))
        batch.sort(key=lambda x: x["mel"].size(1), reverse=True)
        B = len(batch)

        max_mel = max(x["mel"].size(1) for x in batch)
        max_f0 = max(x["f0"].size(0) for x in batch)
        max_sw = max(x["s_ori"].size(0) for x in batch)

        mels = torch.full((B, 128, max_mel), -10.0, dtype=torch.float32, device=device)
        mel_lens = torch.zeros(B, dtype=torch.long, device=device)
        f0s = torch.full((B, max_f0), 1e-5, dtype=torch.float32, device=device)
        styles = torch.stack([x["style"] for x in batch], dim=0).to(device)
        s_oris = torch.zeros((B, max_sw, batch[0]["s_ori"].size(1)), dtype=torch.float32, device=device)

        pert_waves = []
        for i, item in enumerate(batch):
            ml = item["mel"].size(1)
            mels[i, :, :ml] = item["mel"]
            mel_lens[i] = ml
            fl = item["f0"].size(0)
            f0s[i, :fl] = item["f0"]
            sl = item["s_ori"].size(0)
            s_oris[i, :sl] = item["s_ori"]
            # 85% 概率施加剧场域退化，15% 保留干净特征防漂移
            if rng.random() < 0.85:
                pert_waves.append(perturb_wave_16k(item["wav_16k"], rng))
            else:
                pert_waves.append(item["wav_16k"])

        s_alts = extract_whisper_batch(pert_waves)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=(device.type == "cuda")):
            alt_cond, _, _, _, _ = model.length_regulator(s_alts, ylens=mel_lens, f0=f0s)
            ori_cond, _, _, _, _ = model.length_regulator(s_oris, ylens=mel_lens, f0=f0s)

            # 随机 prompt 长度（与原版 Seed-VC 一致，10% 为 0）
            prompt_len = (torch.rand(B, device=device) * (mel_lens - 1).float()).floor().long()
            prompt_len[torch.rand(B, device=device) < 0.1] = 0

            cond = alt_cond.clone()
            for i in range(B):
                pl = int(prompt_len[i].item())
                if pl > 0:
                    cond[i, :pl] = ori_cond[i, :pl]

            common_len = min(mels.size(2), cond.size(1))
            x_tgt = mels[:, :, :common_len]
            cond = cond[:, :common_len]
            eff_lens = torch.clamp(mel_lens, max=common_len)
            prompt_len = torch.clamp(prompt_len, max=eff_lens - 1)

            loss, _ = model.cfm(x_tgt, eff_lens, prompt_len, cond, styles)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 10.0)
        optimizer.step()

        lv = float(loss.detach().item())
        ema_loss = lv if ema_loss is None else (0.97 * ema_loss + 0.03 * lv)
        if step % 20 == 0 or step == 1:
            pbar.set_postfix(loss=f"{lv:.4f}", ema=f"{ema_loss:.4f}")
        if step % 100 == 0:
            elapsed = time.time() - t_start
            print(f"    step {step:4d}/{args.max_steps} | loss={lv:.4f} | ema={ema_loss:.4f} | elapsed={elapsed:.0f}s", flush=True)
        if args.save_every > 0 and step % args.save_every == 0 and step < args.max_steps:
            save_ckpt(f"dit_ft_step_{step}")

    save_ckpt(f"dit_ft_step_{args.max_steps}")
    save_ckpt("dit_ft_latest")
    print(f"🎉 微调完成！总耗时 {(time.time() - t_start)/60:.1f} 分钟，输出目录: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
