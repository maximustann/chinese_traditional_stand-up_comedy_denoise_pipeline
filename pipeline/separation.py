"""前级分离、去混响与神经网络降噪模块 (Stage 2~4)。"""
import os
import shutil
import sys
from pathlib import Path

from .config import CHECKPOINTS_DIR, PROJECT_DIR
from .io_utils import clear_cuda_cache, ensure_checkpoint


def _run_mel_band_roformer(
    y48,
    sr: int,
    repo_id: str,
    local_dir: Path,
    ckpt_name: str,
    cfg_name: str,
    subtract_target: bool,
    desc: str,
    num_overlap: int = 4,
    batch_size: int = 2,
):
    """
    通用 Mel-Band RoFormer (44.1kHz) 滑窗批处理推理。
    - subtract_target=True: 模型输出为干扰轨（如 crowd），返回 (mix - pred, pred)
    - subtract_target=False: 模型输出为纯净目标轨（如 noreverb），返回 (pred, mix - pred)
    """
    import librosa
    import numpy as np
    import torch
    import yaml
    from tqdm import tqdm

    if str(PROJECT_DIR) not in sys.path:
        sys.path.insert(0, str(PROJECT_DIR))
    from models.bs_roformer.mel_band_roformer import MelBandRoformer

    ensure_checkpoint(repo_id, local_dir, [ckpt_name, cfg_name])
    ckpt_path = local_dir / ckpt_name
    cfg_path = local_dir / cfg_name

    with open(cfg_path, "r") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MelBandRoformer(**cfg["model"])
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()

    y48 = y48.astype(np.float32)
    y44 = librosa.resample(y48, orig_sr=sr, target_sr=44100)
    mix_stereo = np.stack([y44, y44], axis=0)  # (2, T)

    chunk_size = int(cfg["audio"]["chunk_size"])  # 352800 (8s)
    num_overlap = max(1, int(num_overlap))
    step = max(1, chunk_size // num_overlap)
    fade_size = chunk_size // 10

    total_len = mix_stereo.shape[1]
    pad_len = chunk_size // 2
    padded = np.pad(mix_stereo, ((0, 0), (pad_len, pad_len)), mode="reflect")
    padded_len = padded.shape[1]

    win = np.ones(chunk_size, dtype=np.float32)
    win[:fade_size] = np.linspace(0.0, 1.0, fade_size, dtype=np.float32)
    win[-fade_size:] = np.linspace(1.0, 0.0, fade_size, dtype=np.float32)

    positions = list(range(0, padded_len, step))
    pred_acc = np.zeros_like(padded, dtype=np.float64)
    weight_acc = np.zeros(padded_len, dtype=np.float64)

    use_amp = device.type == "cuda"
    with torch.no_grad():
        for b_start in tqdm(range(0, len(positions), batch_size), desc=desc, unit="batch"):
            batch_pos = positions[b_start:b_start + batch_size]
            chunks, valids = [], []
            for pos in batch_pos:
                end = pos + chunk_size
                if end > padded_len:
                    chunk = np.pad(padded[:, pos:padded_len], ((0, 0), (0, end - padded_len)), mode="reflect")
                    valid = padded_len - pos
                else:
                    chunk = padded[:, pos:end]
                    valid = chunk_size
                chunks.append(chunk)
                valids.append(valid)

            inp = torch.from_numpy(np.stack(chunks, axis=0)).to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(inp).float().cpu().numpy()  # (B, 2, chunk_size)

            for pos, valid, pred in zip(batch_pos, valids, preds):
                pred_acc[:, pos:pos + valid] += pred[:, :valid] * win[:valid]
                weight_acc[pos:pos + valid] += win[:valid]

    del model
    clear_cuda_cache()

    pred_stereo = (pred_acc / np.maximum(weight_acc[None, :], 1e-8))[:, pad_len:pad_len + total_len]
    if subtract_target:
        clean_44 = (mix_stereo - pred_stereo).mean(axis=0).astype(np.float32)
        resid_44 = pred_stereo.mean(axis=0).astype(np.float32)
    else:
        clean_44 = pred_stereo.mean(axis=0).astype(np.float32)
        resid_44 = (mix_stereo - pred_stereo).mean(axis=0).astype(np.float32)

    clean_48 = librosa.resample(clean_44, orig_sr=44100, target_sr=sr)
    resid_48 = librosa.resample(resid_44, orig_sr=44100, target_sr=sr)
    clean_48 = clean_48[:len(y48)] if len(clean_48) >= len(y48) else np.pad(clean_48, (0, len(y48) - len(clean_48)))
    resid_48 = resid_48[:len(y48)] if len(resid_48) >= len(y48) else np.pad(resid_48, (0, len(y48) - len(resid_48)))
    return clean_48.astype(np.float32), resid_48.astype(np.float32)


def run_roformer_decrowd(y48, sr: int = 48000, num_overlap: int = 4, batch_size: int = 2):
    """剥离现场观众笑声/掌声/喧哗，返回 (clean_48k, crowd_48k)。"""
    return _run_mel_band_roformer(
        y48=y48,
        sr=sr,
        repo_id="oulianov/mel_band_roformer_crowd_aufr33_viperx",
        local_dir=CHECKPOINTS_DIR / "roformer_crowd",
        ckpt_name="mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
        cfg_name="model_mel_band_roformer_crowd.yaml",
        subtract_target=True,
        desc="De-Crowd",
        num_overlap=num_overlap,
        batch_size=batch_size,
    )


def run_roformer_dereverb(y48, sr: int = 48000, num_overlap: int = 4, batch_size: int = 2):
    """使用单声道专用 Mel-Band RoFormer 去除大厅混响与早期反射，拉近话筒距离感。"""
    dry_48, _ = _run_mel_band_roformer(
        y48=y48,
        sr=sr,
        repo_id="anvuew/dereverb_mel_band_roformer",
        local_dir=CHECKPOINTS_DIR / "roformer_dereverb",
        ckpt_name="dereverb_mel_band_roformer_mono_anvuew_sdr_20.4029.ckpt",
        cfg_name="dereverb_mel_band_roformer_anvuew.yaml",
        subtract_target=False,
        desc="De-Reverb",
        num_overlap=num_overlap,
        batch_size=batch_size,
    )
    return dry_48


def _find_first_wav(directory: str) -> str | None:
    for root, _, fnames in os.walk(directory):
        for fname in sorted(fnames):
            if fname.endswith(".wav"):
                return os.path.join(root, fname)
    return None


def _safe_normalize(y):
    import numpy as np

    peak_999 = float(np.percentile(np.abs(y), 99.9)) + 1e-8
    rms_raw = float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) + 1e-8
    gain = min(0.85 / peak_999, 0.12 / rms_raw)
    return np.clip(y * gain, -0.85, 0.85).astype(np.float32)


def run_mossformer_denoise(
    y48,
    sr: int,
    work_dir: str,
    stem_tag: str,
    enroll_wav: str | None = None,
):
    """
    使用 ClearVoice MossFormer2_SE_48K 进行神经网络降噪。
    若提供 enroll_wav（用于 --cut-laughter 外部参考），则用同一降噪模型对齐声学域。
    返回 (y_denoised_48k, y_enroll_denoised_48k | None)。
    """
    import numpy as np
    import soundfile as sf
    from clearvoice import ClearVoice

    safe_wav = os.path.join(work_dir, f"_se_safe_{stem_tag}.wav")
    se_dir = os.path.join(work_dir, f"_out_se_{stem_tag}")
    enr_safe_wav = os.path.join(work_dir, f"_enr_safe_{stem_tag}.wav")
    enr_se_dir = os.path.join(work_dir, f"_out_se_enr_{stem_tag}")

    try:
        sf.write(safe_wav, _safe_normalize(y48), sr)
        shutil.rmtree(se_dir, ignore_errors=True)
        os.makedirs(se_dir, exist_ok=True)

        cv_se = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])
        cv_se(input_path=safe_wav, online_write=True, output_path=se_dir)

        y_enr_den = None
        if enroll_wav:
            import librosa

            y_enr_raw, enr_sr = sf.read(enroll_wav)
            y_enr_raw = y_enr_raw.astype(np.float32)
            if y_enr_raw.ndim > 1:
                y_enr_raw = y_enr_raw.mean(axis=1)
            if enr_sr != sr:
                y_enr_raw = librosa.resample(y_enr_raw, orig_sr=enr_sr, target_sr=sr)
            sf.write(enr_safe_wav, _safe_normalize(y_enr_raw), sr)

            shutil.rmtree(enr_se_dir, ignore_errors=True)
            os.makedirs(enr_se_dir, exist_ok=True)
            cv_se(input_path=enr_safe_wav, online_write=True, output_path=enr_se_dir)
            enr_out_wav = _find_first_wav(enr_se_dir)
            if enr_out_wav and os.path.exists(enr_out_wav):
                y_enr_den, _ = sf.read(enr_out_wav)
                y_enr_den = y_enr_den.astype(np.float32)

        del cv_se
        clear_cuda_cache()

        den_wav = _find_first_wav(se_dir)
        if not den_wav or not os.path.exists(den_wav):
            raise RuntimeError("MossFormer2_SE_48K 降噪输出未生成，请检查模型推理状态。")

        y_den, _ = sf.read(den_wav)
        return y_den.astype(np.float32), y_enr_den
    finally:
        for f in (safe_wav, enr_safe_wav):
            if os.path.exists(f):
                os.remove(f)
        shutil.rmtree(se_dir, ignore_errors=True)
        shutil.rmtree(enr_se_dir, ignore_errors=True)
