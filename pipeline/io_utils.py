"""通用基础设施：模型缓存下载、ONNX 会话、ffmpeg 音视频读写与时间段解析。"""
import gc
import subprocess
from pathlib import Path

from .config import CHECKPOINTS_DIR, PROJECT_DIR


def clear_cuda_cache():
    """释放 Python 垃圾与 CUDA 显存缓存。"""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def ensure_checkpoint(repo_id: str, local_dir: Path, required_files: list[str]) -> Path:
    """确保所需权重文件存在于本地目录，缺失时自动从 HuggingFace 下载。"""
    local_dir.mkdir(parents=True, exist_ok=True)
    missing = [fname for fname in required_files if not (local_dir / fname).exists()]
    if missing:
        from huggingface_hub import hf_hub_download

        for fname in missing:
            target = local_dir / fname
            print(f"==> 未找到本地文件 {target}，正在从 HuggingFace ({repo_id}) 下载...", flush=True)
            hf_hub_download(repo_id=repo_id, filename=fname, local_dir=str(local_dir))
            if not target.exists():
                raise FileNotFoundError(f"下载后仍未找到模型文件: {target}")
    return local_dir / required_files[0]


def create_onnx_session(onnx_path: Path, label: str = "ONNX"):
    """创建 ONNX Runtime 会话：优先 CUDAExecutionProvider，不可用时回退 CPU。"""
    import onnxruntime as ort
    import torch

    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls(cuda=True, cudnn=True)
        except Exception:
            pass

    avail = ort.get_available_providers()
    if torch.cuda.is_available() and "CUDAExecutionProvider" in avail:
        try:
            sess = ort.InferenceSession(
                str(onnx_path),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            if "CUDAExecutionProvider" in sess.get_providers():
                return sess, True
        except Exception as e:
            print(f"⚠️ {label} 初始化 CUDAExecutionProvider 失败，回退 CPU: {e}", flush=True)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    return sess, False


def resolve_studio_ref_path(ref_path: str | None) -> Path | None:
    """解析录音棚参考音视频路径：优先用户指定，其次 raw_data/ground_truth.mp4，再其次内置参考 WAV。"""
    if ref_path:
        p = Path(ref_path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"找不到参考音色文件: {p}")
        return p

    default_gt = PROJECT_DIR / "raw_data" / "ground_truth.mp4"
    if default_gt.exists():
        return default_gt

    bundled_ref = CHECKPOINTS_DIR / "seed_vc" / "default_ref_studio.wav"
    if bundled_ref.exists():
        return bundled_ref

    return None


def extract_wav_48k(mp4_in: str, out_wav: str):
    """用 ffmpeg 从视频提取 48kHz 单声道 float32 WAV。"""
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", mp4_in, "-vn",
            "-ac", "1", "-ar", "48000", "-c:a", "pcm_f32le", out_wav,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def remux_mp4(mp4_in: str, audio_wav: str, mp4_out: str):
    """无损复制原视频流并将处理后的音频编码为 256kbps AAC 封装为 MP4。"""
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", mp4_in, "-i", audio_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
            mp4_out,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def load_audio_mono_ffmpeg(
    media_path: Path,
    sr: int = 44100,
    start_sec: float | None = None,
    end_sec: float | None = None,
    max_sec: float = 24.0,
):
    """用 ffmpeg 从任意音视频抽取指定时间段的单声道 float32 波形。"""
    import numpy as np

    dur = None
    try:
        probe = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(media_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        dur = float(probe.stdout.strip())
    except Exception:
        dur = None

    if start_sec is None and end_sec is None:
        if dur is not None and dur > 80.0:
            start_sec, end_sec = 60.0, 78.0
        elif dur is not None and dur > max_sec:
            start_sec, end_sec = 0.0, min(18.0, max_sec)
    elif start_sec is not None and end_sec is None:
        end_sec = start_sec + min(18.0, max_sec)

    cmd = ["ffmpeg", "-y"]
    if start_sec is not None and start_sec > 0:
        cmd += ["-ss", f"{start_sec:.3f}"]
    cmd += ["-i", str(media_path), "-vn"]
    if end_sec is not None:
        seg_dur = end_sec - (start_sec or 0.0)
        if seg_dur > 0:
            cmd += ["-t", f"{min(seg_dur, max_sec):.3f}"]
    else:
        cmd += ["-t", f"{max_sec:.3f}"]
    cmd += ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-c:a", "pcm_f32le", "pipe:1"]

    res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    wav = np.frombuffer(res.stdout, dtype=np.float32).copy()
    if len(wav) < sr:
        raise RuntimeError(f"参考音色片段过短 ({len(wav) / sr:.2f}s): {media_path}")
    return wav


def parse_time_ranges(ranges_str: str | None) -> list[tuple[float, float]]:
    """解析时间段字符串，如 '120-135,540-560' 或 '2:00-2:15,9:00-9:20' -> [(120.0, 135.0), ...]。"""
    if not ranges_str:
        return []

    def _to_sec(tok: str) -> float:
        parts = [float(p) for p in tok.strip().split(":")]
        if len(parts) == 1:
            return parts[0]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        raise ValueError(f"无效时间格式: {tok}")

    out = []
    for item in ranges_str.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" not in item:
            raise ValueError(f"时间段格式应为 start-end，如 120-135 或 2:00-2:15，收到: {item}")
        a_str, b_str = item.split("-", 1)
        a, b = _to_sec(a_str), _to_sec(b_str)
        if b > a:
            out.append((a, b))
    return out
