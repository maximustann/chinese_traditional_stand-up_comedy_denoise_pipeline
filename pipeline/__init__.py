"""音视频降噪、高频扩展与音色对齐模块化处理管线。"""
from .config import CHECKPOINTS_DIR, DEFAULT_OUTPUT_DIR, PROJECT_DIR, PipelineConfig
from .enhancement import (
    analyze_bandwidth_48k,
    apply_eq_and_deess_chunked,
    apply_studio_match_eq_chunked,
    run_ap_bwe_48k,
)
from .io_utils import (
    create_onnx_session,
    ensure_checkpoint,
    load_audio_mono_ffmpeg,
    parse_time_ranges,
    resolve_studio_ref_path,
)
from .postprocess import (
    apply_studio_warmth_mastering,
    run_two_pass_loudnorm,
    trim_long_silence,
)
from .runner import process_video_audio_pipeline
from .separation import (
    run_mossformer_denoise,
    run_roformer_decrowd,
    run_roformer_dereverb,
)
from .speaker import (
    auto_enroll_campp_embedding,
    compute_campp_routing_weights,
    compute_fbank_16k,
    detect_and_cut_laughter,
    suppress_nearfield_audience,
)
from .rvc_restore import resolve_rvc_model_paths, run_rvc_48k_restore
from .voice_conversion import resolve_vc_dit_checkpoint, run_seedvc_campp_reconstruct

__all__ = [
    "PROJECT_DIR",
    "CHECKPOINTS_DIR",
    "DEFAULT_OUTPUT_DIR",
    "PipelineConfig",
    "ensure_checkpoint",
    "create_onnx_session",
    "resolve_studio_ref_path",
    "load_audio_mono_ffmpeg",
    "parse_time_ranges",
    "run_roformer_decrowd",
    "run_roformer_dereverb",
    "run_mossformer_denoise",
    "run_ap_bwe_48k",
    "apply_studio_match_eq_chunked",
    "apply_eq_and_deess_chunked",
    "compute_fbank_16k",
    "auto_enroll_campp_embedding",
    "compute_campp_routing_weights",
    "detect_and_cut_laughter",
    "suppress_nearfield_audience",
    "resolve_rvc_model_paths",
    "run_rvc_48k_restore",
    "resolve_vc_dit_checkpoint",
    "run_seedvc_campp_reconstruct",
    "trim_long_silence",
    "apply_studio_warmth_mastering",
    "run_two_pass_loudnorm",
    "process_video_audio_pipeline",
]
