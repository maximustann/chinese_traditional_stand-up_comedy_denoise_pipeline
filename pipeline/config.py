"""全局路径常量与流水线配置数据类。"""
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "output"


@dataclass
class PipelineConfig:
    """音视频降噪、高频扩展、音色对齐与后处理完整参数配置。"""

    # 输出配置
    output_dir: str | Path | None = None
    output_suffix: str = "_clean_bright"
    enable_report: bool = True

    # 前级分离与去混响 (Stage 2~4)
    enable_decrowd: bool = True
    enable_dereverb: bool = True
    enable_suppress_nearfield: bool = True
    nearfield_att_db: float = -42.0
    roformer_overlap: int = 4
    roformer_batch_size: int = 2

    # 可选笑声剪除 (Stage 5, 默认关闭)
    enable_cut_laughter: bool = False
    enroll_start: float = 0.0
    enroll_end: float = 30.0
    enroll_wav: str | None = None
    cut_sim_thresh: float = 0.305
    cut_min_sec: float = 1.5
    cut_pad_sec: float = 0.25
    cut_pause_sec: float = 0.30

    # 高频扩展、音色对齐与齿音控制 (Stage 6)
    enable_bwe: bool = True
    bwe_mode: str = "auto"
    enable_match_eq: bool = True
    match_eq_ref: str | None = None
    match_eq_strength: float = 0.75
    eq_gains: dict | None = None
    enable_de_ess: bool = True
    de_ess_threshold_percentile: float = 75.0
    de_ess_compress_ratio: float = 0.6

    # RVC 48kHz 专属声学音色重建 (Stage 7, 本地存在专属 .pth 时自动启用，--no-rvc 可关闭)
    enable_rvc: bool = True
    rvc_model: str | None = None
    rvc_index: str | None = None
    rvc_embedder: str | None = None
    rvc_index_rate: float = 0.30
    rvc_protect: float = 0.50
    rvc_volume_envelope: float = 0.0
    rvc_pause_gate_db: float = -28.0

    # 可选 Seed-VC 局部/全片重建 (Stage 7 备选, 默认关闭)
    enable_vc: bool = False
    vc_only: bool = False
    vc_ranges: str | list[tuple[float, float]] | None = None
    vc_ref: str | None = None
    vc_ref_start: float | None = None
    vc_ref_end: float | None = None
    vc_checkpoint: str | None = None
    vc_use_pretrained: bool = False
    vc_sim_low: float = 0.35
    vc_sim_high: float = 0.46
    vc_diffusion_steps: int = 30
    vc_cfg_rate: float = 0.7
    vc_soft_laugh_db: float = 0.0

    # 智能静音裁切与响度标准化 (Stage 8~9)
    enable_trim_silence: bool = True
    trim_silence_only: bool = False
    silence_crowd_only: bool = True
    silence_crowd_thresh_db: float | None = None
    silence_thresh_db: float | None = None
    silence_ref_start: float | None = None
    silence_ref_end: float | None = None
    silence_ref_margin_db: float = 3.0
    silence_min_sec: float = 2.0
    silence_keep_sec: float = 0.8
    enable_studio_warmth: bool = True
    warmth_booth_wet_db: float = -19.5
    warmth_mono: bool = False
    target_lufs: float = -16.0

    @classmethod
    def from_args(cls, args) -> "PipelineConfig":
        """从 argparse.Namespace 构造 PipelineConfig。"""
        return cls(
            output_dir=args.output_dir,
            output_suffix=args.output_suffix,
            enable_report=not args.no_report,
            enable_decrowd=not args.no_decrowd,
            enable_dereverb=not args.no_dereverb,
            enable_suppress_nearfield=not args.no_suppress_nearfield,
            nearfield_att_db=args.nearfield_att_db,
            roformer_overlap=args.roformer_overlap,
            roformer_batch_size=args.roformer_batch_size,
            enable_cut_laughter=args.cut_laughter,
            enroll_start=args.enroll_start,
            enroll_end=args.enroll_end,
            enroll_wav=args.enroll_wav,
            cut_sim_thresh=args.cut_sim_thresh,
            cut_min_sec=args.cut_min_sec,
            cut_pad_sec=args.cut_pad_sec,
            cut_pause_sec=args.cut_pause_sec,
            enable_bwe=not args.no_bwe,
            bwe_mode=args.bwe_mode,
            enable_match_eq=not args.no_match_eq,
            match_eq_ref=args.match_eq_ref,
            match_eq_strength=args.match_eq_strength,
            enable_de_ess=not args.no_de_ess,
            de_ess_threshold_percentile=args.de_ess_percentile,
            de_ess_compress_ratio=args.de_ess_ratio,
            enable_rvc=not args.no_rvc,
            rvc_model=args.rvc_model,
            rvc_index=args.rvc_index,
            rvc_embedder=args.rvc_embedder,
            rvc_index_rate=args.rvc_index_rate,
            rvc_protect=args.rvc_protect,
            rvc_volume_envelope=args.rvc_volume_envelope,
            rvc_pause_gate_db=args.rvc_pause_gate_db,
            enable_vc=args.enable_vc and not args.no_vc,
            vc_only=args.vc_only,
            vc_ranges=args.vc_ranges,
            vc_ref=args.vc_ref,
            vc_ref_start=args.vc_ref_start,
            vc_ref_end=args.vc_ref_end,
            vc_checkpoint=args.vc_checkpoint,
            vc_use_pretrained=args.vc_pretrained,
            vc_sim_low=args.vc_sim_low,
            vc_sim_high=args.vc_sim_high,
            vc_diffusion_steps=args.vc_diffusion_steps,
            vc_cfg_rate=args.vc_cfg_rate,
            vc_soft_laugh_db=args.vc_soft_laugh_db,
            enable_trim_silence=not args.no_trim_silence,
            trim_silence_only=args.trim_silence_only,
            silence_crowd_only=not args.trim_all_silence,
            silence_crowd_thresh_db=args.silence_crowd_thresh_db,
            silence_thresh_db=args.silence_thresh_db,
            silence_ref_start=args.silence_ref_start,
            silence_ref_end=args.silence_ref_end,
            silence_ref_margin_db=args.silence_ref_margin_db,
            silence_min_sec=args.silence_min_sec,
            silence_keep_sec=args.silence_keep_sec,
            enable_studio_warmth=not args.no_studio_warmth,
            warmth_booth_wet_db=args.warmth_booth_wet_db,
            warmth_mono=args.warmth_mono,
            target_lufs=args.target_lufs,
        )
