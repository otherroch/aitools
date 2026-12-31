"""Configuration dataclasses for the character replacement pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class CharacterMapping:
    """Maps an original character in the video to a replacement identity.

    *   ``reference_paths`` — photos of the face to **find** in the video.
    *   ``portrait_paths``  — photos of the **new** face to swap in.
    """

    source_label: str  # descriptive label, e.g. "villain"
    reference_paths: list[str] = field(default_factory=list)  # face to FIND
    portrait_paths: list[str] = field(default_factory=list)   # face to REPLACE with
    similarity_threshold: float = 0.5  # ArcFace cosine-similarity cutoff


@dataclass
class PipelineConfig:
    """Top-level configuration for the face-replacement pipeline."""

    # ── I/O ──────────────────────────────────────────────────────────────
    input_video: str = ""
    output_video: str = ""

    # ── Engine selection ─────────────────────────────────────────────────
    # "swap"     – frame-wise face detection + ONNX face swap (default)
    # "loxiedit" – video-level character replacement via the Soul-AILab
    #              Loxi-Edit autoregressive diffusion backend, executed as
    #              a subprocess against a Loxi-Edit repository checkout.
    engine: str = "swap"

    # ── Loxi-Edit backend (only used when engine == "loxiedit") ─────────
    loxiedit_repo: str = ""  # Soul-AILab/Loxi-Edit checkout containing eval_loxi_edit.py
    loxiedit_ckpt_dir: str = ""  # checkpoint dir (high_noise_model/, low_noise_model/, Wan2.1_VAE.pth)
    loxiedit_height: int = 832  # generation height (model default; must be divisible by 16)
    loxiedit_width: int = 480  # generation width (model default; must be divisible by 16)
    loxiedit_max_chunks: Optional[int] = None  # stop after N latent chunks (None = full video)
    loxiedit_python: Optional[str] = None  # interpreter of the Loxi-Edit env (default: sys.executable)
    loxiedit_mxfp8: bool = False  # pass --mxfp8 to eval_loxi_edit.py (MXFP8 GEMM path)
    loxiedit_fuse_qkv: bool = False  # pass --fuse_qkv to eval_loxi_edit.py

    # ── Character mappings (up to 3) ─────────────────────────────────────
    characters: list[CharacterMapping] = field(default_factory=list)

    # ── Detection / tracking ─────────────────────────────────────────────
    detection_model: str = "buffalo_l"  # "dlib"/"hog"/"cnn" → dlib backend; else InsightFace model pack
    detection_threshold: float = 0.5
    detection_size: tuple[int, int] = (640, 640)
    tracker_max_age: int = 30  # frames to keep a lost track
    tracker_iou_threshold: float = 0.3

    # ── Swap model ───────────────────────────────────────────────────────
    swap_model_path: Optional[str] = None  # path to swap .onnx (inswapper or simswap)
    # If None, the pipeline will attempt to auto-detect inswapper_128.onnx
    embedding_converter_path: Optional[str] = None  # optional crossface converter for simswap

    # ── Enhancement ──────────────────────────────────────────────────────
    enable_face_enhancement: bool = True
    enhancement_model: str = "gfpgan"  # "gfpgan" or "codeformer_onnx"
    enhancement_weight: float = 0.7  # blend weight for enhanced face
    enhance_model_path: Optional[str] = None  # custom path to enhancement model

    # ── GPU / Performance ────────────────────────────────────────────────
    device_id: int = 0  # CUDA device ordinal
    batch_size: int = 4  # frames to prefetch
    use_fp16: bool = True
    pin_memory: bool = True
    num_io_workers: int = 2

    # ── Output quality ───────────────────────────────────────────────────
    output_codec: str = "libx264"
    output_quality: int = 18  # CRF value (lower = better quality)
    copy_audio: bool = True  # mux original audio into output

    # ── Blending ─────────────────────────────────────────────────────────
    blend_mode: str = "alpha"  # "seamless" (hybrid Poisson+alpha) or "alpha"
    mask_blur_kernel: int = 15  # Gaussian blur kernel size for softening mask edges
    mask_erode_pixels: int = 2  # erosion pixels to avoid boundary artifacts

    # ── Scene-cut detection ──────────────────────────────────────────────
    # Mean per-pixel difference threshold between consecutive frames.
    # When exceeded, the pipeline resets all temporal state (landmark
    # smoothing history, tracker tracks, temporal blend buffers) so that
    # stale data from the previous scene does not contaminate the new one.
    # 0.0 disables scene-cut detection.
    scene_cut_threshold: float = 35.0

    # ── Temporal smoothing ────────────────────────────────────────────────
    # Previous-frame weight for overlap-only temporal smoothing.
    # 0.0 disables it; small values such as 0.1-0.2 can damp residual shimmer.
    temporal_smooth_alpha: float = 0.0

    # ── Logging ──────────────────────────────────────────────────────────
    log_level: str = "INFO"
    log_file: Optional[str] = None

    # ── Diagnostics ──────────────────────────────────────────────────────
    enable_timers: bool = False  # Collect and report per-stage timing distribution

    def validate(self) -> list[str]:
        """Return a list of validation error messages (empty = OK)."""
        errors: list[str] = []
        if not self.input_video:
            errors.append("input_video is required")
        elif not Path(self.input_video).is_file():
            errors.append(f"input_video not found: {self.input_video}")
        if not self.output_video:
            errors.append("output_video is required")
        if self.engine not in ("swap", "loxiedit"):
            errors.append(
                f"Unknown engine '{self.engine}' (expected 'swap' or 'loxiedit')"
            )
        if len(self.characters) == 0:
            errors.append("At least one character mapping is required")
        if self.engine == "loxiedit":
            if len(self.characters) > 1:
                errors.append(
                    "Loxi-Edit engine replaces a single performer with one "
                    "reference character; provide exactly one --char mapping"
                )
            errors.extend(self._validate_loxiedit())
        elif len(self.characters) > 3:
            errors.append("Maximum of 3 character replacements supported")
        for i, ch in enumerate(self.characters):
            if self.engine != "loxiedit" and not ch.reference_paths:
                errors.append(
                    f"Character '{ch.source_label}' has no reference images "
                    f"(needed to identify the face in the video)"
                )
            for p in ch.reference_paths:
                if not Path(p).is_file():
                    errors.append(
                        f"Reference image not found for '{ch.source_label}': {p}"
                    )
            if not ch.portrait_paths:
                errors.append(
                    f"Character '{ch.source_label}' has no portrait images "
                    f"(the replacement {'character' if self.engine == 'loxiedit' else 'face'})"
                )
            for p in ch.portrait_paths:
                if not Path(p).is_file():
                    errors.append(
                        f"Portrait not found for '{ch.source_label}': {p}"
                    )
        return errors

    def _validate_loxiedit(self) -> list[str]:
        """Validate the Loxi-Edit backend paths and generation settings."""
        errors: list[str] = []
        repo = Path(self.loxiedit_repo) if self.loxiedit_repo else None
        if repo is None or not repo.is_dir():
            errors.append(
                "loxiedit_repo is required and must be a Loxi-Edit repository "
                f"directory: {self.loxiedit_repo!r}"
            )
        else:
            if not (repo / "eval_loxi_edit.py").is_file():
                errors.append(
                    f"eval_loxi_edit.py not found in loxiedit_repo: {repo}"
                )
            if not (repo / "replace.npz").is_file():
                errors.append(
                    f"replace.npz not found in loxiedit_repo: {repo}"
                )
        ckpt = Path(self.loxiedit_ckpt_dir) if self.loxiedit_ckpt_dir else None
        if ckpt is None or not ckpt.is_dir():
            errors.append(
                "loxiedit_ckpt_dir is required and must be a directory: "
                f"{self.loxiedit_ckpt_dir!r}"
            )
        else:
            for sub in ("high_noise_model", "low_noise_model"):
                if not (ckpt / sub).is_dir():
                    errors.append(
                        f"Missing Loxi-Edit checkpoint subdirectory "
                        f"'{sub}' in {ckpt}"
                    )
            if not (ckpt / "Wan2.1_VAE.pth").is_file():
                errors.append(
                    f"Missing Wan2.1_VAE.pth in loxiedit_ckpt_dir: {ckpt}"
                )
        for name, value in (
            ("loxiedit_height", self.loxiedit_height),
            ("loxiedit_width", self.loxiedit_width),
        ):
            if value <= 0 or value % 16 != 0:
                errors.append(
                    f"{name} must be a positive multiple of 16 "
                    f"(got {value})"
                )
        if (
            self.loxiedit_max_chunks is not None
            and self.loxiedit_max_chunks < 1
        ):
            errors.append(
                "loxiedit_max_chunks must be >= 1 when set "
                f"(got {self.loxiedit_max_chunks})"
            )
        return errors
