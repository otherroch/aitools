"""CLI entry point for the character replacement pipeline."""

import os

# Prevent OpenMP duplicate-library crash (conda + pip torch on Windows).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import dataclasses
import json
import logging
import math
import sys
from pathlib import Path

from .config import CharacterMapping, PipelineConfig
from .pipeline import CharacterReplacementPipeline


def _positive_int(value: str) -> int:
    """Argparse type that accepts only positive integers (>= 1)."""
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}")
    if n < 1:
        raise argparse.ArgumentTypeError(
            f"--batch must be a positive integer (>= 1), got {n}"
        )
    return n


def _unit_interval(value: str) -> float:
    """Argparse type for floats in the closed interval [0, 1]."""
    try:
        x = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}")
    if math.isnan(x):
        raise argparse.ArgumentTypeError(
            f"expected a value in [0, 1], got {x}"
        )
    if x < 0.0 or x > 1.0:
        raise argparse.ArgumentTypeError(
            f"expected a value in [0, 1], got {x}"
        )
    return x


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="chararep",
        description=(
            "Replace characters (faces) in a video with different identities.\n"
            "Requires an NVIDIA GPU with CUDA support (optimised for RTX 5090)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # Replace one character using a JSON config:
  chararep --config swap_config.json

  # Quick run — each --char takes a FIND folder and a REPLACE folder.
  # The FIND folder name becomes the character label.
  chararep -i input.mp4 -o output.mp4 \\
      --char originals/villain replacements/villain \\
      --char originals/hero replacements/hero

  Folder layout:
    originals/
      villain/             <- photos of the original "villain" face in the video
        screenshot1.jpg
        screenshot2.png
      hero/
        hero_frame.jpg
    replacements/
      villain/             <- photos of the new face to swap in for "villain"
        new_face1.jpg
      hero/
        new_hero.jpg

Config JSON format
------------------
  {
    "input_video": "input.mp4",
    "output_video": "output.mp4",
    "characters": [
      {
        "find": "originals/villain",
        "replace": "replacements/villain",
        "similarity_threshold": 0.5
      },
      {
        "find": "originals/hero",
        "replace": "replacements/hero"
      }
    ],
    "enable_face_enhancement": true,
    "device_id": 0
  }

Loxi-Edit engine
----------------
  # Video-level character replacement via the Soul-AILab Loxi-Edit
  # diffusion model.  Requires a Loxi-Edit repository checkout and
  # checkpoint directory, plus exactly one --char mapping (the first
  # REPLACE image is used as the reference character). The repo must
  # include eval_loxi_edit.py and replace.npz.
  chararep -i input.mp4 -o output.mp4 \
      --engine loxiedit \
      --char originals/performer replacements/anime_hero \
      --loxiedit-repo /path/to/Loxi-Edit \
      --loxiedit-ckpt /path/to/Loxi-Edit-checkpoint \
      --loxiedit-python /path/to/loxiedit-env/bin/python
""",
    )

    # ── I/O ──────────────────────────────────────────────────────────────
    p.add_argument("-i", "--input", dest="input_video", help="Input video path.")
    p.add_argument("-o", "--output", dest="output_video", help="Output video path.")
    p.add_argument(
        "--config",
        dest="config_file",
        help="JSON config file (overrides all other args).",
    )

    # ── Characters ───────────────────────────────────────────────────────
    p.add_argument(
        "--char",
        dest="characters",
        action="append",
        default=[],
        nargs=2,
        metavar=("FIND_FOLDER", "REPLACE_FOLDER"),
        help=(
            "A pair of folders: the first contains images of the original "
            "face to find in the video, the second contains images of the "
            "new face to swap in.  The FIND folder name is used as the "
            "character label.  Repeat up to 3 times."
        ),
    )
    p.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.5,
        help="Cosine-similarity threshold for identity matching (default: 0.5).",
    )

    # ── Model paths ──────────────────────────────────────────────────────
    p.add_argument(
        "--swap-model-path",
        default=None,
        help=(
            "Path to the face-swap ONNX model. "
            "Supports inswapper_128.onnx (default, auto-detected) and "
            "SimSwap models such as simswap_256.onnx or "
            "simswap_unofficial_512.onnx. "
            "The model family is detected automatically from the filename."
        ),
    )
    p.add_argument(
        "--embedding-converter-path",
        default=None,
        help=(
            "Optional path to the SimSwap embedding converter ONNX model "
            "(e.g. crossface_simswap.onnx). "
            "Only used with SimSwap models; improves identity fidelity. "
            "If omitted, the raw ArcFace embedding is used directly."
        ),
    )
    p.add_argument(
        "--detection-model",
        default="buffalo_l",
        help=(
            "Face detection backend and model. "
            "Use 'dlib', 'hog', or 'cnn' for the dlib backend; "
            "any other value (e.g. 'buffalo_l', 'buffalo_sc') selects "
            "an InsightFace model pack (default: buffalo_l)."
        ),
    )
    p.add_argument(
        "--detect-size",
        type=int,
        default=640,
        metavar="N",
        help="Detection resolution: frame is resized to NxN before RetinaFace runs (default: 640). Try 1024 for better landmark precision on HD video.",
    )

    # ── Engine selection ────────────────────────────────────────────────
    p.add_argument(
        "--engine",
        choices=["swap", "loxiedit"],
        default=PipelineConfig.engine,
        help=(
            f"Character-replacement backend (default: {PipelineConfig.engine}). "
            "'swap' runs the frame-wise ONNX face-swap pipeline. "
            "'loxiedit' delegates the whole video to the Soul-AILab Loxi-Edit "
            "autoregressive diffusion model (video-level character "
            "replacement driven by a single reference image); requires "
            "--loxiedit-repo and --loxiedit-ckpt and exactly one --char."
        ),
    )

    # ── Loxi-Edit backend ───────────────────────────────────────────────
    p.add_argument(
        "--loxiedit-repo",
        default=None,
        help=(
            "Path to a Soul-AILab/Loxi-Edit repository checkout "
            "(must contain eval_loxi_edit.py and replace.npz).  Required with "
            "--engine loxiedit."
        ),
    )
    p.add_argument(
        "--loxiedit-ckpt",
        default=None,
        help=(
            "Path to the Loxi-Edit checkpoint directory (must contain "
            "high_noise_model/, low_noise_model/ and Wan2.1_VAE.pth).  "
            "Required with --engine loxiedit."
        ),
    )
    p.add_argument(
        "--loxiedit-height",
        type=int,
        default=PipelineConfig.loxiedit_height,
        help=(
            "Generation height in pixels, multiple of 16 "
            f"(default: {PipelineConfig.loxiedit_height})."
        ),
    )
    p.add_argument(
        "--loxiedit-width",
        type=int,
        default=PipelineConfig.loxiedit_width,
        help=(
            "Generation width in pixels, multiple of 16 "
            f"(default: {PipelineConfig.loxiedit_width})."
        ),
    )
    p.add_argument(
        "--loxiedit-max-chunks",
        type=int,
        default=None,
        help=(
            "Stop Loxi-Edit generation after N latent chunks "
            "(default: process the full driving video)."
        ),
    )
    p.add_argument(
        "--loxiedit-python",
        default=None,
        help=(
            "Python interpreter of the Loxi-Edit environment "
            "(default: the current interpreter).  Point this at the "
            "conda env created from the Loxi-Edit requirements.txt."
        ),
    )
    p.add_argument(
        "--loxiedit-mxfp8",
        action="store_true",
        help="Use the MXFP8 GEMM path (passes --mxfp8 to eval_loxi_edit.py).",
    )
    p.add_argument(
        "--loxiedit-fuse-qkv",
        action="store_true",
        help="Fuse self-attention QKV projections (passes --fuse_qkv).",
    )

    # ── Enhancement ──────────────────────────────────────────────────────
    p.add_argument(
        "--enhance",
        action="store_true",
        help="Enable GFPGAN face enhancement.",
    )
    p.add_argument(
        "--enhance-model",
        choices=["gfpgan", "codeformer_onnx"],
        default="gfpgan",
        help=(
            "Enhancement backend (default: gfpgan). "
            "'codeformer_onnx' runs a CodeFormer ONNX model via "
            "ONNX Runtime with CUDA, sharing the GPU path used by "
            "the rest of the pipeline and avoiding PyTorch overhead."
        ),
    )
    p.add_argument(
        "--enhance-model-path",
        default=None,
        help=(
            "Path to the enhancement model file. "
            "For gfpgan this defaults to ~/.gfpgan/weights/GFPGANv1.4.pth. "
            "For codeformer_onnx this is **required** (e.g. codeformer.onnx)."
        ),
    )
    p.add_argument(
        "--enhance-weight",
        type=float,
        default=0.7,
        help="Enhancement blend weight 0-1 (default: 0.7).",
    )

    # ── GPU / performance ────────────────────────────────────────────────
    p.add_argument(
        "--batch",
        type=_positive_int,
        default=4,
        dest="batch_size",
        help=(
            "Number of frames to process in parallel (default: 4). "
            "When greater than 1, the pipeline detects faces sequentially "
            "but runs swap/blend/enhance in a thread pool with this many "
            "workers.  Set to 1 for fully sequential processing."
        ),
    )
    p.add_argument(
        "--device",
        type=int,
        default=0,
        help="CUDA device ID (default: 0).",
    )
    p.add_argument(
        "--no-fp16",
        action="store_true",
        help="Disable FP16 (use FP32 everywhere).",
    )

    # ── Output quality ───────────────────────────────────────────────────
    p.add_argument(
        "--codec",
        default="libx264",
        help="Output video codec (default: libx264).",
    )
    p.add_argument(
        "--crf",
        type=int,
        default=18,
        help="CRF quality value, lower = better (default: 18).",
    )
    p.add_argument(
        "--no-audio",
        action="store_true",
        help="Do not copy audio from the original video.",
    )

    # ── Blending ─────────────────────────────────────────────────────────
    p.add_argument(
        "--blend-mode",
        choices=["seamless", "alpha"],
        default=PipelineConfig.blend_mode,
        help=(
            f"Blending strategy (default: {PipelineConfig.blend_mode}). "
            "'alpha' uses a soft mask and is faster and more predictable, "
            "often good when colors/lighting already match reasonably well. "
            "'seamless' uses Poisson cloning to better match lighting and color "
            "with the background, which can look more natural but is slower and "
            "may produce artifacts on extreme lighting or high-contrast edges."
        ),
    )
    p.add_argument(
        "--blender-blur",
        type=int,
        default=PipelineConfig.mask_blur_kernel,
        dest="mask_blur_kernel",
        help=(
            "Gaussian blur kernel size for softening mask edges before blending. "
            "Higher values produce smoother transitions but may lose detail; "
            "lower values keep sharper edges but may leave visible seams. "
            f"0 disables blurring (default: {PipelineConfig.mask_blur_kernel})."
        ),
    )
    p.add_argument(
        "--blender-erode",
        type=int,
        default=PipelineConfig.mask_erode_pixels,
        dest="mask_erode_pixels",
        help=(
            "Pixels to erode from mask to avoid boundary artifacts "
            f"(default: {PipelineConfig.mask_erode_pixels})."
        ),
    )
    p.add_argument(
        "--temporal-smooth-alpha",
        type=_unit_interval,
        default=0.0,
        help=(
            "Previous-frame weight for overlap-only temporal smoothing. "
            "0 disables it; small values like 0.1-0.2 can reduce residual shimmer."
        ),
    )
    p.add_argument(
        "--scene-cut-threshold",
        type=float,
        default=PipelineConfig.scene_cut_threshold,
        help=(
            "Mean per-pixel grayscale difference between consecutive frames "
            "above which a scene cut is declared and all temporal state "
            "(landmark smoothing, tracker tracks, blend buffers) is reset. "
            f"0 disables scene-cut detection (default: {PipelineConfig.scene_cut_threshold})."
        ),
    )

    # ── Logging ──────────────────────────────────────────────────────────
    p.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    p.add_argument(
        "--log-file",
        default=None,
        help="Write log to a file in addition to stderr.",
    )

    # ── Diagnostics ──────────────────────────────────────────────────────
    p.add_argument(
        "--timers",
        action="store_true",
        help=(
            "Collect cumulative timing for each pipeline stage and report "
            "the percentage distribution when processing completes."
        ),
    )    
    p.add_argument(
        "--dump-config",
        action="store_true",
        help="Print the resolved pipeline configuration as JSON before running.",
    )
    return p.parse_args()


def _scan_image_dir(folder: str, kind: str) -> list[str]:
    """Return sorted image paths from a folder, or exit on error."""
    _IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    p = Path(folder)
    if not p.is_dir():
        print(f"ERROR: {kind} path is not a directory: {folder}", file=sys.stderr)
        sys.exit(1)

    paths = sorted(
        str(f) for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in _IMAGE_EXTS
    )
    if not paths:
        print(
            f"ERROR: no images found in {kind} folder: {folder}",
            file=sys.stderr,
        )
        sys.exit(1)

    return paths


def _build_config_from_args(args: argparse.Namespace) -> PipelineConfig:
    """Construct a PipelineConfig from CLI arguments."""

    temporal_smooth_alpha = getattr(
        args,
        "temporal_smooth_alpha",
        PipelineConfig.temporal_smooth_alpha,
    )
    if (
        not isinstance(temporal_smooth_alpha, (int, float))
        or isinstance(temporal_smooth_alpha, bool)
    ):
        temporal_smooth_alpha = PipelineConfig.temporal_smooth_alpha

    characters: list[CharacterMapping] = []
    for find_folder, replace_folder in args.characters:
        label = Path(find_folder).name
        ref_paths = _scan_image_dir(find_folder, "find")
        portrait_paths = _scan_image_dir(replace_folder, "replace")
        characters.append(
            CharacterMapping(
                source_label=label,
                reference_paths=ref_paths,
                portrait_paths=portrait_paths,
                similarity_threshold=args.similarity_threshold,
            )
        )

    return PipelineConfig(
        input_video=args.input_video or "",
        output_video=args.output_video or "",
        characters=characters,
        engine=getattr(args, "engine", PipelineConfig.engine),
        loxiedit_repo=getattr(args, "loxiedit_repo", None) or "",
        loxiedit_ckpt_dir=getattr(args, "loxiedit_ckpt", None) or "",
        loxiedit_height=getattr(args, "loxiedit_height", PipelineConfig.loxiedit_height),
        loxiedit_width=getattr(args, "loxiedit_width", PipelineConfig.loxiedit_width),
        loxiedit_max_chunks=getattr(args, "loxiedit_max_chunks", None),
        loxiedit_python=getattr(args, "loxiedit_python", None),
        loxiedit_mxfp8=getattr(args, "loxiedit_mxfp8", False),
        loxiedit_fuse_qkv=getattr(args, "loxiedit_fuse_qkv", False),
        detection_model=args.detection_model,
        detection_size=(args.detect_size, args.detect_size),
        swap_model_path=args.swap_model_path,
        embedding_converter_path=args.embedding_converter_path,
        enable_face_enhancement=args.enhance,
        enhancement_model=args.enhance_model,
        enhance_model_path=args.enhance_model_path,
        enhancement_weight=args.enhance_weight,
        device_id=args.device,
        batch_size=args.batch_size,
        use_fp16=not args.no_fp16,
        output_codec=args.codec,
        output_quality=args.crf,
        copy_audio=not args.no_audio,
        blend_mode=args.blend_mode,
        mask_blur_kernel=args.mask_blur_kernel,
        mask_erode_pixels=args.mask_erode_pixels,
        temporal_smooth_alpha=float(temporal_smooth_alpha),
        scene_cut_threshold=float(args.scene_cut_threshold),
        log_level="DEBUG" if args.verbose else "INFO",
        log_file=args.log_file,
        enable_timers=args.timers,
    )


def _build_config_from_json(path: str) -> PipelineConfig:
    """Load a PipelineConfig from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    characters: list[CharacterMapping] = []
    for ch in data.pop("characters", []):
        if "find" in ch and "replace" in ch:
            find_folder = ch.pop("find")
            replace_folder = ch.pop("replace")
            label = ch.pop("label", Path(find_folder).name)
            ref_paths = _scan_image_dir(find_folder, "find")
            portrait_paths = _scan_image_dir(replace_folder, "replace")
            threshold = ch.pop("similarity_threshold", 0.5)
            characters.append(
                CharacterMapping(
                    source_label=label,
                    reference_paths=ref_paths,
                    portrait_paths=portrait_paths,
                    similarity_threshold=threshold,
                )
            )
        else:
            # Explicit paths lists
            if "label" in ch:
                ch.setdefault("source_label", ch.pop("label"))
            characters.append(CharacterMapping(**ch))

    return PipelineConfig(characters=characters, **data)


def _setup_logging(cfg: PipelineConfig) -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if cfg.log_file:
        handlers.append(logging.FileHandler(cfg.log_file, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def main() -> None:
    args = _parse_args()

    # Build configuration
    if args.config_file:
        cfg = _build_config_from_json(args.config_file)
    else:
        cfg = _build_config_from_args(args)

    _setup_logging(cfg)
    logger = logging.getLogger("chararep")

    # Validate
    errors = cfg.validate()
    if errors:
        for e in errors:
            logger.error("Config error: %s", e)
        sys.exit(1)

    logger.debug("Pipeline configuration: %s", cfg)

    if args.dump_config:
        print(json.dumps(dataclasses.asdict(cfg), indent=2))

    # Run pipeline
    pipeline = CharacterReplacementPipeline(cfg)
    stats = pipeline.run()

    # Summary
    logger.info("=" * 60)
    logger.info("Done!  Output: %s", cfg.output_video)
    logger.info(
        "Processed %d frames in %.1fs (%.1f fps)",
        stats["frames_total"],
        stats["elapsed_s"],
        stats["fps"],
    )
    logger.info(
        "Frames with swaps: %d  |  Total faces swapped: %d",
        stats["frames_swapped"],
        stats["faces_swapped"],
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
