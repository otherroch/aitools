#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
videsc – Unified Video Description CLI

Supports two description modes:

  WD14 mode (default):
    Fast, tag-based descriptions using the WD14 ONNX tagger.
    Requires --input-dir or --youtube-url.

  VL mode (--vl):
    Rich, natural-language descriptions using a Qwen3-VL vision-language
    model (or its Qwen3-Omni multimodal variant, Qwen3.8 model, Qwen3.5
    model, Gemma 4, or Qwen 4.0).
    Requires --video, --videos, --indir, or --filelist.
"""

import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("videsc")


def main(argv: list[str] | None = None) -> int:
    from videsc.cli.args import parse_args

    args = parse_args(argv)

    logging.getLogger().setLevel(getattr(logging, getattr(args, "log_level", "INFO")))
    logger.debug("videsc starting  vl=%s  vllm=%s  log_level=%s", args.vl, args.vllm, getattr(args, "log_level", "INFO"))

    if args.vllm:
        return _run_vllm(args)
    if args.vl:
        return _run_vl(args)
    return _run_wd14(args)


def _run_vllm(args) -> int:
    """Run video description via a remote vLLM server."""
    import tempfile
    import shutil
    from pathlib import Path
    from videsc.pipeline.vllm_runner import run_single_video_vllm, run_batch_vllm

    is_batch = bool(args.videos or args.indir or getattr(args, "filelist", None))

    logger.debug("_run_vllm: is_batch=%s  host=%s  port=%d  model=%s",
                 is_batch, args.vllm_host, args.vllm_port, args.vllm_model)

    if is_batch:
        return run_batch_vllm(args)

    # Handle YouTube URL: download to a temp dir and set args.video
    tmp_dir = None
    if args.youtube_url:
        from videsc.describe import _download_youtube_video

        if not args.youtube_api_key:
            logger.error("videsc: --youtube-url requires --youtube-api-key")
            return 1

        if not args.outdir and args.output_dir:
            args.outdir = str(args.output_dir)

        tmp_dir = Path(tempfile.mkdtemp(prefix="videsc_yt_"))
        logger.info("Downloading YouTube video %s …", args.youtube_url)
        video_path = _download_youtube_video(args.youtube_url, tmp_dir)
        if video_path is None:
            logger.error("Failed to download YouTube video: %s", args.youtube_url)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return 1
        args.video = video_path

        if getattr(args, "save_video", None) is not None:
            dest = Path(args.save_video)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(video_path, dest)
            logger.info("Saved video to %s", dest)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return 0

    if not args.video:
        logger.error("videsc --vllm: --video or --youtube-url is required for single-video mode")
        return 1

    try:
        return run_single_video_vllm(args)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_vl(args) -> int:
    """Run Qwen3-VL / Qwen3.8 / Qwen3-Omni / Qwen3.5 / Gemma 4 / Qwen 4.0 vision-language pipeline."""
    import tempfile
    import shutil
    from pathlib import Path
    from videsc.model.loader import (
        load_model_and_processor,
        load_omni_model_and_processor,
        load_qwen38_model_and_processor,
        load_qwen35_model_and_processor,
        load_gemma4_model_and_processor,
        load_qwen4_model_and_processor,
    )
    from videsc.pipeline.runner import run_batch, run_single_video, run_single_video_gemma4

    print("args: ", str(args))
    is_batch = bool(args.videos or args.indir or getattr(args, "filelist", None))

    logger.debug("_run_vl: is_batch=%s  omni=%s  qwen38=%s  qwen35=%s  gemma4=%s  qwen4=%s",
                 is_batch, getattr(args, "omni", None), getattr(args, "qwen38", None),
                 getattr(args, "qwen35", None), getattr(args, "gemma4", None),
                 getattr(args, "qwen4", None))

    if is_batch:
        return run_batch(args)

    # Handle YouTube URL: download to a temp dir and set args.video
    tmp_dir = None
    if args.youtube_url:
        from videsc.describe import _download_youtube_video

        if not args.youtube_api_key:
            logger.error("videsc: --youtube-url requires --youtube-api-key")
            return 1

        # In VL + YouTube mode, honour --output-dir as fallback for --outdir
        # so the description isn't written into (and deleted with) the temp dir.
        if not args.outdir and args.output_dir:
            args.outdir = str(args.output_dir)

        tmp_dir = Path(tempfile.mkdtemp(prefix="videsc_yt_"))
        logger.info("Downloading YouTube video %s …", args.youtube_url)
        video_path = _download_youtube_video(args.youtube_url, tmp_dir)
        if video_path is None:
            logger.error("Failed to download YouTube video: %s", args.youtube_url)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return 1
        args.video = video_path

        # If --save-video was requested, save and exit immediately.
        if args.save_video is not None:
            dest = Path(args.save_video)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(video_path, dest)
            logger.info("Saved video to %s", dest)
            shutil.rmtree(tmp_dir, ignore_errors=True)
            return 0

    try:
        if args.omni:
            model, processor = load_omni_model_and_processor(args)
        elif args.qwen38:
            model, processor = load_qwen38_model_and_processor(args)
        elif args.qwen35:
            model, processor = load_qwen35_model_and_processor(args)
        elif getattr(args, "gemma4", False):
            model, processor = load_gemma4_model_and_processor(args)
            return run_single_video_gemma4(args, model, processor)
        elif getattr(args, "qwen4", False):
            model, processor = load_qwen4_model_and_processor(args)
        else:
            model, processor = load_model_and_processor(args)
        return run_single_video(args, model, processor)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_wd14(args) -> int:
    """Run WD14 tagger pipeline."""
    logger.debug(
        "_run_wd14: input_dir=%s  youtube_url=%s  every_n=%s  max_frames=%s",
        getattr(args, "input_dir", None),
        getattr(args, "youtube_url", None),
        getattr(args, "every_n", None),
        getattr(args, "max_frames", None),
    )
    if not args.input_dir and not args.youtube_url:
        logger.error(
            "videsc: one of --input-dir or --youtube-url is required "
            "(or pass --vl to use the Qwen3-VL mode)"
        )
        return 1

    if args.youtube_url and not args.youtube_api_key:
        logger.error("videsc: --youtube-url requires --youtube-api-key")
        return 1

    if args.youtube_url:
        # If --save-video was requested, download, save, and exit immediately.
        if args.save_video is not None:
            import tempfile
            import shutil
            from pathlib import Path
            from videsc.describe import _download_youtube_video

            tmp_dir = Path(tempfile.mkdtemp(prefix="videsc_yt_"))
            try:
                logger.info("Downloading YouTube video %s …", args.youtube_url)
                video_path = _download_youtube_video(args.youtube_url, tmp_dir)
                if video_path is None:
                    logger.error("Failed to download YouTube video: %s", args.youtube_url)
                    return 1
                dest = Path(args.save_video)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(video_path, dest)
                logger.info("Saved video to %s", dest)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            return 0

        from videsc.describe import describe_youtube

        logger.info("videsc: processing YouTube video %s", args.youtube_url)
        stats = describe_youtube(
            args.youtube_url,
            args.youtube_api_key,
            output_dir=args.output_dir,
            every_n=args.every_n,
            max_frames=args.max_frames,
            prefix=args.prefix,
            threshold=args.threshold,
            model_repo=args.model_repo,
            include_ratings=args.include_ratings,
            skip_existing=not args.no_skip_existing,
        )
    else:
        from videsc.describe import describe_folder

        logger.info("videsc: processing videos in %s", args.input_dir)
        stats = describe_folder(
            args.input_dir,
            output_dir=args.output_dir,
            every_n=args.every_n,
            max_frames=args.max_frames,
            prefix=args.prefix,
            threshold=args.threshold,
            model_repo=args.model_repo,
            include_ratings=args.include_ratings,
            skip_existing=not args.no_skip_existing,
        )

    logger.info(
        "videsc: %d described, %d skipped",
        stats["described"],
        stats["skipped"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
