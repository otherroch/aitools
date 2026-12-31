"""Loxi-Edit backend – video-level character replacement.

Loxi-Edit (Soul-AILab) is a 1.3B four-step autoregressive diffusion model
that replaces the performer in a driving video with the character from a
single reference image.  Unlike the frame-wise ONNX face-swap engine, it
regenerates whole frames and therefore requires its own runtime
environment (torch 2.8, xfuser, SageAttention, optional vLLM/TensorRT).

To keep those dependencies out of the chararep environment, this backend
executes the Loxi-Edit repository's own ``eval_loxi_edit.py`` entry point
as a subprocess (``--loxiedit-python`` selects the interpreter of the
Loxi-Edit conda environment).  After generation, the original audio track
is muxed back into the output with ffmpeg, mirroring
:mod:`chararep.video_io`.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from .config import PipelineConfig

logger = logging.getLogger(__name__)

#: Entry-point script inside the Loxi-Edit repository.
EVAL_SCRIPT = "eval_loxi_edit.py"

#: Checkpoint layout expected inside ``loxiedit_ckpt_dir``.
CKPT_SUBDIRS = ("high_noise_model", "low_noise_model")
CKPT_VAE = "Wan2.1_VAE.pth"


class LoxiEditEngine:
    """Drive the Soul-AILab/Loxi-Edit model through its eval script.

    Usage::

        cfg = PipelineConfig(engine="loxiedit", loxiedit_repo=..., ...)
        engine = LoxiEditEngine(cfg)
        stats = engine.run()
    """

    def __init__(self, cfg: PipelineConfig):
        self._cfg = cfg
        self._check_paths()

    # ── validation ──────────────────────────────────────────────────────

    def _check_paths(self) -> None:
        """Raise ``ValueError`` when the Loxi-Edit setup is incomplete."""
        repo = Path(self._cfg.loxiedit_repo)
        if not repo.is_dir():
            raise ValueError(
                f"loxiedit_repo is not a directory: {self._cfg.loxiedit_repo!r}"
            )
        if not (repo / EVAL_SCRIPT).is_file():
            raise ValueError(
                f"{EVAL_SCRIPT} not found in loxiedit_repo: {repo}"
            )
        ckpt = Path(self._cfg.loxiedit_ckpt_dir)
        if not ckpt.is_dir():
            raise ValueError(
                f"loxiedit_ckpt_dir is not a directory: "
                f"{self._cfg.loxiedit_ckpt_dir!r}"
            )
        for sub in CKPT_SUBDIRS:
            if not (ckpt / sub).is_dir():
                raise ValueError(
                    f"Missing Loxi-Edit checkpoint subdirectory "
                    f"'{sub}' in {ckpt}"
                )
        if not (ckpt / CKPT_VAE).is_file():
            raise ValueError(
                f"Missing {CKPT_VAE} in loxiedit_ckpt_dir: {ckpt}"
            )
        if len(self._cfg.characters) != 1:
            raise ValueError(
                "Loxi-Edit engine replaces a single performer with one "
                "reference character; provide exactly one character mapping"
            )

    # ── reference image ─────────────────────────────────────────────────

    @property
    def reference_image(self) -> str:
        """Path of the single reference image used for generation.

        Loxi-Edit conditions on one character image; the first portrait of
        the (single) character mapping is used.
        """
        return self._cfg.characters[0].portrait_paths[0]

    # ── command construction ────────────────────────────────────────────

    def build_command(self, output_path: Optional[str] = None) -> list[str]:
        """Return the ``eval_loxi_edit.py`` command line for this config."""
        cfg = self._cfg
        python = cfg.loxiedit_python or sys.executable
        cmd = [
            python,
            EVAL_SCRIPT,
            "--ckpt_dir", str(cfg.loxiedit_ckpt_dir),
            "--video", cfg.input_video,
            "--image", self.reference_image,
            "--height", str(cfg.loxiedit_height),
            "--width", str(cfg.loxiedit_width),
            "--output", str(output_path if output_path is not None else cfg.output_video),
        ]
        if cfg.loxiedit_max_chunks is not None:
            cmd += ["--max-chunks", str(cfg.loxiedit_max_chunks)]
        if cfg.loxiedit_mxfp8:
            cmd.append("--mxfp8")
        if cfg.loxiedit_fuse_qkv:
            cmd.append("--fuse_qkv")
        return cmd

    # ── execution ───────────────────────────────────────────────────────

    def run(self) -> dict:
        """Generate the replacement video and return pipeline-compatible stats."""
        cfg = self._cfg
        tmp_output = cfg.output_video + ".loxiedit.tmp.mp4"

        cmd = self.build_command(output_path=tmp_output)
        logger.info(
            "Loxi-Edit engine: running %s in %s", " ".join(cmd), cfg.loxiedit_repo
        )
        t0 = time.perf_counter()
        result = subprocess.run(
            cmd,
            cwd=str(cfg.loxiedit_repo),
        )
        elapsed = time.perf_counter() - t0
        if result.returncode != 0:
            raise RuntimeError(
                f"Loxi-Edit generation failed (exit code {result.returncode})"
            )
        if not Path(tmp_output).is_file():
            raise RuntimeError(
                f"Loxi-Edit generation produced no output file: {tmp_output}"
            )

        frames_total = self._count_frames(tmp_output)
        logger.info(
            "Loxi-Edit generation complete: %d frames in %.1fs (%.1f fps)",
            frames_total,
            elapsed,
            frames_total / elapsed if elapsed > 0 else 0.0,
        )

        if cfg.copy_audio:
            self._mux_audio(tmp_output)
        else:
            Path(tmp_output).rename(cfg.output_video)

        return {
            "engine": "loxiedit",
            "frames_total": frames_total,
            "frames_swapped": frames_total,
            "faces_swapped": len(cfg.characters),
            "elapsed_s": elapsed,
            "frames_detected": frames_total,
            "faces_identified": 0,
            "fps": frames_total / elapsed if elapsed > 0 else 0.0,
        }

    # ── helpers ─────────────────────────────────────────────────────────

    def _mux_audio(self, generated_path: str) -> None:
        """Mux the original audio into the generated video with ffmpeg."""
        logger.info("Muxing original audio into generated video...")
        cmd = [
            "ffmpeg",
            "-y",
            "-i", generated_path,
            "-i", self._cfg.input_video,
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-shortest",
            self._cfg.output_video,
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300
            )
        except subprocess.TimeoutExpired:
            logger.warning("Audio mux timed out – output will have no audio.")
            Path(generated_path).rename(self._cfg.output_video)
            return
        if result.returncode == 0:
            Path(generated_path).unlink(missing_ok=True)
            logger.info("Audio muxed successfully.")
        else:
            logger.warning(
                "Audio mux failed (output will have no audio): %s",
                result.stderr[-500:] if result.stderr else "",
            )
            # Fall back to video-only output
            Path(generated_path).rename(self._cfg.output_video)

    @staticmethod
    def _count_frames(video_path: str) -> int:
        """Best-effort frame count of a video file via OpenCV."""
        try:
            import cv2

            cap = cv2.VideoCapture(video_path)
            try:
                return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            finally:
                cap.release()
        except Exception:  # pragma: no cover – diagnostics only
            logger.warning("Could not count frames in %s", video_path)
            return 0