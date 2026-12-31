"""Tests for the Loxi-Edit backend (chararep/loxiedit.py) and its wiring.

Covers:
  * LoxiEditEngine path/character validation
  * build_command() command-line construction
  * run() subprocess execution, audio muxing, and failure handling
  * CharacterReplacementPipeline engine dispatch
  * CLI flag parsing and config plumbing in chararep.main
"""

import argparse
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from chararep.config import CharacterMapping, PipelineConfig
from chararep.loxiedit import (
    CKPT_SUBDIRS,
    CKPT_VAE,
    EVAL_SCRIPT,
    LoxiEditEngine,
    REPLACE_CONTEXT,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_loxiedit_setup(tmp_path, **cfg_kw):
    """Create a valid Loxi-Edit repo/ckpt/portrait layout and a PipelineConfig."""
    repo = tmp_path / "Loxi-Edit"
    repo.mkdir()
    (repo / EVAL_SCRIPT).write_text("# eval script stub\n")
    (repo / REPLACE_CONTEXT).write_bytes(b"")

    ckpt = tmp_path / "ckpt"
    for sub in CKPT_SUBDIRS:
        (ckpt / sub).mkdir(parents=True)
    (ckpt / CKPT_VAE).write_bytes(b"")

    video = tmp_path / "input.mp4"
    video.write_bytes(b"")
    portrait = tmp_path / "hero.jpg"
    portrait.write_bytes(b"")

    defaults = dict(
        engine="loxiedit",
        input_video=str(video),
        output_video=str(tmp_path / "output.mp4"),
        characters=[
            CharacterMapping(
                source_label="hero",
                reference_paths=[],
                portrait_paths=[str(portrait)],
            )
        ],
        loxiedit_repo=str(repo),
        loxiedit_ckpt_dir=str(ckpt),
    )
    defaults.update(cfg_kw)
    return PipelineConfig(**defaults), repo, ckpt, video, portrait


# ---------------------------------------------------------------------------
# LoxiEditEngine validation
# ---------------------------------------------------------------------------


class TestLoxiEditEngineValidation:
    def test_valid_setup(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path)
        engine = LoxiEditEngine(cfg)
        assert engine.reference_image == cfg.characters[0].portrait_paths[0]

    def test_missing_repo_dir(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path)
        cfg.loxiedit_repo = str(tmp_path / "nope")
        with pytest.raises(ValueError, match="loxiedit_repo is not a directory"):
            LoxiEditEngine(cfg)

    def test_missing_eval_script(self, tmp_path):
        cfg, repo, _, _, _ = _make_loxiedit_setup(tmp_path)
        (repo / EVAL_SCRIPT).unlink()
        with pytest.raises(ValueError, match=EVAL_SCRIPT):
            LoxiEditEngine(cfg)

    def test_missing_replace_context(self, tmp_path):
        cfg, repo, _, _, _ = _make_loxiedit_setup(tmp_path)
        (repo / REPLACE_CONTEXT).unlink()
        with pytest.raises(ValueError, match=REPLACE_CONTEXT):
            LoxiEditEngine(cfg)

    def test_missing_ckpt_dir(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path)
        cfg.loxiedit_ckpt_dir = str(tmp_path / "no_ckpt")
        with pytest.raises(ValueError, match="loxiedit_ckpt_dir is not a directory"):
            LoxiEditEngine(cfg)

    def test_missing_ckpt_subdir(self, tmp_path):
        cfg, _, ckpt, _, _ = _make_loxiedit_setup(tmp_path)
        import shutil

        shutil.rmtree(ckpt / "low_noise_model")
        with pytest.raises(ValueError, match="low_noise_model"):
            LoxiEditEngine(cfg)

    def test_missing_vae_file(self, tmp_path):
        cfg, _, ckpt, _, _ = _make_loxiedit_setup(tmp_path)
        (ckpt / CKPT_VAE).unlink()
        with pytest.raises(ValueError, match=CKPT_VAE):
            LoxiEditEngine(cfg)

    def test_multiple_characters_rejected(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path)
        cfg.characters.append(
            CharacterMapping(source_label="villain", portrait_paths=["x.jpg"])
        )
        with pytest.raises(ValueError, match="exactly one character"):
            LoxiEditEngine(cfg)

# ---------------------------------------------------------------------------
# build_command
# ---------------------------------------------------------------------------


class TestBuildCommand:
    def test_default_command(self, tmp_path):
        cfg, repo, ckpt, video, portrait = _make_loxiedit_setup(tmp_path)
        cfg.loxiedit_python = "loxipy"
        engine = LoxiEditEngine(cfg)
        cmd = engine.build_command()
        assert cmd[0] == "loxipy"
        assert cmd[1] == EVAL_SCRIPT
        assert cmd[cmd.index("--ckpt_dir") + 1] == str(ckpt)
        assert cmd[cmd.index("--video") + 1] == str(video)
        assert cmd[cmd.index("--image") + 1] == str(portrait)
        assert cmd[cmd.index("--height") + 1] == "832"
        assert cmd[cmd.index("--width") + 1] == "480"
        assert cmd[cmd.index("--output") + 1] == cfg.output_video
        assert "--once" in cmd
        assert "--max-chunks" not in cmd
        assert "--mxfp8" not in cmd
        assert "--fuse_qkv" not in cmd

    def test_default_python_is_sys_executable(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path)
        engine = LoxiEditEngine(cfg)
        assert engine.build_command()[0] == sys.executable

    def test_all_options(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(
            tmp_path,
            loxiedit_max_chunks=7,
            loxiedit_mxfp8=True,
            loxiedit_fuse_qkv=True,
            loxiedit_height=512,
            loxiedit_width=512,
        )
        engine = LoxiEditEngine(cfg)
        cmd = engine.build_command(output_path="gen.mp4")
        assert cmd[cmd.index("--max-chunks") + 1] == "7"
        assert "--mxfp8" in cmd
        assert "--fuse_qkv" in cmd
        assert cmd[cmd.index("--height") + 1] == "512"
        assert cmd[cmd.index("--width") + 1] == "512"
        assert cmd[cmd.index("--output") + 1] == "gen.mp4"


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------


def _fake_run_factory(tmp_output: Path, mux_returncode: int = 0):
    """subprocess.run side effect: create tmp output on the first call."""
    calls = []

    def _run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if len(calls) == 1:
            # generation call – simulate the model writing its output
            tmp_output.write_bytes(b"fake mp4")
            return subprocess.CompletedProcess(cmd, 0)
        return subprocess.CompletedProcess(
            cmd, mux_returncode, stdout="", stderr="boom"
        )

    return _run, calls


class TestRun:
    def test_run_with_audio_mux(self, tmp_path):
        cfg, repo, _, _, _ = _make_loxiedit_setup(tmp_path, copy_audio=True)
        engine = LoxiEditEngine(cfg)
        tmp_output = Path(cfg.output_video + ".loxiedit.tmp.mp4")
        fake_run, calls = _fake_run_factory(tmp_output)

        with patch("chararep.loxiedit.subprocess.run", side_effect=fake_run):
            stats = engine.run()

        assert len(calls) == 2  # generation + ffmpeg mux
        assert calls[0][1]["cwd"] == str(repo)
        assert calls[1][0][0] == "ffmpeg"
        assert stats["engine"] == "loxiedit"
        assert stats["faces_swapped"] == 1
        for key in ("frames_total", "frames_swapped", "elapsed_s", "fps"):
            assert key in stats
        assert not tmp_output.exists()  # tmp removed after successful mux

    def test_run_without_audio_renames(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(
            tmp_path, copy_audio=False, output_video=str(tmp_path / "out.mp4")
        )
        engine = LoxiEditEngine(cfg)
        tmp_output = Path(cfg.output_video + ".loxiedit.tmp.mp4")
        fake_run, calls = _fake_run_factory(tmp_output)

        with patch("chararep.loxiedit.subprocess.run", side_effect=fake_run):
            engine.run()

        assert len(calls) == 1  # no mux call
        assert Path(cfg.output_video).is_file()  # tmp renamed to final
    def test_generation_failure_raises(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path)
        engine = LoxiEditEngine(cfg)

        def _fail(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1)

        with patch("chararep.loxiedit.subprocess.run", side_effect=_fail):
            with pytest.raises(RuntimeError, match="exit code 1"):
                engine.run()

    def test_missing_output_file_raises(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path)
        engine = LoxiEditEngine(cfg)

        with patch(
            "chararep.loxiedit.subprocess.run",
            return_value=subprocess.CompletedProcess([], 0),
        ):
            with pytest.raises(RuntimeError, match="produced no output file"):
                engine.run()

    def test_mux_failure_falls_back_to_video_only(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path, copy_audio=True)
        engine = LoxiEditEngine(cfg)
        tmp_output = Path(cfg.output_video + ".loxiedit.tmp.mp4")
        fake_run, _ = _fake_run_factory(tmp_output, mux_returncode=1)

        with patch("chararep.loxiedit.subprocess.run", side_effect=fake_run):
            stats = engine.run()

        assert stats["engine"] == "loxiedit"
        # tmp file renamed to the final output on mux failure
        assert Path(cfg.output_video).is_file()

    def test_mux_timeout_falls_back_to_video_only(self, tmp_path):
        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path, copy_audio=True)
        engine = LoxiEditEngine(cfg)
        tmp_output = Path(cfg.output_video + ".loxiedit.tmp.mp4")

        def _run(cmd, **kwargs):
            if not kwargs.get("capture_output"):
                tmp_output.write_bytes(b"fake mp4")
                return subprocess.CompletedProcess(cmd, 0)
            raise subprocess.TimeoutExpired(cmd, 300)

        with patch("chararep.loxiedit.subprocess.run", side_effect=_run):
            stats = engine.run()

        assert stats["engine"] == "loxiedit"
        assert Path(cfg.output_video).is_file()


# ---------------------------------------------------------------------------
# Pipeline engine dispatch
# ---------------------------------------------------------------------------


class TestPipelineDispatch:
    def test_loxiedit_engine_skips_face_components(self, tmp_path):
        from chararep import pipeline as pipeline_mod
        from chararep.pipeline import CharacterReplacementPipeline

        cfg, _, _, _, _ = _make_loxiedit_setup(tmp_path)
        mock_engine = MagicMock()
        mock_engine.run.return_value = {"engine": "loxiedit", "frames_total": 3}

        with patch.object(pipeline_mod, "LoxiEditEngine", return_value=mock_engine):
            pipe = CharacterReplacementPipeline(cfg)
            assert pipe._loxiedit is mock_engine
            assert not hasattr(pipe, "_detector")

            stats = pipe.run()

        assert stats == {"engine": "loxiedit", "frames_total": 3}
        mock_engine.run.assert_called_once()

    def test_swap_engine_does_not_build_loxiedit(self):
        from chararep import pipeline as pipeline_mod
        from chararep.pipeline import CharacterReplacementPipeline

        cfg = PipelineConfig(engine="swap")
        mock_engine_cls = MagicMock()

        with patch.object(pipeline_mod, "LoxiEditEngine", mock_engine_cls), \
             patch.object(pipeline_mod, "log_gpu_info"), \
             patch.object(pipeline_mod, "warmup_cuda"), \
             patch.object(pipeline_mod, "gpu_mem_info", return_value=(0, 8)), \
             patch("chararep.pipeline.FaceDetector"), \
             patch("chararep.pipeline.FaceRecognizer"), \
             patch("chararep.pipeline.FaceSwapper"), \
             patch("chararep.pipeline.FaceEnhancer"), \
             patch("chararep.pipeline.FaceBlender"):
            pipe = CharacterReplacementPipeline(cfg)

        mock_engine_cls.assert_not_called()
        assert not hasattr(pipe, "_loxiedit")


# ---------------------------------------------------------------------------
# CLI plumbing
# ---------------------------------------------------------------------------


def _minimal_namespace(**kw):
    """Minimal argparse.Namespace compatible with _build_config_from_args."""
    defaults = dict(
        input_video="in.mp4",
        output_video="out.mp4",
        characters=[],
        similarity_threshold=0.5,
        swap_model_path=None,
        embedding_converter_path=None,
        detection_model="buffalo_l",
        detect_size=640,
        enhance=False,
        enhance_model="gfpgan",
        enhance_model_path=None,
        enhance_weight=0.7,
        batch_size=4,
        device=0,
        no_fp16=False,
        codec="libx264",
        crf=18,
        no_audio=False,
        blend_mode="alpha",
        mask_blur_kernel=15,
        mask_erode_pixels=2,
        verbose=False,
        log_file=None,
        timers=False,
        scene_cut_threshold=PipelineConfig.scene_cut_threshold,
    )
    defaults.update(kw)
    return argparse.Namespace(**defaults)


class TestCliPlumbing:
    def test_parse_args_defaults(self):
        from chararep.main import _parse_args

        with patch("sys.argv", ["chararep", "-i", "in.mp4", "-o", "out.mp4"]):
            args = _parse_args()
        assert args.engine == "swap"
        assert args.loxiedit_repo is None
        assert args.loxiedit_max_chunks is None
        assert args.loxiedit_mxfp8 is False

    def test_parse_args_loxiedit_flags(self):
        from chararep.main import _parse_args

        with patch("sys.argv", [
            "chararep", "-i", "in.mp4", "-o", "out.mp4",
            "--engine", "loxiedit",
            "--loxiedit-repo", "/repo",
            "--loxiedit-ckpt", "/ckpt",
            "--loxiedit-height", "512",
            "--loxiedit-width", "512",
            "--loxiedit-max-chunks", "5",
            "--loxiedit-python", "/usr/bin/python3.10",
            "--loxiedit-mxfp8",
            "--loxiedit-fuse-qkv",
        ]):
            args = _parse_args()
        assert args.engine == "loxiedit"
        assert args.loxiedit_repo == "/repo"
        assert args.loxiedit_ckpt == "/ckpt"
        assert args.loxiedit_height == 512
        assert args.loxiedit_width == 512
        assert args.loxiedit_max_chunks == 5
        assert args.loxiedit_python == "/usr/bin/python3.10"
        assert args.loxiedit_mxfp8 is True
        assert args.loxiedit_fuse_qkv is True

    def test_build_config_passes_loxiedit_fields(self):
        from chararep.main import _build_config_from_args

        args = _minimal_namespace(
            engine="loxiedit",
            loxiedit_repo="/repo",
            loxiedit_ckpt="/ckpt",
            loxiedit_height=512,
            loxiedit_width=512,
            loxiedit_max_chunks=5,
            loxiedit_python="/usr/bin/python3.10",
            loxiedit_mxfp8=True,
            loxiedit_fuse_qkv=True,
        )
        cfg = _build_config_from_args(args)
        assert cfg.engine == "loxiedit"
        assert cfg.loxiedit_repo == "/repo"
        assert cfg.loxiedit_ckpt_dir == "/ckpt"
        assert cfg.loxiedit_height == 512
        assert cfg.loxiedit_width == 512
        assert cfg.loxiedit_max_chunks == 5
        assert cfg.loxiedit_python == "/usr/bin/python3.10"
        assert cfg.loxiedit_mxfp8 is True
        assert cfg.loxiedit_fuse_qkv is True

    def test_build_config_tolerates_missing_attrs(self):
        """Hand-built Namespaces without loxiedit attrs must still work."""
        from chararep.main import _build_config_from_args

        cfg = _build_config_from_args(_minimal_namespace())
        assert cfg.engine == "swap"
        assert cfg.loxiedit_repo == ""
        assert cfg.loxiedit_ckpt_dir == ""
        assert cfg.loxiedit_height == 832
        assert cfg.loxiedit_width == 480
        assert cfg.loxiedit_max_chunks is None
        assert cfg.loxiedit_mxfp8 is False
        assert cfg.loxiedit_fuse_qkv is False