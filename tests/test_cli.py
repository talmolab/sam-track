"""Tests for sam-track CLI."""

import re
from pathlib import Path

from click.testing import CliRunner

from sam_track.cli import app


def strip_ansi(text: str) -> str:
    """Remove ANSI escape codes from text."""
    ansi_pattern = re.compile(r"\x1b\[[0-9;]*m")
    return ansi_pattern.sub("", text)


runner = CliRunner()


class TestVersion:
    """Tests for --version flag."""

    def test_version(self):
        """Test --version flag shows version."""
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "sam-track" in result.output


class TestTrackValidation:
    """Tests for track command validation."""

    def test_video_not_found(self, tmp_path: Path):
        """Test error when video file doesn't exist."""
        video_path = str(tmp_path / "nonexistent.mp4")
        result = runner.invoke(
            app, ["track", video_path, "--text", "mouse", "--out-bbox"]
        )
        assert result.exit_code != 0

    def test_no_prompt_specified(self, tmp_path: Path):
        """Test error when no prompt type is specified."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(app, ["track", str(video), "--out-bbox"])
        assert result.exit_code != 0
        assert "Must specify one of" in result.output

    def test_multiple_prompts_text_roi(self, tmp_path: Path):
        """Test error when multiple prompt types are specified."""
        video = tmp_path / "test.mp4"
        video.touch()
        roi = tmp_path / "rois.yml"
        roi.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--roi",
                str(roi),
                "--out-bbox",
            ],
        )
        assert result.exit_code != 0
        assert "Only one prompt type allowed" in result.output
        assert "--text" in result.output
        assert "--roi" in result.output

    def test_multiple_prompts_all_three(self, tmp_path: Path):
        """Test error when all three prompt types are specified."""
        video = tmp_path / "test.mp4"
        video.touch()
        roi = tmp_path / "rois.yml"
        roi.touch()
        pose = tmp_path / "labels.slp"
        pose.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--roi",
                str(roi),
                "--pose",
                str(pose),
                "--out-bbox",
            ],
        )
        assert result.exit_code != 0
        assert "Only one prompt type allowed" in result.output

    def test_no_output_specified(self, tmp_path: Path):
        """Test error when no output format is specified."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(app, ["track", str(video), "--text", "mouse"])
        assert result.exit_code != 0
        assert "Must specify at least one output" in result.output

    def test_out_pose_requires_pose(self, tmp_path: Path):
        """Test error when --out-pose is used without --pose."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            ["track", str(video), "--text", "mouse", "--out-pose"],
        )
        assert result.exit_code != 0
        assert "--out-pose is only valid with --pose" in result.output

    def test_anchor_requires_primary_prompt(self, tmp_path: Path):
        """Test error when --anchor is used without a primary prompt."""
        video = tmp_path / "test.mp4"
        video.touch()
        anchor = tmp_path / "masks.h5"
        anchor.touch()

        result = runner.invoke(
            app,
            ["track", str(video), "--anchor", str(anchor), "--out-bbox"],
        )
        assert result.exit_code != 0
        assert "--anchor requires a primary prompt" in result.output


class TestPoseOnlyOptions:
    """Tests for pose-specific options validation."""

    def test_remove_unmatched_requires_pose(self, tmp_path: Path):
        """Test --remove-unmatched requires --pose."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--remove-unmatched",
            ],
        )
        assert result.exit_code != 0
        assert "--remove-unmatched is only valid with --pose" in result.output

    def test_exclude_nodes_requires_pose(self, tmp_path: Path):
        """Test --exclude-nodes requires --pose."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--exclude-nodes",
                "tail",
            ],
        )
        assert result.exit_code != 0
        assert "--exclude-nodes is only valid with --pose" in result.output

    def test_filter_outputs_requires_pose(self, tmp_path: Path):
        """Test --filter-outputs requires --pose."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--filter-outputs",
            ],
        )
        assert result.exit_code != 0
        assert "--filter-outputs is only valid with --pose" in result.output

    def test_ignore_existing_tracks_requires_pose(self, tmp_path: Path):
        """Test --ignore-existing-tracks requires --pose."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--ignore-existing-tracks",
            ],
        )
        assert result.exit_code != 0
        assert "--ignore-existing-tracks is only valid with --pose" in result.output


class TestFrameRangeOptions:
    """Tests for frame range options."""

    def test_stop_max_frames_mutual_exclusivity(self, tmp_path: Path):
        """Test error when both --stop and --max-frames are specified."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--stop",
                "100",
                "--max-frames",
                "50",
            ],
        )
        assert result.exit_code != 0
        assert "mutually exclusive" in result.output

    def test_negative_start(self, tmp_path: Path):
        """Test error when --start is negative."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--start",
                "-1",
            ],
        )
        assert result.exit_code != 0
        assert "non-negative" in result.output

    def test_stop_less_than_start(self, tmp_path: Path):
        """Test error when --stop is less than --start."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--start",
                "50",
                "--stop",
                "30",
            ],
        )
        assert result.exit_code != 0
        assert "greater than" in result.output

    def test_stop_equals_start(self, tmp_path: Path):
        """Test error when --stop equals --start."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--start",
                "50",
                "--stop",
                "50",
            ],
        )
        assert result.exit_code != 0
        assert "greater than" in result.output

    def test_zero_max_frames(self, tmp_path: Path):
        """Test error when --max-frames is zero."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--max-frames",
                "0",
            ],
        )
        assert result.exit_code != 0
        assert "positive" in result.output

    def test_negative_max_frames(self, tmp_path: Path):
        """Test error when --max-frames is negative."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--max-frames",
                "-10",
            ],
        )
        assert result.exit_code != 0
        assert "positive" in result.output


class TestAuthCommand:
    """Tests for auth command."""

    def test_auth_help(self):
        """Test auth command help."""
        result = runner.invoke(app, ["auth", "--help"])
        assert result.exit_code == 0
        output = strip_ansi(result.output)
        assert "HuggingFace" in output
        assert "--token" in output

    def test_auth_shows_status(self):
        """Test auth command shows authentication status."""
        result = runner.invoke(app, ["auth"])
        output = result.output.lower()
        assert "authenticated" in output or "authentication" in output


class TestSystemCommand:
    """Tests for system command."""

    def test_system_help(self):
        """Test system command help."""
        result = runner.invoke(app, ["system", "--help"])
        assert result.exit_code == 0
        assert "system information" in result.output.lower() or "GPU" in result.output

    def test_system_shows_info(self):
        """Test system command shows system information."""
        result = runner.invoke(app, ["system"])
        assert result.exit_code == 0
        assert "sam-track version" in result.output
        assert "Python version" in result.output
        assert "PyTorch version" in result.output


class TestHelpText:
    """Tests for help text quality."""

    def test_main_help(self):
        """Test main help is informative."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        output = strip_ansi(result.output)
        assert "sam-track" in output.lower() or "SAM3" in output

    def test_track_help_has_option_groups(self):
        """Test track command help shows grouped options."""
        result = runner.invoke(app, ["track", "--help"])
        assert result.exit_code == 0
        output = strip_ansi(result.output)
        assert "Prompt" in output
        assert "Output" in output
        assert "--text" in output
        assert "--out-bbox" in output
        assert "--out-seg" in output
        assert "--out-pose" in output

    def test_track_help_examples(self):
        """Test track command includes usage examples."""
        result = runner.invoke(app, ["track", "--help"])
        assert result.exit_code == 0
        output = strip_ansi(result.output)
        assert "Examples" in output


class TestShortOptions:
    """Tests for short option aliases."""

    def test_short_options_available(self):
        """Test that short options are available."""
        result = runner.invoke(app, ["track", "--help"])
        output = strip_ansi(result.output)
        assert "-t" in output  # --text
        assert "-r" in output  # --roi
        assert "-p" in output  # --pose
        assert "-m" in output  # --masks
        assert "-b" in output  # --out-bbox
        assert "-s" in output  # --out-seg
        assert "-a" in output  # --anchor
        assert "-d" in output  # --device
        assert "-n" in output  # --max-frames
        assert "-q" in output  # --quiet


class TestOptArgOption:
    """Tests for optional-value output flags."""

    def test_out_bbox_flag_only(self, tmp_path: Path):
        """Test --out-bbox without value uses auto path."""
        video = tmp_path / "test.mp4"
        video.touch()

        # Will fail at tracking stage, but validation should pass
        result = runner.invoke(
            app,
            ["track", str(video), "--text", "mouse", "--out-bbox"],
        )
        # Should get past validation (fail in tracking, not in flag parsing)
        assert "Must specify" not in result.output

    def test_out_bbox_with_value(self, tmp_path: Path):
        """Test --out-bbox with explicit path."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "custom.json",
            ],
        )
        assert "Must specify" not in result.output

    def test_multiple_outputs_flag_only(self, tmp_path: Path):
        """Test --out-bbox --out-seg both as flags."""
        video = tmp_path / "test.mp4"
        video.touch()

        result = runner.invoke(
            app,
            [
                "track",
                str(video),
                "--text",
                "mouse",
                "--out-bbox",
                "--out-seg",
            ],
        )
        assert "Must specify" not in result.output
