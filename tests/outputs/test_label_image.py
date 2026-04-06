"""Tests for LabelImageOutput."""

import numpy as np
import pytest
import sleap_io as sio

from sam_track.outputs.label_image import LabelImageOutput
from sam_track.tracker import TrackingResult


@pytest.fixture
def sample_result():
    """Create a sample TrackingResult for testing."""
    masks = np.zeros((2, 100, 100), dtype=bool)
    masks[0, 10:50, 10:50] = True  # Object 0: square in top-left
    masks[1, 60:90, 60:90] = True  # Object 1: square in bottom-right
    return TrackingResult(
        frame_idx=0,
        object_ids=np.array([0, 1]),
        masks=masks,
        boxes=np.array([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 90.0, 90.0]]),
        scores=np.array([0.95, 0.88]),
    )


@pytest.fixture
def sample_result_frame_5():
    """Create a sample TrackingResult for frame 5."""
    masks = np.zeros((1, 100, 100), dtype=bool)
    masks[0, 20:60, 20:60] = True
    return TrackingResult(
        frame_idx=5,
        object_ids=np.array([0]),
        masks=masks,
        boxes=np.array([[20.0, 20.0, 60.0, 60.0]]),
        scores=np.array([0.92]),
    )


@pytest.fixture
def empty_result():
    """Create an empty TrackingResult."""
    return TrackingResult(
        frame_idx=10,
        object_ids=np.array([], dtype=np.int64),
        masks=np.zeros((0, 100, 100), dtype=bool),
        boxes=np.zeros((0, 4)),
        scores=np.array([]),
    )


class TestLabelImageOutput:
    """Tests for LabelImageOutput."""

    def test_creates_file(self, tmp_path, sample_result):
        """Test that finalize creates the output file."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        ) as writer:
            writer.add_result(sample_result)

        assert output_path.exists()

    def test_creates_parent_dirs(self, tmp_path, sample_result):
        """Test that writer creates parent directories."""
        output_path = tmp_path / "subdir" / "nested" / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        ) as writer:
            writer.add_result(sample_result)

        assert output_path.exists()

    def test_single_result(self, tmp_path, sample_result):
        """Test writing a single result and reading it back."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        ) as writer:
            writer.add_result(sample_result)

        labels = sio.load_slp(str(output_path))
        assert len(labels.label_images) == 1

        li = labels.label_images[0]
        assert li.frame_idx == 0
        assert li.n_objects == 2

    def test_multiple_frames(self, tmp_path, sample_result, sample_result_frame_5):
        """Test writing multiple frames."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        ) as writer:
            writer.add_result(sample_result)
            writer.add_result(sample_result_frame_5)

        labels = sio.load_slp(str(output_path))
        assert len(labels.label_images) == 2

        frame_indices = [li.frame_idx for li in labels.label_images]
        assert 0 in frame_indices
        assert 5 in frame_indices

    def test_empty_result(self, tmp_path, empty_result, sample_result):
        """Test handling of empty results (no objects)."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        ) as writer:
            writer.add_result(sample_result)  # Need at least one frame
            writer.add_result(empty_result)  # Empty frame should be skipped

        labels = sio.load_slp(str(output_path))
        # Empty frame should not create a label image
        assert len(labels.label_images) == 1

    def test_masks_roundtrip(self, tmp_path):
        """Test that specific mask patterns survive write/read."""
        masks = np.zeros((2, 50, 50), dtype=bool)
        masks[0, 0:25, 0:25] = True  # Top-left quadrant
        masks[1, 25:50, 25:50] = True  # Bottom-right quadrant

        result = TrackingResult(
            frame_idx=0,
            object_ids=np.array([0, 1]),
            masks=masks,
            boxes=np.array([[0.0, 0.0, 25.0, 25.0], [25.0, 25.0, 50.0, 50.0]]),
            scores=np.array([0.9, 0.8]),
        )

        output_path = tmp_path / "output.slp"
        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=50,
            video_height=50,
        ) as writer:
            writer.add_result(result)

        # Read back and verify
        labels = sio.load_slp(str(output_path))
        li = labels.label_images[0]

        # label_id 1 = obj_id 0 (top-left), label_id 2 = obj_id 1 (bottom-right)
        mask_0 = (li.data == 1)
        mask_1 = (li.data == 2)

        assert mask_0[0, 0] == True  # noqa: E712
        assert mask_0[49, 49] == False  # noqa: E712
        assert mask_1[49, 49] == True  # noqa: E712
        assert mask_1[0, 0] == False  # noqa: E712

        # Verify exact pixel counts
        assert mask_0.sum() == 25 * 25
        assert mask_1.sum() == 25 * 25

    def test_label_ids_stable(self, tmp_path):
        """Test that the same obj_id always maps to the same label_id."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=50,
            video_height=50,
        ) as writer:
            for frame_idx in range(3):
                masks = np.zeros((2, 50, 50), dtype=bool)
                masks[0, 0:10, 0:10] = True
                masks[1, 20:30, 20:30] = True
                result = TrackingResult(
                    frame_idx=frame_idx,
                    object_ids=np.array([3, 7]),  # Non-sequential IDs
                    masks=masks,
                    boxes=np.zeros((2, 4)),
                    scores=np.array([0.9, 0.8]),
                )
                writer.add_result(result)

        labels = sio.load_slp(str(output_path))
        for li in labels.label_images:
            # obj_id 3 -> label_id 4, obj_id 7 -> label_id 8
            assert 4 in li.label_ids
            assert 8 in li.label_ids

    def test_apply_track_name_mapping(self, tmp_path, sample_result):
        """Test applying track name mapping before finalize."""
        output_path = tmp_path / "output.slp"

        writer = LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        )
        writer.add_result(sample_result)
        writer.apply_track_name_mapping({0: "mouse_left", 1: "mouse_right"})
        writer.finalize()

        labels = sio.load_slp(str(output_path))
        track_names = {t.name for t in labels.tracks}
        assert "mouse_left" in track_names
        assert "mouse_right" in track_names

    def test_scores_preserved(self, tmp_path, sample_result):
        """Test that confidence scores are preserved."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        ) as writer:
            writer.add_result(sample_result)

        labels = sio.load_slp(str(output_path))
        li = labels.label_images[0]

        # Check scores via objects dict
        scores = []
        for label_id in sorted(li.label_ids):
            info = li.objects[label_id]
            scores.append(info.score)

        assert len(scores) == 2
        assert np.isclose(scores[0], 0.95)
        assert np.isclose(scores[1], 0.88)

    def test_context_manager(self, tmp_path, sample_result):
        """Test context manager properly finalizes."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        ) as writer:
            writer.add_result(sample_result)

        # File should be readable after context exit
        labels = sio.load_slp(str(output_path))
        assert len(labels.label_images) == 1

    def test_finalize_returns_labels(self, tmp_path, sample_result):
        """Test that finalize returns the Labels object."""
        output_path = tmp_path / "output.slp"

        writer = LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        )
        writer.add_result(sample_result)
        labels = writer.finalize()

        assert isinstance(labels, sio.Labels)
        assert len(labels.label_images) == 1

    def test_double_finalize(self, tmp_path, sample_result):
        """Test that calling finalize twice doesn't raise."""
        output_path = tmp_path / "output.slp"

        writer = LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        )
        writer.add_result(sample_result)
        labels1 = writer.finalize()
        labels2 = writer.finalize()

        assert labels1 is not None
        assert labels2 is labels1  # Returns cached Labels

    def test_tracks_created(self, tmp_path, sample_result):
        """Test that Track objects are created for each object ID."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
        ) as writer:
            writer.add_result(sample_result)

        labels = sio.load_slp(str(output_path))
        assert len(labels.tracks) == 2

    def test_obj_names_at_init(self, tmp_path, sample_result):
        """Test that obj_names provided at init are used for track names."""
        output_path = tmp_path / "output.slp"

        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=100,
            video_height=100,
            obj_names={0: "cat", 1: "dog"},
        ) as writer:
            writer.add_result(sample_result)

        labels = sio.load_slp(str(output_path))
        track_names = {t.name for t in labels.tracks}
        assert "cat" in track_names
        assert "dog" in track_names

    def test_squeezed_4d_masks(self, tmp_path):
        """Test handling of (N, 1, H, W) masks from SAM3."""
        masks_4d = np.zeros((2, 1, 50, 50), dtype=bool)
        masks_4d[0, 0, 0:25, 0:25] = True
        masks_4d[1, 0, 25:50, 25:50] = True

        result = TrackingResult(
            frame_idx=0,
            object_ids=np.array([0, 1]),
            masks=masks_4d,
            boxes=np.zeros((2, 4)),
            scores=np.array([0.9, 0.8]),
        )

        output_path = tmp_path / "output.slp"
        with LabelImageOutput(
            output_path=output_path,
            video_path="video.mp4",
            video_width=50,
            video_height=50,
        ) as writer:
            writer.add_result(result)

        labels = sio.load_slp(str(output_path))
        li = labels.label_images[0]
        assert li.n_objects == 2
