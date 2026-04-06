"""Tests for LabelImageReader."""

import numpy as np
import pytest

from sam_track.inputs.label_image import LabelImageReader
from sam_track.outputs.label_image import LabelImageOutput
from sam_track.tracker import TrackingResult


def _write_test_slp(path, results=None):
    """Helper to write a test SLP file with label images."""
    if results is None:
        masks = np.zeros((2, 50, 50), dtype=bool)
        masks[0, 0:25, 0:25] = True
        masks[1, 25:50, 25:50] = True
        results = [
            TrackingResult(
                frame_idx=0,
                object_ids=np.array([0, 1]),
                masks=masks,
                boxes=np.zeros((2, 4)),
                scores=np.array([0.95, 0.88]),
            ),
            TrackingResult(
                frame_idx=5,
                object_ids=np.array([0]),
                masks=np.zeros((1, 50, 50), dtype=bool),
                boxes=np.zeros((1, 4)),
                scores=np.array([0.92]),
            ),
        ]
        results[1].masks[0, 10:30, 10:30] = True

    writer = LabelImageOutput(
        output_path=path,
        video_path="video.mp4",
        video_width=50,
        video_height=50,
        obj_names={0: "mouse_left", 1: "mouse_right"},
    )
    for r in results:
        writer.add_result(r)
    writer.finalize()


@pytest.fixture
def slp_file(tmp_path):
    """Create a test SLP file with label images."""
    path = tmp_path / "test.slp"
    _write_test_slp(path)
    return path


class TestLabelImageReader:
    """Tests for LabelImageReader."""

    def test_file_not_found(self, tmp_path):
        """Test FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            LabelImageReader(tmp_path / "nonexistent.slp")

    def test_metadata_properties(self, slp_file):
        """Test width, height, resolution, num_frames, num_tracks."""
        reader = LabelImageReader(slp_file)
        assert reader.width == 50
        assert reader.height == 50
        assert reader.resolution == (50, 50)
        assert reader.num_frames == 2
        assert reader.num_tracks == 2

    def test_labeled_frame_indices(self, slp_file):
        """Test sorted list of frame indices."""
        reader = LabelImageReader(slp_file)
        assert reader.labeled_frame_indices == [0, 5]

    def test_has_frame(self, slp_file):
        """Test has_frame for existing and missing frames."""
        reader = LabelImageReader(slp_file)
        assert reader.has_frame(0) is True
        assert reader.has_frame(5) is True
        assert reader.has_frame(1) is False
        assert reader.has_frame(99) is False

    def test_get_num_objects(self, slp_file):
        """Test object count per frame."""
        reader = LabelImageReader(slp_file)
        assert reader.get_num_objects(0) == 2
        assert reader.get_num_objects(5) == 1

    def test_get_num_objects_missing_frame(self, slp_file):
        """Test KeyError for missing frame."""
        reader = LabelImageReader(slp_file)
        with pytest.raises(KeyError):
            reader.get_num_objects(99)

    def test_get_masks_shape_and_dtype(self, slp_file):
        """Test mask shapes and dtypes."""
        reader = LabelImageReader(slp_file)

        masks_0 = reader.get_masks(0)
        assert masks_0.shape == (2, 50, 50)
        assert masks_0.dtype == np.uint8

        masks_5 = reader.get_masks(5)
        assert masks_5.shape == (1, 50, 50)
        assert masks_5.dtype == np.uint8

    def test_get_masks_values(self, slp_file):
        """Test that mask values are correct (binary 0/1)."""
        reader = LabelImageReader(slp_file)
        masks = reader.get_masks(0)

        # First mask: top-left quadrant
        assert masks[0, 0, 0] == 1
        assert masks[0, 49, 49] == 0

        # Second mask: bottom-right quadrant
        assert masks[1, 49, 49] == 1
        assert masks[1, 0, 0] == 0

        # Pixel counts
        assert masks[0].sum() == 25 * 25
        assert masks[1].sum() == 25 * 25

    def test_get_masks_missing_frame(self, slp_file):
        """Test KeyError for missing frame."""
        reader = LabelImageReader(slp_file)
        with pytest.raises(KeyError):
            reader.get_masks(99)

    def test_get_track_ids(self, slp_file):
        """Test track IDs match writer's obj_ids."""
        reader = LabelImageReader(slp_file)

        ids_0 = reader.get_track_ids(0)
        assert ids_0.dtype == np.int32
        assert list(ids_0) == [0, 1]

        ids_5 = reader.get_track_ids(5)
        assert list(ids_5) == [0]

    def test_get_confidences(self, slp_file):
        """Test confidence scores match writer's scores."""
        reader = LabelImageReader(slp_file)

        scores_0 = reader.get_confidences(0)
        assert scores_0.dtype == np.float32
        assert np.isclose(scores_0[0], 0.95)
        assert np.isclose(scores_0[1], 0.88)

        scores_5 = reader.get_confidences(5)
        assert np.isclose(scores_5[0], 0.92)

    def test_get_track_names(self, slp_file):
        """Test track name mapping."""
        reader = LabelImageReader(slp_file)
        names = reader.get_track_names()

        assert names[0] == "mouse_left"
        assert names[1] == "mouse_right"

    def test_context_manager(self, slp_file):
        """Test context manager usage."""
        with LabelImageReader(slp_file) as reader:
            assert reader.num_frames == 2
            masks = reader.get_masks(0)
            assert masks.shape[0] == 2

    def test_roundtrip(self, tmp_path):
        """Test full write/read roundtrip with value verification."""
        # Create specific mask patterns
        masks = np.zeros((3, 80, 80), dtype=bool)
        masks[0, 0:20, 0:20] = True     # Small square top-left
        masks[1, 30:60, 30:60] = True    # Medium square center
        masks[2, 60:80, 0:20] = True     # Small square bottom-left

        result = TrackingResult(
            frame_idx=42,
            object_ids=np.array([5, 10, 15]),
            masks=masks,
            boxes=np.zeros((3, 4)),
            scores=np.array([0.99, 0.77, 0.55]),
        )

        slp_path = tmp_path / "roundtrip.slp"
        writer = LabelImageOutput(
            output_path=slp_path,
            video_path="video.mp4",
            video_width=80,
            video_height=80,
            obj_names={5: "cat", 10: "dog", 15: "bird"},
        )
        writer.add_result(result)
        writer.finalize()

        # Read back
        reader = LabelImageReader(slp_path)
        assert reader.labeled_frame_indices == [42]
        assert reader.num_tracks == 3

        read_masks = reader.get_masks(42)
        assert read_masks.shape == (3, 80, 80)

        read_ids = reader.get_track_ids(42)
        assert list(read_ids) == [5, 10, 15]

        read_scores = reader.get_confidences(42)
        assert np.isclose(read_scores[0], 0.99)
        assert np.isclose(read_scores[1], 0.77)
        assert np.isclose(read_scores[2], 0.55)

        names = reader.get_track_names()
        assert names[5] == "cat"
        assert names[10] == "dog"
        assert names[15] == "bird"

        # Verify mask pixel values
        assert read_masks[0].sum() == 20 * 20
        assert read_masks[1].sum() == 30 * 30
        assert read_masks[2].sum() == 20 * 20

    def test_repr(self, slp_file):
        """Test string representation."""
        reader = LabelImageReader(slp_file)
        r = repr(reader)
        assert "LabelImageReader" in r
        assert "num_frames=2" in r
