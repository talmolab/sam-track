"""Label image input reader using sleap-io.

This module provides a reader for loading segmentation masks from SLP files
containing label images written by LabelImageOutput (or any sleap-io tool).

Requires sleap-io >= 0.6.5.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sleap_io as sio

if not hasattr(sio, "LabelImageWriter"):
    raise ImportError(
        "sleap-io >= 0.6.5 is required for .slp label image support. "
        f"Current version: {sio.__version__}"
    )


class LabelImageReader:
    """Reader for segmentation masks from sleap-io SLP files.

    This class reads label images from SLP files and provides the same
    interface as SegmentationReader for interoperability. Masks are extracted
    by decomposing label images into per-object binary masks.

    The reader uses the convention that track_id = label_id - 1 to reverse
    the LabelImageOutput writer's obj_id + 1 mapping (which avoids 0 as
    background).

    Example:
        >>> reader = LabelImageReader("output.slp")
        >>> print(f"Frames: {reader.num_frames}, Tracks: {reader.num_tracks}")
        >>> for frame_idx in reader.labeled_frame_indices:
        ...     masks = reader.get_masks(frame_idx)
        ...     track_ids = reader.get_track_ids(frame_idx)

        # Context manager usage
        >>> with LabelImageReader("output.slp") as reader:
        ...     masks = reader.get_masks(0)

    Attributes:
        path: Path to the SLP file.
    """

    def __init__(self, path: str | Path):
        """Initialize the label image reader.

        Args:
            path: Path to the SLP file containing label images.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        self.path = Path(path)

        if not self.path.exists():
            raise FileNotFoundError(f"SLP file not found: {self.path}")

        self._labels: sio.Labels | None = None
        self._frame_map: dict[int, sio.LabelImage] | None = None
        self._track_name_map: dict[int, str] | None = None

    def _load(self) -> sio.Labels:
        """Load and return the Labels object (lazy)."""
        if self._labels is None:
            self._labels = sio.load_slp(str(self.path))
            if not self._labels.label_images:
                raise ValueError(
                    f"No label images found in {self.path}. "
                    "The file may contain only pose data."
                )
        return self._labels

    def _build_frame_map(self) -> dict[int, sio.LabelImage]:
        """Build frame index -> LabelImage mapping.

        Returns:
            Dictionary mapping video frame indices to LabelImage objects.
        """
        if self._frame_map is None:
            labels = self._load()
            self._frame_map = {
                li.frame_idx: li for li in labels.label_images
            }
        return self._frame_map

    def _build_track_name_map(self) -> dict[int, str]:
        """Build track_id -> track name mapping.

        Returns:
            Dictionary mapping track IDs to track names.
        """
        if self._track_name_map is None:
            self._track_name_map = {}
            labels = self._load()
            for li in labels.label_images:
                for label_id, info in li.objects.items():
                    track_id = label_id - 1  # Reverse writer's obj_id + 1
                    if info.track is not None:
                        self._track_name_map[track_id] = info.track.name
        return self._track_name_map

    # =========================================================================
    # Metadata properties
    # =========================================================================

    @property
    def width(self) -> int:
        """Mask width in pixels."""
        labels = self._load()
        if labels.label_images:
            return labels.label_images[0].width
        return 0

    @property
    def height(self) -> int:
        """Mask height in pixels."""
        labels = self._load()
        if labels.label_images:
            return labels.label_images[0].height
        return 0

    @property
    def resolution(self) -> tuple[int, int]:
        """Resolution as (width, height)."""
        return (self.width, self.height)

    @property
    def num_frames(self) -> int:
        """Number of frames with label image data."""
        return len(self._build_frame_map())

    @property
    def num_tracks(self) -> int:
        """Number of unique tracks."""
        return len(self._build_track_name_map())

    # =========================================================================
    # Frame access
    # =========================================================================

    @property
    def labeled_frame_indices(self) -> list[int]:
        """Sorted list of frame indices that have label image data."""
        return sorted(self._build_frame_map().keys())

    def has_frame(self, frame_idx: int) -> bool:
        """Check if a frame has label image data.

        Args:
            frame_idx: Video frame index.

        Returns:
            True if the frame has data, False otherwise.
        """
        return frame_idx in self._build_frame_map()

    def get_num_objects(self, frame_idx: int) -> int:
        """Get number of objects in a frame.

        Args:
            frame_idx: Video frame index.

        Returns:
            Number of objects in the frame.

        Raises:
            KeyError: If frame_idx is not in the dataset.
        """
        frame_map = self._build_frame_map()
        if frame_idx not in frame_map:
            raise KeyError(f"Frame {frame_idx} not in label image file")
        return frame_map[frame_idx].n_objects

    def get_masks(self, frame_idx: int) -> np.ndarray:
        """Get binary masks for a frame.

        Args:
            frame_idx: Video frame index.

        Returns:
            Binary masks as (N, H, W) uint8 array where N is num_objects.

        Raises:
            KeyError: If frame_idx is not in the dataset.
        """
        frame_map = self._build_frame_map()
        if frame_idx not in frame_map:
            raise KeyError(f"Frame {frame_idx} not in label image file")

        li = frame_map[frame_idx]
        label_ids = sorted(li.label_ids)

        if not label_ids:
            return np.empty((0, li.height, li.width), dtype=np.uint8)

        masks = []
        for label_id in label_ids:
            masks.append((li.data == label_id).astype(np.uint8))
        return np.stack(masks)

    def get_track_ids(self, frame_idx: int) -> np.ndarray:
        """Get track IDs for objects in a frame.

        Args:
            frame_idx: Video frame index.

        Returns:
            Track IDs as (N,) int32 array where N is num_objects.

        Raises:
            KeyError: If frame_idx is not in the dataset.
        """
        frame_map = self._build_frame_map()
        if frame_idx not in frame_map:
            raise KeyError(f"Frame {frame_idx} not in label image file")

        li = frame_map[frame_idx]
        label_ids = sorted(li.label_ids)

        if not label_ids:
            return np.empty((0,), dtype=np.int32)

        return np.array([lid - 1 for lid in label_ids], dtype=np.int32)

    def get_confidences(self, frame_idx: int) -> np.ndarray:
        """Get confidence scores for objects in a frame.

        Args:
            frame_idx: Video frame index.

        Returns:
            Confidence scores as (N,) float32 array where N is num_objects.

        Raises:
            KeyError: If frame_idx is not in the dataset.
        """
        frame_map = self._build_frame_map()
        if frame_idx not in frame_map:
            raise KeyError(f"Frame {frame_idx} not in label image file")

        li = frame_map[frame_idx]
        label_ids = sorted(li.label_ids)

        if not label_ids:
            return np.empty((0,), dtype=np.float32)

        scores = []
        for label_id in label_ids:
            info = li.objects.get(label_id)
            score = info.score if (info and info.score is not None) else 0.0
            scores.append(score)
        return np.array(scores, dtype=np.float32)

    # =========================================================================
    # Track metadata
    # =========================================================================

    def get_track_names(self) -> dict[int, str]:
        """Get mapping of track IDs to names.

        Returns:
            Dictionary mapping track_id (int) to name (str).
        """
        return self._build_track_name_map().copy()

    # =========================================================================
    # Context manager and cleanup
    # =========================================================================

    def close(self) -> None:
        """Close and release resources."""
        self._labels = None
        self._frame_map = None
        self._track_name_map = None

    def __enter__(self) -> LabelImageReader:
        """Context manager entry."""
        return self

    def __exit__(self, *args) -> None:
        """Context manager exit - close."""
        self.close()

    def __repr__(self) -> str:
        """String representation."""
        try:
            return (
                f"LabelImageReader(path={self.path!r}, "
                f"num_frames={self.num_frames}, num_tracks={self.num_tracks})"
            )
        except Exception:
            return f"LabelImageReader(path={self.path!r})"
