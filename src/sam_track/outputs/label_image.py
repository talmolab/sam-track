"""Label image output writer using sleap-io.

This module provides a writer for saving segmentation masks as sleap-io label
images in SLP format. Label images store per-frame semantic segmentation where
each pixel value identifies the object it belongs to.

Requires sleap-io >= 0.6.5.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import sleap_io as sio

if not hasattr(sio, "LabelImageWriter"):
    raise ImportError(
        "sleap-io >= 0.6.5 is required for .slp label image support. "
        f"Current version: {sio.__version__}"
    )

if TYPE_CHECKING:
    from ..tracker import TrackingResult


class LabelImageOutput:
    """Writer for segmentation masks as sleap-io label images.

    This class writes tracking results to an SLP file using sleap-io's
    LabelImageWriter. Each frame's binary masks are composited into a single
    label image where pixel values identify objects.

    Note: Label images are mutually exclusive (one label per pixel). If SAM3
    produces overlapping masks, later masks in the object list take priority.

    Example:
        >>> writer = LabelImageOutput(
        ...     output_path="output.slp",
        ...     video_path="video.mp4",
        ...     video_width=1920,
        ...     video_height=1080,
        ... )
        >>> for result in tracker.propagate():
        ...     writer.add_result(result)
        >>> writer.finalize()

    Attributes:
        output_path: Path to the output SLP file.
    """

    def __init__(
        self,
        output_path: str | Path,
        video_path: str | Path,
        video_width: int,
        video_height: int,
        max_objects: int = 10,
        fps: float | None = None,
        total_frames: int = 0,
        obj_names: dict[int, str] | None = None,
    ):
        """Initialize the label image output writer.

        Args:
            output_path: Path for the output SLP file.
            video_path: Path to the source video file.
            video_width: Video width in pixels.
            video_height: Video height in pixels.
            max_objects: Maximum number of objects per frame (accepted for
                interface compatibility, not enforced).
            fps: Video frames per second (unused, for interface compatibility).
            total_frames: Total number of frames (used for pre-allocation hint).
            obj_names: Optional mapping from object ID to name.
        """
        self.output_path = Path(output_path)
        self._obj_names = obj_names or {}

        # Ensure parent directory exists
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Create video reference
        try:
            self._video = sio.Video.from_filename(str(video_path))
        except Exception:
            self._video = None

        # Track management: SAM3 obj_id -> Track object
        self._tracks: dict[int, sio.Track] = {}

        # Create the sleap-io writer
        self._writer = sio.LabelImageWriter(
            path=str(self.output_path),
            video=self._video,
            initial_capacity=total_frames if total_frames > 0 else 100,
        )

        self._labels: sio.Labels | None = None

    def _get_or_create_track(self, obj_id: int) -> sio.Track:
        """Get existing track or create new one for a SAM3 object ID.

        Args:
            obj_id: SAM3 object ID.

        Returns:
            The Track object for this object ID.
        """
        if obj_id not in self._tracks:
            name = self._obj_names.get(obj_id, str(obj_id))
            self._tracks[obj_id] = sio.Track(name=name)
        return self._tracks[obj_id]

    def add_result(self, result: TrackingResult) -> None:
        """Add masks from a tracking result.

        Args:
            result: TrackingResult from the tracker containing frame data.
        """
        if self._writer is None:
            return

        num_objects = result.num_objects
        if num_objects == 0:
            return

        # Squeeze masks from (N,1,H,W) to (N,H,W) if needed
        masks = np.squeeze(result.masks[:num_objects])
        if masks.ndim == 2:
            masks = masks[np.newaxis, ...]
        masks = masks.astype(bool)

        # Build track list and label IDs
        tracks = []
        label_ids = []
        scores = []
        for i in range(num_objects):
            obj_id = int(result.object_ids[i])
            tracks.append(self._get_or_create_track(obj_id))
            label_ids.append(obj_id + 1)  # +1 to avoid 0 (background)
            scores.append(float(result.scores[i]))

        li = sio.PredictedLabelImage.from_binary_masks(
            masks=masks,
            label_ids=label_ids,
            tracks=tracks,
            scores=scores,
            frame_idx=result.frame_idx,
            video=self._video,
            source="sam-track",
        )
        self._writer.add(li)

    def apply_track_name_mapping(self, mapping: dict[int, str]) -> None:
        """Apply a SAM3 obj_id -> track_name mapping to all tracks.

        Mutates Track.name in-place. Changes are reflected when finalize()
        serializes the tracks.

        Args:
            mapping: Dictionary mapping SAM3 obj_id to track name.
        """
        self._obj_names.update(mapping)
        for obj_id, name in mapping.items():
            if obj_id in self._tracks:
                self._tracks[obj_id].name = name

    def finalize(self) -> sio.Labels | None:
        """Finalize the SLP file and close the writer.

        Returns:
            The constructed Labels object, or None if already finalized.
        """
        if self._writer is None:
            return self._labels

        self._labels = self._writer.finalize()
        self._writer = None
        return self._labels

    def close(self) -> None:
        """Close the writer and finalize the file."""
        self.finalize()

    def __enter__(self) -> LabelImageOutput:
        """Context manager entry."""
        return self

    def __exit__(self, *args) -> None:
        """Context manager exit - finalize and close."""
        self.finalize()

    def __del__(self) -> None:
        """Destructor - ensure file is closed."""
        if hasattr(self, "_writer") and self._writer is not None:
            try:
                self.finalize()
            except Exception:
                pass
