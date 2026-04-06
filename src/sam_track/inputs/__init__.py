"""Input readers for sam-track."""

from sam_track.inputs.seg import SegmentationReader

try:
    from sam_track.inputs.label_image import LabelImageReader
except ImportError:
    pass

__all__ = ["LabelImageReader", "SegmentationReader"]
