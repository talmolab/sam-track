"""Output writers for tracking results.

This module provides writers for persisting tracking results to disk in
various formats:

- BBoxWriter: JSON bounding box tracks with metadata
- LabelImageOutput: sleap-io SLP label images (requires sleap-io >= 0.6.5)
- SegmentationWriter: HDF5 segmentation masks with compression
- SLPWriter: SLEAP SLP files with track assignments
"""

from .bbox import BBoxWriter
from .seg import SegmentationWriter
from .slp import SLPWriter

try:
    from .label_image import LabelImageOutput
except ImportError:
    pass

__all__ = ["BBoxWriter", "LabelImageOutput", "SegmentationWriter", "SLPWriter"]
