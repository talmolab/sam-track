"""sam-track CLI using Click + rich-click."""

from __future__ import annotations

import platform
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import rich_click as click
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    Task,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

from . import __version__

# Minimum NVIDIA driver versions required for CUDA 13.0
# See: https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/
MIN_DRIVER_VERSION_LINUX = "580.65.06"
MIN_DRIVER_VERSION_WINDOWS = "580.65"

console = Console()

# Global interrupt flag for graceful shutdown
_interrupted = False


def _signal_handler(sig, frame):
    """Handle interrupt signal for graceful shutdown."""
    global _interrupted
    _interrupted = True
    console.print("\n[yellow]Interrupt received, finishing current frame...[/yellow]")


class FPSColumn(ProgressColumn):
    """Display processing speed in frames per second."""

    max_refresh = 0.5

    def render(self, task: Task) -> Text:
        if task.speed is not None:
            return Text(f"{task.speed:.1f} fps", style="green")
        return Text("-- fps", style="dim")


class ObjectsColumn(ProgressColumn):
    """Display number of objects being tracked."""

    def render(self, task: Task) -> Text:
        count = task.fields.get("objects", 0)
        return Text(f"{count} obj", style="cyan")


# =============================================================================
# OptArgOption: Click option with optional value
# =============================================================================


class OptArgOption(click.Option):
    """Click option that accepts an optional value.

    When the flag is used alone (``--out-bbox``), the value is set to
    ``flag_value`` (default ``"auto"``).  When a value follows
    (``--out-bbox path.json``), that value is used instead.  If the flag is
    omitted entirely, the value is ``None``.
    """

    def __init__(self, param_decls, flag_value="auto", **kwargs):
        self._flag_value = flag_value
        super().__init__(param_decls, **kwargs)

    def add_to_parser(self, parser, ctx):
        super().add_to_parser(parser, ctx)
        for optmap in (parser._long_opt, parser._short_opt):
            for key, opt in optmap.items():
                if opt.obj is self:
                    flag_value = self._flag_value

                    def custom_process(
                        value, state, *, _opt=opt, _fv=flag_value
                    ):
                        if value == () or value is None:
                            if (
                                state.rargs
                                and not state.rargs[0].startswith("-")
                            ):
                                value = state.rargs.pop(0)
                            else:
                                value = _fv
                        state.opts[_opt.dest] = value
                        state.order.append(_opt.obj)

                    opt.nargs = 0
                    opt.process = custom_process


# =============================================================================
# Helpers
# =============================================================================


def parse_driver_version(version: str) -> tuple[int, ...]:
    """Parse driver version string into comparable tuple."""
    try:
        return tuple(int(x) for x in version.split("."))
    except ValueError:
        return (0,)


def check_driver_version(driver_version: str) -> tuple[bool, str]:
    """Check if driver version meets minimum requirements for CUDA 13.0.

    Returns:
        Tuple of (is_compatible, minimum_version).
    """
    if sys.platform == "win32":
        min_version = MIN_DRIVER_VERSION_WINDOWS
    else:
        min_version = MIN_DRIVER_VERSION_LINUX

    current = parse_driver_version(driver_version)
    required = parse_driver_version(min_version)

    # Pad tuples to same length for comparison
    max_len = max(len(current), len(required))
    current = current + (0,) * (max_len - len(current))
    required = required + (0,) * (max_len - len(required))

    return current >= required, min_version


def get_nvidia_driver_version() -> str | None:
    """Get NVIDIA driver version from nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip().split("\n")[0]
    except Exception:
        pass
    return None


def _fail(message: str) -> None:
    """Print error message and exit."""
    console.print(f"[red]Error: {message}[/red]")
    raise SystemExit(1)


# =============================================================================
# CLI app
# =============================================================================

_TRACK_OPTION_GROUPS = [
        {
            "name": "Prompt (exactly one required)",
            "options": ["--text", "--roi", "--pose", "--masks"],
        },
        {
            "name": "Output (at least one required)",
            "options": ["--out-bbox", "--out-seg", "--out-pose"],
        },
        {
            "name": "Identity Anchoring",
            "options": ["--anchor"],
        },
        {
            "name": "Pose Matching (only with --pose)",
            "options": [
                "--exclude-nodes",
                "--remove-unmatched",
                "--filter-outputs",
                "--ignore-existing-tracks",
            ],
        },
        {
            "name": "Frame Range",
            "options": ["--start", "--stop", "--max-frames"],
        },
        {
            "name": "Processing",
            "options": ["--device", "--preload", "--quiet"],
        },
    ]

click.rich_click.OPTION_GROUPS = {
    "sam-track track": _TRACK_OPTION_GROUPS,
    "app track": _TRACK_OPTION_GROUPS,  # for click.testing.CliRunner
}


@click.group()
@click.version_option(version=__version__, prog_name="sam-track")
def app():
    """Track objects in videos using SAM3."""
    pass


@app.command()
@click.argument("video", type=click.Path(exists=True))
# --- Prompt (exactly one required) ---
@click.option("--text", "-t", default=None, help="Text description prompt.")
@click.option(
    "--roi",
    "-r",
    type=click.Path(exists=True),
    default=None,
    help="labelroi YAML file with polygon annotations.",
)
@click.option(
    "--pose",
    "-p",
    type=click.Path(exists=True),
    default=None,
    help="SLEAP SLP file with pose annotations for point prompts.",
)
@click.option(
    "--masks",
    "-m",
    type=click.Path(exists=True),
    default=None,
    help="Mask file (seg.h5 or .slp) to use as initial prompt.",
)
# --- Output (at least one required) ---
@click.option(
    "--out-bbox",
    "-b",
    cls=OptArgOption,
    default=None,
    help="Bounding box output [default: VIDEO.bbox.json].",
)
@click.option(
    "--out-seg",
    "-s",
    cls=OptArgOption,
    default=None,
    help="Segmentation mask output [default: VIDEO.seg.h5]. "
    "Use .slp extension for label image format.",
)
@click.option(
    "--out-pose",
    cls=OptArgOption,
    default=None,
    help="Tracked pose output [default: POSE.sam-tracked.slp]. "
    "Only valid with --pose.",
)
# --- Identity Anchoring ---
@click.option(
    "--anchor",
    "-a",
    type=click.Path(exists=True),
    default=None,
    help="Mask file (seg.h5 or .slp) for post-hoc identity correction. "
    "Requires a primary prompt.",
)
# --- Pose Matching (only with --pose) ---
@click.option(
    "--exclude-nodes",
    default=None,
    help="Comma-separated list of nodes to exclude from matching.",
)
@click.option(
    "--remove-unmatched",
    is_flag=True,
    help="Remove poses that couldn't be matched to a SAM3 mask.",
)
@click.option(
    "--filter-outputs",
    is_flag=True,
    help="Only include masks/boxes that matched a pose in output.",
)
@click.option(
    "--ignore-existing-tracks",
    is_flag=True,
    help="Ignore input track identities, letting SAM3 assign new track IDs.",
)
# --- Frame Range ---
@click.option(
    "--start",
    default=0,
    show_default=True,
    type=int,
    help="Frame index to start processing from (0-indexed).",
)
@click.option(
    "--stop",
    default=None,
    type=int,
    help="Frame index to stop processing at (exclusive). "
    "Mutually exclusive with -n.",
)
@click.option(
    "--max-frames",
    "-n",
    default=None,
    type=int,
    help="Maximum number of frames to process from start. "
    "Mutually exclusive with --stop.",
)
# --- Processing ---
@click.option(
    "--device",
    "-d",
    default=None,
    help="Device for inference (e.g., cuda, cuda:0, mps, cpu).",
)
@click.option(
    "--preload",
    is_flag=True,
    help="Preload all video frames before tracking. "
    "Uses more memory but may be slightly faster for text prompts.",
)
@click.option("--quiet", "-q", is_flag=True, help="Suppress progress output.")
def track(
    video,
    text,
    roi,
    pose,
    masks,
    out_bbox,
    out_seg,
    out_pose,
    anchor,
    exclude_nodes,
    remove_unmatched,
    filter_outputs,
    ignore_existing_tracks,
    start,
    stop,
    max_frames,
    device,
    preload,
    quiet,
):
    """Track objects in a video using SAM3.

    Requires exactly one prompt type and at least one output format.

    \b
    Examples:
        # Track with text prompt, output bounding boxes
        sam-track track video.mp4 --text "mouse" --out-bbox

        # Track with ROI file, output both formats
        sam-track track video.mp4 --roi rois.yml --out-bbox --out-seg

        # Track with pose file, output tracked poses
        sam-track track video.mp4 --pose labels.slp --out-pose

        # Track with pose file, all outputs with custom paths
        sam-track track video.mp4 --pose labels.slp \\
            --out-bbox boxes.json --out-seg masks.slp --out-pose tracked.slp

        # Use mask anchors for identity correction
        sam-track track video.mp4 --text "mouse" --anchor gt.seg.h5 --out-bbox
    """
    global _interrupted
    _interrupted = False

    video = Path(video)

    # === Validate prompts ===
    prompts = [
        ("--text", text),
        ("--roi", roi),
        ("--pose", pose),
        ("--masks", masks),
    ]
    provided_prompts = [(name, val) for name, val in prompts if val is not None]

    if len(provided_prompts) == 0:
        if anchor is not None:
            _fail(
                "--anchor requires a primary prompt"
                " (--text, --roi, --pose, or --masks)"
            )
        _fail("Must specify one of --text, --roi, --pose, or --masks")

    if len(provided_prompts) > 1:
        names = ", ".join(name for name, _ in provided_prompts)
        _fail(f"Only one prompt type allowed, but got: {names}")

    # === Validate anchor ===
    if anchor is not None and len(provided_prompts) == 0:
        _fail("--anchor requires a primary prompt (--text, --roi, --pose, or --masks)")

    # === Validate outputs ===
    has_bbox = out_bbox is not None
    has_seg = out_seg is not None
    has_pose_out = out_pose is not None

    if not has_bbox and not has_seg and not has_pose_out:
        _fail("Must specify at least one output: --out-bbox, --out-seg, or --out-pose")

    if has_pose_out and pose is None:
        _fail("--out-pose is only valid with --pose")

    # === Validate pose-specific options ===
    if pose is None:
        if remove_unmatched:
            _fail("--remove-unmatched is only valid with --pose")
        if exclude_nodes:
            _fail("--exclude-nodes is only valid with --pose")
        if filter_outputs:
            _fail("--filter-outputs is only valid with --pose")
        if ignore_existing_tracks:
            _fail("--ignore-existing-tracks is only valid with --pose")

    # === Validate frame range ===
    if stop is not None and max_frames is not None:
        _fail("--stop and --max-frames are mutually exclusive")

    if start < 0:
        _fail("--start must be non-negative")

    if stop is not None and stop <= start:
        _fail("--stop must be greater than --start")

    if max_frames is not None and max_frames <= 0:
        _fail("--max-frames must be positive")

    # === Resolve output paths ===
    bbox_path = _resolve_output_path(out_bbox, video.with_suffix(".bbox.json"))
    seg_path = _resolve_output_path(out_seg, video.with_suffix(".seg.h5"))
    pose_path = _resolve_output_path(
        out_pose,
        Path(pose).with_suffix(".sam-tracked.slp") if pose else None,
    )

    # Convert string paths to Path objects
    pose_path_obj = Path(pose) if pose else None
    masks_path_obj = Path(masks) if masks else None
    anchor_path_obj = Path(anchor) if anchor else None

    # === Print config & run ===
    if not quiet:
        _print_config(
            video=video,
            text=text,
            roi=roi,
            pose=pose_path_obj,
            masks=masks_path_obj,
            anchor=anchor_path_obj,
            bbox_path=bbox_path,
            seg_path=seg_path,
            pose_out_path=pose_path,
            device=device,
            start=start,
            stop=stop,
            max_frames=max_frames,
            preload=preload,
        )

    # Register signal handler for graceful shutdown
    original_handler = signal.signal(signal.SIGINT, _signal_handler)

    try:
        _run_tracking(
            video=video,
            text=text,
            roi=roi,
            pose=pose_path_obj,
            masks=masks_path_obj,
            anchor=anchor_path_obj,
            bbox_path=bbox_path,
            seg_path=seg_path,
            slp_path=pose_path,
            device=device,
            start_frame=start,
            stop_frame=stop,
            max_frames=max_frames,
            quiet=quiet,
            preload=preload,
            remove_unmatched=remove_unmatched,
            exclude_nodes=exclude_nodes,
            filter_by_pose=filter_outputs,
            ignore_gt_tracks=ignore_existing_tracks,
        )
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, original_handler)

    if _interrupted:
        console.print("[yellow]Processing interrupted.[/yellow]")
        raise SystemExit(130)


def _resolve_output_path(
    flag_value: str | None, default: Path | None
) -> Path | None:
    """Resolve an output path from a flag value.

    Returns None if the flag was not provided, the default path if the flag
    was used without a value (``"auto"``), or the explicit path otherwise.
    """
    if flag_value is None:
        return None
    if flag_value == "auto":
        return default
    return Path(flag_value)


def _print_config(
    video: Path,
    text: str | None,
    roi: str | None,
    pose: Path | None,
    masks: Path | None,
    anchor: Path | None,
    bbox_path: Path | None,
    seg_path: Path | None,
    pose_out_path: Path | None,
    device: str | None,
    start: int,
    stop: int | None,
    max_frames: int | None,
    preload: bool,
) -> None:
    """Print configuration summary."""
    table = Table.grid(padding=(0, 2))
    table.add_column(style="cyan", justify="right")
    table.add_column(style="white")

    table.add_row("Video:", str(video))

    if text:
        table.add_row("Prompt:", f'text: "{text}"')
    elif roi:
        table.add_row("Prompt:", f"roi: {roi}")
    elif pose:
        table.add_row("Prompt:", f"pose: {pose}")
    elif masks:
        table.add_row("Prompt:", f"masks: {masks}")

    if anchor:
        table.add_row("Anchor:", str(anchor))

    if bbox_path:
        table.add_row("BBox output:", str(bbox_path))
    if seg_path:
        table.add_row("Seg output:", str(seg_path))
    if pose_out_path:
        table.add_row("Pose output:", str(pose_out_path))

    table.add_row("Mode:", "preload" if preload else "streaming")
    if device:
        table.add_row("Device:", device)

    if start > 0 or stop is not None or max_frames is not None:
        if stop is not None:
            table.add_row("Frame range:", f"{start}:{stop}")
        elif max_frames is not None:
            table.add_row("Frame range:", f"{start}:+{max_frames}")
        else:
            table.add_row("Start frame:", str(start))

    console.print()
    console.print(Panel(table, title="[bold]sam-track[/bold]", border_style="blue"))
    console.print()


def _run_tracking(
    video: Path,
    text: str | None,
    roi: str | None,
    pose: Path | None,
    masks: Path | None,
    anchor: Path | None,
    bbox_path: Path | None,
    seg_path: Path | None,
    slp_path: Path | None,
    device: str | None,
    start_frame: int,
    stop_frame: int | None,
    max_frames: int | None,
    quiet: bool,
    preload: bool,
    remove_unmatched: bool = False,
    exclude_nodes: str | None = None,
    filter_by_pose: bool = False,
    ignore_gt_tracks: bool = False,
) -> None:
    """Run the tracking pipeline."""
    global _interrupted

    from sleap_io import Video

    from .outputs import BBoxWriter, SegmentationWriter, SLPWriter
    from .prompts import (
        MaskPromptHandler,
        PosePromptHandler,
        PromptType,
        ROIPromptHandler,
        TextPromptHandler,
    )
    from .reconciliation import IDReconciler, MaskReconciler
    from .tracker import SAM3Tracker

    # Load video
    if not quiet:
        console.print("Loading video...")
    vid = Video.from_filename(str(video))
    num_frames = len(vid)
    video_height, video_width = vid.shape[1], vid.shape[2]

    if not quiet:
        console.print(f"  {video_width}x{video_height}, {num_frames} frames")

    # Determine prompt type and load prompt
    if not quiet:
        console.print("Loading prompt...")

    if text:
        prompt_handler = TextPromptHandler(text)
        prompt = prompt_handler.load()
        use_text = True
        prompt_type_str = "text"
        prompt_value_str = text
    elif roi:
        prompt_handler = ROIPromptHandler(roi)
        prompt = prompt_handler.load()
        use_text = False
        prompt_type_str = "roi"
        prompt_value_str = str(roi)
    elif masks:
        prompt_handler = MaskPromptHandler(
            masks,
            target_resolution=(video_width, video_height),
        )
        prompt = prompt_handler.load()
        use_text = False
        prompt_type_str = "masks"
        prompt_value_str = str(masks)
    else:  # pose
        prompt_handler = PosePromptHandler(pose, ignore_tracks=ignore_gt_tracks)
        prompt = prompt_handler.load()
        use_text = False
        prompt_type_str = "pose"
        prompt_value_str = str(pose)

    # Load mask anchor handler
    mask_anchor_handler = None
    if anchor:
        if not quiet:
            console.print("Loading mask anchors...")
        mask_anchor_handler = MaskPromptHandler(
            anchor,
            target_resolution=(video_width, video_height),
        )

    if not quiet:
        if prompt.prompt_type == PromptType.TEXT:
            console.print(f'  Text: "{prompt.text}"')
        else:
            console.print(f"  Objects: {prompt.num_objects}")
            for obj_id in prompt.obj_ids:
                console.print(f"    - {prompt.get_name(obj_id)} (id={obj_id})")

    # Validate start_frame against video length
    if start_frame >= num_frames:
        _fail(
            f"--start ({start_frame}) exceeds video length ({num_frames} frames)"
        )

    # Calculate frame range
    if stop_frame is not None:
        actual_stop = min(stop_frame, num_frames)
        frames_to_process = actual_stop - start_frame
    elif max_frames is not None:
        frames_to_process = min(max_frames, num_frames - start_frame)
    else:
        frames_to_process = num_frames - start_frame

    # Initialize tracker
    if not quiet:
        console.print("Loading SAM3 model...")
    tracker = SAM3Tracker(device=device)

    # Check for multi-frame pose mode
    is_multi_frame_pose = (
        pose is not None and prompt_handler.num_labeled_frames > 1
    )

    if is_multi_frame_pose and not quiet:
        console.print(
            f"  Multi-frame mode: {prompt_handler.num_labeled_frames}"
            " labeled frames"
        )

    # Parse exclude_nodes
    excluded_nodes_set = None
    if exclude_nodes:
        excluded_nodes_set = set(
            n.strip() for n in exclude_nodes.split(",")
        )

    # Initialize output writers
    bbox_writer = None
    seg_writer = None
    slp_writer = None
    reconciler = None

    if bbox_path:
        bbox_writer = BBoxWriter(
            output_path=bbox_path,
            video_path=video,
            video_width=video_width,
            video_height=video_height,
            fps=getattr(vid, "fps", None),
            total_frames=frames_to_process,
            prompt_type=prompt_type_str,
            prompt_value=prompt_value_str,
            obj_names=prompt.obj_names,
        )

    if seg_path:
        seg_writer_kwargs = dict(
            output_path=seg_path,
            video_path=video,
            video_width=video_width,
            video_height=video_height,
            max_objects=max(10, prompt.num_objects) if not use_text else 10,
            fps=getattr(vid, "fps", None),
            total_frames=frames_to_process,
            obj_names=prompt.obj_names,
        )
        if seg_path.suffix == ".slp":
            from .outputs.label_image import LabelImageOutput

            seg_writer = LabelImageOutput(**seg_writer_kwargs)
        else:
            seg_writer = SegmentationWriter(**seg_writer_kwargs)

    if slp_path and pose is not None:
        import sleap_io as sio

        source_labels = sio.load_slp(str(pose), open_videos=False)
        slp_writer = SLPWriter(
            output_path=slp_path,
            source_labels=source_labels,
            remove_unmatched=remove_unmatched,
            clear_unmatched_tracks=ignore_gt_tracks,
        )

        # Initialize reconciler for pose matching
        reconciler = IDReconciler(
            skeleton=prompt_handler.skeleton,
            exclude_nodes=excluded_nodes_set or set(),
            ignore_gt_tracks=ignore_gt_tracks,
        )

    # Initialize mask reconciler for anchor mode
    mask_reconciler = None
    if mask_anchor_handler is not None:
        track_names = mask_anchor_handler._get_reader().get_track_names()
        mask_reconciler = MaskReconciler(
            min_iou=0.3,
            track_names=track_names,
        )
        if not quiet:
            anchor_frames = mask_anchor_handler.labeled_frame_indices
            console.print(f"  Mask anchors: {len(anchor_frames)} frame(s)")

    try:
        if preload:
            _run_tracking_preload(
                vid=vid,
                tracker=tracker,
                prompt=prompt,
                prompt_handler=prompt_handler if pose else None,
                mask_anchor_handler=mask_anchor_handler,
                use_text=use_text,
                video_height=video_height,
                video_width=video_width,
                start_frame=start_frame,
                frames_to_process=frames_to_process,
                bbox_writer=bbox_writer,
                seg_writer=seg_writer,
                slp_writer=slp_writer,
                reconciler=reconciler,
                mask_reconciler=mask_reconciler,
                filter_by_pose=filter_by_pose,
                quiet=quiet,
            )
        else:
            _run_tracking_streaming(
                vid=vid,
                tracker=tracker,
                prompt=prompt,
                prompt_handler=prompt_handler if pose else None,
                mask_anchor_handler=mask_anchor_handler,
                use_text=use_text,
                video_height=video_height,
                video_width=video_width,
                start_frame=start_frame,
                frames_to_process=frames_to_process,
                bbox_writer=bbox_writer,
                seg_writer=seg_writer,
                slp_writer=slp_writer,
                reconciler=reconciler,
                mask_reconciler=mask_reconciler,
                filter_by_pose=filter_by_pose,
                quiet=quiet,
            )

    except Exception as e:
        import torch

        if isinstance(e, torch.cuda.OutOfMemoryError):
            console.print()
            console.print("[red]Error: GPU out of memory[/red]")
            console.print()
            console.print("Try one of these solutions:")
            console.print("  1. Use -n to process fewer frames")
            console.print("  2. Use a GPU with more memory")
            console.print("  3. Close other GPU applications")
            if preload:
                console.print(
                    "  4. Remove --preload flag (streaming mode uses less memory)"
                )
            raise SystemExit(1)
        console.print()
        console.print(f"[red]Error during tracking: {e}[/red]")
        raise SystemExit(1)

    finally:
        tracker.close()
        if seg_writer:
            seg_writer.close()


def _run_tracking_streaming(
    vid,
    tracker,
    prompt,
    prompt_handler,
    mask_anchor_handler,
    use_text: bool,
    video_height: int,
    video_width: int,
    start_frame: int,
    frames_to_process: int,
    bbox_writer,
    seg_writer,
    slp_writer,
    reconciler,
    mask_reconciler,
    filter_by_pose: bool,
    quiet: bool,
) -> None:
    """Run tracking in streaming mode (frame-by-frame, memory-efficient)."""
    global _interrupted

    import numpy as np

    # Initialize streaming session
    if not quiet:
        console.print("Initializing streaming session...")

    tracker.init_streaming_session(
        use_text=use_text,
        num_frames=frames_to_process,
    )

    # Add prompt
    if use_text:
        tracker.add_text_prompt(prompt.text)
    else:
        tracker.add_prompt(prompt, original_size=(video_height, video_width))

    # Run tracking with progress
    if not quiet:
        console.print("Tracking...")
        console.print()

    frames_processed = 0
    total_objects = 0

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        FPSColumn(),
        ObjectsColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=quiet,
    )

    # Get GT frame indices for pose reconciliation
    gt_frame_indices = set()
    if reconciler and prompt_handler:
        gt_frame_indices = set(prompt_handler.labeled_frame_indices)

    # Get mask anchor frame indices for mask reconciliation
    mask_anchor_indices = set()
    if mask_reconciler and mask_anchor_handler:
        mask_anchor_indices = set(mask_anchor_handler.labeled_frame_indices)

    # For filter_by_pose, track which object IDs matched poses
    matched_obj_ids: set[int] = set()

    with progress:
        task = progress.add_task("Processing", total=frames_to_process)

        for i in range(frames_to_process):
            if _interrupted:
                break

            frame_idx = start_frame + i
            frame = vid[frame_idx]

            # Ensure RGB format
            if frame.ndim == 2:
                frame = np.stack([frame] * 3, axis=-1)
            elif frame.shape[-1] == 4:
                frame = frame[..., :3]

            result = tracker.process_frame(frame)

            from .tracker import TrackingResult

            result = TrackingResult(
                frame_idx=frame_idx,
                object_ids=result.object_ids,
                masks=result.masks,
                boxes=result.boxes,
                scores=result.scores,
            )

            # Run pose reconciliation at GT frames
            if reconciler and frame_idx in gt_frame_indices:
                _reconcile_pose_frame(
                    reconciler, prompt_handler, slp_writer,
                    frame_idx, result, matched_obj_ids,
                )

            # Run mask reconciliation at anchor frames
            if mask_reconciler and frame_idx in mask_anchor_indices:
                _reconcile_mask_frame(
                    mask_reconciler, mask_anchor_handler, frame_idx, result,
                )

            # Update outputs (with optional pose filtering)
            _write_outputs(
                result, bbox_writer, seg_writer,
                filter_by_pose, matched_obj_ids,
            )

            frames_processed += 1
            total_objects = max(total_objects, result.num_objects)
            progress.update(task, advance=1, objects=result.num_objects)

    _save_outputs(
        bbox_writer=bbox_writer,
        seg_writer=seg_writer,
        slp_writer=slp_writer,
        reconciler=reconciler,
        mask_reconciler=mask_reconciler,
        frames_processed=frames_processed,
        frames_to_process=frames_to_process,
        total_objects=total_objects,
        quiet=quiet,
    )


def _run_tracking_preload(
    vid,
    tracker,
    prompt,
    prompt_handler,
    mask_anchor_handler,
    use_text: bool,
    video_height: int,
    video_width: int,
    start_frame: int,
    frames_to_process: int,
    bbox_writer,
    seg_writer,
    slp_writer,
    reconciler,
    mask_reconciler,
    filter_by_pose: bool,
    quiet: bool,
) -> None:
    """Run tracking in preload mode (all frames loaded upfront)."""
    global _interrupted

    import numpy as np

    # Load video frames from the specified range
    if not quiet:
        console.print("Loading video frames...")

    video_frames = []
    for i in range(frames_to_process):
        if _interrupted:
            break
        frame = vid[start_frame + i]
        if frame.ndim == 2:
            frame = np.stack([frame] * 3, axis=-1)
        elif frame.shape[-1] == 4:
            frame = frame[..., :3]
        video_frames.append(frame)

    if _interrupted:
        console.print("[yellow]Interrupted during frame loading[/yellow]")
        return

    # Initialize tracking session
    if not quiet:
        console.print("Initializing tracking session...")

    tracker.init_session(
        video_frames=video_frames,
        use_text=use_text,
        video_storage_device="cpu",
        max_vision_cache_size=4,
    )

    # Add prompt
    if use_text:
        tracker.add_text_prompt(prompt.text)
    else:
        tracker.add_prompt(prompt)

    # Run tracking with progress
    if not quiet:
        console.print("Tracking...")
        console.print()

    frames_processed = 0
    total_objects = 0

    progress = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        FPSColumn(),
        ObjectsColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        disable=quiet,
    )

    # Get GT frame indices for pose reconciliation
    gt_frame_indices = set()
    if reconciler and prompt_handler:
        gt_frame_indices = set(prompt_handler.labeled_frame_indices)

    # Get mask anchor frame indices for mask reconciliation
    mask_anchor_indices = set()
    if mask_reconciler and mask_anchor_handler:
        mask_anchor_indices = set(mask_anchor_handler.labeled_frame_indices)

    # For filter_by_pose, track which object IDs matched poses
    matched_obj_ids: set[int] = set()

    with progress:
        task = progress.add_task("Processing", total=frames_to_process)

        for result in tracker.propagate():
            if _interrupted:
                break

            frame_idx = start_frame + result.frame_idx

            from .tracker import TrackingResult

            result = TrackingResult(
                frame_idx=frame_idx,
                object_ids=result.object_ids,
                masks=result.masks,
                boxes=result.boxes,
                scores=result.scores,
            )

            # Run pose reconciliation at GT frames
            if reconciler and frame_idx in gt_frame_indices:
                _reconcile_pose_frame(
                    reconciler, prompt_handler, slp_writer,
                    frame_idx, result, matched_obj_ids,
                )

            # Run mask reconciliation at anchor frames
            if mask_reconciler and frame_idx in mask_anchor_indices:
                _reconcile_mask_frame(
                    mask_reconciler, mask_anchor_handler, frame_idx, result,
                )

            # Update outputs (with optional pose filtering)
            _write_outputs(
                result, bbox_writer, seg_writer,
                filter_by_pose, matched_obj_ids,
            )

            frames_processed += 1
            total_objects = max(total_objects, result.num_objects)
            progress.update(task, advance=1, objects=result.num_objects)

    _save_outputs(
        bbox_writer=bbox_writer,
        seg_writer=seg_writer,
        slp_writer=slp_writer,
        reconciler=reconciler,
        mask_reconciler=mask_reconciler,
        frames_processed=frames_processed,
        frames_to_process=frames_to_process,
        total_objects=total_objects,
        quiet=quiet,
    )


def _reconcile_pose_frame(
    reconciler, prompt_handler, slp_writer, frame_idx, result, matched_obj_ids
):
    """Run pose reconciliation for a single frame."""
    import sleap_io as sio

    lf = prompt_handler._build_frame_map().get(frame_idx)
    if lf is None:
        return

    gt_instances = [i for i in lf.instances if type(i) is sio.Instance]
    pred_instances = [
        i for i in lf.instances if type(i) is sio.PredictedInstance
    ]
    instances = gt_instances if gt_instances else pred_instances

    assignments = reconciler.match_frame(
        frame_idx=frame_idx,
        poses=instances,
        masks=result.masks,
        object_ids=result.object_ids,
        scores=result.scores,
    )

    for a in assignments:
        matched_obj_ids.add(a.sam3_obj_id)

    if slp_writer:
        slp_writer.add_frame_assignments(
            frame_idx=frame_idx,
            assignments=assignments,
            original_instances=instances,
        )


def _reconcile_mask_frame(
    mask_reconciler, mask_anchor_handler, frame_idx, result
):
    """Run mask reconciliation for a single frame."""
    import numpy as np

    anchor_prompt = mask_anchor_handler.get_prompt(frame_idx)
    if anchor_prompt is None:
        return

    input_masks = np.stack(anchor_prompt.masks)
    input_track_ids = np.array(anchor_prompt.obj_ids)

    mask_reconciler.match_frame(
        frame_idx=frame_idx,
        input_masks=input_masks,
        input_track_ids=input_track_ids,
        sam3_masks=result.masks,
        sam3_obj_ids=result.object_ids,
        scores=result.scores,
    )


def _write_outputs(
    result, bbox_writer, seg_writer, filter_by_pose, matched_obj_ids
):
    """Write tracking result to output writers, with optional pose filtering."""
    import numpy as np

    if filter_by_pose and matched_obj_ids:
        mask = np.isin(result.object_ids, list(matched_obj_ids))
        if mask.any():
            filtered_result = type(result)(
                frame_idx=result.frame_idx,
                object_ids=result.object_ids[mask],
                masks=result.masks[mask],
                boxes=result.boxes[mask],
                scores=result.scores[mask],
            )
            if bbox_writer:
                bbox_writer.add_result(filtered_result)
            if seg_writer:
                seg_writer.add_result(filtered_result)
    else:
        if bbox_writer:
            bbox_writer.add_result(result)
        if seg_writer:
            seg_writer.add_result(result)


def _save_outputs(
    bbox_writer,
    seg_writer,
    slp_writer,
    reconciler,
    mask_reconciler,
    frames_processed: int,
    frames_to_process: int,
    total_objects: int,
    quiet: bool,
) -> None:
    """Save tracking outputs and print summary."""
    global _interrupted

    if not quiet:
        console.print()

    from .reconciliation import TrackNameResolver

    # Apply track name resolution from pose reconciler to writers
    if reconciler:
        resolver = TrackNameResolver.from_reconciler(reconciler)
        canonical_mapping = resolver.get_canonical_mapping()

        if canonical_mapping:
            if bbox_writer:
                bbox_writer.apply_track_name_mapping(canonical_mapping)
            if seg_writer:
                seg_writer.apply_track_name_mapping(canonical_mapping)
            if slp_writer:
                slp_writer.apply_track_name_mapping(canonical_mapping)

    # Apply track name resolution from mask reconciler to writers
    if mask_reconciler and not reconciler:
        id_map = mask_reconciler.build_id_map()
        resolver = TrackNameResolver.from_id_map(id_map)
        canonical_mapping = resolver.get_canonical_mapping()

        if canonical_mapping:
            if bbox_writer:
                bbox_writer.apply_track_name_mapping(canonical_mapping)
            if seg_writer:
                seg_writer.apply_track_name_mapping(canonical_mapping)

    if bbox_writer:
        bbox_writer.save()
        if not quiet:
            console.print(
                f"[green]Saved bounding boxes:[/green] {bbox_writer.output_path}"
            )

    if seg_writer:
        seg_writer.finalize()
        if not quiet:
            console.print(
                f"[green]Saved segmentation masks:[/green]"
                f" {seg_writer.output_path}"
            )

    if slp_writer:
        slp_writer.finalize()
        if not quiet:
            console.print(
                f"[green]Saved tracked poses:[/green]"
                f" {slp_writer.output_path}"
            )
            if reconciler:
                swaps = reconciler.detect_swaps()
                if swaps:
                    console.print(
                        f"  [yellow]Warning: {len(swaps)} identity swap(s)"
                        " detected[/yellow]"
                    )

    # Report mask reconciliation swaps
    if mask_reconciler and not quiet:
        swaps = mask_reconciler.detect_swaps()
        if swaps:
            console.print(
                f"  [yellow]Warning: {len(swaps)} mask identity swap(s)"
                " detected[/yellow]"
            )
        stats = mask_reconciler.get_iou_stats()
        if stats["mean"] > 0:
            console.print(
                f"  Mask IoU: mean={stats['mean']:.2f},"
                f" min={stats['min']:.2f}, max={stats['max']:.2f}"
            )

    # Summary
    if not quiet:
        console.print()
        if _interrupted:
            console.print(
                f"[yellow]Processed {frames_processed}/{frames_to_process}"
                " frames (interrupted)[/yellow]"
            )
        else:
            console.print(
                f"[green]Processed {frames_processed} frames,"
                f" {total_objects} objects tracked[/green]"
            )


# =============================================================================
# auth command
# =============================================================================


@app.command()
@click.option(
    "--token",
    "-t",
    default=None,
    help="Login with a HuggingFace token.",
)
def auth(token):
    """Check HuggingFace authentication status for SAM3 model access.

    SAM3 is a gated model that requires:

    \b
    1. A HuggingFace account
    2. Accepting the model license at https://huggingface.co/facebook/sam3

    Use --token to login, or run 'uvx hf auth login' for interactive
    authentication.
    """
    from huggingface_hub import login as hf_login

    from .auth import (
        SAM3_REPO_ID,
        check_authentication,
        check_model_access,
        get_username,
    )

    # Handle login request first
    if token:
        console.print()
        console.print("[bold]HuggingFace Login[/bold]")
        try:
            hf_login(token=token)
            console.print(
                "[green]Successfully logged in with provided token.[/green]"
            )
            console.print()
        except Exception as e:
            console.print(f"[red]Login failed: {e}[/red]")
            raise SystemExit(1)

    # Check authentication status
    is_authenticated = check_authentication()
    username = get_username() if is_authenticated else None
    has_model_access = check_model_access()

    # Build status table
    table = Table(title="HuggingFace Authentication Status", show_header=False)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")

    if is_authenticated:
        table.add_row("Authenticated", "[green]Yes[/green]")
        table.add_row("Username", username or "Unknown")
    else:
        table.add_row("Authenticated", "[red]No[/red]")

    table.add_row("SAM3 model", SAM3_REPO_ID)
    if has_model_access:
        table.add_row("Model access", "[green]Granted[/green]")
    else:
        table.add_row("Model access", "[red]Not granted[/red]")

    console.print()
    console.print(table)

    issues_found = False

    if not is_authenticated:
        issues_found = True
        console.print()
        console.print("[red]⚠ Not authenticated with HuggingFace Hub[/red]")
        console.print()
        console.print("  [bold]Step 1:[/bold] Create a token at:")
        console.print(
            "    [link=https://huggingface.co/settings/tokens]"
            "https://huggingface.co/settings/tokens[/link]"
        )
        console.print()
        console.print("    - Click [bold]Create new token[/bold]")
        console.print("    - Name it: [cyan]sam-track[/cyan]")
        console.print(
            "    - Select [bold]Read[/bold] permission"
            " (top tab, not fine-grained)"
        )
        console.print()
        console.print("  [bold]Step 2:[/bold] Login with your token:")
        console.print("    [cyan]uv run sam-track auth --token hf_...[/cyan]")
        console.print()
        console.print("  Alternatives:")
        console.print("    [cyan]uvx hf auth login[/cyan]  (interactive)")
        console.print("    [cyan]export HF_TOKEN=hf_...[/cyan]  (env var)")

    if is_authenticated and not has_model_access:
        issues_found = True
        console.print()
        console.print("[red]⚠ No access to SAM3 model[/red]")
        console.print()
        console.print(
            "  SAM3 is a gated model that requires accepting Meta's license."
        )
        console.print()
        console.print(
            f"  Request access at:"
            f" [link=https://huggingface.co/{SAM3_REPO_ID}]"
            f"https://huggingface.co/{SAM3_REPO_ID}[/link]"
        )
        console.print()
        console.print(
            "  After approval, run"
            " [cyan]uv run sam-track auth[/cyan] again to verify."
        )

    if not issues_found:
        console.print()
        console.print("[green]✓[/green] Ready to use SAM3!")
        console.print()
        console.print(
            '  Run [cyan]uv run sam-track track <video> --text "object"'
            " --out-bbox[/cyan] to get started."
        )
    else:
        raise SystemExit(1)


# =============================================================================
# system command
# =============================================================================


@app.command()
def system():
    """Display system information and GPU status."""
    import torch

    from .auth import (
        SAM3_REPO_ID,
        check_authentication,
        check_model_access,
        get_username,
    )

    # System info table
    table = Table(title="System Information", show_header=False)
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("sam-track version", __version__)
    table.add_row("Python version", sys.version.split()[0])
    table.add_row("Platform", platform.platform())
    table.add_row("PyTorch version", torch.__version__)
    table.add_row("CUDA available", str(torch.cuda.is_available()))

    driver_version = get_nvidia_driver_version()
    driver_warning = None

    if driver_version:
        is_compatible, min_version = check_driver_version(driver_version)
        if is_compatible:
            table.add_row("Driver version", f"{driver_version}")
        else:
            table.add_row("Driver version", f"[red]{driver_version}[/red]")
            driver_warning = (driver_version, min_version)

    if torch.cuda.is_available():
        table.add_row("CUDA version", torch.version.cuda or "N/A")
        table.add_row("cuDNN version", str(torch.backends.cudnn.version()))
        table.add_row("GPU count", str(torch.cuda.device_count()))

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        table.add_row("MPS available", "True")

    console.print(table)

    # Driver version warning
    if driver_warning:
        current, minimum = driver_warning
        console.print()
        console.print(
            f"[red]⚠ Driver version {current} is below the minimum"
            f" required ({minimum}) for CUDA 13.0.[/red]"
        )
        console.print(
            "[yellow]  Please update your NVIDIA driver:"
            " https://www.nvidia.com/drivers[/yellow]"
        )
        if not torch.cuda.is_available():
            console.print(
                "[yellow]  This is likely why CUDA"
                " is not available.[/yellow]"
            )

    # GPU details
    if torch.cuda.is_available():
        console.print()
        gpu_table = Table(title="GPU Details")
        gpu_table.add_column("ID", style="cyan")
        gpu_table.add_column("Name", style="white")
        gpu_table.add_column("Compute Cap.", style="green")
        gpu_table.add_column("Memory", style="yellow")

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            memory_gb = props.total_memory / (1024**3)
            gpu_table.add_row(
                str(i),
                props.name,
                f"{props.major}.{props.minor}",
                f"{memory_gb:.1f} GB",
            )

        console.print(gpu_table)

        console.print()
        try:
            x = torch.randn(100, 100, device="cuda")
            y = torch.randn(100, 100, device="cuda")
            _ = torch.mm(x, y)
            console.print("[green]✓[/green] CUDA tensor operations working")
        except Exception as e:
            console.print(
                f"[red]✗[/red] CUDA tensor operations failed: {e}"
            )

    elif (
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    ):
        console.print()
        try:
            x = torch.randn(100, 100, device="mps")
            y = torch.randn(100, 100, device="mps")
            _ = torch.mm(x, y)
            console.print("[green]✓[/green] MPS tensor operations working")
        except Exception as e:
            console.print(
                f"[red]✗[/red] MPS tensor operations failed: {e}"
            )

    else:
        console.print()
        console.print(
            "[yellow]![/yellow] No GPU acceleration available, using CPU"
        )

    # HuggingFace authentication status
    console.print()
    auth_table = Table(
        title="HuggingFace Authentication", show_header=False
    )
    auth_table.add_column("Property", style="cyan")
    auth_table.add_column("Value", style="white")

    is_authenticated = check_authentication()
    has_model_access = check_model_access()

    if is_authenticated:
        username = get_username()
        auth_table.add_row("Authenticated", "[green]Yes[/green]")
        auth_table.add_row("Username", username or "Unknown")
    else:
        auth_table.add_row("Authenticated", "[red]No[/red]")

    if has_model_access:
        auth_table.add_row("SAM3 access", "[green]Granted[/green]")
    else:
        auth_table.add_row("SAM3 access", "[red]Not granted[/red]")

    console.print(auth_table)

    if not is_authenticated:
        console.print()
        console.print(
            "[yellow]![/yellow] Run [cyan]sam-track auth[/cyan]"
            " to set up HuggingFace authentication"
        )
    elif not has_model_access:
        console.print()
        console.print(
            f"[yellow]![/yellow] Request SAM3 access at:"
            f" [link=https://huggingface.co/{SAM3_REPO_ID}]"
            f"https://huggingface.co/{SAM3_REPO_ID}[/link]"
        )


if __name__ == "__main__":
    app()
