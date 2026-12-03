import os
from typing import Iterable, Tuple, Sequence

import cv2
import numpy as np
from tqdm import tqdm, trange

import peyes._DataModels.config as cnfg
import peyes._utils.visualization_utils as vis_utils
from peyes._utils.event_utils import calculate_sampling_rate, parse_label

_DEFAULT_EXTENSION = ".mp4"
_DEFAULT_CODEC = cv2.VideoWriter_fourcc(*"mp4v")


def _iter_rendered_frames(
        x: np.ndarray,
        y: np.ndarray,
        labels: Sequence,
        resolution: Tuple[int, int],
        bg_image: np.ndarray = None,
        bg_image_format: str = "BGR",
        bg_image_alpha: float = 1,
        label_colors: vis_utils.LabelColormapType = None,
        gaze_radius: int = 10,
        verbose: bool = False,
) -> Iterable[np.ndarray]:
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if not len(x_arr) == len(y_arr) == len(labels):
        raise ValueError("All input arrays must have the same length.")
    parsed_labels = [parse_label(lbl) for lbl in labels]
    bg = vis_utils.create_image(resolution, bg_image, bg_image_alpha, bg_image_format, "#000000")
    resolved_colors = vis_utils.get_label_colormap(label_colors)
    for i in trange(len(x_arr), desc="Creating Frames", disable=not verbose):
        curr_img = bg.copy()
        if np.isfinite(x_arr[i]) and np.isfinite(y_arr[i]):
            rgb = resolved_colors.get(parsed_labels[i], resolved_colors[cnfg.EventLabelEnum.UNDEFINED])
            bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
            cv2.circle(curr_img, (int(x_arr[i]), int(y_arr[i])), gaze_radius, bgr, -1)
        yield curr_img


def create_video(
        t: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        labels: np.ndarray,
        output_path: str,
        resolution: Tuple[int, int],
        bg_image: np.ndarray = None,
        bg_image_format: str = "BGR",
        label_colors: vis_utils.LabelColormapType = None,
        gaze_radius: int = 10,
        codec: int = _DEFAULT_CODEC,
        extension: str = _DEFAULT_EXTENSION,
        verbose: bool = False,
) -> str:
    """
    Creates a video file from gaze data, streaming frames directly to disk without buffering the entire recording in RAM.
    """
    t_arr = np.asarray(t, dtype=float).reshape(-1)
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if not len(t_arr) == len(x_arr) == len(y_arr) == len(labels):
        raise ValueError("All input arrays must have the same length.")
    fps = round(calculate_sampling_rate(t_arr))
    frame_stream = _iter_rendered_frames(
        x=x_arr, y=y_arr, labels=labels, resolution=resolution,
        bg_image=bg_image, bg_image_format=bg_image_format,
        label_colors=label_colors, gaze_radius=gaze_radius, verbose=False,
    )
    return _write_video(
        frame_stream, output_path, fps=fps, codec=codec, extension=extension,
        verbose=verbose, frame_size=resolution, total_frames=len(t_arr),
    )


def create_frames(
        x: np.ndarray,
        y: np.ndarray,
        labels: np.ndarray,
        resolution: Tuple[int, int],
        bg_image: np.ndarray = None,
        bg_image_format: str = "BGR",
        bg_image_alpha: float = 1,
        label_colors: vis_utils.LabelColormapType = None,
        gaze_radius: int = 10,
        verbose: bool = False,
) -> Sequence[np.ndarray]:
    """
    Creates a list of BGRA frames (numpy arrays) from gaze data.
    """
    return list(_iter_rendered_frames(
        x=x, y=y, labels=labels, resolution=resolution,
        bg_image=bg_image, bg_image_format=bg_image_format, bg_image_alpha=bg_image_alpha,
        label_colors=label_colors, gaze_radius=gaze_radius, verbose=verbose,
    ))


def _write_video(
        frames: Iterable[np.ndarray],
        output_path: str,
        fps: int = 30,
        codec: int = _DEFAULT_CODEC,
        extension: str = _DEFAULT_EXTENSION,
        verbose: bool = False,
        frame_size: Tuple[int, int] = None,
        total_frames: int = None,
) -> str:
    if not output_path.endswith(extension):
        output_path += extension
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    if verbose:
        print(f"Writing video to: {output_path}")
    it = iter(frames)
    first = next(it, None)
    if first is None:
        raise ValueError("Cannot write an empty frame sequence to video")
    if frame_size is None:
        h, w = first.shape[:2]
        frame_size = (w, h)
    writer = cv2.VideoWriter(output_path, codec, fps, frame_size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Failed to open video writer for path `{output_path}` with codec `{codec}`")
    try:
        def _all_frames():
            yield first
            yield from it

        for frame in tqdm(_all_frames(), total=total_frames, desc="Writing Frames", disable=not verbose):
            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
            writer.write(frame)
    finally:
        writer.release()
    if verbose:
        print("Video writing complete.")
    return output_path


