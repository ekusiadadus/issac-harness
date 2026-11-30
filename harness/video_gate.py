"""Check demo video quality and physics traces (`harness video-check`).

Blocks low-framerate slideshows (< 30 fps), low-resolution videos (< 1920x1080),
duplicate-frame padding (faking 30/60 fps from 6 fps frames!), static filler openings,
black legal-disclaimer end cards, and missing >= 120 Hz physics simulation traces.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


def _ffprobe_info(video_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,codec_name:format=duration,size",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout)
    streams = data.get("streams", [])
    if not streams:
        raise ValueError(f"{video_path}: no video stream found")
    st = streams[0]
    fmt = data.get("format", {})
    num, den = map(int, str(st.get("r_frame_rate", "0/1")).split("/"))
    fps = num / den if den else 0.0
    duration = float(fmt.get("duration", 0.0))
    nb_frames = int(st.get("nb_frames") or round(duration * fps))
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": round(fps, 4),
        "nb_frames": nb_frames,
        "duration_s": round(duration, 4),
        "codec": st.get("codec_name", ""),
        "size_bytes": int(fmt.get("size", 0)),
        "sha256": hashlib.file_digest(video_path.open("rb"), "sha256").hexdigest(),
    }


def _sample_video_frames(video_path: Path, max_frames: int = 180) -> list[np.ndarray]:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        "scale=320:180",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    frame_bytes = 320 * 180 * 3
    total = len(proc.stdout) // frame_bytes
    return [
        np.frombuffer(proc.stdout[i * frame_bytes : (i + 1) * frame_bytes], dtype=np.uint8).reshape((180, 320, 3))
        for i in range(total)
    ]


def check_demo_video(
    video_path: Path,
    physics_trace_path: Path | None = None,
    min_fps: float = 30.0,
    min_width: int = 1920,
    min_height: int = 1080,
) -> dict:
    video_path = Path(video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    errors: list[str] = []
    meta = _ffprobe_info(video_path)

    if meta["fps"] < min_fps - 1e-3:
        errors.append(
            f"framerate {meta['fps']} fps is below minimum {min_fps} fps (low-fps slideshow captures are forbidden)"
        )
    if meta["width"] < min_width or meta["height"] < min_height:
        errors.append(
            f"resolution {meta['width']}x{meta['height']} is below minimum {min_width}x{min_height}"
        )
    if meta["duration_s"] < 4.0:
        errors.append(f"duration {meta['duration_s']}s is too short (< 4.0s) for a verifiable motion demo")

    # Decode consecutive frames to ban frozen openings, duplicate-frame rate faking, and dark disclaimer cards
    samples = _sample_video_frames(video_path, max_frames=min(meta["nb_frames"], 240))
    identical_adjacent = 0
    for i in range(1, len(samples)):
        mad = float(np.mean(np.abs(samples[i].astype(np.int16) - samples[i - 1].astype(np.int16))))
        if mad < 0.08:
            identical_adjacent += 1
    dup_ratio = identical_adjacent / max(1, len(samples) - 1)
    if dup_ratio > 0.20:
        errors.append(
            f"{dup_ratio * 100:.1f}% of consecutive frames are near-identical (max 20% allowed; "
            "static slide padding or frame-duplicated low-fps video is forbidden)"
        )

    # Check tail frame isn't a near-black text-only disclaimer screen
    tail_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-sseof",
        "-1.0",
        "-i",
        str(video_path),
        "-vf",
        "scale=320:180",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    tail_proc = subprocess.run(tail_cmd, capture_output=True, check=False)
    tail_dark_fraction = 0.0
    if len(tail_proc.stdout) == 320 * 180 * 3:
        tail_arr = np.frombuffer(tail_proc.stdout, dtype=np.uint8).reshape((180, 320, 3))
        luma = 0.2126 * tail_arr[..., 0] + 0.7152 * tail_arr[..., 1] + 0.0722 * tail_arr[..., 2]
        tail_dark_fraction = float(np.mean(luma < 28.0))
        if tail_dark_fraction > 0.88:
            errors.append(
                f"ending frame is {tail_dark_fraction * 100:.1f}% dark background (> 88%); "
                "black text-only disclaimer end cards are forbidden"
            )

    trace_summary = None
    if physics_trace_path is not None:
        p_path = Path(physics_trace_path).resolve()
        if not p_path.is_file():
            errors.append(f"missing physics trace file: {p_path}")
        else:
            tr = json.loads(p_path.read_text())
            solver = str(tr.get("physics_engine", ""))
            hz = float(tr.get("solver_hz", 0.0))
            dyn_bodies = int(tr.get("dynamic_body_count", 0))
            joint_count = int(tr.get("joint_count", 0))
            contacts_verified = int(tr.get("total_active_contacts_logged", 0))
            disabled_bodies = int(tr.get("disabled_rigid_bodies", 0))
            if not solver or "kinematic" in solver.lower():
                errors.append(f"physics trace engine {solver!r} is kinematic-only; require real rigid/multi-body solver")
            if hz < 120.0:
                errors.append(f"physics solver rate {hz} Hz is below minimum 120 Hz")
            if dyn_bodies < 5:
                errors.append(f"only {dyn_bodies} dynamic bodies in physics trace; expected full-scene dynamic props & machines")
            if joint_count < 1:
                errors.append("physics trace has 0 articulated joints")
            if contacts_verified < 10:
                errors.append(f"physics trace logged only {contacts_verified} active contacts")
            if disabled_bodies > 0:
                errors.append(f"physics trace reports {disabled_bodies} disabled rigid bodies (must be 0)")
            trace_summary = {
                "physics_engine": solver,
                "solver_hz": hz,
                "dynamic_body_count": dyn_bodies,
                "joint_count": joint_count,
                "total_active_contacts_logged": contacts_verified,
                "trace_sha256": hashlib.file_digest(p_path.open("rb"), "sha256").hexdigest(),
            }

    return {
        "status": "fail" if errors else "pass",
        "video": str(video_path),
        "metadata": meta,
        "duplicate_adjacent_ratio": round(dup_ratio, 4),
        "tail_dark_fraction": round(tail_dark_fraction, 4),
        "physics_trace": trace_summary,
        "errors": errors,
    }
