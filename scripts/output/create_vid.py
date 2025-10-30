#!/usr/bin/env python3
"""
make_video.py — Turn sequential PNG frames into a video.

Examples:
  python create_vid.py /path/to/frames --pattern "frame_*.png" --fps 30 -o output.mp4
  python create_vid.py . --pattern "frame_*.png" --fps 24 --codec mp4v -o movie.mp4
  python create_vid.py frames --auto-resize --fps 60 -o timelapse.mp4
"""

import argparse
import re
from pathlib import Path
import sys

import cv2
import numpy as np


def natural_numeric_key(p: Path):
    # Split filename into chunks of digits and non-digits for natural sort
    parts = re.split(r'(\d+)', p.stem)
    key = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part)
    # Add suffix too, just in case there's info after stem
    key.append(p.suffix)
    return tuple(key)


def detect_sequence_gaps(files):
    # Try to extract the last integer in the stem to spot gaps (frame_0, frame_1, ...)
    nums = []
    for f in files:
        m = re.findall(r'(\d+)', f.stem)
        if m:
            nums.append(int(m[-1]))
    gaps = []
    if nums:
        nums_sorted = sorted(nums)
        for a, b in zip(nums_sorted, nums_sorted[1:]):
            if b != a + 1:
                gaps.append((a, b))
    return gaps


def main():
    parser = argparse.ArgumentParser(description="Combine sequential image frames into a video.")
    parser.add_argument("input_dir", type=str, help="Directory containing the PNG frames.")
    parser.add_argument("--pattern", type=str, default="frame_*.png",
                        help="Glob pattern for frames (default: frame_*.png)")
    parser.add_argument("--fps", type=float, default=30.0, help="Frames per second (default: 30)")
    parser.add_argument("-o", "--output", type=str, default="output.mp4", help="Output video filename")
    parser.add_argument("--codec", type=str, default="mp4v",
                        help="FourCC codec (mp4v is broadly supported; examples: mp4v, avc1, H264, MJPG)")
    parser.add_argument("--auto-resize", action="store_true",
                        help="Automatically resize frames to match the first frame's size")
    parser.add_argument("--quiet", action="store_true", help="Reduce logging")
    args = parser.parse_args()

    in_dir = Path(args.input_dir).expanduser().resolve()
    if not in_dir.is_dir():
        print(f"ERROR: {in_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    files = sorted(in_dir.glob(args.pattern), key=natural_numeric_key)

    if not files:
        print(f"ERROR: No files matched {args.pattern} in {in_dir}", file=sys.stderr)
        sys.exit(1)

    # Warn about gaps in numeric sequence
    gaps = detect_sequence_gaps(files)
    if gaps and not args.quiet:
        print("Warning: Detected gaps in the sequence:")
        for a, b in gaps:
            print(f"  Missing frames between {a} and {b}")

    # Read first frame to get frame size
    first = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
    if first is None:
        print(f"ERROR: Failed to read first frame: {files[0]}", file=sys.stderr)
        sys.exit(1)

    # If frame has alpha, drop it (most codecs expect 3 channels)
    if first.ndim == 3 and first.shape[2] == 4:
        first = cv2.cvtColor(first, cv2.COLOR_BGRA2BGR)

    height, width = first.shape[:2]

    # Setup VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    out_path = Path(args.output).expanduser().resolve()
    vw = cv2.VideoWriter(str(out_path), fourcc, args.fps, (width, height))
    if not vw.isOpened():
        print("ERROR: Could not open video writer. Try a different --codec (e.g., MJPG) or output extension.",
              file=sys.stderr)
        sys.exit(1)

    written = 0
    for i, f in enumerate(files, start=1):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if img is None:
            if not args.quiet:
                print(f"Skipping unreadable frame: {f}", file=sys.stderr)
            continue

        # Drop alpha channel if present
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        h, w = img.shape[:2]
        if (w, h) != (width, height):
            if args.auto_resize:
                img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
            else:
                print(f"ERROR: Frame {f.name} is {w}x{h}, but first frame is {width}x{height}. "
                      f"Use --auto-resize to resize automatically.", file=sys.stderr)
                vw.release()
                sys.exit(1)

        vw.write(img)
        written += 1
        if not args.quiet and (i % 50 == 0 or i == len(files)):
            print(f"Wrote {written}/{len(files)} frames...")

    vw.release()
    if written == 0:
        print("ERROR: No frames were written.", file=sys.stderr)
        sys.exit(1)

    if not args.quiet:
        print(f"✅ Done. {written} frames → {out_path} at {args.fps} fps using codec {args.codec}.")


if __name__ == "__main__":
    main()