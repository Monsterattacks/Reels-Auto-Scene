#!/usr/bin/env python3
"""
Automatic scene-cut Shorts maker for ArcaTales.

- Detects scene changes automatically with PySceneDetect (no fixed interval).
- Takes 2 seconds before + 2 seconds after each detected cut by default.
- Groups 15 cut windows (15 x 4 sec = about 60 sec) into each Short.
- Creates 1080x1920 vertical video with blurred background and fitted foreground.
- Removes audio completely.

Requirements:
    FFmpeg + ffprobe on PATH
    pip install "scenedetect[opencv]"

Usage:
    py shorts_auto_scene.py "Strigoi.mp4"
    py shorts_auto_scene.py "Strigoi.mp4" --threshold 27
    py shorts_auto_scene.py "Strigoi.mp4" --before 2 --after 2 --cuts-per-short 15
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

WIDTH = 1080
HEIGHT = 1920
FPS = 30


def require_tools() -> None:
    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        raise RuntimeError(
            "Missing required command(s): " + ", ".join(missing) +
            ". Make sure FFmpeg and ffprobe are installed and on PATH."
        )


def run_checked(command: list[str]) -> subprocess.CompletedProcess:
    result = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode != 0:
        details = result.stderr[-7000:] if result.stderr else "No error details returned."
        raise RuntimeError(details)
    return result


def probe_duration(video_path: Path) -> float:
    result = run_checked([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ])
    try:
        return float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("Could not read the source video duration with ffprobe.") from exc


def detect_cuts(video_path: Path, threshold: float):
    try:
        from scenedetect import open_video, SceneManager
        from scenedetect.detectors import ContentDetector
    except ImportError as exc:
        raise RuntimeError(
            'PySceneDetect is not installed for this Python. Run: '
            'py -m pip install "scenedetect[opencv]"'
        ) from exc

    print(f"\nScanning for scene changes (ContentDetector threshold={threshold:g})...")
    video = open_video(str(video_path))
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=threshold))
    manager.detect_scenes(video=video, show_progress=True)
    scenes = manager.get_scene_list()

    # Each scene after the first begins at a detected cut.
    cuts = [scene[0].get_seconds() for scene in scenes[1:]]
    return cuts, len(scenes)


def make_windows(cuts: list[float], duration: float, before: float,
                 after: float) -> tuple[list[tuple[float, float]], int]:
    windows = []
    skipped_edges = 0
    last_end = -1.0

    for cut in cuts:
        start = cut - before
        end = cut + after

        # Do not create truncated windows at the beginning/end of the source.
        if start < 0 or end > duration:
            skipped_edges += 1
            continue

        # Avoid reusing overlapping source footage if cuts are unusually close.
        if start < last_end:
            print(f"Warning: skipped overlapping cut at {cut:.3f}s.")
            continue

        windows.append((start, end))
        last_end = end

    return windows, skipped_edges


def write_cut_report(path: Path, cuts: list[float], windows: list[tuple[float, float]]) -> None:
    accepted = {round((start + end) / 2, 4): (start, end) for start, end in windows}
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["cut_time_seconds", "extract_start_seconds", "extract_end_seconds", "accepted"])
        for cut in cuts:
            key = round(cut, 4)
            if key in accepted:
                start, end = accepted[key]
                writer.writerow([f"{cut:.3f}", f"{start:.3f}", f"{end:.3f}", "yes"])
            else:
                writer.writerow([f"{cut:.3f}", "", "", "no"])


def group_windows(windows: list[tuple[float, float]], per_short: int,
                  min_last: int) -> list[list[tuple[float, float]]]:
    groups = []
    for index in range(0, len(windows), per_short):
        group = windows[index:index + per_short]
        if len(group) == per_short or len(group) >= min_last:
            groups.append(group)
    return groups


def build_filtergraph(group: list[tuple[float, float]], before: float,
                      after: float, blur: int, brightness: float) -> str:
    chains = []
    video_labels = []

    source_labels = "".join(f"[src{i}]" for i in range(len(group)))
    chains.append(f"[0:v]split={len(group)}{source_labels}")

    for i, (start, end) in enumerate(group):
        bg_in = f"bg{i}in"
        fg_in = f"fg{i}in"
        bg = f"bg{i}"
        fg = f"fg{i}"
        out = f"v{i}"
        chains.append(
            f"[src{i}]trim=start={start:.6f}:end={end:.6f},"
            f"setpts=PTS-STARTPTS,split=2[{bg_in}][{fg_in}]"
        )
        chains.append(
            f"[{bg_in}]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,"
            f"crop={WIDTH}:{HEIGHT},boxblur={blur}:2,"
            f"eq=brightness={brightness:.3f}[{bg}]"
        )
        chains.append(
            f"[{fg_in}]scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease[{fg}]"
        )
        chains.append(
            f"[{bg}][{fg}]overlay=(W-w)/2:(H-h)/2,"
            f"setsar=1,fps={FPS},format=yuv420p[{out}]"
        )
        video_labels.append(f"[{out}]")

    chains.append(
        "".join(video_labels) +
        f"concat=n={len(group)}:v=1:a=0[outv]"
    )
    return ";".join(chains)


def render_group(source: Path, output: Path, group: list[tuple[float, float]],
                 before: float, after: float, blur: int, brightness: float,
                 crf: int, preset: str) -> None:
    graph = build_filtergraph(group, before, after, blur, brightness)
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source),
        "-filter_complex", graph,
        "-map", "[outv]", "-an",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-r", str(FPS), "-fps_mode", "cfr",
        "-movflags", "+faststart",
        str(output.with_name(output.stem + ".partial.mp4"))
    ]
    partial = output.with_name(output.stem + ".partial.mp4")
    run_checked(command)

    # Validate that FFmpeg created a readable output before publishing its name.
    run_checked([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=p=0", str(partial)
    ])
    partial.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Detect scene cuts automatically and create silent vertical Shorts."
    )
    parser.add_argument("video", help="Source video path, e.g. Strigoi.mp4")
    parser.add_argument("--before", type=float, default=2.0,
                        help="Seconds to take before each cut (default: 2)")
    parser.add_argument("--after", type=float, default=2.0,
                        help="Seconds to take after each cut (default: 2)")
    parser.add_argument("--cuts-per-short", type=int, default=15,
                        help="Detected cuts per Short; 15 x 4 sec is about 60 sec (default: 15)")
    parser.add_argument("--min-last-cuts", type=int, default=8,
                        help="Keep final Short only if it has at least this many cut windows (default: 8)")
    parser.add_argument("--threshold", type=float, default=27.0,
                        help="PySceneDetect ContentDetector threshold (default: 27)")
    parser.add_argument("--blur", type=int, default=20,
                        help="Background blur strength (default: 20)")
    parser.add_argument("--brightness", type=float, default=-0.15,
                        help="Background brightness adjustment (default: -0.15)")
    parser.add_argument("--crf", type=int, default=20,
                        help="H.264 quality; lower means larger/better (default: 20)")
    parser.add_argument("--preset", default="veryfast",
                        help="x264 encoding preset (default: veryfast)")
    parser.add_argument("--out", default="shorts_auto_out",
                        help="Output folder (default: shorts_auto_out)")
    args = parser.parse_args()

    source = Path(args.video).expanduser().resolve()
    if not source.is_file():
        raise RuntimeError(f"Video file not found: {source}")
    if args.before <= 0 or args.after <= 0:
        raise RuntimeError("--before and --after must be greater than zero.")
    if args.cuts_per_short < 1:
        raise RuntimeError("--cuts-per-short must be at least 1.")
    if not 1 <= args.min_last_cuts <= args.cuts_per_short:
        raise RuntimeError("--min-last-cuts must be between 1 and --cuts-per-short.")
    if args.blur < 0:
        raise RuntimeError("--blur cannot be negative.")

    require_tools()
    output_dir = Path(args.out).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    duration = probe_duration(source)
    cuts, scene_count = detect_cuts(source, args.threshold)
    windows, skipped_edges = make_windows(cuts, duration, args.before, args.after)
    report = output_dir / f"{source.stem}_scene_report.csv"
    write_cut_report(report, cuts, windows)

    groups = group_windows(windows, args.cuts_per_short, args.min_last_cuts)

    print("\n--- Detection summary ---")
    print(f"Video duration: {duration:.2f} sec")
    print(f"Detected scenes: {scene_count}")
    print(f"Detected cuts: {len(cuts)}")
    print(f"Usable cut windows: {len(windows)}")
    print(f"Skipped incomplete edge windows: {skipped_edges}")
    print(f"Window length: {args.before + args.after:.1f} sec")
    print(f"Target Short length: about {args.cuts_per_short * (args.before + args.after):.0f} sec")
    print(f"Cut report: {report}")

    if not groups:
        print(
            "\nNo Shorts were created. There are not enough usable cuts. "
            "Try lowering --min-last-cuts or changing --threshold."
        )
        return 0

    for number, group in enumerate(groups, start=1):
        output = output_dir / f"{source.stem}_auto_short_{number:02d}.mp4"
        expected = sum(end - start for start, end in group)
        print(f"\nRendering Short {number}/{len(groups)} ({len(group)} cuts, about {expected:.1f} sec)...")
        render_group(
            source, output, group, args.before, args.after,
            args.blur, args.brightness, args.crf, args.preset
        )
        print(f"Created: {output}")

    print("\nAll done. Outputs contain no audio.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
