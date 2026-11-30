"""
Usage:
    python run_all.py                          # videos/  -> outputs/
    python run_all.py my_videos my_results     # my_videos/ -> my_results/
    python run_all.py phase3_videos phase3_test_outputs --phase 3  # force the phase (if the file names do not say it)

The phase of each video is read from its name (group_X_phase1_static_..., group_X_phase2_pan_...,
group_X_phase3_pan_dynamic_...), unless --phase is given.
"""
import argparse
import re
from pathlib import Path

import phase1
import phase2
import phase3

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}
PHASES = {1: phase1.process_video, 2: phase2.process_video, 3: phase3.process_video}


def guess_phase(name):
    """Phase written in the file name, or None."""
    name = name.lower()
    explicit = re.search(r"phase([123])(?!\d)", name)
    if explicit:
        return int(explicit[1])
    if "dynamic" in name and "pan" in name:
        return 3
    if "pan" in name:
        return 2
    if "static" in name:
        return 1
    if "dynamic" in name:
        return 3
    return None


def main():
    parser = argparse.ArgumentParser(description="Run the right phase on all the videos of a folder")
    parser.add_argument("input", nargs="?", default="videos", help="folder with the videos (default: videos)")
    parser.add_argument("output", nargs="?", default="outputs", help="folder for the results (default: outputs)")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], help="force the phase for all the videos")
    args = parser.parse_args()

    in_dir = Path(args.input)
    if not in_dir.is_dir():
        raise SystemExit(f"Folder not found: {in_dir}")
    # .suffix.lower() so that phone files named .MP4 are also found
    videos = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
    if not videos:
        raise SystemExit(f"No video found in {in_dir}")

    failed = []
    for k, video in enumerate(videos, start=1):
        phase = args.phase or guess_phase(video.name)
        print(f"\n[{k}/{len(videos)}] {video.name} -> phase {phase}")
        if phase is None:
            print("  SKIPPED: the phase is not in the file name, use --phase")
            failed.append(video.name)
            continue
        try:
            PHASES[phase](video, args.output)
        except Exception as error:   # one broken video should not stop the others
            print(f"  FAILED: {error}")
            failed.append(video.name)

    print(f"\nFinished: {len(videos) - len(failed)}/{len(videos)} videos processed, results in {args.output}/")
    if failed:
        print("Failed:", ", ".join(failed))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
