"""
Usage:
    python run_all.py
    python run_all.py my_videos my_results
    python run_all.py phase3_videos phase3_test_outputs --phase 3
    python run_all.py --threads 12

The phase of each video is read from its name,
unless --phase is given.
"""

import argparse
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import phase1
import phase2
import phase3


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

PHASES = {
    1: phase1.process_video,
    2: phase2.process_video,
    3: phase3.process_video,
}

PRINT_LOCK = Lock()


def safe_print(*args, **kwargs):
    with PRINT_LOCK:
        print(*args, **kwargs, flush=True)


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


def process_single_video(video, output, forced_phase):
    """Process one video in a worker thread."""

    phase = forced_phase or guess_phase(video.name)

    if phase is None:
        safe_print(
            f"[SKIPPED] {video.name}: "
            "phase not found, use --phase"
        )
        return False

    safe_print(f"[STARTED] {video.name} -> phase {phase}")

    try:
        PHASES[phase](video, output)
        return True

    except Exception as error:
        safe_print(f"[FAILED] {video.name}: {error}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Process videos in parallel"
    )

    parser.add_argument(
        "input",
        nargs="?",
        default="videos",
        help="folder with the videos (default: videos)",
    )

    parser.add_argument(
        "output",
        nargs="?",
        default="outputs",
        help="folder for the results (default: outputs)",
    )

    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2, 3],
        help="force the phase for all the videos",
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=12,
        help="number of parallel threads (default: 12)",
    )

    args = parser.parse_args()

    if args.threads < 1:
        parser.error("--threads must be at least 1")

    in_dir = Path(args.input)

    if not in_dir.is_dir():
        raise SystemExit(f"Folder not found: {in_dir}")

    videos = sorted(
        p for p in in_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    if not videos:
        raise SystemExit(f"No video found in {in_dir}")

    Path(args.output).mkdir(parents=True, exist_ok=True)

    failed = []
    total = len(videos)

    print(
        f"Processing {total} videos "
        f"with {args.threads} threads...\n"
    )

    # Run videos in parallel using 12 threads by default.
    with ThreadPoolExecutor(max_workers=args.threads) as executor:

        futures = {
            executor.submit(
                process_single_video,
                video,
                args.output,
                args.phase,
            ): video
            for video in videos
        }

        # Collect results as each video finishes.
        for k, future in enumerate(
            as_completed(futures), start=1
        ):
            video = futures[future]

            try:
                success = future.result()
            except Exception as error:
                safe_print(f"[ERROR] {video.name}: {error}")
                success = False

            if not success:
                failed.append(video.name)

            status = "DONE" if success else "FAILED"

            safe_print(
                f"[{k}/{total}] [{status}] "
                f"{video.name} ({100 * k / total:.1f}%)"
            )

    print(
        f"\nFinished: {total - len(failed)}/{total} "
        f"videos processed, results in {args.output}/"
    )

    if failed:
        print("Failed:", ", ".join(sorted(failed)))
        raise SystemExit(1)


if __name__ == "__main__":
    main()