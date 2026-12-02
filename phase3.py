"""
Phase 3: clean panorama and ghost panorama of a dynamic scene filmed with a panning camera.
Reuses the alignment of phase2.py and the foreground detection and ghosts of phase1.py.

Usage:
    python phase3.py path/to/group_X_phase3_pan_dynamic_indoor.mp4
"""
import argparse
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

import panorama
import phase1
import phase2

# ------------------------- Parameters -------------------------
# (alignment parameters: see phase2.py; foreground threshold and ghost look: see phase1.py)
TOLERANCE = 8          # radius for sampling nearby reference colors at misaligned edges
TILE = 8               # tile width in a quarter-resolution view (32 original pixels)
GHOST_EVERY = 1.2      # seconds at normal sampling; short clips use the same gap in sampled frames
# --------------------------------------------------------------


def find_foreground(images, valid, poses, reference):
    size = valid.shape[::-1]
    observed = valid > 0
    masks, costs = [], []
    for image, pose in zip(images, poses):
        background = cv2.warpAffine(reference, pose, size, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
        matched = phase1.match_brightness(image, background, valid)
        mask = phase1.foreground_mask(matched, background, TOLERANCE, valid)
        masks.append(mask)
        difference = cv2.absdiff(matched, background).max(axis=2)
        moving_fraction = np.mean(mask[observed] > 0)
        costs.append(difference[observed].mean() + 100 * moving_fraction)
    return masks, np.array(costs)


def recurring_tiles(source, other, visible):
    h, w = visible.shape
    tile = TILE
    votes = np.zeros(((h + tile - 1) // tile, (w + tile - 1) // tile), np.uint8)
    seen = np.zeros_like(votes)
    for row, y in enumerate(range(0, h, tile)):
        for col, x in enumerate(range(0, w, tile)):
            top, left = max(0, y - 4), max(0, x - 4)
            bottom, right = min(h, y + tile + 4), min(w, x + tile + 4)
            if not visible[min(y + tile // 2, h - 1), min(x + tile // 2, w - 1)]:
                continue
            seen[row, col] = 1
            patch = source[top:bottom, left:right]
            sy, sx = max(0, top - tile), max(0, left - tile)
            search = other[sy:bottom + tile, sx:right + tile]
            scores = cv2.matchTemplate(search, patch, cv2.TM_SQDIFF)
            error, _, (dx, dy), _ = cv2.minMaxLoc(scores)
            footprint = visible[sy + dy:sy + dy + patch.shape[0], sx + dx:sx + dx + patch.shape[1]]
            if footprint.all() and error < patch.size * 16**2:
                votes[row, col] = 1
    return votes, seen


def background_support(images, valid, poses, sources):
    h, w = valid.shape
    centers = np.array([pose @ [w / 2, h / 2, 1] for pose in poses])
    orb = cv2.ORB_create(nfeatures=phase2.N_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    feature_mask = (valid > 0).astype(np.uint8) * 255

    def features(i):
        return panorama.features(images[i], orb, feature_mask)

    weights = {}
    for i in sources:
        distance = np.linalg.norm(centers - centers[i], axis=1)
        nearby = np.flatnonzero(distance < 0.3 * w)
        source = cv2.pyrDown(cv2.pyrDown(images[i]))
        sh, sw = source.shape[:2]
        grid = ((sh + TILE - 1) // TILE, (sw + TILE - 1) // TILE)
        votes = np.zeros(grid, np.uint8)
        seen = np.zeros_like(votes)
        times = [i]
        for j in nearby[np.argsort(distance[nearby])]:
            if min(abs(j - t) for t in times) < 3:
                continue
            times.append(j)
            warp = phase2.view_homography(features(j), features(i), matcher, (w, h))
            if warp is None:
                warp = np.linalg.solve(np.vstack((poses[i], [0, 0, 1])),
                                       np.vstack((poses[j], [0, 0, 1])))
            other = cv2.warpPerspective(images[j], warp, (w, h))
            visible = cv2.warpPerspective(valid, warp, (w, h), flags=cv2.INTER_NEAREST) > 0
            agree, observed = recurring_tiles(source, cv2.pyrDown(cv2.pyrDown(other)), visible[::4, ::4])
            votes += agree
            seen += observed
            if len(times) == 10:
                break
        repeated = (votes >= 2) & (3 * votes >= seen)
        full_size = (grid[1] * TILE * 4, grid[0] * TILE * 4)
        weights[i] = cv2.resize(repeated.astype(np.float32), full_size)[:h, :w]
    return weights


def ghost_panorama(images, valid, M, clean, masks, ghost_frames):
    """Warp foreground masks from the frame and blend them in panorama coordinates."""
    H, W = clean.shape[:2]
    margin = cv2.erode(valid, np.ones((phase1.FEATHER, phase1.FEATHER), np.uint8))  # room for feathering
    occupied = np.zeros((H, W), bool)
    visible_area = np.count_nonzero(margin)
    chosen = []
    for t in ghost_frames:
        foreground = cv2.bitwise_and(masks[t], masks[t], mask=margin)
        if not foreground.any():
            continue
        warped_mask = cv2.warpAffine(foreground, M[t], (W, H), flags=cv2.INTER_NEAREST)
        keep = phase1.select_regions(warped_mask, occupied, visible_area)
        if not keep.any():
            continue
        warped = cv2.warpAffine(images[t], M[t], (W, H))
        chosen.append((warped, keep))
        occupied |= keep
    return phase1.ghost_image(chosen, clean), len(chosen)


def process_video(video_path, out_dir="outputs"):
    """Compute and save the clean panorama and the ghost panorama of one video."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(video_path).stem

    cyl, valid, M, W, H, widest = phase2.align_video(video_path)
    print("Computing the median panorama")
    reference = panorama.median_panorama(cyl, valid, M, W, H)
    masks, costs = find_foreground(cyl, valid, M, reference)
    sources = panorama.strip_sources(M, widest, valid.shape, costs)
    print("removing moving objects")
    support = background_support(cyl, valid, M, sources)
    clean = panorama.stitch(cyl, valid, M, sources, reference, support)
    covered = panorama.coverage(valid, M, (W, H))
    print("Building the ghost panorama...")
    ghost_frames = range(0, len(cyl), max(1, round(GHOST_EVERY / phase2.STEP)))
    ghosts, n = ghost_panorama(cyl, valid, M, clean, masks, ghost_frames)
    print(f"  moving objects pasted from {n} frames")
    box = panorama.crop_box(covered) if phase2.CROP else (slice(None), slice(None))
    cv2.imwrite(str(out_dir / f"{name}_panorama.png"), clean[box])
    cv2.imwrite(str(out_dir / f"{name}_ghosts.png"), ghosts[box])
    print(f"Done. Results saved in {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Phase 3: clean panorama + ghost panorama")
    parser.add_argument("video", help="path to the input video")
    parser.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    args = parser.parse_args()
    process_video(args.video, args.out)


if __name__ == "__main__":
    main()
