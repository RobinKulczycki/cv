"""
Phase 3: clean panorama and ghost panorama of a dynamic scene filmed with a panning camera.
Reuses the alignment of phase2.py and the foreground detection and ghosts of phase1.py.

Usage:
    python phase3.py path/to/group_X_phase3_pan_dynamic_indoor.mp4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import phase1
import phase2

# ------------------------- Parameters -------------------------
# (alignment parameters: see phase2.py; foreground threshold and ghost look: see phase1.py)
STRIP = 128            # the median panorama is computed by vertical strips of 128 columns (limits memory)
TOLERANCE = 8          # use the local range of background colors to tolerate misaligned edges
DILATE = 15           # (pixels) masks of moving objects are enlarged by this much, so that their
                       # blurry borders and shadows are avoided too
GHOST_EVERY = 1.2      # (seconds) one candidate frame for the ghosts every 1.2 s
GHOST_CHECK = 0.5      # (seconds) time offset for checking a candidate against neighboring frames
GHOST_MIN_BLOB = 0.001      # fraction of the observable area before mask refinement
GHOST_WEAK_THRESHOLD = 18  # recover nearby, low-contrast parts of accepted ghosts
GHOST_WEAK_TOLERANCE = 4    # radius in pixels for the weaker background comparison
GHOST_GROW_RADIUS = 14      # maximum distance in pixels from an accepted ghost
GHOST_SUPPORT_RADIUS = 6   # maximum distance in pixels from local motion evidence
# --------------------------------------------------------------


def median_of_stack(stack, has_data):
    """Return the median of the valid observations at each panorama pixel."""
    return phase1.median_valid_pixels(stack, has_data, fallback=0)


def median_panorama(images, valid, M, W, H):
    """Reference background: for each panorama pixel, the median of ALL the frames that
    cover it (as in Phase 1). A person is at a given place only for a short time, and the
    camera comes back to each place at different times (sweeps), so the median does not
    contain the moving people. It is a bit blurry because of parallax between sweeps, so
    it is only used to detect the moving objects, not as the final result."""
    h, w = images[0].shape[:2]
    pano = np.zeros((H, W, 3), np.uint8)
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]])
    x_corners = [corners @ m[0, :2] + m[0, 2] for m in M]   # panorama x of each frame's corners
    for x0 in range(0, W, STRIP):
        x1 = min(x0 + STRIP, W)
        layers, masks = [], []
        for img, m, xc in zip(images, M, x_corners):
            if xc.max() < x0 or xc.min() > x1:   # frame does not reach this strip
                continue
            ms = m.copy()
            ms[0, 2] -= x0                        # draw this strip only
            mask = cv2.warpAffine(valid, ms, (x1 - x0, H), flags=cv2.INTER_NEAREST) > 0
            if mask.any():
                layers.append(cv2.warpAffine(img, ms, (x1 - x0, H)))
                masks.append(mask)
        if layers:
            pano[:, x0:x1] = median_of_stack(layers, masks)
    return pano


def moving_masks(images, valid, M, reference):
    """Mask of the moving objects in each frame: the pixels that differ from the reference
    background (same test as in Phase 1, done in the frame's own coordinates)."""
    h, w = images[0].shape[:2]
    masks = []
    for img, m in zip(images, M):
        ref = cv2.warpAffine(reference, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        mask = phase1.foreground_mask(phase1.match_brightness(img, ref, valid), ref, TOLERANCE)
        mask[valid == 0] = 0
        masks.append(mask)
    return masks


def confirm_motion(candidate, images, valid, M, t):
    """Return accepted regions and pixels that changed against a neighboring view."""
    h, w = candidate.shape
    observed = np.zeros((h, w), bool)
    evidence = np.zeros((h, w), bool)
    gap = max(1, round(GHOST_CHECK / phase2.STEP))
    inverse = cv2.invertAffineTransform(M[t])
    for neighbor in (t - gap, t + gap):
        if not 0 <= neighbor < len(images):
            continue
        transform = inverse @ np.vstack([M[neighbor], [0, 0, 1]])
        visible = cv2.warpAffine(valid, transform, (w, h), flags=cv2.INTER_NEAREST)
        overlap = (visible > 0) & (valid > 0)
        if not (overlap & (candidate > 0)).any():
            continue
        reference = cv2.warpAffine(images[neighbor], transform, (w, h))
        corrected = phase1.match_brightness(images[t], reference, overlap)
        changed = phase1.foreground_mask(corrected, reference, TOLERANCE)
        evidence |= (changed > 0) & overlap
        observed |= overlap

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
    area = stats[:, cv2.CC_STAT_AREA]
    seen = np.bincount(labels[observed], minlength=count)
    changed = np.bincount(labels[evidence], minlength=count)
    keep = (seen < 0.65 * area) | (changed >= 0.20 * seen)
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255, evidence


def refine_ghost_mask(keep, weak_mask, occupied, size, transform, kernel):
    """Keep connected, weak foreground near an accepted region."""
    seeds = keep.astype(np.uint8)
    nearby = cv2.dilate(seeds, kernel) > 0
    weak_warped = cv2.warpAffine(weak_mask, transform, size, flags=cv2.INTER_NEAREST) > 0
    candidates = keep | (nearby & weak_warped & ~occupied)
    count, labels = cv2.connectedComponents(candidates.astype(np.uint8))
    connected = np.zeros(count, bool)
    connected[labels[keep]] = True
    return connected[labels]


def ghost_panorama(images, valid, M, clean, masks, reference=None):
    """Warp foreground masks from the frame and blend them in panorama coordinates."""
    H, W = clean.shape[:2]
    h, w = valid.shape
    step = max(1, round(GHOST_EVERY / phase2.STEP))
    margin = cv2.erode(valid, np.ones((phase1.FEATHER, phase1.FEATHER), np.uint8))  # room for feathering
    occupied = np.zeros((H, W), bool)
    visible_area = np.count_nonzero(margin)
    diameter = 2 * GHOST_GROW_RADIUS + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    diameter = 2 * GHOST_SUPPORT_RADIUS + 1
    support_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    chosen = []
    for t in range(0, len(images), step):
        foreground = cv2.bitwise_and(masks[t], masks[t], mask=margin)
        if not foreground.any():
            continue
        foreground, evidence = confirm_motion(foreground, images, valid, M, t)
        warped_mask = cv2.warpAffine(foreground, M[t], (W, H), flags=cv2.INTER_NEAREST)
        keep = phase1.select_regions(warped_mask, occupied, visible_area, GHOST_MIN_BLOB)
        if not keep.any():
            continue
        occupied |= keep
        if reference is not None and evidence.any():
            local = cv2.warpAffine(reference, M[t], (w, h),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            corrected = phase1.match_brightness(images[t], local, valid)
            weak = phase1.foreground_mask(corrected, local, GHOST_WEAK_TOLERANCE,
                                          threshold=GHOST_WEAK_THRESHOLD)
            support = cv2.dilate(evidence.astype(np.uint8), support_kernel) > 0
            weak[~support | (margin == 0)] = 0
            keep = refine_ghost_mask(keep, weak, occupied, (W, H), M[t], kernel)
        warped = cv2.warpAffine(images[t], M[t], (W, H))
        chosen.append((warped, keep))
    return phase1.ghost_image(chosen, clean), len(chosen)


def process_video(video_path, out_dir="outputs"):
    """Compute and save the clean panorama and the ghost panorama of one video."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(video_path).stem

    cyl, valid, M, W, H, widest = phase2.align_video(video_path)
    w = cyl[0].shape[1]
    print("Computing the median panorama (reference without moving objects)...")
    reference = median_panorama(cyl, valid, M, W, H)
    print("Detecting the moving objects in each frame...")
    masks = moving_masks(cyl, valid, M, reference)
    print("Building the clean panorama...")
    penalty = np.full(len(cyl), float(w))        # other sweeps: only where the widest one fails
    penalty[widest] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE + 1, 2 * DILATE + 1))
    avoid = (cv2.dilate(mask, kernel) for mask in masks)
    clean, covered = phase2.build_panorama(cyl, valid, M, W, H, penalty, avoid=avoid)
    print("Building the ghost panorama...")
    ghosts, n = ghost_panorama(cyl, valid, M, clean, masks, reference)
    print(f"  moving objects pasted from {n} frames")
    box = phase2.crop_box(covered) if phase2.CROP else (slice(None), slice(None))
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
