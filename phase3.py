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
TOLERANCE = 8          # (pixels) a pixel is "moving" only if no background pixel within 8 px looks
                       # like it: edges shifted by parallax between sweeps are not detected as motion
DILATE = 15           # (pixels) masks of moving objects are enlarged by this much, so that their
                       # blurry borders and shadows are avoided too
GHOST_EVERY = 1.2      # (seconds) one candidate frame for the ghosts every 1.2 s
# --------------------------------------------------------------


def median_of_stack(stack, has_data):
    """Per-pixel median over the frames that have data at that pixel: sort each
    pixel's values, pushing the missing ones to the end, and take the middle of the
    valid ones."""
    stack = stack.astype(np.int16)
    stack[~has_data] = 1000                      # larger than any value: sorted last
    stack.sort(axis=0)
    middle = np.maximum(has_data.sum(axis=0) - 1, 0) // 2
    median = np.take_along_axis(stack, middle[None, ..., None].repeat(3, axis=-1), axis=0)[0]
    return np.clip(median, 0, 255).astype(np.uint8)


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
            pano[:, x0:x1] = median_of_stack(np.stack(layers), np.stack(masks))
    return pano


def moving_masks(images, valid, M, reference):
    """Mask of the moving objects in each frame: the pixels that differ from the reference
    background (same test as in Phase 1, done in the frame's own coordinates)."""
    h, w = images[0].shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE + 1, 2 * DILATE + 1))
    masks = []
    for img, m in zip(images, M):
        ref = cv2.warpAffine(reference, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        mask = phase1.foreground_mask(phase1.match_brightness(img, ref), ref, TOLERANCE)
        mask[valid == 0] = 0
        masks.append(cv2.dilate(mask, kernel))
    return masks


def ghost_panorama(images, valid, M, clean):
    """Phase 1's fading ghosts, in the panorama: every GHOST_EVERY seconds, the frame is
    warped into the panorama and pasted on the clean panorama, so that it can be handled
    exactly like a frame of a static camera by phase1.select_ghosts and phase1.ghost_image."""
    H, W = clean.shape[:2]
    step = max(1, round(GHOST_EVERY / phase2.STEP))
    margin = cv2.erode(valid, np.ones((phase1.FEATHER, phase1.FEATHER), np.uint8))  # room for feathering
    frames, inside = [], []
    for t in range(0, len(images), step):
        v = cv2.warpAffine(margin, M[t], (W, H), flags=cv2.INTER_NEAREST)
        warped = cv2.warpAffine(images[t], M[t], (W, H))
        frames.append(np.where(v[..., None] > 0, warped, clean))
        inside.append(v)
    chosen = phase1.select_ghosts(frames, clean, inside, step=1, tolerance=TOLERANCE)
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
    clean, covered = phase2.build_panorama(cyl, valid, M, W, H, penalty, avoid=masks)
    print("Building the ghost panorama...")
    ghosts, n = ghost_panorama(cyl, valid, M, clean)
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
