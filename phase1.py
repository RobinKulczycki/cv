"""
Usage:
    python phase1.py path/to/group_X_phase1_static_indoor.mp4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

# ------------------------- Parameters -------------------------
# Background
WIDTH = 960           # frames are resized to this width (960x540 for 16:9), whatever the video resolution
N_FRAMES = 100        # number of frames sampled evenly over the video
DIFF_THRESHOLD = 30   # pixel is foreground if it differs by more than this (0-255) from the background
# Alignment (camera shake)
MIN_MATCHES = 20      # below this number of reliable matches, a frame is left as it is
MAX_SHIFT = 0.10      # reject a motion that moves an image corner by more than 10% of the width:
                      # that is not hand shake, but RANSAC following a moving person
MIN_GAIN = 0.10       # use the aligned frames only if they reduce the mismatch by at least 10%
# Ghosts
MIN_BLOB = 0.00035    # keep small moving objects down to 0.035% of the image
MAX_BLOB = 0.5        # ignore blobs bigger than 50% of the image (lighting change, bad alignment)
MAX_OVERLAP = 0.2     # skip a blob if more than 20% of it is already covered by a ghost
                      # (lower = ghosts more separated; 0 = ghosts never touch)
GHOST_STEP = 2        # only every 2nd sampled frame can give a ghost, i.e. one every ~1.2 s
                      # for a 1-minute video (higher = fewer ghosts, more spaced in time)
OLDEST_OPACITY = 0.3  # opacity of the oldest ghost
NEWEST_OPACITY = 1.0  # opacity of the most recent ghost
FEATHER = 21          # size of the blur that softens the mask borders (must be odd)
# --------------------------------------------------------------


def read_frames(path):
    """Read about N_FRAMES frames, evenly spaced over the whole video, resized to WIDTH."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open the video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // N_FRAMES)

    frames = []
    i = 0
    try:
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    if w > WIDTH:
                        frame = cv2.resize(frame, (WIDTH, max(1, round(h * WIDTH / w))),
                                           interpolation=cv2.INTER_AREA)
                    frames.append(frame)
            i += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"No frame could be read from: {path}")
    return frames


def align_frames(frames):
    """Warp every frame onto the middle frame, to cancel small camera motions.
    The motion is a similarity (rotation + translation + scale) estimated from
    ORB feature matches with RANSAC, so matches on moving people are rejected
    as outliers. Returns the aligned frames, their valid masks (0 where the
    warped frame has no data) and how many frames could be aligned."""
    orb = cv2.ORB_create(nfeatures=1000)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    ref = frames[len(frames) // 2]
    h, w = ref.shape[:2]
    ones = np.ones((h, w), np.uint8)
    corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    kp_ref, des_ref = orb.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)

    aligned, valid, n_ok = [], [], 0
    for frame in frames:
        kp, des = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
        M = None
        if des is not None and des_ref is not None:
            matches = matcher.match(des, des_ref)
            if len(matches) >= MIN_MATCHES:
                src = np.float32([kp[m.queryIdx].pt for m in matches])
                dst = np.float32([kp_ref[m.trainIdx].pt for m in matches])
                M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                         ransacReprojThreshold=3)
                if M is not None:
                    shift = np.abs(corners @ M[:, :2].T + M[:, 2] - corners).max()
                    if inliers.sum() < MIN_MATCHES or shift > MAX_SHIFT * w:
                        M = None      # too few matches agree, or too big to be hand shake
        if M is None:
            aligned.append(frame)     # keep the frame as it is
            valid.append(ones)
        else:
            aligned.append(cv2.warpAffine(frame, M, (w, h)))
            v = cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_NEAREST)        # 0 outside
            valid.append(cv2.erode(v, np.ones((3, 3), np.uint8)))             # interpolation margin
            n_ok += 1
    return aligned, valid, n_ok


def median_valid_pixels(frames, valid, fallback):
    """Compute the channel medians, ignoring missing observations."""
    stack = np.stack(frames).astype(np.uint16)
    observed = np.stack(valid) > 0
    stack[~observed] = 256
    stack.sort(axis=0)
    count = observed.sum(axis=0)
    low = np.maximum(count - 1, 0) // 2
    high = count // 2
    first = np.take_along_axis(stack, low[None, ..., None], axis=0)[0]
    second = np.take_along_axis(stack, high[None, ..., None], axis=0)[0]
    return np.where(count[..., None] > 0, (first + second) // 2, fallback).astype(np.uint8)


def median_background(frames, valid=None, fallback=None):
    """Temporal median: for each pixel, take the median value over time.
    A moving person covers a given pixel only for a short time, so the
    median picks the background value seen most of the time."""
    if valid is None:
        return np.median(np.stack(frames), axis=0, overwrite_input=True).astype(np.uint8)
    background = np.empty_like(frames[0])
    for left in range(0, background.shape[1], 64):
        cols = slice(left, left + 64)
        background[:, cols] = median_valid_pixels(
            [frame[:, cols] for frame in frames], [mask[:, cols] for mask in valid], fallback[:, cols]
        )
    return background


def mismatch(frames, background, valid=None):
    """Average fraction of the pixels that differ from the background. With a good
    background, only the moving objects differ from it, so lower is better."""
    scores = []
    for i, frame in enumerate(frames):
        differs = cv2.absdiff(frame, background).max(axis=2) > DIFF_THRESHOLD
        if valid is not None:
            differs = differs[valid[i] > 0]
        if differs.size:
            scores.append(differs.mean())
    return np.mean(scores) if scores else 1.0


def match_brightness(frame, background, valid=None):
    """Estimate a bounded per-channel gain from valid, aligned midtone pixels."""
    current, reference = frame[::4, ::4], background[::4, ::4]
    usable = ((current > 12) & (current < 245) & (reference > 12) & (reference < 245)).all(axis=2)
    if valid is not None:
        usable &= valid[::4, ::4] > 0
    if usable.sum() < 32:
        return frame
    ratios = reference[usable].astype(np.float32) / current[usable]
    gain = np.clip(np.median(ratios, axis=0), 0.8, 1.25)
    return np.clip(frame * gain, 0, 255).astype(np.uint8)


def foreground_mask(frame, background, tolerance=0, threshold=None):
    """Binary mask (0 or 255) of the pixels that differ from the background.
    With tolerance > 0, each channel is compared with the range of nearby background
    values. This suppresses differences near edges that are slightly misaligned."""
    if tolerance > 0:
        k = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
        darkest, brightest = cv2.erode(background, k), cv2.dilate(background, k)
        diff = cv2.max(cv2.subtract(darkest, frame), cv2.subtract(frame, brightest)).max(axis=2)
    else:
        diff = cv2.absdiff(frame, background).max(axis=2)   # largest difference over B, G, R
    cutoff = DIFF_THRESHOLD if threshold is None else threshold
    mask = np.uint8(diff > cutoff) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))    # remove noise specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) # fill holes in objects
    return mask


def select_regions(mask, occupied, observable_area, min_blob=MIN_BLOB):
    """Keep plausible, separated foreground regions in chronological order."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros(mask.shape, bool)
    for k in range(1, count):
        area = stats[k, cv2.CC_STAT_AREA]
        if not min_blob * observable_area <= area <= MAX_BLOB * observable_area:
            continue
        x, y, w, h = stats[k, :4]
        region = np.s_[y:y + h, x:x + w]
        blob = labels[region] == k
        if (blob & occupied[region]).sum() <= MAX_OVERLAP * area:
            keep[region] |= blob
    return keep


def select_ghosts(frames, background, valid=None, step=GHOST_STEP, tolerance=0):
    """Choose what to paste back, going through the frames in time order
    (one frame every `step`).
    Each moving blob (connected component of the mask) is kept only if it does
    not overlap too much with the ghosts already kept, so copies don't pile up.
    Returns a list of (frame, mask of the blobs kept in that frame)."""
    h, w = background.shape[:2]
    occupied = np.zeros((h, w), bool)    # pixels already covered by a ghost
    chosen = []
    for t in range(0, len(frames), step):
        usable = None if valid is None else valid[t]
        frame = match_brightness(frames[t], background, usable)
        mask = foreground_mask(frame, background, tolerance)
        if usable is not None:
            margin = cv2.erode(usable, np.ones((FEATHER, FEATHER), np.uint8))
            mask[margin == 0] = 0       # leave valid pixels around the mask for feathering
        keep = select_regions(mask, occupied, h * w)
        if keep.any():
            chosen.append((frame, keep))
            occupied |= keep
    return chosen


def ghost_image(chosen, background):
    """Paste the chosen blobs on the background, from oldest to newest,
    with an opacity growing linearly from OLDEST_OPACITY to NEWEST_OPACITY."""
    result = background.astype(np.float32)
    # built from newest to oldest then reversed, so that a single ghost gets NEWEST_OPACITY
    opacities = np.linspace(NEWEST_OPACITY, OLDEST_OPACITY, len(chosen))[::-1]
    for (frame, keep), opacity in zip(chosen, opacities):
        mask = cv2.GaussianBlur(keep.astype(np.float32), (FEATHER, FEATHER), 0)  # feathering
        alpha = opacity * mask[..., None]
        result = (1 - alpha) * result + alpha * frame.astype(np.float32)
    return result.astype(np.uint8)


def process_video(video_path, out_dir="outputs"):
    """Compute and save the clean background and the ghost image of one video."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(video_path).stem

    print("Reading frames...")
    frames = read_frames(video_path)
    print(f"  kept {len(frames)} frames of {frames[0].shape[1]}x{frames[0].shape[0]}")

    print("Computing the median background...")
    background = median_background(frames)
    valid = None

    print("Trying camera-shake correction...")
    aligned, aligned_valid, n_ok = align_frames(frames)
    aligned_background = median_background(aligned, aligned_valid, background)
    before = mismatch(frames, background, aligned_valid)
    after = mismatch(aligned, aligned_background, aligned_valid)
    print(f"  aligned {n_ok}/{len(frames)} frames; pixels differing from the background: "
          f"{before:.1%} without, {after:.1%} with")
    if after < (1 - MIN_GAIN) * before:
        print("  -> using the aligned frames (the camera moved)")
        frames, valid, background = aligned, aligned_valid, aligned_background
    else:
        print("  -> keeping the original frames (the camera was still)")
    cv2.imwrite(str(out_dir / f"{name}_background.png"), background)

    print("Building the ghost image...")
    chosen = select_ghosts(frames, background, valid)
    print(f"  moving objects pasted from {len(chosen)} frames")
    cv2.imwrite(str(out_dir / f"{name}_ghosts.png"), ghost_image(chosen, background))

    print(f"Done. Results saved in {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Phase 1: clean background + ghost image")
    parser.add_argument("video", help="path to the input video")
    parser.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    args = parser.parse_args()
    process_video(args.video, args.out)


if __name__ == "__main__":
    main()
