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
MIN_BLOB = 0.001      # ignore moving blobs smaller than 0.1% of the image (noise)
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
    while cap.grab():                 # move to the next frame
        if i % step == 0:             # only decode and keep one frame every `step`
            _, frame = cap.retrieve()
            h, w = frame.shape[:2]
            if w > WIDTH:
                frame = cv2.resize(frame, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
            frames.append(frame)
        i += 1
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
            # outside the original frame, BORDER_REPLICATE repeats the edge pixels:
            # fine for the median, but marked as not valid so it is never pasted as a ghost
            aligned.append(cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE))
            v = cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_NEAREST)        # 0 outside
            valid.append(cv2.erode(v, np.ones((FEATHER, FEATHER), np.uint8)))   # margin for feathering
            n_ok += 1
    return aligned, valid, n_ok


def median_background(frames):
    """Temporal median: for each pixel, take the median value over time.
    A moving person covers a given pixel only for a short time, so the
    median picks the background value seen most of the time."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def mismatch(frames, background):
    """Average fraction of the pixels that differ from the background. With a good
    background, only the moving objects differ from it, so lower is better."""
    return np.mean([(cv2.absdiff(f, background).max(axis=2) > DIFF_THRESHOLD).mean()
                    for f in frames])


def match_brightness(frame, background):
    """Compensate a global lighting change (e.g. a cloud): scale each color channel so
    that the frame has the same median value as the background. The median ignores
    the moving objects as long as they cover less than half of the image."""
    gain = np.median(background, axis=(0, 1)) / np.maximum(np.median(frame, axis=(0, 1)), 1)
    return np.clip(frame * gain, 0, 255).astype(np.uint8)


def foreground_mask(frame, background, tolerance=0):
    """Binary mask (0 or 255) of the pixels that differ from the background.
    With tolerance > 0 (used in Phase 3), a pixel only counts if it differs from ALL the
    background pixels within `tolerance` pixels: the frame is compared with the darkest
    (erode) and brightest (dilate) background values nearby, so edges that are slightly
    misaligned are not detected as moving."""
    if tolerance > 0:
        k = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
        darkest, brightest = cv2.erode(background, k), cv2.dilate(background, k)
        diff = cv2.max(cv2.subtract(darkest, frame), cv2.subtract(frame, brightest)).max(axis=2)
    else:
        diff = cv2.absdiff(frame, background).max(axis=2)   # largest difference over B, G, R
    mask = np.uint8(diff > DIFF_THRESHOLD) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))    # remove noise specks
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) # fill holes in objects
    return mask


def select_ghosts(frames, background, valid=None, step=GHOST_STEP, tolerance=0):
    """Choose what to paste back, going through the frames in time order
    (one frame every `step`; Phase 3 passes frames that are already spaced out,
    and a tolerance for foreground_mask).
    Each moving blob (connected component of the mask) is kept only if it does
    not overlap too much with the ghosts already kept, so copies don't pile up.
    Returns a list of (frame, mask of the blobs kept in that frame)."""
    h, w = background.shape[:2]
    occupied = np.zeros((h, w), bool)    # pixels already covered by a ghost
    chosen = []
    for t in range(0, len(frames), step):
        frame = match_brightness(frames[t], background)   # compensate global lighting changes
        mask = foreground_mask(frame, background, tolerance)
        if valid is not None:
            mask[valid[t] == 0] = 0      # never paste pixels the warped frame did not have
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        keep = np.zeros((h, w), bool)
        for k in range(1, count):        # component 0 is the background
            area = stats[k, cv2.CC_STAT_AREA]
            if area < MIN_BLOB * h * w or area > MAX_BLOB * h * w:
                continue                 # noise, or lighting change / bad alignment
            blob = labels == k
            if (blob & occupied).sum() > MAX_OVERLAP * area:
                continue                 # this place already has a ghost
            keep |= blob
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
    aligned_background = median_background(aligned)
    before = mismatch(frames, background)
    after = mismatch(aligned, aligned_background)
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