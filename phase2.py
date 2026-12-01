"""
Phase 2: panorama of a static scene filmed with a panning camera.

Usage:
    python phase2.py path/to/group_X_phase2_pan_indoor.mp4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

# ------------------------- Parameters -------------------------
WIDTH = 960            # frames are resized to this width
STEP = 0.25            # keep one frame every 0.25 s (about 240 frames for 1 minute)
FOCAL = 0.8            # focal length as a fraction of the image width. 0.8 = a 64 deg horizontal
                       # field of view, typical of a phone main camera (0.5x ultra-wide: about 0.45)
# Alignment
N_FEATURES = 2000      # ORB keypoints per frame
MIN_MATCHES = 20       # a motion is trusted only if at least this many matches agree with it
RANSAC_THRESHOLD = 3   # (pixels) a match agrees with a motion if it lands within 3 px
LOOP_GAP = 2.0         # (seconds) frames further apart in time than this, but showing the same
                       # place (other sweep), are also matched, to cancel the accumulated drift
LOOP_PAIRS = 3         # number of such extra matches per frame
# Panorama
TURN = 0.1             # the camera changed direction (new sweep) if it came back by more
                       # than 10% of the image width
CROP = True            # cut the black borders (False: keep the whole covered area)
# --------------------------------------------------------------


def read_frames(path):
    """Read one frame every STEP seconds, resized to WIDTH."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open the video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    frames, i, next_t = [], 0, 0.0
    try:
        while cap.grab():
            if i / fps >= next_t:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    if w > WIDTH:
                        frame = cv2.resize(frame, (WIDTH, max(1, round(h * WIDTH / w))),
                                           interpolation=cv2.INTER_AREA)
                    frames.append(frame)
                next_t = max(next_t + STEP, i / fps)
            i += 1
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError(f"Not enough frames in: {path}")
    return frames


def to_cylinder(frames):
    """Project all frames onto a cylinder of radius f (the focal length).
    When the camera rotates horizontally, the cylindrical images of two frames differ
    by a simple shift: the rotation angle becomes a horizontal translation.
    Returns the projected images and their valid mask (0 where there is no data)."""
    h, w = frames[0].shape[:2]
    f = FOCAL * w
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    theta = (u - w / 2) / f                       # angle around the vertical axis
    map_x = f * np.tan(theta) + w / 2             # where that point is in the original image
    map_y = (v - h / 2) / np.cos(theta) + h / 2
    valid = cv2.remap(np.ones((h, w), np.uint8), map_x, map_y, cv2.INTER_NEAREST, borderValue=0)
    valid = cv2.erode(valid, np.ones((5, 5), np.uint8))   # drop the interpolated border pixels
    cyl = [cv2.remap(fr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
           for fr in frames]
    return cyl, valid


def rot(angle):
    """2x2 rotation matrix."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def find_motion(feat_a, feat_b, matcher, center):
    """Motion from frame a to frame b: a small rotation (angle) and a shift, such that
    point_b = rot(angle) @ point_a + shift (coordinates relative to the image center).
    Estimated from ORB matches with RANSAC, so wrong matches are ignored.
    Returns (angle, shift), or None if too few matches agree."""
    (kp_a, des_a), (kp_b, des_b) = feat_a, feat_b
    if des_a is None or des_b is None or len(des_a) < MIN_MATCHES or len(des_b) < MIN_MATCHES:
        return None
    matches = matcher.match(des_a, des_b)
    if len(matches) < MIN_MATCHES:
        return None
    pa = np.float32([kp_a[m.queryIdx].pt for m in matches]) - center
    pb = np.float32([kp_b[m.trainIdx].pt for m in matches]) - center
    M, inliers = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                             ransacReprojThreshold=RANSAC_THRESHOLD)
    if M is None or inliers.sum() < MIN_MATCHES:
        return None
    return np.arctan2(M[1, 0], M[0, 0]), M[:, 2]   # the scale (should be 1) is ignored


def estimate_motion(cyl, valid):
    """Place every frame in the panorama: angle[i] and pos[i] such that
    panorama point = rot(angle[i]) @ point in frame i + pos[i].
    1. Motion between each frame and the next one.
    2. Extra motions between frames of different sweeps that show the same place.
    3. Least squares: the angles, then the positions, that best agree with all of them.
    Without step 2, the small errors of step 1 add up and a return sweep does not
    land exactly on the previous one."""
    orb = cv2.ORB_create(nfeatures=N_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    feats = [orb.detectAndCompute(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), valid) for c in cyl]
    n = len(cyl)
    h, w = cyl[0].shape[:2]
    center = np.float32([w / 2, h / 2])

    # 1. consecutive frames, chained to get a first estimate
    pairs = []                                   # (i, j, angle, shift, weight)
    angle, pos = np.zeros(n), np.zeros((n, 2))
    last, n_fail = (0.0, np.zeros(2)), 0
    for i in range(n - 1):
        motion = find_motion(feats[i], feats[i + 1], matcher, center)
        if motion is None:                       # no reliable match (blur, blank wall...):
            motion = last                        # assume the camera kept the same motion
            n_fail += 1
            weight = 0.05
        else:
            weight = 1.0
        pairs.append((i, i + 1, *motion, weight))
        a, t = motion
        angle[i + 1] = angle[i] - a
        pos[i + 1] = pos[i] - rot(angle[i + 1]) @ t
        last = motion

    # 2. same place, other sweep
    gap = max(2, round(LOOP_GAP / STEP))
    n_loop = 0
    for i in range(n):
        later = np.arange(i + gap, n)
        dist = np.abs(pos[later, 0] - pos[i, 0])
        candidates = later[dist < 0.5 * w][np.argsort(dist[dist < 0.5 * w])][:LOOP_PAIRS]
        for j in candidates:
            motion = find_motion(feats[i], feats[j], matcher, center)
            if motion is None:
                continue
            # ignore a motion far from what the chain predicts: it is a wrong match
            # (e.g. repeated windows on a facade), not drift
            predicted = rot(angle[j]).T @ (pos[i] - pos[j])
            if np.abs(motion[1] - predicted).max() < 0.1 * w:
                pairs.append((i, j, *motion, 1.0))
                n_loop += 1

    # 3. least squares. A motion (a, t) from i to j means:
    #    angle[j] - angle[i] = -a   and   pos[j] - pos[i] = -rot(angle[j]) @ t
    #    plus angle[0] = 0 and pos[0] = 0 to fix the reference.
    # Accumulate the normal equations of the weighted graph directly.
    # The anchor and the consecutive links make this system positive definite.
    graph = np.zeros((n, n))
    graph[0, 0] = 1
    b_angle = np.zeros((n, 1))
    for i, j, a, _, weight in pairs:
        graph[i, i] += weight
        graph[j, j] += weight
        graph[i, j] -= weight
        graph[j, i] -= weight
        b_angle[i, 0] += weight * a
        b_angle[j, 0] -= weight * a
    _, angle = cv2.solve(graph, b_angle, flags=cv2.DECOMP_CHOLESKY)
    angle = angle[:, 0]
    b_pos = np.zeros((n, 2))
    for i, j, _, t, weight in pairs:
        delta = weight * (rot(angle[j]) @ t)
        b_pos[i] += delta
        b_pos[j] -= delta
    _, pos = cv2.solve(graph, b_pos, flags=cv2.DECOMP_CHOLESKY)

    # level the panorama: remove the average roll of the camera
    mean = angle.mean()
    angle = angle - mean
    pos = pos @ rot(-mean).T
    print(f"  {n - 1 - n_fail}/{n - 1} consecutive motions measured, {n_loop} extra matches between sweeps")
    return angle, pos


def frame_to_panorama(angle, pos, w, h):
    """2x3 affine matrices (for cv2.warpAffine) from frame pixels to panorama pixels,
    and the panorama size."""
    center = np.array([w / 2, h / 2])
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) - center
    M = [np.hstack([rot(a), (p - rot(a) @ center)[:, None]]) for a, p in zip(angle, pos)]
    all_corners = np.vstack([corners @ rot(a).T + p for a, p in zip(angle, pos)])
    origin = np.floor(all_corners.min(axis=0))
    for m in M:
        m[:, 2] -= origin                        # panorama starts at (0, 0)
    W, H = np.ceil(all_corners.max(axis=0) - origin).astype(int)
    return M, W, H


def compensate_exposure(images, valid, M):
    """The phone changes its exposure during the pan (e.g. when a window enters the view),
    which shows as brightness steps at the cuts between frames. Compare each frame with the
    next one where they overlap, chain the brightness ratios, and rescale every frame
    (one gain per color channel, about 1 on average)."""
    h, w = images[0].shape[:2]
    stride = 4
    sample_size = ((w + stride - 1) // stride, (h + stride - 1) // stride)
    gains = np.ones((len(images), 3))
    for i in range(len(images) - 1):
        # frame i+1 drawn in the coordinates of frame i
        A = np.linalg.inv(np.vstack([M[i], [0, 0, 1]])) @ np.vstack([M[i + 1], [0, 0, 1]])
        both = (cv2.warpAffine(valid, A[:2], (w, h), flags=cv2.INTER_NEAREST) > 0) & (valid > 0)
        ratio = 1.0
        if both.mean() > 0.2:                    # enough overlap to compare
            # Scale the destination coordinates to compute only the pixels used by the gain.
            first = images[i][::stride, ::stride]
            second = cv2.warpAffine(images[i + 1], A[:2] / stride, sample_size)
            usable = both[::stride, ::stride] & (
                (first > 16) & (first < 240) & (second > 16) & (second < 240)
            ).all(axis=2)
            if usable.sum() >= 64:
                ratio = np.median(first[usable].astype(np.float32) / second[usable], axis=0)
        gains[i + 1] = gains[i] * np.clip(ratio, 0.8, 1.25)
    gains /= np.exp(np.log(gains).mean(axis=0))  # average gain = 1
    gains = np.clip(gains, 0.67, 1.5).astype(np.float32)
    return [np.clip(img * g, 0, 255).astype(np.uint8) for img, g in zip(images, gains)]


def split_sweeps(pos, w):
    """Split the frames into sweeps (left to right or right to left). A new sweep starts
    when the camera turns back by more than TURN of the image width, so a small hand
    wobble is not counted as a turn. Returns a list of arrays of frame indices."""
    x = pos[:, 0]
    turns = [0]
    direction = 0                    # +1 moving right, -1 moving left, 0 not known yet
    extreme = 0                      # frame where the camera went furthest in this direction
    for i in range(1, len(x)):
        if direction == 0:           # start of the video: wait for a clear movement
            if abs(x[i] - x[0]) > TURN * w:
                direction, extreme = np.sign(x[i] - x[0]), i
        elif (x[i] - x[extreme]) * direction > 0:
            extreme = i              # still going the same way, further
        elif abs(x[i] - x[extreme]) > TURN * w:
            turns.append(extreme)    # came back far enough: the sweep ended at `extreme`
            direction, extreme = -direction, i
    turns.append(len(x))
    return [np.arange(a, b) for a, b in zip(turns[:-1], turns[1:]) if b > a]


def build_panorama(images, valid, M, W, H, penalty, avoid=None):
    """Copy each panorama pixel from a single frame: the one that sees it closest to its
    center (where the image is the least distorted), plus a penalty per frame:
    0 for the preferred frames, a large value for frames used only where the preferred
    ones have nothing, infinity for frames never used. In Phase 3, `avoid` gives for each
    frame a mask of pixels to use only as a last resort (moving people).
    A median of all the frames would be blurry: the camera does not turn exactly around
    its lens, so near and far objects shift differently between sweeps (parallax).
    Consecutive frames of one sweep tend to agree more closely.
    Returns the panorama and a mask of the covered pixels."""
    h, w = images[0].shape[:2]
    center_dist = np.abs(np.arange(w, dtype=np.float32) - w / 2)[None, :].repeat(h, axis=0)
    center_dist[valid == 0] = np.inf             # no data: never chosen
    pano = np.zeros((H, W, 3), np.uint8)
    best = np.full((H, W), np.inf, np.float32)   # cost of the frame chosen so far
    corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    masks = avoid if avoid is not None else (None for _ in images)
    for img, m, frame_penalty, mask in zip(images, M, penalty, masks):
        if np.isinf(frame_penalty):
            continue
        cost = center_dist + frame_penalty
        if mask is not None:
            cost = cost + 4 * w * (mask > 0)  # worse than any other option
        extent = corners @ m[:, :2].T + m[:, 2]
        left, top = np.maximum(0, np.floor(extent.min(axis=0)).astype(int) - 1)
        right, bottom = np.minimum([W, H], np.ceil(extent.max(axis=0)).astype(int) + 1)
        if right <= left or bottom <= top:
            continue
        region = np.s_[top:bottom, left:right]
        local = m.copy()
        local[:, 2] -= [left, top]
        size = (right - left, bottom - top)
        cost = cv2.warpAffine(cost, local, size, flags=cv2.INTER_NEAREST, borderValue=np.inf)
        best_region = best[region]
        better = cost < best_region
        if better.any():
            pane = pano[region]
            pane[better] = cv2.warpAffine(img, local, size)[better]
            best_region[better] = cost[better]
    return pano, np.isfinite(best)


def crop_box(covered):
    """Rectangle without black borders. Shave the side (top, bottom, left or right)
    that has the most empty pixels, one row or column at a time, until no side has
    any empty pixel left. Returns the rows and columns to keep (use as pano[box])."""
    empty = ~covered
    top, bottom, left, right = 0, empty.shape[0], 0, empty.shape[1]
    while bottom - top > 10 and right - left > 10:
        e = empty[top:bottom, left:right]
        sides = [e[0].mean(), e[-1].mean(), e[:, 0].mean(), e[:, -1].mean()]
        k = int(np.argmax(sides))
        if sides[k] == 0:
            break
        if k == 0: top += 1
        elif k == 1: bottom -= 1
        elif k == 2: left += 1
        else: right -= 1
    return slice(top, bottom), slice(left, right)


def expand_crop(covered, box):
    """Expand an existing crop while each added row or column has full coverage."""
    rows, cols = box
    top, bottom, left, right = rows.start, rows.stop, cols.start, cols.stop
    h, w = covered.shape
    while top > 0 and covered[top - 1, left:right].all():
        top -= 1
    while bottom < h and covered[bottom, left:right].all():
        bottom += 1
    while left > 0 and covered[top:bottom, left - 1].all():
        left -= 1
    while right < w and covered[top:bottom, right].all():
        right += 1
    return slice(top, bottom), slice(left, right)


def align_video(video_path):
    """Steps shared by Phases 2 and 3: read the frames, project them on the cylinder,
    find where each one goes in the panorama and equalize their exposure.
    Returns the frames (cylindrical), their valid mask, their 2x3 matrices to the
    panorama, the panorama size, and the frames of the widest sweep."""
    print("Reading frames...")
    frames = read_frames(video_path)
    h, w = frames[0].shape[:2]
    print(f"  kept {len(frames)} frames of {w}x{h}")
    print("Projecting on a cylinder...")
    cyl, valid = to_cylinder(frames)
    del frames
    print("Estimating the camera motion...")
    angle, pos = estimate_motion(cyl, valid)
    sweeps = split_sweeps(pos, w)
    widest = max(sweeps, key=lambda s: np.ptp(pos[s, 0]))
    print(f"  {len(sweeps)} sweeps; widest: frames {widest[0]}-{widest[-1]}")
    M, W, H = frame_to_panorama(angle, pos, w, h)
    print("Equalizing the exposure...")
    cyl = compensate_exposure(cyl, valid, M)
    return cyl, valid, M, W, H, widest


def process_video(video_path, out_dir="outputs"):
    """Compute and save the panorama of one video."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(video_path).stem

    cyl, valid, M, W, H, widest = align_video(video_path)
    print("Building the panorama, with the widest sweep preferred...")
    penalty = np.full(len(cyl), float(cyl[0].shape[1]))
    penalty[widest] = 0
    pano, covered = build_panorama(cyl, valid, M, W, H, penalty)
    if CROP:
        preferred = np.zeros((H, W), np.uint8)
        for i in widest:
            preferred |= cv2.warpAffine(valid, M[i], (W, H), flags=cv2.INTER_NEAREST)
        pano = pano[expand_crop(covered, crop_box(preferred > 0))]
    cv2.imwrite(str(out_dir / f"{name}_panorama.png"), pano)
    print(f"Done: {pano.shape[1]}x{pano.shape[0]} panorama saved in {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Phase 2: panorama of a static scene")
    parser.add_argument("video", help="path to the input video")
    parser.add_argument("--out", default="outputs", help="output folder (default: outputs)")
    args = parser.parse_args()
    process_video(args.video, args.out)


if __name__ == "__main__":
    main()
