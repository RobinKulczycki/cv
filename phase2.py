"""
Phase 2: panorama of a static scene filmed with a panning camera.

Usage:
    python phase2.py path/to/group_X_phase2_pan_indoor.mp4
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import panorama
from phase1 import median_valid_pixels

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


def read_frames(path, min_samples=0):
    """Read one frame every STEP seconds, resized to WIDTH."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open the video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    interval = STEP
    count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    if min_samples > 1 and np.isfinite(count) and count > 1:
        interval = min(STEP, (count - 1) / (fps * (min_samples - 1)))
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
                next_t = max(next_t + interval, i / fps)
            i += 1
    finally:
        cap.release()
    if len(frames) < 2:
        raise ValueError(f"Not enough frames in: {path}")
    return frames


def view_homography(source, target, matcher, size):
    src, dst = panorama.matched_points(source, target, matcher, max_distance=56)
    if len(src) < MIN_MATCHES:
        return None
    pose, inliers = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_THRESHOLD)
    if (pose is None or not np.isfinite(pose).all()
            or inliers.sum() < max(MIN_MATCHES, 0.3 * len(src))):
        return None
    span = np.ptp(dst[inliers.ravel() > 0], axis=0)
    if np.any(span < 0.35 * np.array(size)):
        return None
    w, h = size
    corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
    projected = cv2.perspectiveTransform(corners, pose)
    if not np.isfinite(projected).all() or np.linalg.norm(projected - corners, axis=2).max() > 0.5 * w:
        return None
    return pose


def estimate_focal(frames):
    h, w = frames[0].shape[:2]
    default = FOCAL * w
    orb = cv2.ORB_create(nfeatures=N_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    
    indices = np.unique(np.linspace(0, len(frames) - 1, min(25, len(frames)), dtype=int))
    features = [panorama.features(frames[i], orb) for i in indices]
    
    center = np.float64([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])
    focal = np.linspace(0.3, 1.5, 61) * w
    errors = []
    for first, second in zip(features, features[1:]):
        pose = view_homography(first, second, matcher, (w, h))
        if pose is None:
            continue
        
        pose = center @ pose @ np.linalg.inv(center)
        if np.linalg.norm(pose[:2, 2] / pose[2, 2]) < 0.07 * w:
            continue

        pair_errors = []
        for f in focal:
            K = np.diag([f, f, 1.0])
            rotation = np.linalg.solve(K, pose @ K)
            pair_errors.append(np.log(np.linalg.cond(rotation)))
        errors.append(pair_errors)
    if len(errors) >= 3:
        score = np.median(errors, axis=0)
        best = score.argmin()
        baseline = np.argmin(np.abs(focal - default))
        if 0 < best < len(focal) - 1 and score[best] < min(0.12, 0.8 * score[baseline]):
            return float(focal[best])
    return default

def to_cylinder(frames, focal=None):
    """Project all frames onto a cylinder of radius f (the focal length).
    When the camera rotates horizontally, the cylindrical images of two frames differ
    by a simple shift: the rotation angle becomes a horizontal translation.
    Returns the projected images and their valid mask (0 where there is no data)."""
    h, w = frames[0].shape[:2]
    if focal is None:
        focal = FOCAL * w
    f = focal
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
    pa, pb = panorama.matched_points(feat_a, feat_b, matcher)
    if len(pa) < MIN_MATCHES:
        return None
    pa = pa - center
    pb = pb - center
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
    feature_mask = cv2.compare(valid, 0, cv2.CMP_NE)  # ORB needs 255 to retain pixels at coarser scales
    feats = [panorama.features(c, orb, feature_mask) for c in cyl]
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
    for i in range(n):
        later = np.arange(i + gap, n)
        dist = np.abs(pos[later, 0] - pos[i, 0])
        nearby = dist < 0.5 * w
        candidates = later[nearby][np.argsort(dist[nearby])[:LOOP_PAIRS]]
        for j in candidates:
            motion = find_motion(feats[i], feats[j], matcher, center)
            if motion is None:
                continue
            # ignore a motion far from what the chain predicts: it is a wrong match
            # (e.g. repeated windows on a facade), not drift
            predicted = rot(angle[j]).T @ (pos[i] - pos[j])
            if np.abs(motion[1] - predicted).max() < 0.1 * w:
                pairs.append((i, j, *motion, 1.0))

    n_loop = len(pairs) - (n - 1)
    return fit_poses(pairs, n)


def fit_poses(pairs, n):
    equations = np.zeros((len(pairs) + 1, n))
    equations[-1, 0] = 1
    angle_targets = np.zeros(len(equations))
    for row, (i, j, a, _, weight) in enumerate(pairs):
        scale = np.sqrt(weight)
        equations[row, i], equations[row, j] = -scale, scale
        angle_targets[row] = -scale * a
    angle = np.linalg.lstsq(equations, angle_targets, rcond=None)[0]

    position_targets = np.zeros((len(equations), 2))
    for row, (_, j, _, t, weight) in enumerate(pairs):
        position_targets[row] = -np.sqrt(weight) * (rot(angle[j]) @ t)
    pos = np.linalg.lstsq(equations, position_targets, rcond=None)[0]

    # level the panorama: remove the average roll of the camera
    mean = angle.mean()
    angle = angle - mean
    pos = pos @ rot(-mean).T
    return angle, pos


def frame_to_panorama(angle, pos, w, h):
    """2x3 affine matrices (for cv2.warpAffine) from frame pixels to panorama pixels,
    and the panorama size."""
    center = np.array([w / 2, h / 2])
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) - center
    rotations = [rot(a) for a in angle]
    M = [np.column_stack((R, p - R @ center)) for R, p in zip(rotations, pos)]
    all_corners = np.vstack([corners @ R.T + p for R, p in zip(rotations, pos)])
    origin = np.floor(all_corners.min(axis=0))
    for m in M:
        m[:, 2] -= origin                        # panorama starts at (0, 0)
    W, H = np.ceil(all_corners.max(axis=0) - origin).astype(int)
    return M, W, H


def compensate_exposure(images, valid, poses, size):
    """The phone changes its exposure during the pan (e.g. when a window enters the view),
    which shows as brightness steps at the cuts between frames. Compare each frame with the
    next one where they overlap, chain the brightness ratios, and rescale every frame
    (one gain per color channel, about 1 on average)."""
    small_size = tuple((length + 7) // 8 for length in size)
    small_valid = valid[::8, ::8]
    previews, footprints = [], []
    for image, pose in zip(images, poses):
        thumbnail = cv2.resize(image, small_valid.shape[::-1], interpolation=cv2.INTER_AREA)
        small_pose = pose.copy()
        small_pose[:, 2] /= 8
        previews.append(cv2.warpAffine(thumbnail, small_pose, small_size))
        footprints.append(panorama.warp_mask(small_valid, small_pose, small_size))

    reference = median_valid_pixels(previews, footprints, fallback=0)
    midtones = ((reference > 16) & (reference < 240)).all(axis=2)
    corrected = []
    for image, preview, visible in zip(images, previews, footprints):
        usable = visible & midtones & ((preview > 16) & (preview < 240)).all(axis=2)
        if usable.sum() >= 32:
            ratios = reference[usable] / preview[usable].astype(np.float32)
            gain = np.clip(np.median(ratios, axis=0), 0.67, 1.5)
            image = cv2.multiply(image, tuple(gain.astype(float)))
        corrected.append(image)
    return corrected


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
    frames = read_frames(video_path, min_samples=60)
    h, w = frames[0].shape[:2]
    print(f"  kept {len(frames)} frames of {w}x{h}")
    print("Projecting on a cylinder...")
    focal = estimate_focal(frames)
    print(f"  focal length: {focal:.0f} px at {w}")
    cyl, valid = to_cylinder(frames, focal)
    del frames
    print("Estimating the camera motion...")
    angle, pos = estimate_motion(cyl, valid)
    sweeps = split_sweeps(pos, w)
    widest = max(sweeps, key=lambda s: np.ptp(pos[s, 0]))
    print(f"  {len(sweeps)} sweeps; widest: frames {widest[0]}-{widest[-1]}")
    M, W, H = frame_to_panorama(angle, pos, w, h)
    print("Equalizing the exposure...")
    if len(sweeps) > 1:
        cyl = compensate_exposure(cyl, valid, M, (W, H))
    return cyl, valid, M, W, H, widest


def process_video(video_path, out_dir="outputs"):
    """Compute and save the panorama of one video."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = Path(video_path).stem

    cyl, valid, M, W, H, widest = align_video(video_path)
    print("Building the panorama")
    reference = panorama.median_panorama(cyl, valid, M, W, H)
    sources = panorama.strip_sources(M, widest, valid.shape)
    pano = panorama.stitch(cyl, valid, M, sources, reference)
    if CROP:
        covered = panorama.coverage(valid, M, (W, H))
        preferred = panorama.coverage(valid, (M[i] for i in widest), (W, H))
        pano = pano[expand_crop(covered, panorama.crop_box(preferred))]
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
