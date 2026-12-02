"""Feature matching, temporal medians and strip blending for panning videos."""
import cv2
import numpy as np

from phase1 import median_valid_pixels

STRIP = 128

def features(image, orb, mask=None):
    return orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)

def matched_points(first, second, matcher, max_distance=None):
    points, descriptors = first
    other_points, other_descriptors = second
    if descriptors is None or other_descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    matches = matcher.match(descriptors, other_descriptors)
    if max_distance is not None:
        matches = [m for m in matches if m.distance < max_distance]
    source = np.float32([points[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    target = np.float32([other_points[m.trainIdx].pt for m in matches]).reshape(-1, 2)
    return source, target

def warp_mask(valid, pose, size):
    return cv2.warpAffine(valid, pose, size, flags=cv2.INTER_NEAREST) > 0

def coverage(valid, poses, size):
    covered = np.zeros(size[::-1], bool)
    for pose in poses:
        covered |= warp_mask(valid, pose, size)
    return covered

def median_panorama(images, valid, M, W, H):
    h, w = images[0].shape[:2]
    pano = np.zeros((H, W, 3), np.uint8)
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]])
    frame_columns = [corners @ m[0, :2] + m[0, 2] for m in M]
    for x0 in range(0, W, STRIP):
        block_size = (min(STRIP, W - x0), H)
        layers, masks = [], []
        for img, m, xc in zip(images, M, frame_columns):
            if xc.max() < x0 or xc.min() > x0 + block_size[0]:
                continue
            ms = m.copy()
            ms[0, 2] -= x0
            mask = warp_mask(valid, ms, block_size)
            if mask.any():
                layers.append(cv2.warpAffine(img, ms, block_size))
                masks.append(mask)
        if layers:
            pano[:, x0:x0 + block_size[0]] = median_valid_pixels(layers, masks, fallback=0)
    return pano

def strip_sources(poses, sweep, shape, costs=None):
    height, width = shape
    centers = np.array([pose[0] @ [width / 2, height / 2, 1] for pose in poses])
    positions = centers[sweep]
    count = 1 + int(np.ceil(np.ptp(positions) / (0.25 * width)))
    sources = set()
    for x in np.linspace(positions.min(), positions.max(), count):
        nearest = sweep[np.abs(positions - x).argmin()]
        if costs is not None:
            distance = np.abs(centers - centers[nearest])
            nearest = np.argmin(costs + 0.15 * distance)
        sources.add(nearest)
    return sorted(sources, key=lambda i: (centers[i], i))

def join_column(left, right, shared, first, second, taper):
    midpoint = (first + second) / 2
    radius = 0.35 * (second - first)
    band = slice(max(0, int(np.ceil(midpoint - radius))),
                 min(shared.shape[1], int(np.floor(midpoint + radius)) + 1))
    if band.stop <= band.start:
        return midpoint
    error = cv2.absdiff(left[:, band], right[:, band]).max(axis=2)
    cost = np.where(shared[:, band], error, 255).mean(axis=0)
    cost = cv2.blur(cost[None, :], (2 * taper + 1, 1)).ravel()
    distance = np.abs(np.arange(band.start, band.stop) - midpoint)
    return band.start + np.argmin(cost + 0.03 * distance)

def stitch(images, valid, poses, sources, reference, support=None):
    h, w = valid.shape
    size = reference.shape[1::-1]
    centers = [poses[i][0] @ [w / 2, h / 2, 1] for i in sources]
    views = [cv2.warpAffine(images[i], poses[i], size) for i in sources]
    footprints = [warp_mask(valid, poses[i], size) for i in sources]
    taper = max(1, round(0.01 * w))
    cuts = [join_column(views[k - 1], views[k], footprints[k - 1] & footprints[k], centers[k - 1], centers[k], taper) for k in range(1, len(sources))]

    if support is not None:
        radius = max(1, round(0.035 * w))
        window = np.ones((2 * radius + 1,) * 2, np.uint8)
        tolerance = (30, 30, 30)
        lower = cv2.subtract(cv2.erode(reference, window), tolerance)
        upper = cv2.add(cv2.dilate(reference, window), tolerance)
        kernel = np.ones((5, 5), np.uint8)
    columns = np.arange(size[0], dtype=np.float32)
    total = np.zeros(reference.shape, np.float32)
    weights = np.zeros(size[::-1], np.float32)
    boundaries = zip([-np.inf, *cuts], [*cuts, np.inf])
    for i, view, footprint, (start, stop) in zip(sources, views, footprints, boundaries):
        left = np.clip((columns - start + taper) / (2 * taper), 0, 1)
        right = np.clip((stop - columns + taper) / (2 * taper), 0, 1)
        weight = footprint * left * right
        if support is not None:
            weight *= cv2.warpAffine(support[i], poses[i], size)
            novel = cv2.bitwise_not(cv2.inRange(view, lower, upper))
            novel = cv2.morphologyEx(novel, cv2.MORPH_OPEN, kernel)
            weight *= cv2.dilate(novel, kernel) == 0
        total += view * weight[..., None]
        weights += weight
    weights = weights[..., None]
    total += reference * np.maximum(0, 1 - weights)
    return np.uint8(np.clip(np.rint(total / np.maximum(1, weights)), 0, 255))

def crop_box(covered):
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
