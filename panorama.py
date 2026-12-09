"""Feature matching, temporal medians and strip blending for panning videos."""
import cv2
import numpy as np

from phase1 import median_valid_pixels

STRIP = 128
EXPOSURE_RAMPS = True   # spread the exposure step at each cut over the band (no visible line)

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

def seam_ratios(views, footprints, cuts, band):
    """Brightness ratio between neighbouring sources at each cut: log(left / right) per
    channel, the median over mid-tone pixels both sources see within `band` of the cut."""
    ratios = []
    for k, cut in enumerate(cuts, start=1):
        cols = slice(max(0, int(cut - band)), int(cut + band) + 1)
        a = views[k - 1][:, cols].astype(np.float32)
        b = views[k][:, cols].astype(np.float32)
        usable = footprints[k - 1][:, cols] & footprints[k][:, cols]
        usable &= ((a > 16) & (a < 240) & (b > 16) & (b < 240)).all(axis=2)
        if usable.sum() < 32:
            ratios.append(np.zeros(3))
            continue
        ratio = np.median(a[usable] / b[usable], axis=0)
        ratios.append(np.clip(np.log(ratio), -np.log(4), np.log(4)))
    return ratios

def exposure_ramps(ratios, cuts, n_columns):
    """Per-source log gain along the columns: at each cut both sources meet at their
    geometric mean, and in between the gain varies linearly, so exposure steps are
    spread over a whole band instead of showing as a line."""
    columns = np.arange(n_columns, dtype=np.float32)
    ramps = []
    for k in range(len(cuts) + 1):
        xs, values = [], []
        if k > 0:
            xs.append(cuts[k - 1]); values.append(ratios[k - 1] / 2)
        if k < len(cuts):
            xs.append(cuts[k]); values.append(-ratios[k] / 2)
        if not xs:
            ramps.append(np.zeros((n_columns, 3), np.float32))
            continue
        values = np.array(values)
        ramps.append(np.stack([np.interp(columns, xs, values[:, c]) for c in range(3)], axis=1)
                     .astype(np.float32))
    return ramps

def match_reference(reference, blended, weights, width):
    """Rescale the median panorama, column by column (smoothly), to the brightness of the
    blended sources, so that the places it fills do not show as brighter or darker patches."""
    core = (weights >= 0.999) & ((reference > 16) & (reference < 240)).all(axis=2)
    core &= ((blended > 16) & (blended < 240)).all(axis=2)
    log_ratio = np.clip(np.log(blended + 1) - np.log(reference.astype(np.float32) + 1), -1.4, 1.4)
    total = (log_ratio * core[..., None]).sum(axis=0)[None]            # 1 x W x 3
    count = core.sum(axis=0).astype(np.float32)[None]                  # 1 x W
    total = cv2.blur(total, (width, 1), borderType=cv2.BORDER_REPLICATE)
    count = cv2.blur(count, (width, 1), borderType=cv2.BORDER_REPLICATE)
    gain = np.exp(np.where(count[..., None] > 0, total / np.maximum(count[..., None], 1e-6), 0))
    return reference * gain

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
    if EXPOSURE_RAMPS:
        ratios = seam_ratios(views, footprints, cuts, band=max(taper, round(0.05 * w)))
        ramps = exposure_ramps(ratios, cuts, size[0])
    columns = np.arange(size[0], dtype=np.float32)
    total = np.zeros(reference.shape, np.float32)
    weights = np.zeros(size[::-1], np.float32)
    boundaries = zip([-np.inf, *cuts], [*cuts, np.inf])
    for k, (i, view, footprint, (start, stop)) in enumerate(zip(sources, views, footprints, boundaries)):
        raw = view
        if EXPOSURE_RAMPS:
            view = view * np.exp(ramps[k])[None]
        left = np.clip((columns - start + taper) / (2 * taper), 0, 1)
        right = np.clip((stop - columns + taper) / (2 * taper), 0, 1)
        weight = footprint * left * right
        if support is not None:
            weight *= cv2.warpAffine(support[i], poses[i], size)
            novel = cv2.bitwise_not(cv2.inRange(raw, lower, upper))
            novel = cv2.morphologyEx(novel, cv2.MORPH_OPEN, kernel)
            weight *= cv2.dilate(novel, kernel) == 0
        total += view * weight[..., None]
        weights += weight
    if EXPOSURE_RAMPS:
        blended = total / np.maximum(weights, 1e-6)[..., None]
        reference = match_reference(reference, blended, weights, max(3, round(0.25 * w)))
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
