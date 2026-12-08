# 02 · Phase 2: panorama of a static scene from a panning camera

Code: `phase2.py` (375 lines) and `panorama.py` (129 lines). Keep both open.

`phase2.align_video` is also the **front-end of Phase 3**, so everything up to §5.10 applies to Phase 3 too.

Prerequisites from `01_phase1.md`: median and `median_valid_pixels` (§4.3–4.4), ORB, matching, RANSAC and the similarity transform (§4.5).

---

## 1. The goal

Input: a video where the camera **rotates horizontally** over a static scene, possibly sweeping left-right-left several times. Output: `<name>_panorama.png`, one wide image of the whole scene, without black borders.

---

## 2. Intuition and pipeline

### 2.1 Four problems to solve

1. **Where does each frame go?** You need each frame's position (and small tilt) in a common canvas. You get it by matching features between frames, as in Phase 1, but now chained along the video.
2. **A flat canvas does not work for a rotating camera.** Rotating the camera changes the perspective of what you see. Projecting every frame onto a **cylinder** around the camera turns a rotation into a simple **horizontal shift**, which is easy to estimate and chain.
3. **Small errors add up (drift).** Chaining 240 frame-to-frame estimates accumulates error. When the camera sweeps back, frame 200 should land exactly on frame 40. Extra matches between such frames ("loop closures") and a **least-squares** fit spread out and cancel the accumulated error.
4. **Making it look like one photograph.** You must equalise exposure (the phone changes it while panning), choose **which frame** provides each part of the panorama, hide the **seams**, and **crop** the black borders.

### 2.2 Pipeline

```
align_video (phase2.py:321-344)                       ← shared with Phase 3
  read_frames(min_samples=60)  ──► ~240 frames, one every 0.25 s, 960 px wide
  estimate_focal(frames)       ──► focal length f in pixels (or the default 0.8·w)
  to_cylinder(frames, f)       ──► cylindrical images + ONE valid mask (same for all)
  estimate_motion(cyl, valid)  ──► angle[i], pos[i] for each frame
        1. consecutive pairs   (find_motion = ORB + RANSAC similarity)
        2. loop closures       (same place, ≥ 2 s apart)
        3. fit_poses           (weighted linear least squares)
  split_sweeps(pos, w)         ──► list of sweeps; the widest one is preferred
  frame_to_panorama            ──► 2×3 matrix M[i] (frame → panorama), canvas W×H
  compensate_exposure          ──► per-frame colour gains (only if > 1 sweep)

process_video (phase2.py:347-363)
  panorama.median_panorama     ──► reference: median of all frames at each panorama pixel
  panorama.strip_sources       ──► frames of the widest sweep, ≤ 1/4 width apart
  panorama.stitch              ──► one strip per source, seams at low-difference columns,
                                   20-px cross-fades, reference fills the gaps
  crop_box + expand_crop       ──► remove the black borders
  save <name>_panorama.png
```

---

## 3. Camera geometry primer

### 3.1 The pinhole camera

Put the camera at the origin, Z pointing forward, X right and Y down. A 3D point `(X, Y, Z)` lands at pixel:

```
x = f · X / Z + cx
y = f · Y / Z + cy
```

- `f` is the **focal length in pixels** (the physical focal length divided by the pixel size).
- `(cx, cy)` is the **principal point**, assumed here to be the image centre `(w/2, h/2)`.

In matrix form, with homogeneous coordinates ("∼" means "equal up to a scale factor"):

```
[x, y, 1]ᵀ ∼ K · [X, Y, Z]ᵀ        K = | f  0  cx |
                                       | 0  f  cy |
                                       | 0  0  1  |
```

### 3.2 Focal length and field of view

The image edge, `w/2` pixels from the centre, corresponds to the angle `atan((w/2)/f)`. So:

```
horizontal field of view  FOV = 2 · atan( w / (2f) )        ⇔      f = w / (2 · tan(FOV/2))
```

`FOCAL = 0.8` means `f = 0.8·w`, so FOV = 2·atan(0.625) = **64.0°**, a typical phone main camera in video mode. An ultra-wide lens at `0.45·w` gives 96°. Expressing `f` as a **fraction of the width** makes it independent of the resolution (the same 0.8 at 960 or 1920 px).

### 3.3 A rotating camera gives a homography

Suppose the camera only **rotates** (rotation matrix `R`) and does not move. A direction `d` seen in the first image is at `x₁ ∼ K·d`. After the rotation, the same direction has camera coordinates `R·d`, so `x₂ ∼ K·R·d = K·R·K⁻¹·x₁`:

```
x₂ ∼ H · x₁        with        H = K · R · K⁻¹        (a 3×3 homography)
```

**The depth Z has disappeared.** Every point, near or far, obeys the same `H`. That is why a panorama is possible at all for a rotating camera.

When the camera also **translates**, which always happens when hand-held because you rotate around your wrist or body rather than the lens, near and far points move differently: **parallax**. No single transform aligns everything, which causes the doubled edges and seams discussed in §7.

### 3.4 Why a cylinder instead of a plane

You could warp every frame onto the plane of the first frame with its homography. But a plane cannot hold views beyond ±90°: points at 90° land at infinity, and anything near that gets stretched enormously. A **cylinder** around the camera, with a vertical axis, can hold a full 360°, and a horizontal rotation becomes a **shift** along it (§5.4).

---

## 4. Parameters

### 4.1 Named parameters (`phase2.py:16-32`, `panorama.py:7`)

| Name | Value | Meaning | Reason |
| --- | --- | --- | --- |
| `WIDTH` | 960 | frames resized to 960 px wide | same as Phase 1 (`01_phase1.md` §3) |
| `STEP` | 0.25 s | keep one frame every 0.25 s (~240 per minute) | documented (count), inferred (why) |
| `FOCAL` | 0.8 | default focal length = 0.8 × width (64° FOV) | documented |
| `N_FEATURES` | 2000 | ORB keypoints per frame | inferred |
| `MIN_MATCHES` | 20 | a motion needs ≥ 20 agreeing matches | documented (what) |
| `RANSAC_THRESHOLD` | 3 px | a match agrees with a motion if it lands within 3 px | documented |
| `LOOP_GAP` | 2.0 s | loop-closure pairs must be ≥ 2 s apart | documented |
| `LOOP_PAIRS` | 3 | up to 3 loop-closure matches per frame | documented (what), inferred (3) |
| `TURN` | 0.1 | a new sweep starts after coming back by > 10% of the width | documented |
| `CROP` | True | cut black borders | documented |
| `panorama.STRIP` | 128 | the median panorama is built in 128-column strips | inferred (memory) |

**`STEP = 0.25`.** Consecutive samples must overlap a lot so they can be matched. At a moderate pan of 20°/s, the camera turns 5° per step, about 8% of a 64° field of view, leaving 92% overlap. A fast pan of 60°/s turns 15° per step (23%) and still leaves 77%. Smaller steps mean more frames, so more memory (240 cylinder images take 373 MB) and more matching time. The README's troubleshooting suggests lowering `STEP` for very fast pans.

**`FOCAL = 0.8`.** It is only the **fallback**: `estimate_focal` tries to measure the real value (§5.3). The comment gives the reasoning: 64° is typical for a phone's main camera in video, and an ultra-wide would be about 0.45. A wrong focal makes straight lines bend and spoils the "rotation = shift" property, which shows up as alignment errors (README troubleshooting).

**`N_FEATURES = 2000` (vs 1000 in Phase 1).** In a pan, consecutive frames overlap only partly, so only some of the keypoints can match. Loop closures compare frames taken many seconds apart, possibly with different exposure. More keypoints keep enough matches in both cases. Brute-force matching costs 2000 × 2000 = 4 million Hamming distances per pair, still fast.

**`MIN_MATCHES = 20`, `RANSAC_THRESHOLD = 3`.** Same reasoning as Phase 1 (`01_phase1.md` §3).

**`LOOP_GAP = 2.0`.** Frames less than 2 s apart are already well connected by the chain of consecutive motions. Loop closures are useful precisely between frames far apart **in time** but close **in space**, when the camera came back.

**`LOOP_PAIRS = 3`.** A few constraints per frame are enough to pin the sweeps together. Each extra pair costs a brute-force match. With 240 frames and 3 pairs, that is at most 720 extra matchings.

**`TURN = 0.1`.** 96 px of hysteresis, so hand wobble during a sweep is not mistaken for a change of direction (§5.7).

**`STRIP = 128`.** Memory. A median over 240 frames warped to a full 3000×500 panorama would need 240 × 4.5 MB ≈ 1 GB, doubled by the `uint16` sort. In 128-column strips, each layer is about 192 KB, and only frames that reach the strip are warped.

### 4.2 Hard-coded constants

| Where | Value | Meaning / why |
| --- | --- | --- |
| `phase2.py:42` | fps = 30 if unknown | sensible default if the metadata is broken |
| `phase2.py:327` | `min_samples=60` | at least 60 frames, even for short clips (§5.2) |
| `phase2.py:68` | Hamming < 56 | keep only matches whose 256-bit descriptors differ in < 56 bits (≈22%). Random pairs differ in about 128. |
| `phase2.py:73` | inliers ≥ 30% of matches | a homography supported by a small minority is suspicious |
| `phase2.py:76` | inlier spread ≥ 35% of w and h | points clustered in one corner give a poorly constrained homography |
| `phase2.py:81` | corners move ≤ 0.5·w | between two sampled frames, more is implausible |
| `phase2.py:92` | 25 frames | enough pairs for a robust median, cheap to compute |
| `phase2.py:96` | focal grid 0.3·w … 1.5·w, 61 values | FOV from 118° to 37°, in steps of 0.02·w |
| `phase2.py:104` | centre must move ≥ 0.07·w | ≈ 5° of rotation; smaller rotations carry no focal information (§5.3) |
| `phase2.py:113` | ≥ 3 pairs | a median of fewer is not meaningful |
| `phase2.py:117` | score < min(0.12, 0.8 × default's score) | accept only a clearly good, clearly better focal |
| `phase2.py:135` | erode 5×5 | drop 2 px at the cylinder's valid border |
| `phase2.py:189` | weight 0.05 | weak "constant motion" guess when matching fails |
| `phase2.py:203` | 0.5·w | loop candidates must overlap at least half a frame |
| `phase2.py:212` | 0.1·w | a loop closure must agree with the chain within 96 px |
| `phase2.py:261-262` | ÷ 8 | exposure measured on 1/8-resolution previews |
| `phase2.py:272, 275` | 16 / 240 | midtone limits for gain estimation |
| `phase2.py:278` | gain ∈ [0.67, 1.5] | about ±0.58 photographic stops; a pan can change exposure more than a static shot |
| `panorama.py:58` | 0.25·width | maximum spacing between source frames |
| `panorama.py:70` | 0.35 × gap | seam search band radius |
| `panorama.py:76` | 255 | cost of a column where the two frames do not both have data |
| `panorama.py:79` | 0.03 per px | slight preference for seams near the midpoint |
| `panorama.py:87` | taper = 1% of width | cross-fade half-width: 10 px, so 20-px blends |
| `panorama.py:119` | 10 px | the greedy crop stops if the box gets this small |

---

## 5. Line-by-line walkthrough

### 5.1 Header and imports (`phase2.py:1-14`)

- `import panorama`: shared panorama tools.
- `from phase1 import median_valid_pixels`: the "median with missing data" from `01_phase1.md` §4.4.

### 5.2 `read_frames(path, min_samples=0)` (`phase2.py:35-64`)

Unlike Phase 1, which wants a fixed **number** of frames, Phase 2 wants a fixed **time spacing**. At constant pan speed that means a constant angular spacing, whatever the video length.

```python
fps = cap.get(cv2.CAP_PROP_FPS)
if not np.isfinite(fps) or fps <= 0:
    fps = 30.0                                   # metadata missing or broken: assume 30
interval = STEP
count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
if min_samples > 1 and np.isfinite(count) and count > 1:
    interval = min(STEP, (count - 1) / (fps * (min_samples - 1)))
```

- `(count − 1)/fps` is the time of the last frame (the duration). Spreading `min_samples` samples over it needs a spacing of `duration / (min_samples − 1)`. The `min` means the code never samples **less** often than `STEP`.
- Examples with `min_samples = 60` (as called from `align_video`):
  - 60 s at 30 fps: count = 1800 → 1799 / (30·59) = 1.016 s, so interval = min(0.25, 1.016) = **0.25 s**, about **240** frames.
  - 10 s at 30 fps: count = 300 → 299 / 1770 = **0.169 s**, about **60** frames.

```python
frames, i, next_t = [], 0, 0.0
while cap.grab():
    if i / fps >= next_t:                        # frame i is shown at time i/fps
        ok, frame = cap.retrieve()
        if ok and frame is not None:
            ... resize as in Phase 1 ...
            frames.append(frame)
        next_t = max(next_t + interval, i / fps) # next sampling time
    i += 1
```

- `i / fps` assumes a constant frame rate. For variable-rate phone videos it is approximate, which is fine here.
- **`max(next_t + interval, i / fps)`** is a safety guard. Normally `next_t + interval` is larger. If sampling ever fell behind (for example when `interval < 1/fps` for very short clips), the guard resynchronises `next_t` with the current time, so the code does not take a burst of "catch-up" samples.
- At least 2 frames are required (`phase2.py:62`).

### 5.3 Focal estimation: `estimate_focal(frames)` (`phase2.py:86-119`) and its helpers

#### Helpers in `panorama.py`

```python
def features(image, orb, mask=None):                 # panorama.py:9-10
    return orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), mask)
```

This returns `(keypoints, descriptors)`. `mask` limits detection to nonzero pixels.

```python
def matched_points(first, second, matcher, max_distance=None):   # panorama.py:12-22
    points, descriptors = first
    other_points, other_descriptors = second
    if descriptors is None or other_descriptors is None:          # one image had no keypoints
        return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32)
    matches = matcher.match(descriptors, other_descriptors)       # cross-checked brute force
    if max_distance is not None:
        matches = [m for m in matches if m.distance < max_distance]   # drop weak matches
    source = np.float32([points[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    target = np.float32([other_points[m.trainIdx].pt for m in matches]).reshape(-1, 2)
    return source, target
```

`.reshape(-1, 2)` makes the result shape `(0, 2)` instead of `(0,)` when there are no matches, so later code can always use `len()` and column indexing.

#### `view_homography(source, target, matcher, size)` (`phase2.py:67-83`)

Estimates a homography from one image to another, with strict sanity checks. It is used here and in Phase 3.

```python
src, dst = panorama.matched_points(source, target, matcher, max_distance=56)
if len(src) < MIN_MATCHES: return None
pose, inliers = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_THRESHOLD)
if (pose is None or not np.isfinite(pose).all()
        or inliers.sum() < max(MIN_MATCHES, 0.3 * len(src))):
    return None
span = np.ptp(dst[inliers.ravel() > 0], axis=0)   # (x range, y range) of the inlier points
if np.any(span < 0.35 * np.array(size)): return None
w, h = size
corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
projected = cv2.perspectiveTransform(corners, pose)
if not np.isfinite(projected).all() or np.linalg.norm(projected - corners, axis=2).max() > 0.5 * w:
    return None
return pose
```

**Algorithm box: estimating a homography (DLT + RANSAC).** With `p = (x, y, 1)`, `x' = (h₁·p)/(h₃·p)` and `y' = (h₂·p)/(h₃·p)`, where hₖ is row k of H. Multiplying out gives two equations that are **linear** in the 9 entries of H:

```
h₁·p − x'·(h₃·p) = 0
h₂·p − y'·(h₃·p) = 0
```

H has 8 degrees of freedom (it is defined up to scale), so **4 matches** determine it. The solution is the null vector of the 8×9 system, computed by SVD. `cv2.findHomography` with `cv2.RANSAC` repeatedly samples 4 matches, fits H, counts the inliers (reprojection error < 3 px), keeps the best model and refines it on all inliers.

The checks, in order:

1. **Hamming < 56**: matches whose descriptors differ in 56 or more of 256 bits are dropped. True matches typically differ in 10–40 bits and random descriptors in about 128.
2. **≥ 20 matches** before RANSAC.
3. **≥ max(20, 30% of matches) inliers**: the homography must be supported by a real share of the matches.
4. **Spread**: the inliers must span at least 35% of the width **and** 35% of the height. A homography fitted to a small cluster of points is only constrained there and can be wildly wrong elsewhere.
5. **Plausibility**: no corner may move more than half the width.

`np.ptp` ("peak to peak") is max − min along the axis.

#### `estimate_focal` itself

```python
h, w = frames[0].shape[:2]
default = FOCAL * w                                                  # 768 px at 960 wide
orb = cv2.ORB_create(nfeatures=N_FEATURES)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
indices = np.unique(np.linspace(0, len(frames) - 1, min(25, len(frames)), dtype=int))
features = [panorama.features(frames[i], orb) for i in indices]
```

- It uses up to **25 evenly spread** frames. `np.unique` removes repeated indices when there are few frames.
- It uses the **original flat frames**, not cylindrical ones: the model `H = K·R·K⁻¹` holds for ordinary perspective images.

```python
center = np.float64([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]])     # moves the origin to the image centre
focal = np.linspace(0.3, 1.5, 61) * w                                 # candidates: 0.30w, 0.32w, ..., 1.50w
errors = []
for first, second in zip(features, features[1:]):                     # consecutive pairs among the 25
    pose = view_homography(first, second, matcher, (w, h))
    if pose is None: continue
    pose = center @ pose @ np.linalg.inv(center)                      # same map, in centred coordinates
    if np.linalg.norm(pose[:2, 2] / pose[2, 2]) < 0.07 * w: continue  # too small a rotation: skip
    pair_errors = []
    for f in focal:
        K = np.diag([f, f, 1.0])
        rotation = np.linalg.solve(K, pose @ K)                       # K⁻¹ · H · K
        pair_errors.append(np.log(np.linalg.cond(rotation)))
    errors.append(pair_errors)
```

**Algorithm box: focal length from the "rotation-ness" of homographies.**

From §3.3, for a purely rotating camera `H = λ · K·R·K⁻¹` (λ is the unknown scale of a homography). In centred coordinates, `K = diag(f, f, 1)`. For a candidate focal `g`, compute:

```
R̂(g) = K(g)⁻¹ · H · K(g)
```

- If `g` is the true focal, `R̂ = λ·R`, a **scaled rotation matrix**. Rotations preserve lengths, so all three singular values of `λR` equal |λ|.
- The **condition number** κ = σ_max / σ_min is then exactly **1**, so log κ = 0, whatever λ is. This is why the unknown scale does not matter.
- If `g` is wrong, `R̂` is not a scaled rotation and κ > 1.

**Worked example.** Pan by angle φ around the vertical axis, with c = cos φ, s = sin φ and r = f_true / g. Then:

```
R̂ = |  c     0   r·s |
    |  0     1    0  |
    | −s/r   0    c  |
```

Its middle singular value is 1. The other two satisfy σ₊·σ₋ = det = c² + s² = 1 and σ₊² + σ₋² = 2c² + s²·(r² + 1/r²). That sum equals 2 (so σ₊ = σ₋ = 1) **only if r = 1**. For φ = 10° and a 20% focal error (r = 1.2): κ ≈ 1.065, log κ ≈ 0.063.

**Why skip small rotations.** The deviation grows like s², so for a tiny rotation `R̂` is nearly a rotation for every `g`: the curve is flat and noise decides. The test "the image centre moves by ≥ 0.07·w" (67 px, about 5°) keeps only informative pairs.

Code details:

- `center @ pose @ inv(center)`: read right to left. `inv(center)` turns centred coordinates back into pixels, `pose` maps pixels to pixels, and `center` re-centres. This is needed because `K = diag(f, f, 1)` assumes the principal point is at the origin.
- `pose[:2, 2] / pose[2, 2]` is where the centre `(0, 0, 1)` lands: the third column, normalised. Its norm is the centre's displacement.
- `np.linalg.solve(K, pose @ K)` computes `K⁻¹·(H·K)` without forming the inverse explicitly.
- `np.linalg.cond` uses the 2-norm by default, so it computes σ_max/σ_min.

The decision:

```python
if len(errors) >= 3:
    score = np.median(errors, axis=0)                   # for each candidate: median over pairs
    best = score.argmin()
    baseline = np.argmin(np.abs(focal - default))       # the candidate closest to 0.8·w
    if 0 < best < len(focal) - 1 and score[best] < min(0.12, 0.8 * score[baseline]):
        return float(focal[best])
return default
```

- **Median over pairs**: robust to a few bad pairs (matches on something moving, strong parallax).
- **Not at the edge of the grid**: a minimum at 0.3·w or 1.5·w suggests that the curve keeps decreasing outside the range, or is flat. Unreliable.
- **score < 0.12** (κ < e^0.12 ≈ 1.13): the best candidate must actually make the homographies look like rotations.
- **score < 0.8 × the default's score**: the measured focal must beat the default by at least 20%. Otherwise the code keeps the default. It only overrides with strong evidence.

### 5.4 `to_cylinder(frames, focal=None)` (`phase2.py:121-138`)

#### Geometry (top view)

```
        scene directions
          \    |    /
           \   |θ  /
    --------\--+--/--------   flat image plane at distance f:   x = f·tan θ
             \ | /
           ,-'\|/'-.          cylinder of radius f:  arc length  u = f·θ
                C             camera centre
```

A pixel at centred coordinates `(x, y)` is the ray `(x, y, f)`. On a cylinder of radius `f` around the vertical axis:

```
forward (image → cylinder):   θ = atan(x / f),    u = f·θ,    v = f·y / √(x² + f²) = y·cos θ
inverse (cylinder → image):   θ = u / f,          x = f·tan θ,  y = v / cos θ
```

**The key property.** Rotating the camera by φ around the vertical axis changes every ray's azimuth θ to θ − φ and leaves its height unchanged. So on the cylinder, the image just **shifts horizontally by f·φ pixels**. A small tilt is approximately a vertical shift, and a small roll is approximately an in-plane rotation. So the motion between cylindrical frames is approximately a **2D rotation + translation**, which is what `find_motion` estimates.

#### Code

```python
h, w = frames[0].shape[:2]
if focal is None: focal = FOCAL * w
f = focal
u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))  # every output pixel
theta = (u - w / 2) / f                       # angle around the vertical axis
map_x = f * np.tan(theta) + w / 2             # where that point is in the original image
map_y = (v - h / 2) / np.cos(theta) + h / 2
valid = cv2.remap(np.ones((h, w), np.uint8), map_x, map_y, cv2.INTER_NEAREST, borderValue=0)
valid = cv2.erode(valid, np.ones((5, 5), np.uint8))   # drop the interpolated border pixels
cyl = [cv2.remap(fr, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
       for fr in frames]
return cyl, valid
```

- `np.meshgrid` gives two `(h, w)` arrays: `u[y, x] = x` and `v[y, x] = y`.
- The formulas are the **inverse** mapping (cylinder to image), with the `w/2` and `h/2` offsets to move between centred and pixel coordinates.
- **Why the inverse**: `cv2.remap(src, map_x, map_y)` sets `dst[v, u] = src[map_y[v, u], map_x[v, u]]` (a "pull", see `00_overview.md` §4.7), so every output pixel gets one value and there are no holes.
- **The maps are computed once**: every frame has the same size and focal, so the same lookup tables are reused for all of them, and the **valid mask is the same for every frame**.
- **Valid mask**: remapping an all-ones image with `INTER_NEAREST` and `borderValue=0` gives 1 where the lookup falls inside the source. The output keeps the input size, w × h. The source only spans `θ ∈ ±atan(w/2f)`, but the output spans `±w/(2f)`, which is wider. So there are black wedges left and right. At the default `f = 768` the useful width is `2·f·atan(w/2f)` = 858 px. I measured valid columns 53 to 906 on the middle row after erosion. Top and bottom are curved, because `1/cos θ` grows toward the sides: at the first valid column only rows 43–496 are valid.
- **Erode 5×5**: removes a 2-px rim where interpolation used border pixels. It is a bit more conservative than Phase 1's 3×3, which makes sense since this mask is warped again later.
- **`BORDER_REPLICATE`** for the colour images: lookups just outside the image reuse the nearest edge pixel instead of black, so bilinear interpolation does not darken the border. Those areas are excluded by `valid` anyway, but they contain smeared streaks, which is why the feature detector must ignore them (next section).

### 5.5 Motion estimation: `rot`, `find_motion`, `estimate_motion` (`phase2.py:141-216`)

#### `rot(angle)` (`phase2.py:141-144`)

The 2×2 rotation matrix `[[cos, −sin], [sin, cos]]`.

#### `find_motion(feat_a, feat_b, matcher, center)` (`phase2.py:147-161`)

```python
pa, pb = panorama.matched_points(feat_a, feat_b, matcher)
if len(pa) < MIN_MATCHES: return None
pa = pa - center                                   # coordinates relative to the image centre
pb = pb - center
M, inliers = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC,
                                         ransacReprojThreshold=RANSAC_THRESHOLD)
if M is None or inliers.sum() < MIN_MATCHES: return None
return np.arctan2(M[1, 0], M[0, 0]), M[:, 2]       # (angle, shift); the scale (should be 1) is ignored
```

- The same similarity + RANSAC as Phase 1 (`01_phase1.md` §4.5), returning `pb = s·R(a)·pa + t`.
- **Why centre the coordinates**: so that the rotation is **about the image centre**. With the origin at the top-left corner, a small roll would come with a large compensating translation, and angle and shift would be entangled.
- `M = [[s·cos a, −s·sin a, tx], [s·sin a, s·cos a, ty]]`, so `a = atan2(M[1,0], M[0,0])` and `t = M[:, 2]`. The scale `s` should be 1 on the cylinder (same `f`, no zoom), so it is ignored.

#### The pose representation

Each frame `i` gets an angle `angle[i]` and a position `pos[i]` such that:

```
panorama point  P = R(angle[i]) · p + pos[i]          p = frame pixel − image centre
```

So `pos[i]` is the panorama position of frame i's **centre** and `angle[i]` is its roll.

#### Step 0: features (`phase2.py:172-178`)

```python
orb = cv2.ORB_create(nfeatures=N_FEATURES)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
feature_mask = cv2.compare(valid, 0, cv2.CMP_NE)   # 255 where valid ≠ 0
feats = [panorama.features(c, orb, feature_mask) for c in cyl]
```

**Why mask the features**: corners on the boundary of the valid area, or in the replicated streaks outside it, belong to the **frame**, not the scene. They stay at the same pixel position however the camera moves, so they would pull every motion estimate toward zero. (On the comment about 255: see issue #8 in `00_overview.md`. Mask values 1 and 255 behaved the same in my tests.)

#### Step 1: chain consecutive frames (`phase2.py:180-196`)

```python
pairs = []                                    # (i, j, angle, shift, weight)
angle, pos = np.zeros(n), np.zeros((n, 2))
last, n_fail = (0.0, np.zeros(2)), 0
for i in range(n - 1):
    motion = find_motion(feats[i], feats[i + 1], matcher, center)
    if motion is None:                         # blur, blank wall...
        motion = last                          # assume the camera kept the same motion
        n_fail += 1
        weight = 0.05
    else:
        weight = 1.0
    pairs.append((i, i + 1, *motion, weight))
    a, t = motion
    angle[i + 1] = angle[i] - a
    pos[i + 1] = pos[i] - rot(angle[i + 1]) @ t
    last = motion
```

**Derivation of the chaining formulas.** The motion from frame i to frame j is `p_j = R(a)·p_i + t`, so `p_i = R(−a)·(p_j − t)`. Substitute into frame i's pose:

```
P = R(angle_i) · p_i + pos_i
  = R(angle_i) · R(−a) · (p_j − t) + pos_i
  = R(angle_i − a) · p_j  −  R(angle_i − a) · t  +  pos_i
```

Comparing with `P = R(angle_j)·p_j + pos_j` gives:

```
angle_j = angle_i − a
pos_j   = pos_i − R(angle_j) · t
```

These are exactly lines 194–195. Frame 0 is at `angle = 0` and `pos = (0, 0)`.

**When matching fails** (motion blur, a blank wall), the code reuses the last measured motion, a **constant-velocity** guess (pans are smooth), with a **low weight of 0.05**. Why keep a guess at all? Without any equation linking frames i and i+1, the least-squares problem would split into two disconnected parts with no relative position. The low weight lets any real measurement, such as a loop closure, override the guess. In squared terms a real measurement counts 20× more.

`n_fail` is counted but never used (issue #4).

#### Step 2: loop closures, "same place, other sweep" (`phase2.py:198-213`)

```python
gap = max(2, round(LOOP_GAP / STEP))             # 2.0 / 0.25 = 8 samples
for i in range(n):
    later = np.arange(i + gap, n)                # frames at least 8 samples later
    dist = np.abs(pos[later, 0] - pos[i, 0])     # horizontal distance in the chained estimate
    nearby = dist < 0.5 * w                      # overlap at least half a frame
    candidates = later[nearby][np.argsort(dist[nearby])[:LOOP_PAIRS]]   # the 3 closest
    for j in candidates:
        motion = find_motion(feats[i], feats[j], matcher, center)
        if motion is None: continue
        predicted = rot(angle[j]).T @ (pos[i] - pos[j])
        if np.abs(motion[1] - predicted).max() < 0.1 * w:
            pairs.append((i, j, *motion, 1.0))
```

- **Why this is needed**: chaining is like dead reckoning. Each step's small random error adds up, roughly like σ·√n after n steps. When the camera sweeps back, the chained position of frame 200 can be off from frame 40 (which shows the same place) by tens of pixels. A direct measurement between 40 and 200 makes that error visible to the least-squares fit, which then spreads the correction over the whole chain.
- **`predicted`**: from `pos_j = pos_i − R(angle_j)·t`, the shift the chain expects is `t = R(angle_j)ᵀ·(pos_i − pos_j)` (Rᵀ = R⁻¹ for a rotation).
- **The 0.1·w check (96 px)**: drift is moderate, but a **wrong** loop closure (for example matching window 3 to window 5 on a facade with repeated windows) can be off by hundreds of pixels. Least squares has **no outlier protection** (one bad equation bends everything), so suspicious closures are filtered out **before** the fit.
- `gap = max(2, …)`: at least 2 samples, even if `STEP` were large.

`n_loop` is computed and unused (issue #4). The function returns `fit_poses(pairs, n)`.

### 5.6 `fit_poses(pairs, n)` (`phase2.py:219-238`): weighted linear least squares

**Unknowns**: angle₀…angle_{n−1}, then pos₀…pos_{n−1}.

**Each pair (i, j, a, t, weight) says**: `angle_j − angle_i = −a` and `pos_j − pos_i = −R(angle_j)·t`.

#### Angles

```python
equations = np.zeros((len(pairs) + 1, n))        # one row per pair, plus one anchor row
equations[-1, 0] = 1                              # anchor: angle_0 = 0
angle_targets = np.zeros(len(equations))
for row, (i, j, a, _, weight) in enumerate(pairs):
    scale = np.sqrt(weight)
    equations[row, i], equations[row, j] = -scale, scale
    angle_targets[row] = -scale * a
angle = np.linalg.lstsq(equations, angle_targets, rcond=None)[0]
```

Example with 4 frames, 3 consecutive pairs and one loop closure (0, 3), all weights 1:

```
          θ0   θ1   θ2   θ3   | target
(0,1)     -1    1    0    0   | -a01
(1,2)      0   -1    1    0   | -a12
(2,3)      0    0   -1    1   | -a23
(0,3)     -1    0    0    1   | -a03
anchor     1    0    0    0   |  0
```

The system has more equations than unknowns. `lstsq` finds the θ that minimises `Σ (row · θ − target)²`. If the chain says `a01 + a12 + a23 = 0.050` but the loop closure says `a03 = 0.044`, the disagreement is shared among the four equations instead of piling up at the end.

- **Why `√weight`**: the squared residual of a row multiplied by `√w` is multiplied by `w`. So the minimised quantity is `Σ w_k · residual_k²`.
- **Why the anchor**: all other equations involve **differences**, so adding a constant to every θ changes nothing. Without the anchor the solution is not unique (the matrix is rank-deficient). Because nothing else constrains that constant, the optimum satisfies the anchor **exactly**: angle₀ = 0.
- `lstsq` uses an SVD. (An earlier version solved the normal equations `AᵀA·θ = Aᵀb`, a weighted graph Laplacian plus the anchor, with a Cholesky factorisation. That gives the same answer.)

#### Positions

```python
position_targets = np.zeros((len(equations), 2))
for row, (_, j, _, t, weight) in enumerate(pairs):
    position_targets[row] = -np.sqrt(weight) * (rot(angle[j]) @ t)
pos = np.linalg.lstsq(equations, position_targets, rcond=None)[0]
```

- The **same matrix**, because the structure is again `pos_j − pos_i = …`, with two right-hand columns (x and y), both solved at once.
- **Two stages**: the position equations contain `R(angle_j)`, which is non-linear in the angles. Solving the angles first and then **fixing** them makes the position problem linear. The joint problem is a small "pose-graph optimisation", as in SLAM. The two-stage shortcut is accurate here because the roll angles are tiny.

#### Levelling (`phase2.py:234-238`)

```python
mean = angle.mean()
angle = angle - mean               # average roll = 0
pos = pos @ rot(-mean).T           # rotate all positions by −mean (row vectors: p @ Rᵀ = (R·p)ᵀ)
return angle, pos
```

This rotates the whole panorama by `−mean`, so the camera's **average** roll becomes zero and the horizon comes out level instead of tilted like frame 0.

### 5.7 `split_sweeps(pos, w)` (`phase2.py:284-302`)

Splits the video into sweeps (continuous pans in one direction).

```python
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
```

**Algorithm: turning-point detection with hysteresis.** It tracks the furthest point reached in the current direction. A new sweep is declared only when the camera has come back **more than 96 px** from that extreme, so a small wobble does not split a sweep. The extreme frame becomes the first frame of the next sweep.

Example (w = 960, so the hysteresis is 96 px):

```
frame :  0    5    10   ...  40    41    42    43   ...  90   ...
x     :  0   60   150   ...  2000  1990  1950  1890 ...  200  ...
          └ direction = +1 once |x − 0| > 96
                               └ extreme = 40 (x = 2000)
                                                 └ 2000 − 1890 = 110 > 96 → turn at 40
sweeps: [0 … 39], [40 … next turn − 1], ...
```

`process_video` uses the **widest** sweep, the one with the largest x range, `max(sweeps, key=lambda s: np.ptp(pos[s, 0]))` (`phase2.py:338`), as the preferred source of pixels. Consecutive frames of one sweep were filmed seconds apart, so they agree with each other better than frames from different sweeps.

### 5.8 `frame_to_panorama(angle, pos, w, h)` (`phase2.py:241-253`)

Builds the 2×3 matrix that `cv2.warpAffine` needs to map **pixel coordinates** of frame i into the panorama.

```python
center = np.array([w / 2, h / 2])
corners = np.array([[0, 0], [w, 0], [0, h], [w, h]]) - center      # corners relative to the centre
rotations = [rot(a) for a in angle]
M = [np.column_stack((R, p - R @ center)) for R, p in zip(rotations, pos)]
all_corners = np.vstack([corners @ R.T + p for R, p in zip(rotations, pos)])
origin = np.floor(all_corners.min(axis=0))
for m in M:
    m[:, 2] -= origin                        # panorama starts at (0, 0)
W, H = np.ceil(all_corners.max(axis=0) - origin).astype(int)
return M, W, H
```

- From `P = R·(x − c) + pos = R·x + (pos − R·c)`, the matrix is `[R | pos − R·c]`, built by `np.column_stack`.
- `all_corners` holds every frame's 4 corners in panorama coordinates. Their bounding box defines the canvas.
- Subtracting `origin` from every translation shifts everything so the smallest coordinate becomes 0. Canvas coordinates must be non-negative.
- `W, H` are the canvas size. The canvas includes the frames' black wedges, so it has empty margins that the crop removes later.

### 5.9 `compensate_exposure(images, valid, poses, size)` (`phase2.py:256-281`)

**Problem**: the phone adjusts its exposure while panning (for example when a bright window enters the view). Two frames that meet at a seam can differ in brightness, which shows as a visible step.

**Idea**: build a common **reference** (the median of all frames at each panorama position) and give each frame the per-channel gain that best matches it to the reference, using the same median-of-ratios estimator as `match_brightness` (`01_phase1.md` §4.8).

```python
small_size = tuple((length + 7) // 8 for length in size)      # panorama size / 8, rounded up
small_valid = valid[::8, ::8]                                 # frame mask / 8
previews, footprints = [], []
for image, pose in zip(images, poses):
    thumbnail = cv2.resize(image, small_valid.shape[::-1], interpolation=cv2.INTER_AREA)
    small_pose = pose.copy()
    small_pose[:, 2] /= 8                                     # same map at 1/8 scale
    previews.append(cv2.warpAffine(thumbnail, small_pose, small_size))
    footprints.append(panorama.warp_mask(small_valid, small_pose, small_size))
```

- **Everything at 1/8 resolution**: exposure is a global property and needs many pixels, not detail. Averaging 8×8 blocks (`INTER_AREA`) also makes the comparison tolerant to small misalignment and parallax. And it is 64× cheaper.
- **Scaling a transform**: if `x' = A·x + t` in full-resolution pixels, then with `x = 8·x_s` and `x' = 8·x'_s`, you get `x'_s = A·x_s + t/8`. The 2×2 part stays the same and only the translation is divided by 8. (Rounding the thumbnail height up to 68 rows, since 540/8 = 67.5, together with OpenCV's pixel-centre convention, misplaces preview pixels by at most about half a preview pixel, a few full-resolution pixels. That is negligible for a brightness ratio.)
- `(length + 7) // 8` is integer ceiling division.

`panorama.warp_mask(valid, pose, size)` (`panorama.py:24-25`) is `cv2.warpAffine(valid, pose, size, flags=cv2.INTER_NEAREST) > 0`: a frame's valid mask moved into the panorama, as booleans.

```python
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
```

- **Reference = median across frames**: a frame with an unusual exposure is an outlier among the frames covering a place, so the median follows the majority. This anchors the gains to the "typical" exposure without accumulating errors. (An older version chained ratios from frame to frame, which drifts like the motion chain.)
- **Midtones 16–240** in both images: same reasons as Phase 1 (clipping, noise).
- **Clip [0.67, 1.5]**: wider than Phase 1's [0.8, 1.25], because a pan sweeps from dark corners to bright windows and the phone's exposure can legitimately change more. log₂(1.5) ≈ 0.58 stop, and the bounds are symmetric in log scale (0.67 ≈ 1/1.5).
- `cv2.multiply(image, (gB, gG, gR))`: the tuple acts as an OpenCV scalar, so each channel is multiplied by its own gain, with saturation at 255. I checked this: `100 × (1.1, 0.5, 3.0)` gives `(110, 50, 255)`.

**Called only if there is more than one sweep** (`phase2.py:342`). The code gives no reason. A likely one (inferred): with a single sweep, the median at each place comes from the source frame itself and its immediate neighbours, so the gains would be close to 1. With several sweeps, filmed at different times and possibly different exposures, the median mixes them, and mismatches become visible between strips and the median-filled areas.

### 5.10 Orchestration: `align_video` (`phase2.py:321-344`) and `process_video` (`phase2.py:347-363`)

```python
def align_video(video_path):
    frames = read_frames(video_path, min_samples=60)
    h, w = frames[0].shape[:2]
    focal = estimate_focal(frames)
    cyl, valid = to_cylinder(frames, focal)
    del frames                                          # free the originals (hundreds of MB)
    angle, pos = estimate_motion(cyl, valid)
    sweeps = split_sweeps(pos, w)
    widest = max(sweeps, key=lambda s: np.ptp(pos[s, 0]))
    M, W, H = frame_to_panorama(angle, pos, w, h)
    if len(sweeps) > 1:
        cyl = compensate_exposure(cyl, valid, M, (W, H))
    return cyl, valid, M, W, H, widest
```

Returns: the cylindrical (exposure-corrected) frames, the shared valid mask, the frame-to-panorama matrices, the canvas size and the indices of the widest sweep.

```python
def process_video(video_path, out_dir="outputs"):
    ...
    cyl, valid, M, W, H, widest = align_video(video_path)
    reference = panorama.median_panorama(cyl, valid, M, W, H)          # §5.11
    sources = panorama.strip_sources(M, widest, valid.shape)           # §5.12
    pano = panorama.stitch(cyl, valid, M, sources, reference)          # §5.13
    if CROP:                                                           # §5.14
        covered = panorama.coverage(valid, M, (W, H))
        preferred = panorama.coverage(valid, (M[i] for i in widest), (W, H))
        pano = pano[expand_crop(covered, panorama.crop_box(preferred))]
    cv2.imwrite(str(out_dir / f"{name}_panorama.png"), pano)
```

### 5.11 `panorama.median_panorama(images, valid, M, W, H)` (`panorama.py:33-52`)

The "reference" panorama: at each canvas position, the median of all frames that see it.

```python
h, w = images[0].shape[:2]
pano = np.zeros((H, W, 3), np.uint8)
corners = np.array([[0, 0], [w, 0], [0, h], [w, h]])
frame_columns = [corners @ m[0, :2] + m[0, 2] for m in M]   # panorama x of each frame's 4 corners
for x0 in range(0, W, STRIP):                               # strips of 128 columns
    block_size = (min(STRIP, W - x0), H)                    # the last strip may be narrower
    layers, masks = [], []
    for img, m, xc in zip(images, M, frame_columns):
        if xc.max() < x0 or xc.min() > x0 + block_size[0]:
            continue                                        # this frame does not reach the strip
        ms = m.copy()
        ms[0, 2] -= x0                                      # shift left so the strip starts at x = 0
        mask = warp_mask(valid, ms, block_size)
        if mask.any():
            layers.append(cv2.warpAffine(img, ms, block_size))
            masks.append(mask)
    if layers:
        pano[:, x0:x0 + block_size[0]] = median_valid_pixels(layers, masks, fallback=0)
return pano
```

- `m[0, :2]` and `m[0, 2]` are the x-row of the affine matrix, so `frame_columns` holds the 4 corner x-coordinates of each frame in the panorama: a quick test of whether a frame can touch a strip.
- `ms[0, 2] -= x0`: decreasing the x translation by x0 renders the canvas columns `[x0, x0+128)` into a 128-wide image.
- `fallback=0`: black where no frame has data.
- **Uses**: the gap filler in `stitch`, and in Phase 3 the background model.
- **Why it is not the final output**: the camera does not rotate exactly around its lens, so near and far objects shift differently between sweeps (parallax). The median of slightly misaligned observations is **blurry**. (This reason was in an older version's comments.)

### 5.12 Choosing source frames and seams

#### `strip_sources(poses, sweep, shape, costs=None)` (`panorama.py:54-66`), Phase 2 version (no costs)

```python
height, width = shape
centers = np.array([pose[0] @ [width / 2, height / 2, 1] for pose in poses])  # panorama x of each frame centre
positions = centers[sweep]
count = 1 + int(np.ceil(np.ptp(positions) / (0.25 * width)))
sources = set()
for x in np.linspace(positions.min(), positions.max(), count):
    nearest = sweep[np.abs(positions - x).argmin()]       # widest-sweep frame whose centre is closest to x
    if costs is not None: ...                             # Phase 3 only (see 03_phase3.md §4.4)
    sources.add(nearest)
return sorted(sources, key=lambda i: (centers[i], i))     # left to right
```

- Target positions are spread evenly from one end of the sweep to the other, **at most a quarter of a frame width apart**. Example: a sweep covering 1000 px gives count = 1 + ceil(1000/240) = 6 positions, 200 px apart.
- **Why a quarter width (inferred)**: each source contributes only a **central strip** around its centre. The centre of a frame has the least lens distortion and vignetting, and the smallest parallax between neighbours. Narrower strips mean more seams, wider strips mean more off-centre pixels. A quarter width is a compromise that also keeps every strip well inside the cylinder's valid area (see the margin calculation below).
- A `set` removes duplicates when two target positions pick the same frame.

#### `join_column(left, right, shared, first, second, taper)` (`panorama.py:68-79`)

Finds the best **vertical seam column** between two neighbouring sources, with centres `first < second`.

```python
midpoint = (first + second) / 2
radius = 0.35 * (second - first)                      # search the middle 70% of the gap
band = slice(max(0, int(np.ceil(midpoint - radius))),
             min(shared.shape[1], int(np.floor(midpoint + radius)) + 1))
if band.stop <= band.start: return midpoint
error = cv2.absdiff(left[:, band], right[:, band]).max(axis=2)   # (H, band width) colour difference
cost = np.where(shared[:, band], error, 255).mean(axis=0)        # per column; 255 where not both covered
cost = cv2.blur(cost[None, :], (2 * taper + 1, 1)).ravel()       # average over the cross-fade width
distance = np.abs(np.arange(band.start, band.stop) - midpoint)
return band.start + np.argmin(cost + 0.03 * distance)
```

- **Idea**: a seam is invisible if, along it, the two images agree, for example through a plain wall rather than through an object that shows parallax. So: choose the column where they differ least.
- **Band = midpoint ± 0.35 × gap.** This guarantees that each frame contributes pixels at most `0.5 + 0.35 = 0.85` gaps from its centre. With a gap of 240 px that is 204 px, plus the 10-px taper, which stays inside the cylinder's ±429-px valid half-width.
- **255 where not shared**: a column where one of the frames has no data is penalised heavily.
- **Blur over 2·taper + 1 = 21 columns**: the cross-fade uses ±10 columns around the cut, so a column is only good if its neighbourhood is good too.
- **+0.03 per pixel from the midpoint**: a gentle tie-breaker. Over the whole ±84-px band it adds at most 2.5 levels, enough to prefer the centre when the costs are similar.
- A full "optimal seam" method would find a **curved** path with dynamic programming or graph cuts. A straight column is simpler and usually enough.

### 5.13 `panorama.stitch(images, valid, poses, sources, reference, support=None)` (`panorama.py:81-114`), Phase 2 path

```python
h, w = valid.shape
size = reference.shape[1::-1]                                       # (W, H)
centers = [poses[i][0] @ [w / 2, h / 2, 1] for i in sources]       # panorama x of each source centre
views = [cv2.warpAffine(images[i], poses[i], size) for i in sources]   # each source on the full canvas
footprints = [warp_mask(valid, poses[i], size) for i in sources]
taper = max(1, round(0.01 * w))                                     # 10 px at w = 960
cuts = [join_column(views[k - 1], views[k], footprints[k - 1] & footprints[k],
                    centers[k - 1], centers[k], taper) for k in range(1, len(sources))]
```

`cuts[k−1]` is the seam column between source k−1 and source k. (Lines 90–96 and 105–109 only run in Phase 3; see `03_phase3.md`.)

```python
columns = np.arange(size[0], dtype=np.float32)                      # 0, 1, ..., W−1
total = np.zeros(reference.shape, np.float32)                       # weighted colour sum
weights = np.zeros(size[::-1], np.float32)                          # sum of weights
boundaries = zip([-np.inf, *cuts], [*cuts, np.inf])                 # (start, stop) of each source's strip
for i, view, footprint, (start, stop) in zip(sources, views, footprints, boundaries):
    left = np.clip((columns - start + taper) / (2 * taper), 0, 1)   # ramps up 0 → 1 around `start`
    right = np.clip((stop - columns + taper) / (2 * taper), 0, 1)   # ramps down 1 → 0 around `stop`
    weight = footprint * left * right                               # (H, W) via broadcasting
    total += view * weight[..., None]
    weights += weight
weights = weights[..., None]
total += reference * np.maximum(0, 1 - weights)                     # fill what the sources lack
return np.uint8(np.clip(np.rint(total / np.maximum(1, weights)), 0, 255))
```

**Algorithm box: linear cross-fade (feathering) around each cut.**

```
           start−taper   start   start+taper            stop−taper   stop   stop+taper
left  :        0    ↗     0.5      ↗   1  ───────────────────  1  ───────────────────
right :   1 ─────────────────────────────────────────────  1    ↘   0.5    ↘   0
```

At a cut `c`, the source on the left fades out with `(c − x + taper)/(2·taper)` and the source on the right fades in with `(x − c + taper)/(2·taper)`. The two weights **sum to exactly 1** everywhere in the 20-px blend zone, so brightness is preserved, and the transition is smooth instead of a hard edge. The first source has `start = −∞` and the last has `stop = +∞`, so they extend to the panorama ends as far as their data goes.

**The reference as filler**: wherever the source weights sum to **less than 1** (no source covers the pixel, or only one side of a cross-fade has data), `reference · (1 − weights)` adds the missing share from the median panorama. Areas seen only by other sweeps, or beyond the sources' footprints, are therefore filled with the median. Finally `total / max(1, weights)` normalises in case weights exceed 1. `np.rint` rounds to the nearest integer and `clip` keeps the result within 0–255.

**Memory note**: `views` holds every source warped onto the **full** canvas, for example 3000 × 500 × 3 bytes = 4.5 MB each. With about 10 sources that is fine.

### 5.14 Cropping: `coverage`, `crop_box`, `expand_crop`

```python
def coverage(valid, poses, size):                     # panorama.py:27-31
    covered = np.zeros(size[::-1], bool)
    for pose in poses:
        covered |= warp_mask(valid, pose, size)       # union of all footprints
    return covered
```

#### `crop_box(covered)` (`panorama.py:116-129`): greedy shaving

```python
empty = ~covered
top, bottom, left, right = 0, empty.shape[0], 0, empty.shape[1]
while bottom - top > 10 and right - left > 10:
    e = empty[top:bottom, left:right]
    sides = [e[0].mean(), e[-1].mean(), e[:, 0].mean(), e[:, -1].mean()]   # empty fraction of each border line
    k = int(np.argmax(sides))
    if sides[k] == 0: break                           # no empty pixel on any side: done
    if k == 0: top += 1
    elif k == 1: bottom -= 1
    elif k == 2: left += 1
    else: right -= 1
return slice(top, bottom), slice(left, right)
```

At each step it removes the border row or column (top, bottom, left or right) with the **highest fraction of empty pixels**, until all four borders are completely covered. It is a simple **greedy** heuristic: it does not guarantee the largest possible rectangle, but it is fast and good for the panorama's "wavy band" shape. The `> 10` guard stops on degenerate inputs.

#### `expand_crop(covered, box)` (`phase2.py:305-318`)

```python
rows, cols = box
top, bottom, left, right = rows.start, rows.stop, cols.start, cols.stop
while top > 0 and covered[top - 1, left:right].all(): top -= 1
while bottom < h and covered[bottom, left:right].all(): bottom += 1
while left > 0 and covered[top:bottom, left - 1].all(): left -= 1
while right < w and covered[top:bottom, right].all(): right += 1
return slice(top, bottom), slice(left, right)
```

This grows a box outward, one line at a time, as long as the new line is **fully covered**.

**The Phase 2 crop strategy** (`phase2.py:358-361`): start from the greedy crop of the **widest sweep's** coverage (the area made of good source strips), then expand into areas covered by **any** frame. The final image is guaranteed to contain the best-quality area and to be as large as full coverage allows around it.

---

## 6. A full run, with numbers

For a one-minute 1080p, 30 fps video, panning left-right-left (the specific values are illustrative):

1. `read_frames`: 240 frames of 960×540, 0.25 s apart.
2. `estimate_focal`: 24 consecutive pairs among 25 frames, of which, for example, 18 pass the checks. The best candidate is, say, 0.82·w = 787 px with a score of 0.03, which passes both tests, so f = 787.
3. `to_cylinder`: 240 cylindrical images and one valid mask.
4. `estimate_motion`: 239 consecutive motions (for example 2 failures, filled with weight 0.05) plus a few hundred validated loop closures. `fit_poses` gives 240 poses.
5. `split_sweeps`: 3 sweeps. The widest spans, for example, 1100 px.
6. `frame_to_panorama`: a canvas of, for example, 2100 × 620.
7. `compensate_exposure` (3 sweeps > 1): 240 gain triplets, each within [0.67, 1.5].
8. `median_panorama`: 17 strips of 128 columns.
9. `strip_sources`: 1 + ceil(1100/240) = 6 target positions, so 6 source frames.
10. `stitch`: 5 seams, 20-px cross-fades, median filling the rest.
11. Crop: for reference, the committed `outputs/group_5_phase2_pan_outdoor_panorama.png` is 1943 × 459.

---

## 7. Limitations

- **Parallax**: a hand-held phone rotates around the wrist or body, not the lens, so it also translates. Near objects then shift differently from far ones, which causes doubled edges, ghosts at seams, or a blurrier median. Seam selection reduces this but cannot remove it.
- **Horizontal pans only**: the cylinder's axis is vertical. A vertical pan or a strong tilt breaks the "rotation = shift" model.
- **No lens distortion model**: ultra-wide lenses bend straight lines (barrel distortion), which the pinhole model ignores.
- **Rolling shutter**: during fast pans, phone sensors read rows at slightly different times, which skews vertical lines. This is not modelled.
- **Static-scene assumption**: a person walking through gets cut by a seam or appears in a strip. That is what Phase 3 handles.
- **Exposure**: one gain per channel per frame. Vignetting (darker corners) is not corrected.
- **No 360° wrap-around**: a full turn is not closed into a loop. The panorama is a flat strip.
- **Greedy crop**: may not find the largest clean rectangle.

---

## 8. Check yourself (with answers)

1. **Why project onto a cylinder?** On a cylinder, a horizontal camera rotation becomes a horizontal shift, which is easy to estimate and chain, and a cylinder can hold wide (even 360°) views without the extreme stretching of a plane.
2. **What is f, and why express it as a fraction of the width?** The focal length in pixels. As a fraction it does not depend on resolution, and FOV = 2·atan(1/(2·FOCAL)).
3. **How does `estimate_focal` work?** For a rotating camera, `H = K·R·K⁻¹`. For the right f, `K⁻¹·H·K` is a scaled rotation, whose condition number is 1. The code picks the f that minimises the median log condition number over frame pairs.
4. **Why skip pairs with small motion?** For a small rotation, `K⁻¹·H·K` is close to a rotation for every f, so the pair carries no information.
5. **Why centre the coordinates in `find_motion`?** So the rotation is about the image centre, which decouples angle and shift.
6. **Derive `pos[j] = pos[i] − R(angle[j])·t`.** Substitute `p_i = R(−a)·(p_j − t)` into `P = R(angle_i)·p_i + pos_i`.
7. **What is drift, and how is it fixed?** Errors accumulate along the chain. Loop closures between frames far apart in time that see the same place, plus a least-squares fit, distribute the correction.
8. **Why validate loop closures against the chain before the fit?** Least squares is not robust: one wrong closure (repeated windows) would bend the whole panorama.
9. **Why the anchor row?** All other equations involve differences, so the solution is defined only up to a constant. The anchor fixes frame 0.
10. **Why weight 0.05 for a failed match?** It keeps the problem connected (constant-velocity guess) while letting real measurements dominate.
11. **Why the hysteresis in `split_sweeps`?** So hand wobble is not counted as a change of direction.
12. **Why exposure compensation against a median rather than chained ratios?** Chaining accumulates errors. A median reference is a stable common target.
13. **Why not output the median panorama?** Parallax between sweeps makes it blurry. Strips from consecutive frames of one sweep are sharper.
14. **How are seams placed and hidden?** At the column, near the midpoint between two source centres, where the two frames differ least, then a 20-px linear cross-fade whose weights sum to 1.
15. **What fills areas no source strip covers?** The median panorama, with weight `1 − Σ weights`.
