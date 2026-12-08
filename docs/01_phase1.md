# 01 · Phase 1: fixed camera, moving people

Code: `phase1.py` (271 lines). Keep it open on your other screen.

Phase 1 is also the **toolbox** of the project. `median_valid_pixels`, `match_brightness`, `foreground_mask`, `select_regions` and `ghost_image` are reused by Phases 2 and 3, so everything explained here is assumed later.

---

## 1. The goal

Input: a video of about one minute from a phone that is (almost) still. People walk through the scene.

Outputs:

1. `<name>_background.png`: the scene with the people removed.
2. `<name>_ghosts.png`: the clean background with copies of the moving people pasted at regular moments, the oldest faint (30% opacity) and the newest solid (100%).

---

## 2. The intuition in pictures

### 2.1 Why a median removes people

Follow one pixel (one channel) over 9 samples. A person in a dark coat passes through it twice:

```
time     :  t1   t2   t3   t4   t5   t6   t7   t8   t9
value    : 121  119   35   40  122  120   38  118  121        (35, 40, 38 = the coat)
sorted   :  35   38   40  118  119  120  121  121  122
                               ^^^ median = 5th value = 119  → the wall
mean     : (121+119+35+40+122+120+38+118+121)/9 = 92.7      → a dirty mix
```

The median only looks at the **middle** of the sorted list. As long as fewer than half of the values are "wrong", the middle value is a "right" one. The mean, by contrast, is pulled by every wrong value.

### 2.2 Why ghosts work

Once you have a clean background `B`, every frame `F` can be compared with it. The pixels where `F` differs a lot from `B` are where something moved. Cut those regions out of `F` and paste them onto `B`, for a series of moments. This gives a stroboscopic trail.

### 2.3 Pipeline (what `process_video` does, `phase1.py:226-259`)

```
read_frames ──► ~100 frames (960 px wide), evenly spread over the video
     │
     ├─► median_background(frames) ──────────────────────────► background (unaligned)
     │
     ├─► align_frames(frames) ──► aligned frames + valid masks
     │        └─► median_background(aligned, valid, fallback=background) ──► aligned background
     │
     ├─► mismatch(...) before vs after: does alignment help by ≥ 10% ?
     │        yes → use aligned frames/masks/background
     │        no  → keep the original ones
     │
     ├─► save <name>_background.png
     │
     └─► select_ghosts: for every 2nd frame (in time order)
             match_brightness → foreground_mask → select_regions (size + overlap filters)
         ghost_image: paste chosen blobs, oldest (30%) to newest (100%), soft edges
         save <name>_ghosts.png
```

---

## 3. Parameters (`phase1.py:11-31`) and why each has its value

Numbers assume a 1920×1080 video at 30 fps, one minute long, so 960×540 after resizing (518,400 pixels).

| Name | Value | Meaning | Source of the reason |
| --- | --- | --- | --- |
| `WIDTH` | 960 | frames are resized to 960 px wide | inferred |
| `N_FRAMES` | 100 | about 100 frames sampled evenly over the whole video | inferred |
| `DIFF_THRESHOLD` | 30 | a pixel is "different" if some channel differs by > 30 (out of 255) | inferred |
| `MIN_MATCHES` | 20 | fewer agreeing feature matches than this: don't align that frame | inferred |
| `MAX_SHIFT` | 0.10 | reject an alignment that moves a corner by > 10% of the width | documented |
| `MIN_GAIN` | 0.10 | use alignment only if it reduces the mismatch by ≥ 10% | documented |
| `MIN_BLOB` | 0.00035 | smallest ghost blob: 0.035% of the image ≈ 181 px | documented (history) |
| `MAX_BLOB` | 0.5 | largest ghost blob: 50% of the image | documented |
| `MAX_OVERLAP` | 0.2 | skip a blob if > 20% of it is already covered by an earlier ghost | documented |
| `GHOST_STEP` | 2 | only every 2nd sampled frame can give a ghost (≈ every 1.2 s) | documented |
| `OLDEST_OPACITY` | 0.3 | opacity of the oldest ghost | documented (what), inferred (why) |
| `NEWEST_OPACITY` | 1.0 | opacity of the newest ghost | documented (what), inferred (why) |
| `FEATHER` | 21 | size (pixels, odd) of the blur that softens mask edges | documented (odd), inferred (21) |

### `WIDTH = 960`

- **Why 960**: it is exactly half of 1920. Half the width and half the height gives **4× fewer pixels**, so about 4× less memory and time. 100 frames at 960×540×3 bytes take 155 MB. At full resolution they would take 622 MB, and the sorting in the median works on a `uint16` copy, which doubles that.
- **A free bonus**: shrinking with `INTER_AREA` averages each 2×2 block. Averaging 4 pixels with independent noise divides the noise standard deviation by √4 = 2. Less noise means fewer false "differences", so the thresholds work better.
- **If you change it**: many other constants are in **pixels**, not fractions: `FEATHER`, the 5×5 and 15×15 morphology kernels, the 3-pixel RANSAC threshold. At 1920 px they would all be relatively half as big.

### `N_FRAMES = 100`

- A 1-minute, 30 fps video has 1800 frames, so `step = 1800 // 100 = 18`. One sample every 0.6 s gives 100 samples.
- **Why spread over the whole video** rather than 100 consecutive frames: consecutive frames are almost identical. If someone stands still for 3 s, 100 consecutive frames (3.3 s) would all show them, and the median would keep them. What decides whether the median works is the **fraction of time** a pixel is covered by people, measured over the whole video. Even sampling estimates that fraction.
- **Why 100 and not 1000**: more samples estimate the same fraction only a little more precisely, while memory and time grow linearly. 100 also gives 50 candidate ghost frames (with `GHOST_STEP = 2`), which is plenty.
- **If you lower it a lot** (say 15), the median becomes noisy and the ghosts sparse.

### `DIFF_THRESHOLD = 30`

- The difference is measured as `max over B, G, R of |frame − background|` (see §4.9). It is used by `mismatch` (§4.6) and `foreground_mask` (§4.9).
- **Why 30**: after downscaling, sensor noise plus video compression has a standard deviation of a few levels (about 2–4). A threshold of 30 is about 8–10 standard deviations, so noise alone essentially never crosses it. On the other side, people almost always differ from the background by more than 30 in **at least one** channel: a red shirt on a grey wall may have a similar brightness but a very different red channel. 30 is about 12% of the 0–255 range, a classic "safe" choice.
- **Lower**: catches subtle objects, but also noise, shadows and small exposure leftovers. **Higher**: cleaner masks, but misses people whose colours resemble the background.

### `MIN_MATCHES = 20`

- 2 matches are mathematically enough to fix a similarity transform (4 unknowns, 2 equations per match). But a transform supported by only 2–5 matches could be a coincidence.
- With 20 inliers, two things happen. First, a random agreement within 3 px is essentially impossible. Second, the estimate averages the localisation noise of 20 points, so its error shrinks roughly like 1/√20.
- It is used twice: as the minimum number of raw matches (`phase1.py:82`) and as the minimum number of RANSAC inliers (`phase1.py:89`).

### `MAX_SHIFT = 0.10`

- Documented: *"that is not hand shake, but RANSAC following a moving person"*.
- 10% of 960 px is 96 px. Hand shake moves the image by a few to a few tens of pixels. A bigger motion means RANSAC found a consistent motion **of something else**: for example, a person walking close to the camera who fills the frame and carries most of the keypoints. Their motion is "consistent" too, but it is not the camera's motion.
- **Why measure at the corners**: under a rotation or scale change about the centre, the centre does not move and the corners move the most. So the corner displacement is the worst-case displacement of the frame.

### `MIN_GAIN = 0.10`

- Warping a frame has costs: bilinear interpolation blurs slightly, borders become invalid, and a wrong transform damages the frame. So alignment must earn its place: it must reduce the mismatch score by **at least 10%**. A small difference could just be measurement noise.
- On a tripod video, alignment estimates near-identity transforms, the scores are nearly equal, and the original frames are kept. That is the right choice.

### `MIN_BLOB = 0.00035`

- 0.00035 × 518,400 ≈ **181 pixels**, about a 13×13 square.
- The git history shows it was **0.001** (518 px) before. It was lowered, as the comment says, to "keep small moving objects": distant people, a ball, a bird. Anything smaller is most likely noise surviving the morphology.

### `MAX_BLOB = 0.5`

- Documented: *"lighting change, bad alignment"*. If half the image "moved", it is almost certainly not a person. More likely a light was switched on, the exposure jumped beyond what `match_brightness` corrects, or the alignment failed. Pasting such a region would paste a whole different-looking frame.

### `MAX_OVERLAP = 0.2`

- Documented: *"lower = ghosts more separated; 0 = ghosts never touch"*.
- Copies of the same walking person at nearby times overlap. If you accepted all of them, they would pile up into an unreadable smear. Accepting a blob only if at most 20% of it is already covered keeps the trail readable while allowing a little contact.

### `GHOST_STEP = 2`

- Documented: one candidate every 2 samples, about every 1.2 s for a one-minute video (2 × 0.6 s). A walking person (≈ 1.4 m/s) moves about 1.7 m in 1.2 s. That is enough for the copies to be mostly separate, so `MAX_OVERLAP` rejects few of them.

### `OLDEST_OPACITY = 0.3`, `NEWEST_OPACITY = 1.0`

- Opacity increases with time, so the eye reads the **direction** of motion: faint, then solid. 0.3 keeps the oldest ghost visible. 1.0 makes the final position fully solid, as a photo of "now".

### `FEATHER = 21`

- The size of the Gaussian blur applied to each ghost mask, so ghosts have soft edges instead of hard cut-out borders.
- It **must be odd** because the Gaussian kernel needs a centre pixel.
- OpenCV computes σ from the size when σ is 0: σ = 0.3·((21−1)/2 − 1) + 0.8 = **3.5 px**. The edge transition therefore spans about ±2σ ≈ ±7 px around the mask border. At 960 px that is soft but not blurry.
- 21 is reused as the erosion size of the "margin" in `select_ghosts` (§4.11). A 21×21 erosion removes 10 px, exactly the blur radius ((21−1)/2 = 10). Section 4.11 explains why that match matters.

### Hard-coded constants inside functions

| Where | Value | Why |
| --- | --- | --- |
| `phase1.py:68` | ORB `nfeatures=1000` | the frames overlap the reference almost entirely, so 1000 keypoints give hundreds of matches. Phase 2 uses 2000 because its frames only partly overlap. |
| `phase1.py:86` | `ransacReprojThreshold=3` | 3 px tolerance: covers keypoint localisation error (≈1 px at fine scales, more at coarse pyramid levels) and slight non-rigid effects, but rejects wrong matches |
| `phase1.py:97` | erode 3×3 | removes the 1-pixel rim where bilinear interpolation mixed real pixels with the black outside |
| `phase1.py:123` | 64-column chunks | limits the memory of the `uint16` sort (§4.4) |
| `phase1.py:146` | `[::4, ::4]` | uses 1 pixel in 16 for the gain estimate. ≈ 32,000 samples is plenty for a median. |
| `phase1.py:147` | 12 and 245 | ignores near-black (noisy) and near-white (clipped) pixels when estimating brightness ratios (§4.8) |
| `phase1.py:150` | 32 | minimum number of usable pixels for a meaningful median ratio |
| `phase1.py:153` | gain clip [0.8, 1.25] | a static phone changes exposure only a little. The bounds are symmetric in log scale (0.8 = 1/1.25). |
| `phase1.py:169` | opening 5×5 | removes noise specks and thin lines (§4.9) |
| `phase1.py:170` | closing 15×15 | fills holes and joins fragments of a person (§4.9) |

---

## 4. Line-by-line walkthrough

### 4.1 Header and imports (`phase1.py:1-9`)

- Lines 1–4: the docstring, showing how to run the script.
- `argparse`: parses command-line arguments (`main`, §4.13).
- `pathlib.Path`: portable file paths (`Path(video_path).stem` is the file name without extension).
- `cv2`: OpenCV, for video I/O, warping, features, morphology and so on.
- `numpy as np`: arrays and maths.

### 4.2 `read_frames(path)` (`phase1.py:34-59`)

Goal: get about `N_FRAMES` frames spread evenly over the whole video, resized to `WIDTH`.

```python
cap = cv2.VideoCapture(str(path))          # open the file (usually through the FFmpeg backend)
if not cap.isOpened(): raise FileNotFoundError(...)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))   # frame count from the file's metadata
step = max(1, total // N_FRAMES)                 # keep 1 frame out of `step`
```

- `str(path)`: older OpenCV versions do not accept `Path` objects.
- `CAP_PROP_FRAME_COUNT` comes from the container metadata. For phone videos (often variable frame rate) it is an estimate, and for some files it is 0.
- `total // N_FRAMES` is integer division: 1800 // 100 = 18. `max(1, …)` prevents `step = 0` for videos shorter than 100 frames, which would crash `i % step`. (Issue: if `total` is 0, step is 1 and **all** frames are loaded.)
- The number of frames kept is `ceil(total / step)`. That is exactly 100 for 1800 frames, but anything between 100 and 199 in general: for `total = 199`, `step = 1`.

```python
frames = []
i = 0
try:
    while cap.grab():                 # advance to the next frame; False at the end
        if i % step == 0:             # every `step`-th frame
            ok, frame = cap.retrieve()   # convert the grabbed frame into a BGR numpy array
            if ok and frame is not None:
                h, w = frame.shape[:2]
                if w > WIDTH:
                    frame = cv2.resize(frame, (WIDTH, max(1, round(h * WIDTH / w))),
                                       interpolation=cv2.INTER_AREA)
                frames.append(frame)
        i += 1
finally:
    cap.release()                     # always close the file, even if an error happens
```

- **`grab()` + `retrieve()` instead of `read()`**: `read()` = `grab()` + `retrieve()`. `grab()` moves to the next frame. `retrieve()` does the costly conversion into a BGR image. So only 1 frame in `step` pays the conversion. Decoding itself cannot be skipped: compressed video (H.264/HEVC) stores most frames as differences from earlier frames, so the decoder must process them in order. Seeking would be slow and imprecise.
- **Resize**: the new height keeps the aspect ratio: `round(540.0) = 540` for 1080p. `max(1, …)` guards against height 0. It only ever **shrinks** (`if w > WIDTH`) and never enlarges small videos.
- **`INTER_AREA`**: each output pixel is the average of the input pixels it covers. This is the recommended method for shrinking, because it avoids aliasing (moiré on fine patterns like bricks or blinds) and reduces noise.
- `try/finally` guarantees `cap.release()`.

```python
if not frames: raise ValueError(...)
return frames                          # a Python list of (540, 960, 3) uint8 arrays
```

### 4.3 `median_background(frames, valid=None, fallback=None)`, plain case (`phase1.py:116-121`)

```python
if valid is None:
    return np.median(np.stack(frames), axis=0, overwrite_input=True).astype(np.uint8)
```

- `np.stack(frames)` gives one array of shape `(N, h, w, 3)`, for example (100, 540, 960, 3).
- `np.median(..., axis=0)`: for every pixel and every channel, the median over the N frames.
- `overwrite_input=True` allows NumPy to partially sort the stacked array **in place** instead of copying 155 MB. The stack is a temporary anyway.
- The result is `float64`. For even N the median is the average of the 2 middle values (possibly x.5). `.astype(np.uint8)` truncates to an integer.

#### Algorithm box: the temporal median

**Definition.** Sort the N values. For odd N the median is the middle value. For even N it is the average of the two middle values.

**Why it is the "right" estimator here.** The median `m` minimises the sum of **absolute** deviations, `Σ |x_t − m|`, while the mean minimises the sum of **squared** deviations, `Σ (x_t − m)²`. Squaring makes far-away values (people) very influential. Absolute values do not: moving `m` by 1 changes the cost by (number of values above m) − (number of values below m), whatever their distance. So the median sits where half the values are on each side, and it ignores how far the outliers are.

**Breakdown point = 50%.** You can replace up to (just under) half of the values by anything, and the median stays inside the range of the remaining good values. The mean has a breakdown point of 0%: a single crazy value can move it arbitrarily.

**The resulting rule:** the background is recovered at a pixel if that pixel shows the background in **more than half** of the samples.

**Per-channel note.** The median is computed **independently** for B, G and R. In theory the result could combine the B of one frame with the G of another. In practice the background values are all very similar, so this does not create visible artefacts.

**Why not something fancier?** Mixtures of Gaussians or learned background models handle lighting changes and swaying trees better, but they need tuning and many more frames. For "a minute of video, people pass by", the median is simple, robust and has no parameters.

### 4.4 `median_valid_pixels(frames, valid, fallback)` (`phase1.py:102-113`)

This is the median when **some observations are missing**: after warping, some frames have no data at some pixels. It is used by Phase 1 (aligned frames), Phase 2 (exposure reference) and `panorama.median_panorama`.

```python
stack = np.stack(frames).astype(np.uint16)   # (N, h, w, 3), 16-bit so it can hold 256 and sums up to 510
observed = np.stack(valid) > 0               # (N, h, w) True where frame t has data at this pixel
stack[~observed] = 256                       # missing observations get 256: larger than any real value
stack.sort(axis=0)                           # sort each pixel's values over time: real values first, then the 256s
count = observed.sum(axis=0)                 # (h, w) number of real observations per pixel
low = np.maximum(count - 1, 0) // 2          # index of the lower middle value
high = count // 2                            # index of the upper middle value
first = np.take_along_axis(stack, low[None, ..., None], axis=0)[0]
second = np.take_along_axis(stack, high[None, ..., None], axis=0)[0]
return np.where(count[..., None] > 0, (first + second) // 2, fallback).astype(np.uint8)
```

**The trick.** Replace missing values by 256, a "+infinity" that no real 8-bit value can reach. After sorting, the `count` real values occupy positions `0 … count−1` in sorted order, and all the 256s come after. The median of the real values sits at indices `(count−1)//2` and `count//2`:

| count | low | high | median |
| --- | --- | --- | --- |
| 5 (odd) | 2 | 2 | element 2, the true middle |
| 4 (even) | 1 | 2 | average of elements 1 and 2 |
| 1 | 0 | 0 | the only value |
| 0 | 0 | 0 | (it is 256) → replaced by `fallback` |

**Worked example** (one pixel, one channel, 5 frames, frame 3 has no data):

```
values  : 120   30   (118)  121  200        valid: 1 1 0 1 1
after 256: 120   30    256   121  200
sorted  :  30  120    121   200  256        count = 4 → low = 1, high = 2
median  : (120 + 121) // 2 = 120
```

I checked it by running the function: `[10, 200, (30 invalid), 20]` gives 20, and `[10, 200, 30, 20]` gives 25, the same as `np.median`.

**Details.**

- **Why `uint16`**: `uint8` cannot hold the sentinel 256, and `first + second` can reach 510.
- `stack[~observed] = 256`: `observed` has shape (N, h, w) and `stack` has shape (N, h, w, 3). Boolean indexing with the first 3 dimensions selects whole pixels, so all 3 channels get 256.
- **`take_along_axis` shapes**: `low` has shape (h, w). `low[None, ..., None]` has shape (1, h, w, 1), which broadcasts over the channels and picks one time index per pixel. The result has shape (1, h, w, 3), and `[0]` drops the first axis.
- `count[..., None] > 0` has shape (h, w, 1), which broadcasts against (h, w, 3).
- `(first + second) // 2` is an integer average (floored), consistent with `np.median` followed by truncation.

### 4.5 `align_frames(frames)` (`phase1.py:62-99`): camera-shake correction

Goal: warp every frame onto the **middle frame**, so a hand-held video behaves like a tripod video.

#### Setup (`phase1.py:68-74`)

```python
orb = cv2.ORB_create(nfeatures=1000)                       # keypoint detector + descriptor
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True) # brute-force matcher for binary descriptors
ref = frames[len(frames) // 2]                             # the reference: the middle frame
h, w = ref.shape[:2]
ones = np.ones((h, w), np.uint8)                           # all-ones image, warped to get valid masks
corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]])     # the 4 image corners (x, y)
kp_ref, des_ref = orb.detectAndCompute(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), None)
```

- **Why the middle frame**: it is the closest in time to all others, at most half the video away. If the camera slowly drifts, the middle frame is the most "average" view, so the warps stay small.
- ORB works on grayscale. `None` means no mask: search the whole image.
- `kp_ref` is a list of keypoints (each has `.pt = (x, y)`, a scale and an angle). `des_ref` is an array of shape (number of keypoints, 32) `uint8`: 32 bytes = 256 bits per keypoint.

#### Algorithm box: ORB = Oriented FAST + Rotated BRIEF

1. **Detection: FAST.** Look at the 16 pixels on a circle of radius 3 around pixel `p`. `p` is a corner if at least 9 **contiguous** circle pixels are all brighter than `I(p) + t` or all darker than `I(p) − t`. OpenCV's default is `t = 20`. This test is extremely fast.
2. **Ranking: Harris score.** FAST also fires on edges, so each candidate gets a Harris corner score and only the best `nfeatures` are kept.
3. **Scale: image pyramid.** Detection runs on 8 levels, each 1.2× smaller than the previous one. A corner that only shows at coarse scale is found too.
4. **Orientation: intensity centroid.** Over a circular patch, compute the moments `m10 = Σ x·I(x,y)` and `m01 = Σ y·I(x,y)` (coordinates relative to the keypoint). The orientation is `θ = atan2(m01, m10)`, pointing from the keypoint to the "centre of brightness".
5. **Descriptor: rotated BRIEF.** On a smoothed 31×31 patch rotated by θ, perform 256 comparisons between fixed pairs of points: bit = 1 if `I(a) < I(b)`. The 256 bits form the descriptor. Because the patch is rotated by θ first, the same corner gives the same bits even if the image is rotated.

Why ORB: it is fast, free and its binary descriptors compare with one XOR plus a bit count. SIFT is more accurate but slower, and for small shakes or pan steps ORB is enough.

#### Algorithm box: brute-force Hamming matching with cross-check

- The **Hamming distance** between two descriptors is the number of differing bits: `popcount(a XOR b)`, between 0 and 256.
- **Brute force**: compare each descriptor of image A with every descriptor of image B and take the closest. That is 1000 × 1000 = 1 million comparisons, fast with bit operations.
- **Cross-check** (`crossCheck=True`): keep the pair (a, b) only if b is a's best match in B **and** a is b's best match in A. Ambiguous matches (repeated patterns, keypoints that match many others) are usually not mutual, so this removes many wrong matches cheaply.

#### Per-frame loop (`phase1.py:76-98`)

```python
for frame in frames:
    kp, des = orb.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None)
    M = None
    if des is not None and des_ref is not None:        # no keypoints at all → des is None
        matches = matcher.match(des, des_ref)           # query = this frame, train = reference
        if len(matches) >= MIN_MATCHES:
            src = np.float32([kp[m.queryIdx].pt for m in matches])       # points in this frame
            dst = np.float32([kp_ref[m.trainIdx].pt for m in matches])   # same points in the reference
            M, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3)
```

- Each match `m` has `queryIdx` (index into this frame's keypoints), `trainIdx` (index into the reference's) and `distance` (Hamming).
- `src → dst` means the estimated `M` maps **frame coordinates to reference coordinates**.
- `cv2.estimateAffinePartial2D` fits a **similarity** (rotation + uniform scale + translation, 4 degrees of freedom) using RANSAC. It returns `M` (2×3) and `inliers` (N×1 array of 0/1).

#### Algorithm box: similarity transform

```
x' = s·cos(a)·x − s·sin(a)·y + tx
y' = s·sin(a)·x + s·cos(a)·y + ty
```

Write `p = s·cos a` and `q = s·sin a`. The equations become **linear** in the unknowns `(p, q, tx, ty)`:

```
x' = p·x − q·y + tx
y' = q·x + p·y + ty
```

Each match gives 2 equations, so 2 matches determine the 4 unknowns exactly, and more matches are solved by least squares. The returned matrix is `[[p, −q, tx], [q, p, ty]]`. I checked this numerically: angle = `atan2(M[1,0], M[0,0])` and scale = `hypot(M[0,0], M[1,0])`.

**Why a similarity and not a full affine or homography (inferred)?** Hand shake is small rotations of the phone. For small rotations, the image motion is very close to a shift plus a small in-plane rotation, with a tiny scale change if the phone moves back and forth. Fewer parameters means a more stable estimate. The model also cannot produce absurd shears or perspective, and it is less able to "explain" a moving person's motion by distorting the whole image.

#### Algorithm box: RANSAC (Random Sample Consensus)

Feature matches contain **outliers**: wrong matches, and correct matches on moving people. Least squares on all of them would be pulled away by the outliers. RANSAC works like this:

1. Randomly pick a **minimal sample**: 2 matches for a similarity, 4 for a homography.
2. Compute the model from that sample alone.
3. Count the **inliers**: matches whose reprojection error `‖M·src − dst‖` is below the threshold (3 px here).
4. Repeat, and keep the model with the most inliers.
5. Re-estimate the model from **all** its inliers. OpenCV refines it with a few Levenberg–Marquardt iterations.

**How many repetitions?** If a fraction ε of the matches are inliers and a sample needs s matches, one sample is all-inlier with probability εˢ. To get at least one all-inlier sample with probability p, you need:

```
N = log(1 − p) / log(1 − εˢ)
```

With p = 0.99, s = 2 and ε = 0.5 (half of the matches bad), N = log(0.01)/log(0.75) ≈ **16**. With ε = 0.3, N ≈ 49. OpenCV adapts N while it runs: up to 2000 iterations, confidence 0.99.

**Why moving people end up as outliers:** most keypoints lie on the static scene, so the motion with the largest consensus is the camera's. People move differently, so their matches do not fit and are discarded. The failure case is when a person dominates the keypoints, which is why `MAX_SHIFT` exists.

#### Sanity checks (`phase1.py:87-90`)

```python
if M is not None:
    shift = np.abs(corners @ M[:, :2].T + M[:, 2] - corners).max()
    if inliers.sum() < MIN_MATCHES or shift > MAX_SHIFT * w:
        M = None
```

- `corners @ M[:, :2].T + M[:, 2]` applies M to the 4 corners: `(4×2) @ (2×2)ᵀ + (2,)` broadcast. Subtracting `corners` gives each corner's displacement, and `.abs().max()` is the largest x or y displacement over all corners.
- Reject if fewer than 20 matches agree, or if a corner moves more than 96 px.

#### Applying the warp (`phase1.py:91-98`)

```python
if M is None:
    aligned.append(frame)            # unaligned, fully valid
    valid.append(ones)
else:
    aligned.append(cv2.warpAffine(frame, M, (w, h)))                     # frame drawn in reference coordinates
    v = cv2.warpAffine(ones, M, (w, h), flags=cv2.INTER_NEAREST)        # 1 where the warped frame has data
    valid.append(cv2.erode(v, np.ones((3, 3), np.uint8)))               # drop the 1-pixel interpolation rim
    n_ok += 1
```

- The warp uses the default bilinear interpolation. Outside the source, pixels are black.
- **Valid mask**: warp an all-ones image with the same `M` and `INTER_NEAREST`. It is 1 where the warped frame has data and 0 in the black border.
- **Why erode by 3×3**: at the edge of the warped area, the bilinear interpolation of the colour image averaged real pixels with the black outside, which gives a darkened rim. Eroding the mask by one pixel declares those pixels invalid.
- Erosion does not shrink the mask at the **image edge** itself: OpenCV's erosion treats outside pixels as "maximum" by default. Only real borders of the warped area are eroded.

`return aligned, valid, n_ok`: the frames, their masks, and how many frames were really warped.

### 4.3 (continued) `median_background` with masks (`phase1.py:122-128`)

```python
background = np.empty_like(frames[0])
for left in range(0, background.shape[1], 64):       # columns 0, 64, 128, ...
    cols = slice(left, left + 64)
    background[:, cols] = median_valid_pixels(
        [frame[:, cols] for frame in frames], [mask[:, cols] for mask in valid], fallback[:, cols])
return background
```

- **Why 64-column chunks**: `median_valid_pixels` builds a `uint16` stack and sorts it. For the full image that is 100 × 540 × 960 × 3 × 2 bytes = **311 MB**, plus temporaries. For 64 columns it is **20.7 MB**. The result is identical, because every pixel is computed independently.
- `fallback` is the **unaligned median**. It is used where no aligned frame has data (count = 0), typically at the image borders when the warps pushed every frame away from them.

### 4.6 `mismatch(frames, background, valid=None)` (`phase1.py:131-141`)

```python
scores = []
for i, frame in enumerate(frames):
    differs = cv2.absdiff(frame, background).max(axis=2) > DIFF_THRESHOLD   # (h, w) boolean
    if valid is not None:
        differs = differs[valid[i] > 0]          # keep only pixels with data (1D array)
    if differs.size:
        scores.append(differs.mean())            # fraction of differing pixels in this frame
return np.mean(scores) if scores else 1.0        # average over frames (1.0 = worst if nothing to measure)
```

**Intuition.** With a correct and sharp background, a frame differs from it only where people are, a small fraction. If the camera shook and the frames were not aligned, two things go wrong. Every edge in the scene is misaligned in many frames, so differences appear along all edges. And the median itself is blurry. Both raise the score. So **lower is better**, and the score compares "with alignment" against "without".

### 4.7 `process_video(video_path, out_dir)` (`phase1.py:226-259`): orchestration and the alignment decision

```python
out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)   # create the folder if needed
name = Path(video_path).stem                                           # "group_5_phase1_static_indoor"
frames = read_frames(video_path)
background = median_background(frames)          # plain median: the "camera still" hypothesis
valid = None

aligned, aligned_valid, n_ok = align_frames(frames)
aligned_background = median_background(aligned, aligned_valid, background)   # "camera shook" hypothesis
before = mismatch(frames, background, aligned_valid)
after = mismatch(aligned, aligned_background, aligned_valid)
if after < (1 - MIN_GAIN) * before:             # alignment must reduce the mismatch by ≥ 10%
    frames, valid, background = aligned, aligned_valid, aligned_background
cv2.imwrite(str(out_dir / f"{name}_background.png"), background)
```

- **Two hypotheses, keep the better one.** The code computes both backgrounds and measures which one explains the frames better. This is more robust than guessing from the transforms alone.
- **The fairness detail**: `before` is computed with `aligned_valid` masks too, even though it uses the unaligned frames. Both scores are therefore averaged over the **same pixels**, which the README calls "comparable areas". Otherwise the aligned score would ignore the border pixels and look better for free.
- PNG is lossless, so the background is saved exactly.

```python
chosen = select_ghosts(frames, background, valid)
cv2.imwrite(str(out_dir / f"{name}_ghosts.png"), ghost_image(chosen, background))
```

### 4.8 `match_brightness(frame, background, valid=None)` (`phase1.py:144-154`)

**Problem.** Phones change exposure and white balance automatically. If a frame is 8% brighter than the median background, every pixel differs a bit. In bright areas 8% of 200 = 16 levels, which, added to noise, can reach the threshold and create false foreground everywhere.

**Model.** Exposure and white balance act **multiplicatively** on each channel: `F_c ≈ g_c · B_c`. This stays true after the camera's gamma encoding, because a power law keeps products: `(g·L)^γ = g^γ · L^γ`. So a per-channel gain is the right correction even on ordinary 8-bit values (ignoring tone-curve subtleties).

```python
current, reference = frame[::4, ::4], background[::4, ::4]     # every 4th row and column: 1/16 of the pixels
usable = ((current > 12) & (current < 245) & (reference > 12) & (reference < 245)).all(axis=2)
if valid is not None:
    usable &= valid[::4, ::4] > 0
if usable.sum() < 32:
    return frame                                              # not enough data: leave the frame alone
ratios = reference[usable].astype(np.float32) / current[usable]   # (n, 3) per-pixel, per-channel ratios
gain = np.clip(np.median(ratios, axis=0), 0.8, 1.25)              # one robust gain per channel
return np.clip(frame * gain, 0, 255).astype(np.uint8)
```

- **Subsampling `[::4, ::4]`**: exposure is global, so you need many pixels, not all of them. 135 × 240 ≈ 32,000 samples is plenty, and it is 16× faster.
- **Midtones only (12 < value < 245, all channels, in both images)**:
  - Near 255, pixels are **clipped**: a sky at 255 stays 255 when exposure rises, so its ratio is meaningless.
  - Near 0, noise dominates: 3/5 versus 4/5 is a 33% ratio difference caused by one level of noise. Very dark values also fall in the linear "toe" of the sRGB curve, where the multiplicative model is less exact.
- `current > 12` also guarantees **no division by zero**.
- **Median of ratios**: people in the frame give arbitrary ratios. The median ignores them as long as they cover less than half of the usable pixels (the same robustness argument as in §4.3).
- **Clip to [0.8, 1.25]**: a safety limit. A static phone rarely changes exposure by more than ±25%. If the estimate is extreme, something is wrong (a huge object, a light switched on), and a big correction would do more harm than good. In log scale the bounds are symmetric: ln 1.25 = −ln 0.8 ≈ 0.223.
- `frame * gain`: `(h, w, 3) uint8 × (3,) float32` broadcasts per channel and gives `float32`. Values are clipped to 0–255, then converted back to `uint8`.

### 4.9 `foreground_mask(frame, background, tolerance=0, threshold=None)` (`phase1.py:157-171`)

Output: a mask with 255 where the frame differs from the background, cleaned by morphology.

```python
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
```

#### The plain difference (Phase 1 uses `tolerance = 0`)

```
diff(x) = max over c ∈ {B, G, R} of |F_c(x) − B_c(x)|
```

This is the **L∞ (Chebyshev) distance** between the two colours. Using the **max** over channels rather than the average means a change in a single channel counts fully. A red shirt over a grey wall of similar brightness changes R a lot and G and B little. The average would dilute that, while the max catches it.

#### The tolerant difference (`tolerance > 0`, used by Phase 3 with 8)

With `r = tolerance` and a `(2r+1)×(2r+1)` window:

- `cv2.erode` on a colour image is a **local minimum filter** per channel: `darkest_c(x) = min over the window of B_c`.
- `cv2.dilate` is a **local maximum filter**: `brightest_c(x) = max over the window of B_c`.
- `cv2.subtract` saturates at 0, so

```
d_c(x) = max( darkest_c(x) − F_c(x),  F_c(x) − brightest_c(x),  0 )
diff(x) = max over c of d_c(x)
```

`diff` is **how far the frame's colour lies outside the range of background colours found within r pixels**.

**Intuition.** If the frame is misaligned by up to r pixels, the frame's value at x equals the background's value at some point within r of x. That value lies between the local min and max, so `d = 0`: no false detection along misaligned edges. The price: a real foreground pixel whose colour happens to fall within the local range is missed. This is more likely near high-contrast edges, where the range is wide.

#### `cutoff` and `threshold`

`threshold=None` means `DIFF_THRESHOLD` (30). The parameter lets a caller use another value. **Watch out:** `phase3.py:34` passes `valid` here by mistake (see `03_phase3.md` §5).

`np.uint8(diff > cutoff) * 255` converts True/False into 255/0, OpenCV's binary-image convention.

#### Algorithm box: morphology

For binary images with a k×k square "structuring element":

- **Erosion**: a pixel stays 1 only if **all** pixels in its k×k window are 1. Shapes shrink by (k−1)/2 pixels and things thinner than k disappear.
- **Dilation**: a pixel becomes 1 if **any** pixel in its window is 1. Shapes grow by (k−1)/2 and holes smaller than k get filled.
- **Opening = erosion then dilation.** Anything that cannot contain a k×k square disappears, and the rest returns to almost its original shape. It **removes small things**.
- **Closing = dilation then erosion.** Gaps and holes narrower than k get filled, and the outline returns to almost its original shape. It **fills small holes and joins close fragments**.

Why these sizes and this order:

1. **Opening 5×5 first**: removes isolated noise pixels and thin lines 1–4 px wide, such as slightly misaligned edges or compression ringing. It must come **first**: closing first would merge noise specks into bigger blobs that opening could no longer remove.
2. **Closing 15×15 second**: a person is rarely detected as one solid shape. Parts whose colour resembles the background (a grey shirt on a grey wall) leave holes, and an arm may be separated from the body by a thin gap. Closing fills holes and gaps up to about 14 px, so one person becomes one blob. 15 is about 3% of the 540-px height, small enough not to merge two people standing apart.

### 4.10 `select_regions(mask, occupied, observable_area, min_blob=MIN_BLOB)` (`phase1.py:174-187`)

Decides which blobs of a mask become ghosts. It is used by Phase 1 and Phase 3.

```python
count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
keep = np.zeros(mask.shape, bool)
for k in range(1, count):                          # label 0 is the background: skip it
    area = stats[k, cv2.CC_STAT_AREA]
    if not min_blob * observable_area <= area <= MAX_BLOB * observable_area:
        continue                                   # too small (noise) or too big (lighting / misalignment)
    x, y, w, h = stats[k, :4]                      # bounding box: left, top, width, height
    region = np.s_[y:y + h, x:x + w]               # a reusable slice object for that box
    blob = labels[region] == k                     # exactly this component's pixels inside its box
    if (blob & occupied[region]).sum() <= MAX_OVERLAP * area:
        keep[region] |= blob                       # accept the blob
return keep
```

#### Algorithm box: connected components

`cv2.connectedComponentsWithStats` gives every group of touching "on" pixels its own integer **label** (1, 2, 3, …; 0 is the background). By default it uses **8-connectivity**: pixels touching by an edge or a corner belong together. It returns:

- `count`: number of labels, background included.
- `labels`: an image of the same size where each pixel holds its component's label.
- `stats`: one row per label, `[LEFT, TOP, WIDTH, HEIGHT, AREA]`.
- `centroids` (unused here, hence `_`).

Details of the loop:

- **Size filter**: between 181 px and 50% of the image (with Phase 1 numbers).
- **`np.s_[y:y+h, x:x+w]`** builds the slice object `(slice(y, y+h), slice(x, x+w))` once, to index several arrays.
- **Why work inside the bounding box**: comparing full 960×540 arrays for each of possibly hundreds of blobs would be slow. The box contains the whole blob, so nothing is lost.
- `labels[region] == k`: the box may also contain bits of **other** components, and `== k` keeps only this one.
- **Overlap test**: the number of this blob's pixels already covered by earlier ghosts must be ≤ 20% of its area.
- Note: `w` and `h` here are local names (box width and height). They shadow nothing outside the function.

### 4.11 `select_ghosts(frames, background, valid=None, step=GHOST_STEP, tolerance=0)` (`phase1.py:190-210`)

```python
h, w = background.shape[:2]
occupied = np.zeros((h, w), bool)    # pixels already covered by an accepted ghost
chosen = []
for t in range(0, len(frames), step):                 # frames 0, 2, 4, ... in time order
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
```

- **Time order + `occupied`** means "first come, first served". The earliest copy of a person at a given place wins, and later copies overlapping it by more than 20% are rejected. The trail is a sequence of separated snapshots.
- **The brightness-matched frame is stored**, so the pasted ghosts have the background's exposure and do not look like differently lit stickers.
- **The margin trick** (only when frames were aligned): `ghost_image` blurs each mask with a 21×21 Gaussian, so the blurred mask reaches up to 10 px outside the original mask. If a mask touched the black (invalid) border of a warped frame, the blur would blend black pixels into the result as dark halos. Eroding the valid mask by 21×21 removes everything within 10 px of invalid pixels, exactly the blur radius. So every pixel that gets a non-zero alpha has real data.
- `observable_area = h * w`: blob sizes are fractions of the whole image.

### 4.12 `ghost_image(chosen, background)` (`phase1.py:213-223`)

```python
result = background.astype(np.float32)
opacities = np.linspace(NEWEST_OPACITY, OLDEST_OPACITY, len(chosen))[::-1]
for (frame, keep), opacity in zip(chosen, opacities):
    mask = cv2.GaussianBlur(keep.astype(np.float32), (FEATHER, FEATHER), 0)  # feathering
    alpha = opacity * mask[..., None]
    result = (1 - alpha) * result + alpha * frame.astype(np.float32)
return result.astype(np.uint8)
```

#### The opacity schedule

`np.linspace(1.0, 0.3, n)[::-1]` goes from 0.3 (oldest) to 1.0 (newest). Why build it backwards and reverse it? Because of the single-ghost case:

| n | `linspace(1.0, 0.3, n)[::-1]` | `linspace(0.3, 1.0, n)` (the naive way) |
| --- | --- | --- |
| 1 | `[1.0]` | `[0.3]` (a lone ghost would be faint) |
| 2 | `[0.3, 1.0]` | `[0.3, 1.0]` |
| 5 | `[0.3, 0.475, 0.65, 0.825, 1.0]` | same |

#### Algorithm box: Gaussian feathering

The Gaussian kernel `G(x, y) = exp(−(x² + y²)/(2σ²)) / (2πσ²)`. With size 21 and σ passed as 0, OpenCV uses σ = 0.3·((21−1)/2 − 1) + 0.8 = 3.5 px. Blurring the 0/1 mask gives a smooth alpha:

- Deep inside a large blob, α ≈ 1. Far outside, α ≈ 0.
- On a straight border, α = 0.5 exactly at the border, going from about 0.02 to 0.98 over ±2σ ≈ ±7 px.
- **Thin parts become semi-transparent**: a 5-px-wide arm peaks at about erf(5 / (2·√2·3.5)) ≈ 0.52. This is inherent to feathering.

Blending the pixels just **outside** the mask is harmless, because there the frame shows (approximately) the background anyway.

#### Algorithm box: alpha compositing ("over")

```
result = (1 − α) · result + α · frame
```

where α = 1 means "show the frame", α = 0 means "keep what is below", and values in between mix linearly. Ghosts are applied **oldest to newest**, so where two ghosts overlap (they can, by up to 20%), the newer one is on top. Computation is in `float32` to avoid `uint8` rounding at each step. The final `.astype(np.uint8)` truncates, a bias of less than one level.

### 4.13 `main()` (`phase1.py:262-271`)

```python
parser = argparse.ArgumentParser(description="Phase 1: clean background + ghost image")
parser.add_argument("video", help="path to the input video")                   # required positional
parser.add_argument("--out", default="outputs", help="output folder (default: outputs)")
args = parser.parse_args()
process_video(args.video, args.out)

if __name__ == "__main__":   # run main() only when executed as a script, not when imported
    main()
```

The `if __name__ == "__main__"` guard matters: Phases 2 and 3 and `run_all.py` do `import phase1` to reuse its functions, and the guard stops the import from starting a run.

---

## 5. A full run, with numbers

1-minute 1080p, 30 fps video, camera on a tripod:

1. `read_frames`: total = 1800, step = 18, so 100 frames of 960×540, one every 0.6 s.
2. `median_background`: the stack is 100×540×960×3, and the median gives the background.
3. `align_frames`: near-identity transforms for most frames.
4. `mismatch`: for example 3.1% without alignment and 3.0% with. 3.0 is not below 0.9 × 3.1 = 2.79, so the original frames are kept.
5. `select_ghosts`: frames 0, 2, …, 98 (50 candidates). Suppose 22 contain accepted blobs.
6. `ghost_image`: opacities go from 0.3 to 1.0 in 22 steps. Both PNGs are written.

With hand shake instead: for example 9.8% without and 4.1% with. 4.1 < 8.82, so the aligned frames, masks and background are used.

---

## 6. Limitations (good to know for questions)

- **Anything present more than half of the time stays in the background**: a person sitting for the whole video, a parked car. By the definition used (the background is what is seen most of the time), they *are* background.
- **Crowds**: if some area is occupied more than half of the time (a busy doorway), the median there shows people or a mix.
- **Shadows and reflections** of people are real changes in the image, so they are detected as foreground and pasted into ghosts.
- **Non-uniform lighting changes** (a cloud shadow sweeping across) are not handled by a global gain.
- **The alignment is all-or-nothing** for the whole video, and the similarity model cannot represent perspective changes or rolling-shutter wobble.
- **Static ghost copies**: if a person stops, consecutive copies overlap, and `MAX_OVERLAP` rejects them. The trail then shows a single copy at that spot.

---

## 7. Check yourself (with answers)

1. **Why the median and not the mean?** The median ignores how far outliers are and resists up to 50% of them (breakdown point 50%). The mean is pulled by every person passing.
2. **When does the median fail?** When a pixel shows foreground in more than half of the samples.
3. **Why RANSAC in `align_frames`?** Matches include wrong matches and matches on moving people. RANSAC finds the motion supported by the most matches (the camera's) and ignores the rest.
4. **Why is alignment used only if it improves the mismatch by 10%?** Warping costs sharpness, creates invalid borders and can be wrong. It must clearly help, more than the noise in the score.
5. **Why compute `before` with the aligned valid masks?** So both scores are measured on the same pixels (a fair comparison).
6. **Why erode the warped valid mask by 3×3?** To exclude the rim where bilinear interpolation mixed in black.
7. **Why a median of ratios, and only midtones, in `match_brightness`?** The median ignores pixels covered by people. Clipped pixels do not scale with exposure and dark pixels have huge relative noise.
8. **What do opening then closing do, and why in that order?** Opening removes small specks and thin lines. Closing fills holes and joins fragments. Opening goes first so noise is not merged into blobs.
9. **Why do ghosts not pile up?** Time order plus the `occupied` mask: a blob covering more than 20% of already-pasted pixels is rejected.
10. **Why erode the valid mask by `FEATHER` in `select_ghosts`?** The 21×21 blur extends masks by 10 px, and the erosion keeps that extension inside real data, avoiding dark halos.
11. **Why is the opacity list built backwards?** So a single ghost gets opacity 1.0 instead of 0.3.
12. **Why the max over channels in the difference?** A change in a single colour channel (a coloured object of similar brightness) is then detected fully.
