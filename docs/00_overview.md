# 00 · Overview: start here

This guide explains the whole project: the math, the intuition, every parameter and why it has its value, every algorithm, and every line of code. Keep the code open on your second screen. References look like `phase1.py:45` (file and line number) so you can jump straight to them.

Reading order:

| File | Covers | Code it explains |
| --- | --- | --- |
| `00_overview.md` (this file) | Big picture, conventions, glossary, issues found | — |
| `01_phase1.md` | Fixed camera: clean background + ghost image | `phase1.py` (also the toolbox reused by phases 2 and 3) |
| `02_phase2.md` | Panning camera, static scene: panorama | `phase2.py` + most of `panorama.py` |
| `03_phase3.md` | Panning camera, moving people: clean panorama + ghost panorama | `phase3.py` + the phase-3 parts of `panorama.py` |
| `04_run_all.md` | Batch runner | `run_all.py` |

Read them in order. Phase 1 introduces most of the basic tools: median, ORB, RANSAC, morphology, connected components and alpha blending. The later files refer back to Phase 1 rather than repeat those explanations.

---

## 1. What the project does

You film a scene with a phone. People walk through it. You want:

1. **A clean image of the scene without the people** ("tourist removal").
2. **A "ghost" image**: the clean scene with semi-transparent copies of the moving people pasted at several moments. This shows their trajectory, like a stroboscopic photograph (chronophotography).

There are three difficulty levels:

| Phase | Camera | Scene | Outputs |
| --- | --- | --- | --- |
| 1 | Fixed (on a tripod or hand-held, with a little shake) | People move | `_background.png`, `_ghosts.png` |
| 2 | Pans horizontally (rotates left/right, possibly several times) | Static | `_panorama.png` |
| 3 | Pans horizontally | People move | `_panorama.png` (clean), `_ghosts.png` |

Everything is **classical computer vision** with OpenCV and NumPy. There is no deep learning and no training data. Every decision comes from geometry and statistics.

---

## 2. The two ideas behind the whole project

If you remember only two things, remember these.

### Idea A: "The background is what you see most of the time"

Look at **one pixel** over time in a fixed-camera video. Most of the time it shows the wall behind. Sometimes a person walks in front of it for a fraction of a second. If you list the values this pixel takes over 100 frames and take the **median**, you get the wall's value, provided the wall is visible in more than half of the frames. People are "outliers" in time, and the median ignores outliers. This is Phase 1, and it is reused in Phase 3.

### Idea B: "Align first, then apply Idea A"

Idea A needs each pixel position to show **the same point of the scene** in every frame. When the camera moves (shake in Phase 1, panning in Phases 2–3), that is no longer true. So you first estimate the camera motion and **warp** every frame into one common coordinate system: the middle frame in Phase 1, a panorama canvas in Phases 2–3. After that, a given position again corresponds to one scene point, and you can take medians, compare frames, and so on.

The rest is details. They are important, but they are details: robustness to errors, exposure changes, seams and memory limits.

---

## 3. Files and who calls whom

```
run_all.py ──► phase1.process_video   (Phase 1)
           ──► phase2.process_video   (Phase 2)
           ──► phase3.process_video   (Phase 3)

phase1.py      self-contained. Also a LIBRARY for the others:
               median_valid_pixels, match_brightness, foreground_mask,
               select_regions, ghost_image, FEATHER, DIFF_THRESHOLD

panorama.py    shared panorama tools (features, matching, median panorama,
               choice of source frames, seams, stitching, cropping)
               uses phase1.median_valid_pixels

phase2.py      read_frames, focal estimation, cylinder projection, motion
               estimation, exposure, sweeps, cropping. align_video() is
               the shared "alignment front-end" for Phases 2 and 3.
               uses panorama.*, phase1.median_valid_pixels

phase3.py      foreground detection on a panorama, background verification,
               ghost panorama
               uses phase2.align_video, phase2.view_homography, phase2 params,
                    phase1.match_brightness / foreground_mask /
                    select_regions / ghost_image, panorama.*
```

Data flow at the highest level:

```
Phase 1:  video ─► 100 frames ─► [optional shake alignment] ─► median ─► background.png
                                                             └► per-frame foreground masks ─► ghosts.png

Phase 2:  video ─► ~240 frames ─► cylinder ─► camera poses ─► exposure fix
                 ─► median panorama (reference) ─► strips + seams ─► crop ─► panorama.png

Phase 3:  (Phase 2 alignment) ─► median panorama ─► per-frame foreground masks + "dirtiness" cost
                 ─► choose clean source frames ─► verify each source pixel against other frames
                 ─► stitch (fallback: median) ─► panorama.png
                 └► masks ─► ghost panorama ─► ghosts.png
```

---

## 4. Conventions you need in your head while reading the code

### 4.1 Images are NumPy arrays

- A color image is an array of shape `(h, w, 3)`: **rows first**, then columns, then channels.
- Its type (`dtype`) is `uint8`: integers from 0 to 255.
- **OpenCV uses BGR order**, not RGB. `img[y, x]` is `[blue, green, red]`. The code never needs RGB, because OpenCV both reads and writes BGR.
- Indexing is `img[y, x]` (row, column). A **point** is written `(x, y)`.
- The origin `(0, 0)` is the **top-left** corner. `x` grows to the right and `y` grows **downwards**.

### 4.2 OpenCV sizes are (width, height)

NumPy shapes are `(h, w)`, but OpenCV functions that take a size want `(w, h)`, for example `cv2.resize(img, (W, H))` and `cv2.warpAffine(img, M, (W, H))`. That is why the code is full of these patterns:

- `valid.shape[::-1]`: `(h, w)` becomes `(w, h)`
- `reference.shape[1::-1]`: `(H, W, 3)` becomes `(W, H)` (take elements 1 then 0)
- `size[::-1]`: `(W, H)` becomes `(H, W)` to allocate a NumPy array

### 4.3 uint8 arithmetic traps

- NumPy **wraps around**: `np.uint8(250) + np.uint8(10) == 4` and `np.uint8(10) - np.uint8(20) == 246`.
- OpenCV **saturates**: `cv2.add` gives 255 and `cv2.subtract` gives 0.

So when the code subtracts images, it uses `cv2.absdiff` (|a − b|, safe) or `cv2.subtract` (saturating), or it first converts to `float32` or `uint16`. Watch for this every time you see image arithmetic.

### 4.4 Masks: three conventions

| Kind | Values | Where |
| --- | --- | --- |
| Boolean | `False` / `True` | NumPy logic: `occupied`, `keep`, `covered` |
| OpenCV binary | `0` / `255` | outputs of `foreground_mask`, `cv2.inRange`, `cv2.compare` |
| "valid" | `0` / `1` | built from `np.ones(..., np.uint8)` and warped |

OpenCV functions treat "nonzero" as "on", so 1 and 255 behave the same in most places.

### 4.5 The "valid" mask

When you warp (move, rotate, project) an image, some output pixels have no source pixel: they fall outside the original frame. OpenCV fills them with black (0). If you forgot about this, black would look like real data: the median would be pulled toward black and black would look like a "difference". So every warped image travels with a **valid mask** that says which pixels contain real data. You build it by warping an all-ones image with the same transform: wherever a 1 lands, there is data.

### 4.6 Transformations

- **2×3 affine matrix** `M = [[a, b, tx], [c, d, ty]]` maps a point `(x, y)` to `(a·x + b·y + tx, c·x + d·y + ty)`.
- **Homogeneous coordinates**: write the point as `(x, y, 1)`. Then the affine map is a matrix product `M @ [x, y, 1]`.
- To **compose** or **invert** affine maps, extend them to 3×3 by adding the row `[0, 0, 1]`. That is what `np.vstack((pose, [0, 0, 1]))` does in `phase3.py:91`. Then `A @ B` means "apply B, then A".
- **Similarity transform** (4 degrees of freedom): rotation by angle `a`, uniform scale `s` and translation `(tx, ty)`. Its matrix is `[[s·cos a, −s·sin a, tx], [s·sin a, s·cos a, ty]]`.
- **Homography** (8 degrees of freedom): a 3×3 matrix `H`, where `(x', y') = (H₀·p / H₂·p, H₁·p / H₂·p)` with `p = (x, y, 1)` and `Hₖ` the k-th row. It maps one plane to another, and it describes exactly how the image changes when a camera **rotates** about its optical center.

### 4.7 How `cv2.warpAffine` works

`cv2.warpAffine(src, M, (W, H))` creates a `W×H` output. For **each output pixel** `(x', y')`, it computes the source position `M⁻¹·(x', y')` and reads `src` there. This is called **inverse mapping** or "pull". Each output pixel gets exactly one value and no holes appear. If you pushed source pixels forward instead, some output pixels would receive nothing.

The source position is not an integer, so the value is **interpolated**:

- `INTER_LINEAR` (default, **bilinear**): with fractional offsets `fx, fy` inside a pixel cell of 4 neighbours `p00, p10, p01, p11`:
  ```
  value = (1−fx)(1−fy)·p00 + fx(1−fy)·p10 + (1−fx)fy·p01 + fx·fy·p11
  ```
- `INTER_NEAREST`: take the closest pixel. The code uses it for **masks**, so they stay exactly 0/1 and never become 0.37.

Outside the source, the default is `BORDER_CONSTANT` with value 0 (black). With the flag `WARP_INVERSE_MAP`, the given `M` is used directly as the output-to-source mapping, without inversion. `phase3.py:32` uses this to "cut out" a frame's view from the panorama.

`cv2.warpPerspective` is the same with a 3×3 homography. `cv2.remap` is the same with an arbitrary per-pixel lookup table (`map_x`, `map_y`). It is used for the cylinder projection.

---

## 5. Where each algorithm is explained

| Algorithm / concept | Explained in |
| --- | --- |
| Temporal median, why it removes people, breakdown point | `01_phase1.md` §4.3 |
| Median of only the valid observations (sorting trick) | `01_phase1.md` §4.4 |
| ORB features (FAST + rBRIEF) | `01_phase1.md` §4.5 |
| Brute-force Hamming matching with cross-check | `01_phase1.md` §4.5 |
| RANSAC (with the iteration-count formula) | `01_phase1.md` §4.5 |
| Similarity transform estimation | `01_phase1.md` §4.5 |
| Exposure gain by median of ratios | `01_phase1.md` §4.8 |
| Foreground detection by thresholding; "local range" tolerance | `01_phase1.md` §4.9 |
| Morphology: erosion, dilation, opening, closing | `01_phase1.md` §4.9 |
| Connected components | `01_phase1.md` §4.10 |
| Gaussian feathering and alpha compositing | `01_phase1.md` §4.12 |
| Pinhole camera, focal length, field of view | `02_phase2.md` §3 |
| Rotation homography `H = K·R·K⁻¹`, focal estimation by condition number | `02_phase2.md` §5.3 |
| Cylindrical projection | `02_phase2.md` §5.4 |
| Pose chaining, loop closure, weighted linear least squares (pose graph) | `02_phase2.md` §5.5–5.6 |
| Sweep detection with hysteresis | `02_phase2.md` §5.7 |
| Exposure compensation against a median reference | `02_phase2.md` §5.9 |
| Median panorama in strips | `02_phase2.md` §5.11 |
| Seam selection and linear feathering | `02_phase2.md` §5.12–5.13 |
| Greedy crop | `02_phase2.md` §5.14 |
| Per-frame foreground on a panorama; "dirtiness" cost | `03_phase3.md` §4.3 |
| Cost-aware choice of source frames | `03_phase3.md` §4.4 |
| Image pyramids, template matching (SSD), voting | `03_phase3.md` §4.5 |
| "Novel color" veto | `03_phase3.md` §4.6 |
| Ghost panorama | `03_phase3.md` §4.8 |
| Thread pool, GIL, regex phase detection | `04_run_all.md` |

---

## 6. How the "why this value" explanations are labelled

For every parameter, the files say where the reason comes from:

- **Documented**: the reason is written in a code comment or the README.
- **Inferred**: no reason is written down. The git history shows that almost all values were set in the first commit and never tuned, except `MIN_BLOB`, which went from 0.001 to 0.00035. In these cases I give the engineering reasoning that makes the value sensible, with worked numbers. Use these as arguments you can defend, not as historical facts.

---

## 7. Issues I found while reading the code

You should know these before presenting or modifying the project. Details are in the phase files.

| # | Severity | Where | What |
| --- | --- | --- | --- |
| 1 | **High** | `phase3.py:34` | `phase1.foreground_mask(matched, background, TOLERANCE, valid)` passes `valid` in the 4th position, which is the `threshold` parameter. So the threshold becomes the 0/1 valid mask instead of `DIFF_THRESHOLD = 30`. A pixel counts as "moving" as soon as it differs by 2 levels or more (by more than 0 outside the valid area). On a flat wall with ordinary sensor noise, I measured **27%** of pixels flagged, against **0%** with the intended threshold. This affects the phase-3 ghost masks and the frame costs. The previous version of the code instead did `mask[valid == 0] = 0`. See `03_phase3.md` §5. |
| 2 | Medium | `README.md` | Parts of the README describe code that the last refactor removed: `phase3.DILATE` (no longer exists), "expands copies of masks", "masked pixels remain a fallback", "a second, weaker foreground comparison … within 14 pixels … 6 pixels". The focal-length estimation (`phase2.estimate_focal`) and the tile voting (`phase3.background_support`) are not described there at all. These docs follow the **current code**. |
| 3 | Low | `phase3.py:9` | `from functools import lru_cache` is imported but never used. Probably meant to cache `features(i)` in `background_support`, which recomputes ORB features for the same frame many times. Costs time only, not correctness. |
| 4 | Low | `phase2.py:183, 215` | `n_fail` and `n_loop` are computed but never used. An older version printed them. |
| 5 | Low | `phase1.py:39-40` | If the video's frame count metadata is missing (0), `step` becomes 1 and **every** frame is loaded into memory. |
| 6 | Low | `phase2.py:199`, `phase3.py:143` | Gaps "in seconds" are converted to frame counts with `STEP` (0.25 s). For short clips, `read_frames` samples faster than `STEP`, so the real time gaps are shorter. The comment on `GHOST_EVERY` acknowledges this. |
| 7 | Low | `run_all.py` | 12 parallel videos by default can use several GB of RAM. Progress messages from different videos interleave because the phase scripts use plain `print`. |
| 8 | Cosmetic | `phase2.py:174` | The comment "ORB needs 255 to retain pixels at coarser scales" did not hold in my test: masks of 1 and of 255 gave identical keypoints on OpenCV 4.14 and 5.1. Using 255 is still the standard, safe choice. |

---

## 8. Glossary

- **Frame**: one image of the video. **Sample**: a frame the code actually keeps (Phase 1 keeps about 100, Phases 2–3 about 4 per second).
- **Background / foreground**: the static scene / whatever moves (people, objects).
- **Mask**: a binary image that marks a set of pixels.
- **Temporal median**: at each pixel, the median of its values over time.
- **Feature / keypoint**: a distinctive image point (a corner) that can be found again in another image. **Descriptor**: a short code (256 bits for ORB) that describes the neighbourhood of a keypoint, used to compare keypoints.
- **Match**: a pair of keypoints in two images thought to be the same scene point. **Inlier / outlier**: a match that agrees / disagrees with the estimated motion.
- **RANSAC**: Random Sample Consensus, which estimates a model from data that contains many outliers.
- **Pose** (here): where a frame goes in the panorama (rotation angle + position), stored as a 2×3 matrix.
- **Pan / sweep**: rotating the camera horizontally / one continuous pan in one direction. A video can contain several sweeps (left-to-right, then back).
- **Drift**: accumulation of small errors when chaining frame-to-frame motions.
- **Loop closure**: an extra measurement between two frames far apart in time that see the same place. It corrects drift.
- **Parallax**: near and far objects shift by different amounts when the camera **translates**. It cannot be fixed by a single 2D transform.
- **Exposure / gain**: overall brightness setting of the camera / a multiplicative brightness correction.
- **Seam**: the line where the panorama switches from one source frame to the next.
- **Feathering**: softening a mask edge so blends have no hard border.
- **Alpha (α)**: opacity weight in a blend: `result = (1−α)·below + α·above`.
- **Morphology**: operations on shapes in binary images (erode = shrink, dilate = grow, open = remove small bits, close = fill small holes).
- **Connected component / blob**: a group of "on" pixels that touch each other.
