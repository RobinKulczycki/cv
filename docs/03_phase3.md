# 03 · Phase 3: clean panorama and ghost panorama of a dynamic scene

Code: `phase3.py` (161 lines), plus the phase-3-only parts of `panorama.py` (`strip_sources` with `costs`, `stitch` with `support`). Keep both open.

Prerequisites:

- `01_phase1.md`: median (§4.3–4.4), `match_brightness` (§4.8), `foreground_mask` including the tolerant version (§4.9), `select_regions` (§4.10), `ghost_image` (§4.12).
- `02_phase2.md`: the whole alignment front-end (§5.2–5.10), `median_panorama` (§5.11), `strip_sources`, `join_column` and `stitch` (§5.12–5.13), cropping (§5.14).

**Read §5 (the bug) before presenting Phase 3 results.**

---

## 1. The goal

Input: a panning video, like Phase 2, but people move through the scene.

Outputs:

1. `<name>_panorama.png`: a panorama with the moving people removed.
2. `<name>_ghosts.png`: that clean panorama with copies of the moving people pasted every 1.25 s, oldest faint and newest solid.

---

## 2. Intuition and pipeline

### 2.1 Why it is harder than Phases 1 and 2

- In Phase 1, every pixel is seen by **all** 100 frames over the whole minute. In a pan, a panorama position is visible only while the camera points there: a few seconds per sweep. Fewer observations make the median less robust.
- Phase 2's stitching takes each part of the panorama from **one** source frame. If a person is in that frame's strip, they end up in the panorama.

### 2.2 The strategy, in five steps

1. **Global reference** = the median panorama (Phase 2's `median_panorama`). With several sweeps, each place is seen at several different times, so the median is mostly free of people. But it is blurry because of parallax, so it is used as a **model**, not directly as the output.
2. **Per-frame foreground**: compare each frame with the reference, cut to that frame's view. This gives a mask of "what moves" in each frame, plus a **cost**: how "dirty" the frame is.
3. **Choose clean sources**: Phase 2's evenly spaced source frames, but each one may be swapped for a nearby frame with a lower cost, from **any** sweep.
4. **Verify every source pixel** before using it:
   - **Tile voting**: does this content recur at (about) the same place in other frames taken at other moments? Static background recurs, a passing person does not.
   - **Novel-colour veto**: does this colour exist anywhere nearby in the reference? A colour foreign to the scene is a foreign object.

   Verified pixels come from the sharp source strip. Unverified pixels fall back to the median reference.
5. **Ghosts**: paste the foreground masks of every 5th frame onto the clean panorama, with Phase 1's region selection and blending.

### 2.3 Pipeline (`process_video`, `phase3.py:127-149`)

```
phase2.align_video          ──► cylindrical frames, valid mask, M[i], W×H, widest sweep
panorama.median_panorama    ──► reference (median of all frames)
find_foreground             ──► masks[i] (frame coords) + costs[i]
panorama.strip_sources(..., costs) ──► source frames (clean ones preferred)
background_support          ──► for each source: 0..1 weight map "content recurs in other frames"
panorama.stitch(..., support)──► clean panorama
                                 weights × support × (not novel colour); reference fills the rest
panorama.coverage           ──► covered area (for the crop)
ghost_panorama              ──► ghosts on top of the clean panorama (every 5th frame)
crop_box(covered)           ──► same crop for both outputs → save 2 PNGs
```

---

## 3. Parameters

### 3.1 Named parameters (`phase3.py:19-24`)

| Name | Value | Meaning | Reason |
| --- | --- | --- | --- |
| `TOLERANCE` | 8 | radius (px) of the "local range" test when comparing a frame with the reference | documented (what), inferred (8) |
| `TILE` | 8 | tile size at quarter resolution, i.e. 32 px at full resolution | documented |
| `GHOST_EVERY` | 1.2 s | one ghost candidate every 1.2 s (rounded to 5 samples = 1.25 s) | documented |

**`TOLERANCE = 8`.** The reference is a median across sweeps, so it is slightly blurred and slightly misaligned by parallax, and the global poses are a least-squares compromise. A few pixels of misalignment between a frame and the reference is normal. Without tolerance, every edge in the scene would be flagged as "moving". With the 17×17 local-range test (`01_phase1.md` §4.9), misalignments up to 8 px (≈ 0.8% of the width) are absorbed.

**`TILE = 8`.** The documented meaning is "8 px at quarter resolution = 32 px at full resolution". It is a compromise. Large tiles are more distinctive, but they mix a person and the background in the same tile, which blurs the decision. Small tiles locate the decision precisely, but tiny patches match by chance. 32 px is about 1/17 of the frame height: smaller than a person, larger than noise.

**`GHOST_EVERY = 1.2`.** It matches Phase 1's ghost spacing (2 samples × 0.6 s = 1.2 s), so both phases look consistent. `round(1.2 / 0.25) = round(4.8) = 5` samples. The comment notes that for short clips, where sampling is faster than `STEP`, it stays 5 **samples**, so the spacing in seconds is shorter.

### 3.2 Hard-coded constants

| Where | Value | Meaning / why |
| --- | --- | --- |
| `phase3.py:38` | `100 ×` moving fraction | puts "fraction of moving pixels" on the same scale as "mean difference in levels": 1% moving ≈ 1 level (inferred) |
| `panorama.py:64` | `0.15 ×` distance | moving a source 100 px away from its ideal position must buy at least 15 cost units of cleanliness (inferred) |
| `phase3.py:78` | `< 0.3·w` | comparison frames must have their centre within 288 px, so they overlap the source by ≥ 70% |
| `phase3.py:79, 95` | 2 × `pyrDown` | tile voting at quarter resolution: 16× fewer pixels, less noise, tolerant to small shifts |
| `phase3.py:86` | ≥ 3 samples apart | comparison frames ≥ 0.75 s apart from the source and from each other, so people have moved |
| `phase3.py:98` | 10 | at most 9 comparison frames per source (time budget) |
| `phase3.py:49-50` | ± 4 px | context around each 8×8 tile, so the matched patch is up to 16×16 (more distinctive) |
| `phase3.py:55-56` | ± `TILE` | search ± 8 quarter-res px = ± 32 full-res px for the matching patch |
| `phase3.py:60` | `16**2` | match accepted if RMS difference < 16 levels |
| `phase3.py:100` | `votes ≥ 2` and `3·votes ≥ seen` | content found in at least 2 other moments, and in at least 1/3 of the frames that saw the place |
| `panorama.py:91` | `0.035·w` | novel-colour search radius: 34 px (69×69 window) |
| `panorama.py:93` | ± 30 | novel-colour tolerance per channel |
| `panorama.py:96` | 5×5 | opening/dilation of the novel mask |

Phase 3 also uses `phase1.DIFF_THRESHOLD` (meant to be, see §5), `FEATHER`, `MIN_BLOB`, `MAX_BLOB`, `MAX_OVERLAP`, `OLDEST_OPACITY` and `NEWEST_OPACITY`, plus all of Phase 2's alignment parameters, `phase2.N_FEATURES`, `phase2.STEP` and `phase2.CROP`.

---

## 4. Line-by-line walkthrough

### 4.1 Header and imports (`phase3.py:1-17`)

- `from functools import lru_cache`: **imported but never used** (issue #3). It was probably meant to cache `features(i)` inside `background_support` (§4.5).
- `import panorama, phase1, phase2`: Phase 3 is mostly glue around the other modules.

### 4.2 Alignment and the reference (`phase3.py:133-135`)

```python
cyl, valid, M, W, H, widest = phase2.align_video(video_path)   # exactly Phase 2 (02_phase2.md §5.2-5.10)
reference = panorama.median_panorama(cyl, valid, M, W, H)        # 02_phase2.md §5.11
```

**Why the median panorama is (mostly) free of people.** A panorama position stays in view for about (valid width) / (pan speed) samples. For example, 858 px / 40 px per sample ≈ 21 samples ≈ 5 s per sweep. With 3 sweeps, that is about 60 observations at 3 different times. A walking person covers a given position for a much smaller share of those, so the median rejects them (`01_phase1.md` §4.3). The rule is the same as in Phase 1: the background is recovered if it is visible in **more than half** of the observations of that position.

### 4.3 `find_foreground(images, valid, poses, reference)` (`phase3.py:27-39`)

```python
size = valid.shape[::-1]                     # (w, h), the frame size
observed = valid > 0                         # boolean valid mask
masks, costs = [], []
for image, pose in zip(images, poses):
    background = cv2.warpAffine(reference, pose, size, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    matched = phase1.match_brightness(image, background, valid)
    mask = phase1.foreground_mask(matched, background, TOLERANCE, valid)     # ← BUG, see §5
    masks.append(mask)
    difference = cv2.absdiff(matched, background).max(axis=2)
    moving_fraction = np.mean(mask[observed] > 0)
    costs.append(difference[observed].mean() + 100 * moving_fraction)
return masks, np.array(costs)
```

**`WARP_INVERSE_MAP`.** `pose` maps frame → panorama. With this flag, `warpAffine` uses `pose` directly as the destination→source mapping: for every frame pixel `p`, it reads the reference at `pose·p`. The result is **the frame's view of the clean reference**, "what this frame would look like without people", at the frame's own size. (See `00_overview.md` §4.7.)

**Why compare in frame coordinates.** The frame is used as recorded, with no extra resampling, and the masks stay aligned with the frame pixels. They are warped to the panorama later, with nearest-neighbour interpolation, only when needed (§4.8).

**The steps:**

1. `match_brightness` corrects small exposure differences against the reference, using valid pixels only (`01_phase1.md` §4.8).
2. `foreground_mask` with `TOLERANCE = 8`: the tolerant comparison (`01_phase1.md` §4.9). **Intended**: threshold 30, then remove invalid pixels. **Actual**: see §5.
3. **Cost** = mean colour difference over valid pixels + 100 × fraction of moving pixels. It is a "dirtiness score": a frame without people that matches the reference well has a low cost. The ×100 puts the two terms on similar scales. A frame where 10% of the pixels move gets +10, comparable to a 10-level average colour difference.

### 4.4 `strip_sources(..., costs)` (`panorama.py:54-66`): preferring clean frames

The Phase 2 version picks, for each target position, the widest-sweep frame nearest to it (`02_phase2.md` §5.12). Phase 3 adds lines 62–64:

```python
nearest = sweep[np.abs(positions - x).argmin()]           # the nominal frame (widest sweep)
if costs is not None:
    distance = np.abs(centers - centers[nearest])         # horizontal distance of EVERY frame's centre
    nearest = np.argmin(costs + 0.15 * distance)          # trade cleanliness against position
sources.add(nearest)
```

- `centers` holds **all** frames, so the replacement may come from **any sweep**, not only the widest.
- **The trade-off**: a frame whose centre is `d` px away from the nominal one pays `0.15·d`. Moving 100 px costs 15 units, worth it if the other frame's dirtiness is at least 15 lower, for example when the nominal frame has a person covering 15% of it and the alternative has none.
- **Why**: the source strips make up most of the clean panorama. Starting from frames with few people reduces what the verification (§4.5–4.6) must fix.
- If two target positions pick the same frame, the `set` keeps one copy and the gap is wider. `join_column`'s search band scales with the gap, so it adapts.

### 4.5 `background_support(images, valid, poses, sources)` (`phase3.py:65-103`) and `recurring_tiles` (`phase3.py:42-62`)

For each source frame, this builds a weight map between 0 and 1 that says how much each region can be trusted to show **background**, based on whether its content recurs in other frames taken at other times.

#### Setup (`phase3.py:66-73`)

```python
h, w = valid.shape
centers = np.array([pose @ [w / 2, h / 2, 1] for pose in poses])   # (n, 2): panorama (x, y) of each frame centre
orb = cv2.ORB_create(nfeatures=phase2.N_FEATURES)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
feature_mask = (valid > 0).astype(np.uint8) * 255                    # same role as in estimate_motion

def features(i):                                                     # recomputed on every call (no cache)
    return panorama.features(images[i], orb, feature_mask)
```

`pose @ [w/2, h/2, 1]` applies the 2×3 matrix to the centre in homogeneous coordinates, giving its panorama position (x, y).

#### Choosing comparison frames (`phase3.py:76-88`)

```python
for i in sources:
    distance = np.linalg.norm(centers - centers[i], axis=1)          # 2D distance between frame centres
    nearby = np.flatnonzero(distance < 0.3 * w)                       # strong overlap (≥ 70%)
    source = cv2.pyrDown(cv2.pyrDown(images[i]))                      # quarter resolution: 135×240
    sh, sw = source.shape[:2]
    grid = ((sh + TILE - 1) // TILE, (sw + TILE - 1) // TILE)         # 17 × 30 tiles
    votes = np.zeros(grid, np.uint8)
    seen = np.zeros_like(votes)
    times = [i]
    for j in nearby[np.argsort(distance[nearby])]:                    # closest (most overlapping) first
        if min(abs(j - t) for t in times) < 3:
            continue                                                  # too close in time to an already used frame
        times.append(j)
        ...
        if len(times) == 10:
            break                                                     # source + 9 comparison frames max
```

- **Overlap**: centres within 0.3·w = 288 px, so the comparison frame sees most of the source.
- **Time diversity**: each new frame must be **≥ 3 samples (0.75 s)** away from the source **and** from every comparison frame already chosen. In 0.75 s a walker moves about 1 m, so a person in the source is somewhere else in the comparison frame. The source itself is in `nearby` (distance 0) but is skipped automatically, since `|i − i| = 0 < 3`.
- **Order by distance**: the most overlapping frames are used first. They may come from other sweeps, which is ideal because those were filmed at very different times.

#### Algorithm box: image pyramids (`cv2.pyrDown`)

`pyrDown` blurs with a 5×5 Gaussian (kernel [1 4 6 4 1]/16 in each direction) and then drops every other row and column, halving the size. Twice gives 540×960 → 270×480 → 135×240: **1/16 of the pixels**. The blur before subsampling prevents aliasing, reduces noise, and makes the comparison tolerant to sub-pixel and small misalignments. And matching is 16× cheaper.

#### Registering the comparison frame onto the source (`phase3.py:89-95`)

```python
warp = phase2.view_homography(features(j), features(i), matcher, (w, h))   # maps frame j → frame i
if warp is None:
    warp = np.linalg.solve(np.vstack((poses[i], [0, 0, 1])),
                           np.vstack((poses[j], [0, 0, 1])))               # P_i⁻¹ · P_j (global poses)
other = cv2.warpPerspective(images[j], warp, (w, h))                       # frame j drawn in frame i's pixels
visible = cv2.warpPerspective(valid, warp, (w, h), flags=cv2.INTER_NEAREST) > 0
agree, observed = recurring_tiles(source, cv2.pyrDown(cv2.pyrDown(other)), visible[::4, ::4])
votes += agree
seen += observed
```

- **A local homography first.** The global poses are similarity transforms fitted to **all** frames at once by least squares, a compromise. A homography fitted to the matches of just these two frames (with `view_homography`'s strict checks, `02_phase2.md` §5.3) is more precise locally. Precision matters because the tile test only tolerates limited shifts.
- **Fallback**: compose the global poses. `P_j` takes frame-j pixels to the panorama and `P_i⁻¹` takes the panorama to frame i, so `P_i⁻¹·P_j` maps j → i. `np.linalg.solve(A, B)` computes `A⁻¹·B`.
- `visible`: which pixels of frame i are covered by real data of frame j. `[::4, ::4]` brings it to quarter resolution: 135×240, the same shape `pyrDown` produces.
- `features(j)` and `features(i)` are **recomputed** for every comparison (issue #3: wasted time, not wrong).

#### `recurring_tiles(source, other, visible)`: template matching per tile

```python
h, w = visible.shape                             # quarter resolution: 135, 240
tile = TILE
votes = np.zeros(((h + tile - 1) // tile, (w + tile - 1) // tile), np.uint8)
seen = np.zeros_like(votes)
for row, y in enumerate(range(0, h, tile)):
    for col, x in enumerate(range(0, w, tile)):
        top, left = max(0, y - 4), max(0, x - 4)                         # tile + 4 px of context,
        bottom, right = min(h, y + tile + 4), min(w, x + tile + 4)       # clipped to the image
        if not visible[min(y + tile // 2, h - 1), min(x + tile // 2, w - 1)]:
            continue                                                     # frame j does not see this tile's centre
        seen[row, col] = 1
        patch = source[top:bottom, left:right]                           # up to 16×16×3
        sy, sx = max(0, top - tile), max(0, left - tile)
        search = other[sy:bottom + tile, sx:right + tile]                # patch area ± 8 px, up to 32×32×3
        scores = cv2.matchTemplate(search, patch, cv2.TM_SQDIFF)
        error, _, (dx, dy), _ = cv2.minMaxLoc(scores)
        footprint = visible[sy + dy:sy + dy + patch.shape[0], sx + dx:sx + dx + patch.shape[1]]
        if footprint.all() and error < patch.size * 16**2:
            votes[row, col] = 1
return votes, seen
```

**Algorithm box: template matching with the sum of squared differences.** `cv2.matchTemplate(search, patch, TM_SQDIFF)` slides `patch` over every position `(dx, dy)` where it fits inside `search` and computes:

```
R(dx, dy) = Σ over x', y', c of ( patch(x', y', c) − search(dy + y', dx + x', c) )²
```

For an interior tile, the search window is 32×32 and the patch 16×16, so `R` is 17×17: offsets 0…16, i.e. displacements of **−8 … +8** quarter-res pixels (**±32 px** at full resolution) relative to the patch's own position. `cv2.minMaxLoc` returns `(minVal, maxVal, minLoc, maxLoc)`. The best (smallest) error and its location are kept. **Caution**: OpenCV points are `(x, y)`, hence `(dx, dy)`.

**Acceptance tests:**

- `footprint.all()`: the matched area must lie **entirely** in valid data of frame j. Otherwise a dark patch could "match" the black area outside the warped frame.
- `error < patch.size · 16²`: `patch.size` counts every value (rows × columns × 3 channels), so this says the **mean squared difference per value < 256**, i.e. an **RMS difference below 16 levels**. Same content after warping, interpolation and pyramid blur differs by only a few levels. A person versus background differs by tens of levels.
- **Why allow ±32 px of displacement**: the question is "does this content exist in frame j **near here**?", not "exactly here". This absorbs leftover misalignment and parallax.
- **Why ±4 px of context**: the decision is per 8×8 tile, but matching a 16×16 patch is far more distinctive. A small patch could match by coincidence.

#### The decision and the weight map (`phase3.py:100-102`)

```python
repeated = (votes >= 2) & (3 * votes >= seen)
full_size = (grid[1] * TILE * 4, grid[0] * TILE * 4)                   # (960, 544)
weights[i] = cv2.resize(repeated.astype(np.float32), full_size)[:h, :w]
```

- **`votes ≥ 2`**: the content was found at **at least two other moments**, so a single coincidental match is not enough.
- **`3·votes ≥ seen`**: found in at least **one third** of the frames that could see that place. Why not a majority? Other people may stand in front of that background in some comparison frames, which makes the background "not found" there even though the source is clean. Demanding a majority would reject too much real background.
- **Upsampling**: each tile becomes a 32×32 block. `cv2.resize` with its default bilinear interpolation gives **soft** weights between tile centres instead of blocky ones. The grid is 17 × 32 = 544 rows tall, so `[:h, :w]` trims it back to 540×960.

**Intuition, and its limits:**

- Static background recurs at about the same place, so it gets weight ≈ 1 and the sharp source pixel is used.
- A passing person is somewhere else at other moments, so the weight is ≈ 0 and the median reference is used there.
- **Uniform areas** (white wall, clear sky) match everywhere, so they are treated as background. That is correct for the wall, but a uniformly coloured person on a similar wall can slip through.
- **A person who stands still** recurs and is treated as background. Every temporal method has this limit.
- A tile **never seen** by any comparison frame has `votes = 0` and weight 0, so it falls back to the reference.

### 4.6 `stitch(..., support)` (`panorama.py:81-114`): the Phase 3 additions

Phase 2's stitching is explained in `02_phase2.md` §5.13. With `support`, two more factors multiply each source's weight.

#### Setup (`panorama.py:90-96`)

```python
if support is not None:
    radius = max(1, round(0.035 * w))                              # 34 px at w = 960
    window = np.ones((2 * radius + 1,) * 2, np.uint8)              # 69×69 (the tuple trick: (69,)*2 = (69, 69))
    tolerance = (30, 30, 30)
    lower = cv2.subtract(cv2.erode(reference, window), tolerance)  # local minimum of the reference − 30 (saturating)
    upper = cv2.add(cv2.dilate(reference, window), tolerance)      # local maximum + 30 (saturating)
    kernel = np.ones((5, 5), np.uint8)
```

#### Per source (`panorama.py:105-109`)

```python
if support is not None:
    weight *= cv2.warpAffine(support[i], poses[i], size)           # tile votes, moved into the panorama
    novel = cv2.bitwise_not(cv2.inRange(view, lower, upper))       # 255 where SOME channel is out of range
    novel = cv2.morphologyEx(novel, cv2.MORPH_OPEN, kernel)        # drop isolated novel pixels (noise)
    weight *= cv2.dilate(novel, kernel) == 0                       # veto novel pixels plus a 2-px margin
```

**Algorithm box: the "novel colour" veto.** `cv2.inRange(view, lower, upper)` gives 255 where **every** channel of the view lies within `[lower_c, upper_c]`, inclusive. Inverted, a pixel is **novel** if its colour lies more than 30 levels outside the range of reference colours found within ±34 px. A colour that appears **nowhere** near that spot in the clean reference must belong to something foreign: a red jacket in a grey-and-green scene.

- **Big radius (34 px) and big tolerance (±30)**: generous towards misalignment, parallax and slight colour shifts, so only **clearly** foreign colours are vetoed.
- **Why add it to the tile voting**: the voting can miss an object, for example when few comparison frames exist or the object happens to match some background within ±32 px. The colour veto is an independent test that does not depend on other frames.
- Opening 5×5 removes isolated noise pixels. Dilation 5×5 grows the veto by 2 px to cover the object's soft edge.

**Final composition** (unchanged from Phase 2):

```
clean = Σₖ wₖ · viewₖ  +  (1 − Σₖ wₖ) · reference          (then divided by max(1, Σ wₖ))
```

The source weights `wₖ` are now the cross-fade ramps × footprint × tile support × (not novel). Wherever a source pixel is unverified, its share goes to the median reference. The result is sharp where the sources are trusted and median-clean elsewhere.

### 4.7 Coverage and the ghost schedule (`phase3.py:141-143`)

```python
covered = panorama.coverage(valid, M, (W, H))                                  # union of all footprints
ghost_frames = range(0, len(cyl), max(1, round(GHOST_EVERY / phase2.STEP)))    # 0, 5, 10, ...
```

### 4.8 `ghost_panorama(images, valid, M, clean, masks, ghost_frames)` (`phase3.py:106-124`)

The Phase 1 ghost logic (`01_phase1.md` §4.10–4.12), done in panorama coordinates.

```python
H, W = clean.shape[:2]
margin = cv2.erode(valid, np.ones((phase1.FEATHER, phase1.FEATHER), np.uint8))  # room for feathering
occupied = np.zeros((H, W), bool)
visible_area = np.count_nonzero(margin)
chosen = []
for t in ghost_frames:
    foreground = cv2.bitwise_and(masks[t], masks[t], mask=margin)   # keep the mask only inside the safe area
    if not foreground.any(): continue
    warped_mask = cv2.warpAffine(foreground, M[t], (W, H), flags=cv2.INTER_NEAREST)
    keep = phase1.select_regions(warped_mask, occupied, visible_area)
    if not keep.any(): continue
    warped = cv2.warpAffine(images[t], M[t], (W, H))
    chosen.append((warped, keep))
    occupied |= keep
return phase1.ghost_image(chosen, clean), len(chosen)
```

- **`margin`**: the same trick as Phase 1 (`01_phase1.md` §4.11). The cylinder's valid mask, eroded by 21×21, keeps every mask pixel at least 10 px (the blur radius) from invalid data. All frames share the same valid mask, so the margin is computed once.
- `cv2.bitwise_and(m, m, mask=margin)` copies `m` where `margin ≠ 0` and writes 0 elsewhere: a masked copy.
- **The mask is warped with `INTER_NEAREST`**, so it stays 0/255. The image is warped bilinearly.
- **`select_regions` in panorama coordinates**, with `observable_area = visible_area`, the area of **one frame's** safe region (≈ 0.8 × frame). `MIN_BLOB` and `MAX_BLOB` therefore mean the same thing as in Phase 1, a fraction of what one frame sees. They would not if they were relative to the whole panorama, which grows with the pan length.
- **`occupied` lives in panorama coordinates**, so a copy from sweep 2 that overlaps a copy from sweep 1 at the same place is rejected too.
- `phase1.ghost_image` composites onto the **clean** panorama, opacity 0.3 to 1.0, feathered.
- Small difference from Phase 1: Phase 1 pastes the **brightness-matched** frame, while here `images[t]` is pasted as is (already exposure-compensated by `align_video` when there are several sweeps). A ghost can therefore be very slightly brighter or darker than its surroundings.

### 4.9 Crop, save, `main` (`phase3.py:146-161`)

```python
box = panorama.crop_box(covered) if phase2.CROP else (slice(None), slice(None))
cv2.imwrite(str(out_dir / f"{name}_panorama.png"), clean[box])
cv2.imwrite(str(out_dir / f"{name}_ghosts.png"), ghosts[box])
```

- Phase 3 crops on the coverage of **all** frames, unlike Phase 2's "widest sweep, then expand" strategy. Phase 3's sources can come from any sweep, so there is no preferred sweep's area to protect.
- **The same box for both images**, so the clean and ghost panoramas are pixel-aligned and can be compared or overlaid.
- `(slice(None), slice(None))` is the slice equivalent of `[:, :]`: keep everything.
- `main` is the same `argparse` pattern as Phase 1 (`01_phase1.md` §4.13).

---

## 5. The bug in `find_foreground` (`phase3.py:34`)

### 5.1 What happens

```python
def foreground_mask(frame, background, tolerance=0, threshold=None):     # phase1.py:157
    ...
    cutoff = DIFF_THRESHOLD if threshold is None else threshold           # phase1.py:167
    mask = np.uint8(diff > cutoff) * 255                                   # phase1.py:168
```

```python
mask = phase1.foreground_mask(matched, background, TOLERANCE, valid)    # phase3.py:34
```

The 4th positional argument is `threshold`. Phase 3 passes `valid` there, the cylinder mask with values **0 or 1**. NumPy happily compares `diff > valid` element by element, without any error:

- inside the valid area: `diff > 1` (the intended threshold is 30)
- outside the valid area: `diff > 0`

So any pixel whose colour is **2 or more levels** outside the local 17×17 reference range counts as "moving".

### 5.2 Evidence that this is unintended

- The code just **before** the last refactor did:
  ```python
  mask = phase1.foreground_mask(phase1.match_brightness(img, ref, valid), ref, TOLERANCE)
  mask[valid == 0] = 0
  ```
  so `valid` was used to **clear invalid pixels**, and the threshold was the default 30.
- The `threshold` parameter was added in an earlier commit for a "weak" second comparison (`GHOST_WEAK_THRESHOLD = 18`), which the refactor removed. Passing a 0/1 mask as a threshold makes no sense as a deliberate choice.

### 5.3 Measured effect

I ran `foreground_mask` on synthetic images, a background plus sensor-like noise (σ = 2), with the call as written and as intended:

| Background | Intended (threshold 30) | As called in `phase3.py` |
| --- | --- | --- |
| Textured | 0% flagged | 0% flagged |
| **Flat (wall, sky, road)** | **0% flagged** | **27.4% flagged** |

On textured areas the local 17×17 range is wide, so the tolerance hides the bug. On **flat** areas the range is only a few levels, so noise and tiny exposure leftovers cross a threshold of 1 everywhere. The 5×5 opening removes isolated specks but not dense patches.

### 5.4 Consequences

1. **Ghost masks too large**: regions of background get pasted as "ghosts". Where the frame matches the clean panorama, this is nearly invisible. Where it differs (parallax, leaves moving, exposure), it shows as patches. Worse, those regions are added to `occupied`, which **blocks real ghosts** later in the same place. A real person merged with a large false region can exceed `MAX_BLOB` (50%) and be dropped entirely.
2. **Costs inflated and noisier**: `moving_fraction` counts the false positives, so the choice of source frames (§4.4) is less reliable.
3. Invalid pixels are no longer cleared from the masks. This is **harmless** in practice: the costs only use `observed` pixels, and the ghosts only use mask pixels inside `margin`.

**What the committed output shows**: in `outputs/group_5_phase3_pan_dynamic_outdoor_ghosts.png`, large patches in the tree foliage differ from the clean panorama. Counting the people, 15.8% of the pixels differ by more than 25 levels. Leaves really move in the wind, so part of this is genuine motion. Only re-running with the fix will tell how much comes from the bug.

### 5.5 Suggested fix (not applied)

```python
mask = phase1.foreground_mask(matched, background, TOLERANCE)   # default threshold = DIFF_THRESHOLD
mask[~observed] = 0                                              # what the old code did with `valid`
```

Before adopting it, re-run all Phase 3 videos and compare the outputs. With the real threshold the masks will be **much smaller**, so the ghosts and source choices will change. Faint parts of people may need `TOLERANCE` or `DIFF_THRESHOLD` revisited. I did not apply the fix, because it changes your results and you should decide when.

---

## 6. A full run, with numbers

For a one-minute pan with 3 sweeps and people walking (illustrative values):

1. `align_video`: 240 frames, poses, canvas of about 2400×600, widest sweep identified.
2. `median_panorama`: the reference.
3. `find_foreground`: 240 masks plus 240 costs, for example between 4 (clean) and 30 (a person close to the camera).
4. `strip_sources`: about 7 target positions, some of them swapped for cleaner frames from other sweeps.
5. `background_support`: for each of the 7 sources, up to 9 comparison frames × 510 tiles of template matching. This is the slowest step.
6. `stitch`: the clean panorama.
7. `ghost_panorama`: candidates at frames 0, 5, …, 235 (48 frames). Suppose blobs from 20 of them are accepted.
8. Crop and save both images with the same box. The committed `group_5_phase3_pan_dynamic_outdoor_*` outputs are 1819 × 514.

---

## 7. Limitations

- **Crowded places**: where people cover a position in more than half of its observations, the median reference keeps them, and then the fallback is not clean either.
- **People "following" the pan**: someone walking at the camera's angular speed stays in the frame, smearing across many panorama positions for a long time.
- **Uniform-coloured objects on similar backgrounds** pass the tile voting. Static people become background.
- **Parallax** creates false differences. `TOLERANCE` absorbs up to 8 px, and larger shifts (very close objects) are flagged.
- **Shadows** are detected as foreground.
- **Ghost masks are affected by the bug** (§5).
- **Speed**: `background_support` recomputes ORB features for the same frames many times (issue #3).

---

## 8. Check yourself (with answers)

1. **Why not use Phase 2's stitch directly?** It copies each region from one frame. A person in that frame's strip would appear in the panorama.
2. **Why not output the median panorama?** It is clean but blurry, because of parallax between sweeps. It is used as a model and fallback.
3. **What does `WARP_INVERSE_MAP` do in `find_foreground`?** It treats `pose` (frame → panorama) as the output→input mapping, cutting the frame's view out of the reference.
4. **Why `TOLERANCE = 8`?** The frame and the reference are misaligned by a few pixels. The local-range test ignores differences explained by a shift of up to 8 px.
5. **What is the cost of a frame and how is it used?** Mean difference to the reference plus 100 × fraction of moving pixels. `strip_sources` swaps a nominal source for a cleaner one if `cost + 0.15 × distance` is lower.
6. **Explain the tile voting.** For each 32-px tile of a source, look for the same content within ±32 px in up to 9 overlapping frames taken ≥ 0.75 s apart. Background recurs, a moving person does not. A tile is trusted if found in ≥ 2 frames and in ≥ 1/3 of those that saw it.
7. **Why compare at quarter resolution?** 16× faster, less noise, and tolerant to small misalignment.
8. **Why `footprint.all()`?** So a patch cannot match the black area outside the warped comparison frame.
9. **What does `error < patch.size · 16²` mean?** The RMS difference per channel value is below 16 levels.
10. **What is the novel-colour veto?** A source pixel whose colour lies more than 30 levels outside every reference colour within ±34 px is foreign, so its weight is set to 0.
11. **What happens where source weights are reduced?** The median reference fills the missing share.
12. **Why is `MIN_BLOB` relative to one frame's visible area in the ghost panorama?** So it means the same as in Phase 1, independent of the panorama's length.
13. **What is wrong in `phase3.py:34`, and what does it cause?** `valid` lands in the `threshold` parameter, so the threshold is 1 instead of 30. The masks become far too large, especially on flat areas, which affects ghosts and costs.
