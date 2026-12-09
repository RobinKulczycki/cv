# 05 — Pipeline flow of Phases 2 and 3, step by step

This guide follows the code in the order it runs. For each step it says:

- **CALL**: which function runs, and how many times.
- **IN / OUT**: what goes in and what comes out (with array shapes).
- **PICTURE IT**: what physically happens to the images.

There are no pictures in this guide. The descriptions are meant to let you picture the images while you
read the code on your other screen.

**Running example.** All the numbers below use one example video:

- 1 minute long, 1920×1080, 30 fps.
- The camera pans **left → right**, then comes **back right → left** (2 sweeps).
- The pan covers about **3000 px** of scene.

Where a number depends on the video, it is marked "≈".

---

## 0. The whole flow on one page

```
VIDEO (1920x1080, 1800 frames)
 │
 │  phase2.align_video()        ← shared by Phase 2 AND Phase 3
 │   ├─ read_frames            → 240 frames of 960x540 (one every 0.25 s)
 │   ├─ estimate_focal         → one number f (≈768 px)
 │   ├─ to_cylinder            → 240 "unrolled" frames + 1 valid mask
 │   ├─ estimate_motion        → for each frame: angle + position (x, y)
 │   │    ├─ ORB on 240 frames
 │   │    ├─ find_motion x239  (frame i ↔ i+1)        → chain
 │   │    ├─ find_motion x≤720 (same place, other sweep) → loop closures
 │   │    └─ fit_poses          (least squares)
 │   ├─ split_sweeps           → [frames 0..119], [frames 120..239]; keep the widest
 │   ├─ frame_to_panorama      → 240 matrices 2x3 + canvas size W x H (≈3960x600)
 │   └─ compensate_exposure    → 240 frames with equalised brightness
 │
 ├─► PHASE 2 (phase2.process_video)
 │     median_panorama          → reference
 │     strip_sources            → ≈14 frame ids
 │     stitch                   → panorama
 │     coverage x2 + crop_box + expand_crop → crop
 │     write *_panorama.png
 │
 └─► PHASE 3 (phase3.process_video)
       median_panorama          → reference
       find_foreground          → 240 masks + 240 costs
       strip_sources(+costs)    → ≈14 "clean" frame ids
       background_support       → 1 weight map per source
       stitch(+support)         → clean panorama
       ghost_panorama           → ghost panorama
       coverage + crop_box      → crop
       write *_panorama.png, *_ghosts.png
```

**The one idea behind everything.** There is a big empty **canvas** (the panorama). Each frame is a
small photo that must be **pinned at the right place** on it. Phase 2 works out where to pin each
photo, then decides **which photo shows each column** of the canvas. Phase 3 does the same, but it also
asks "does this photo show a person here?" and, when it does, takes the pixel from somewhere else.

---

## PART A — `phase2.align_video` (shared by both phases)

### A1. `read_frames(path, min_samples=60)` — sample the video

**CALL:** once.

- `cap.grab()` runs over **all 1800 frames**. Grabbing a frame is cheap: it is not decoded.
- `cap.retrieve()` decodes only one frame **every STEP = 0.25 s**. That is 1 in 7.5 frames here.
- Each kept frame is shrunk from 1920×1080 to **960×540** with `INTER_AREA`, which averages pixels
  and so also removes some noise.
- For a short clip, `min_samples=60` lowers the interval, so that at least 60 frames are kept.
  Example: a 10 s clip gives one frame every 0.17 s instead of 0.25 s.

**OUT:** `frames`, a list of **240** images, each `540×960×3 uint8`.

**PICTURE IT:** a filmstrip of 240 photos. Each photo is shifted a little to the right compared with
the one before it, until frame ≈119. After that they shift back to the left.

---

### A2. `estimate_focal(frames)` — how "zoomed" is the camera?

**CALL:** once. Inside it:

1. It picks **25 frames** evenly spread over the video. These are frames 0, 10, 20, … 239.
2. It runs **ORB on those 25 frames**. ORB finds up to 2000 corners per frame and gives each one a
   binary fingerprint.
3. It calls `view_homography` **24 times**, once for each pair (frame k, frame k+1) of the 25. Inside
   each call:
   - `matched_points` pairs up fingerprints. Only pairs that choose each other (cross-check) are
     kept, and only if their Hamming distance is below 56.
   - `cv2.findHomography(..., RANSAC, 3 px)` finds the 3×3 matrix H that moves the corners of
     frame k onto the corners of frame k+1.
   - The result is **rejected** if any of these is true:
     - fewer than 20 inliers;
     - inliers are fewer than 30% of the matches;
     - the inliers cover less than 35% of the width or of the height (they are all bunched in one
       spot);
     - H moves an image corner by more than half the width.
4. It **re-centres H** (`center @ H @ inv(center)`), so that (0, 0) is the middle of the image.
   It **skips the pair** if the camera moved less than 0.07·w = 67 px: with such a small rotation,
   every focal fits equally well, so the pair would tell us nothing.
5. It **tries 61 candidate focals**, from 0.3·w to 1.5·w (288 → 1440 px, in steps of 19.2 px). For
   each candidate f:
   - it computes `R = K⁻¹·H·K`;
   - it scores `log(cond(R))`, where `cond` is the condition number.

   If the camera only rotates, the right f makes R a pure rotation. A rotation has condition
   number 1, so its score is 0. A wrong f gives a stretched matrix and a higher score.
6. The score of each candidate is the **median over all valid pairs**. The best candidate is
   accepted only if all of these hold:
   - at least 3 pairs were valid;
   - the minimum is not at either end of the 0.3–1.5 range;
   - the score is below 0.12;
   - the score is at least 20% better than the default 0.8·w.

   Otherwise the function returns the **default 768 px**.

**OUT:** one number, `focal` (≈768 px for a 960-px-wide frame, which is a 64° field of view).

**PICTURE IT:** the camera is a box and f is the distance from the sensor to the hole. Imagine
drawing the two photos on cards placed at distance f, then rotating one card. The cards only line up
perfectly when f is right.

---

### A3. `to_cylinder(frames, focal)` — unroll every photo onto a cylinder

**CALL:** once. It builds the lookup tables once, then calls `cv2.remap` **240 times**.

1. It builds two tables of size 540×960: `map_x` and `map_y`. For each **output** pixel (u, v), they
   say which pixel of the original photo to read:
   - `θ = (u − 480) / f` is the horizontal angle of that column;
   - `map_x = f·tan θ + 480` gives the column to read;
   - `map_y = (v − 270)/cos θ + 270` gives the row to read.
2. It remaps an image of all ones with the same tables, then erodes it with a 5×5 square. This gives
   `valid`, **one mask shared by all frames** (every frame is projected the same way).
   - With f = 768, the valid columns are about 53 → 906.
   - Near the left and right sides, the valid area is shorter, because the top and bottom edges
     curve inward.
3. It remaps all 240 frames with the same tables (bilinear interpolation).

**OUT:** `cyl`, 240 images `540×960×3`, and `valid`, `540×960` with values 0 or 1.

**PICTURE IT:** wrap each flat photo around a can of radius f, then flatten the can's label.

- The middle of the photo barely changes.
- The left and right edges are **squeezed horizontally**.
- The edges also look like a slight **barrel**: the top and bottom corners bend inward, so black
  wedges appear in the corners.

Why bother? On the can, **turning the camera = sliding the label sideways**. The hard 3D problem
(a rotation) becomes an easy 2D problem (a shift).

---

### A4. `estimate_motion(cyl, valid)` — where is each frame on the canvas?

**CALL:** once. It is the heaviest step of the alignment.

**A4.1 Features.** `feature_mask = (valid != 0) → 0/255`. ORB is then run **240 times**, once per
cylindrical frame. The mask stops ORB from finding fake corners on the black border.

**A4.2 Consecutive pairs.** `find_motion` is called **239 times**, for (0,1), (1,2), … (238,239).
Each call:

- **matches** the fingerprints of frame i and frame i+1 (cross-check, no distance limit), which
  gives a few hundred point pairs;
- **centres** the coordinates, by subtracting (480, 270);
- runs `cv2.estimateAffinePartial2D(RANSAC, 3 px)`. This fits a **rotation + shift (+ scale)**
  that moves the points of i onto the points of i+1 and throws away the wrong matches;
- **returns** `(a, t)`: a tiny roll angle a (in radians, ≈ 0.00x) and a shift t (in px). If the
  camera pans right at 25 px per frame, t ≈ (−25, ±1): the scene slides left inside the frame.
- If fewer than 20 matches agree (motion blur, a blank wall…), it returns `None`. The code then
  **reuses the previous motion** and gives it weight 0.05 instead of 1, which means "a guess".

While it loops, it **chains** the motions to get a first pin position for each frame:

```
angle[i+1] = angle[i] − a
pos[i+1]   = pos[i] − rot(angle[i+1]) @ t      ← if the scene slid left by 25, the frame is pinned 25 further right
```

**A4.3 Loop closures.** `find_motion` is called **up to 3 × 240 = 720 more times**. For each frame
i, it:

- looks only at frames **at least 8 frames later** (LOOP_GAP 2 s / STEP 0.25 s);
- among those, keeps the frames whose chained x is **within 480 px** (half a frame), which means
  they show the same place;
- tries the **3 closest**.

In our example, frame 30 (going right) is matched with frames ≈ 208–210, which pass over the same
spot on the way back. A result is accepted only if its shift is **within 96 px (0.1·w)** of what the
chain predicts. Otherwise it is probably a false match, for example between two identical windows.

**A4.4 `fit_poses(pairs, 240)`.** We now have ≈ 239 + ≈ 400 "pairs" (i, j, a, t, weight). Each pair
is a **measurement**: "frame j sits at this offset from frame i".

- It builds one matrix of size (#pairs + 1) × 240.
  - Each row has −√w in column i and +√w in column j.
  - The extra last row says "frame 0 is at 0".
- **First solve, for the angles:** `angle_j − angle_i ≈ −a`, using `lstsq`.
- **Second solve, for the positions**, with the same matrix: `pos_j − pos_i ≈ −rot(angle_j)·t`, done
  for x and y at the same time.
- **Levelling:** it subtracts the mean angle from all the angles and rotates all the positions by the
  same amount, so that the panorama is not tilted overall.

**OUT:** `angle` (240,) and `pos` (240, 2).

**PICTURE IT:** 240 photos linked by **springs**. Every pair is a spring with a preferred length.

- With only the consecutive springs (the chain), small errors build up. When the camera comes back,
  photo 210 lands perhaps 30 px away from photo 30, even though they show the same thing.
- The loop-closure springs pull them together.
- Least squares lets the whole spring network **relax** into the position with the least total
  tension.

---

### A5. `split_sweeps(pos, w)` and choosing `widest`

**CALL:** once. It is a single loop over the 240 x positions.

- It **waits** until the camera has clearly moved more than 96 px (TURN·w) from the start. That
  sets the direction.
- While x keeps going the same way, it remembers the **furthest point** (`extreme`).
- When x comes back by **more than 96 px** from that extreme, it records a **turn at the extreme**
  and flips the direction. A wobble of less than 96 px is ignored.

**OUT:** a list of index ranges, for example `[0..121]` and `[122..239]`. `widest` is the sweep whose
x positions span the largest distance.

**PICTURE IT:** plot x against time. You see a ramp up, then a ramp down. The cut is at the top of
the "∧".

Why do we need it? Phase 2 builds the panorama **from one sweep only**. Within one sweep, the photos
were taken in order, a fraction of a second apart, so neighbours look alike (same light, and in
Phase 3 the people barely moved).

---

### A6. `frame_to_panorama(angle, pos, 960, 540)` — the pinning matrices

**CALL:** once.

- For each frame, it builds a **2×3 matrix** `[R | p − R·c]`. This sends a pixel of the frame to its
  place on the canvas: rotate by the frame's angle around the frame's centre, then move the centre to
  `pos`.
- It sends the 4 corners of all 240 frames through their matrices. The **bounding box** of all of
  them gives the canvas size, for example W ≈ 3960, H ≈ 600 (the vertical wobble makes H a bit
  more than 540).
- It shifts all the matrices so that the canvas starts at (0, 0).

**OUT:** `M`, 240 matrices of size 2×3, plus `W` and `H`.

**PICTURE IT:** a wide sheet of paper, with 240 slightly tilted rectangles drawn on it. They overlap
heavily: every point of the scene is covered by about 65 rectangles (≈ 34 per sweep).

---

### A7. `compensate_exposure(cyl, valid, M, (W, H))` — equalise brightness

**CALL:** only if there is **more than one sweep**. Everything here happens at **1/8 size**, so
it is fast.

1. It loops **240 times**. Each time it:
   - shrinks the frame to 120×68;
   - pins it on a 1/8-size canvas (≈ 495×75), using `warpAffine` with the translation divided by 8;
   - warps the valid mask the same way.
2. It calls `median_valid_pixels` once on the 240 small canvases. This gives a **reference**: the
   typical colour of each spot of the scene.
3. It loops **240 times** more. Each time, it:
   - keeps the pixels where both the frame and the reference are **mid-tones**, between 16 and
     240 (a pixel at 255 cannot tell you anything about brightness);
   - computes `ratio = reference / frame` on those pixels;
   - takes the **median ratio** for each channel (B, G, R) as the gain, clipped to the range
     0.67–1.5;
   - multiplies the full-size frame by that gain.

**OUT:** `cyl`, the same 240 frames, with corrected brightness.

**PICTURE IT:** the phone darkened the image when a bright window came into view. This step brightens
those frames back, so that later, when we cut from one photo to the next, there is no visible step
in brightness.

> `align_video` returns `cyl, valid, M, W, H, widest`. From here on, Phase 2 and Phase 3 differ.

---

## PART B — Phase 2 `process_video`: static scene

### B1. `median_panorama(cyl, valid, M, W, H)` — the "average" panorama

**CALL:** once. It loops over the canvas in **vertical strips 128 px wide**: ≈ 3960/128 = **31
strips**.

For each strip:

- It works out which frames reach it, using the x positions of their 4 corners. In our example,
  each spot is seen during both sweeps, so that is **≈ 65 frames**.
- For each such frame, it pins the frame onto a 128×H piece of canvas (`warpAffine` with the
  translation reduced by `x0`). It also pins the valid mask.
- It calls `median_valid_pixels(layers, masks)`. For each pixel, it sorts the observations that
  really exist (the missing ones are set to 256 so they sort to the end) and takes the middle one.

**OUT:** `reference`, `H×W×3`. For each pixel of the canvas, it holds the **median of every frame
that saw it**.

**PICTURE IT:** stack 65 sheets of tracing paper on top of each other, each with the scene drawn at a
slightly different time, then keep the "majority" colour at each spot.

- It is **complete**: every covered pixel has a value.
- It is **slightly blurry**, because tiny alignment errors and parallax average out.

Why do we work in strips? Pinning 240 frames on the whole canvas at once would need
240 × 3960 × 600 × 3 bytes ≈ 1.7 GB. One strip at a time needs about 30× less memory.

---

### B2. `strip_sources(M, widest, (540, 960))` — choose the "photographers"

**CALL:** once.

- It computes the **centre x** of every frame on the canvas.
- Looking only at the frames of `widest`, it takes the range of their centres, for example
  3000 px.
- **How many sources:** `1 + ceil(3000 / 240) = 14`. 240 px is 0.25·w, so consecutive sources are
  ≤ a quarter of a frame apart.
- It places 14 targets evenly from the leftmost centre to the rightmost. For each target, it takes
  the frame of `widest` whose centre is nearest.
- It removes duplicates and sorts by centre x.

**OUT:** `sources`, ≈ 14 frame indices, ordered from left to right.

**PICTURE IT:** out of 120 photos, keep 14, spaced evenly. Each one will "own" a vertical band of
the canvas about 240 px wide, right around its centre. That is the sharpest and least distorted part
of a cylindrical photo.

---

### B3. `stitch(cyl, valid, M, sources, reference)` — assemble the panorama

**CALL:** once.

1. It pins the **14 sources** onto the full canvas (14 `warpAffine` calls) and pins their masks
   (`footprints`).
2. It sets `taper = round(0.01·960) = 10 px`. This is the half-width of a cross-fade.
3. It calls **`join_column` 13 times**, once per pair of neighbouring sources (k−1, k). Each call
   picks the **column where we cut** from photo k−1 to photo k:
   - It sets `midpoint` = halfway between the two centres, and `radius = 0.35 × distance`. That is
     ±84 px for a 240-px spacing, so the cut may move within a band of 168 px.
   - It computes `error` = the largest of the B, G, R absolute differences between the two pinned
     photos, for each pixel of the band.
   - It computes the cost of each column = the mean of `error` down the column. A pixel where the
     two photos do not both exist counts as 255.
   - It smooths the costs over 21 columns (`2·taper+1`), so the cut lands in a calm area, not just on
     one lucky column.
   - It adds `0.03 × distance to midpoint`, a gentle pull toward the middle, and takes the
     **argmin**.

   The result: the cut goes where the two photos **agree the most**, such as a plain wall, and avoids
   places where they disagree, such as an edge with parallax.
4. **Weights.** For each source, it makes a **trapezoid across the columns**:
   - 0 until `start − 10`;
   - a ramp up to 1 at `start + 10`;
   - 1 in the middle;
   - a ramp down around `stop`.

   `start` and `stop` are the cuts on each side. The trapezoid is then multiplied by the footprint, so
   it is 0 where the photo has no data.
5. **Accumulate.** `total += photo × weight` and `weights += weight`.
6. **Fill.** Wherever the weights add up to less than 1, it tops up with
   `reference × (1 − weights)`. This happens at the black corners of the cylinder and at the top
   and bottom edges, when a photo is a little higher or lower than its neighbour.
7. It divides by `max(1, weights)` and converts to uint8.

**OUT:** `pano`, `H×W×3`.

**PICTURE IT:** 14 photos taped side by side. Each one is trimmed along the column where it matches
its neighbour best. At each join, there is a 20-px soft fade instead of a sharp scissor cut. Any hole
left between them is painted with the median panorama.

---

### B4. Crop (when `CROP = True`)

**CALL:** `coverage` twice, then `crop_box` once, then `expand_crop` once.

- `covered` = the union of the masks of **all 240** frames. These are all the canvas pixels that
  someone saw.
- `preferred` = the union of the masks of the **widest sweep** only.
- `crop_box(preferred)` starts from the whole canvas. Again and again, it **removes one row or
  column from the side that has the most empty pixels**, and it stops when all four edges are 100%
  covered.
- `expand_crop(covered, box)` grows that box back out, one row or column at a time, as long as the
  new row or column is **fully** covered by any frame.

**OUT:** the cropped panorama, written to `*_panorama.png`.

**PICTURE IT:** trim the ragged black border with scissors, until the edge of the paper is clean
everywhere.

---

## PART C — Phase 3 `process_video`: scene with people moving

The idea: the **median** already removes people, but it is **blurry**. The **photos** are
sharp, but they **contain people**. So, Phase 3:

1. chooses photos that contain **few people** (C3);
2. inside each chosen photo, marks the parts that are **confirmed by other moments** (C4);
3. uses the photo only where it is confirmed, and uses the **median** everywhere else (C5).

### C1. `align_video` + `median_panorama`

These are exactly A1–A7 and B1. **OUT:** `reference`.

Physically, the median is taken over ≈ 65 frames per spot. A person standing on one spot for less
than **half** of those frames **disappears** from the median. Someone who stays longer remains.

---

### C2. `find_foreground(cyl, valid, M, reference)` — where are the people in each frame?

**CALL:** once. It loops over all **240 frames**. For each frame:

1. **Cut the reference back out.** `cv2.warpAffine(reference, M[i], …, WARP_INVERSE_MAP)` does the
   reverse of pinning. It takes the 540×960 rectangle of the median panorama that frame i covers.
   The result is "**what frame i would look like if nobody were there**".
2. **`match_brightness`.** Using 1 pixel in 4×4 and only mid-tones (12–245), it takes the median
   ratio background/frame for each channel. The ratio is clipped to 0.8–1.25 and the frame is
   multiplied by it. This way, a small exposure difference is not mistaken for a person.
3. **`foreground_mask(matched, background, TOLERANCE=8, valid)`** builds a **mask over the parts of
   the frame that differ from the empty scene**:
   - It looks at the background in a **17×17 window** around each pixel (TOLERANCE 8). An erode
     gives the darkest value in the window and a dilate gives the brightest. Together they give a
     *range* [darkest, brightest] for each channel.
   - The difference is **how far the frame's pixel falls outside that range**, taking the worst
     channel. A pixel near an edge that is shifted by 2–3 px still falls inside the range, so it is
     **not** flagged.
   - Pixels with a difference above the threshold → 255.
   - An open with a 5×5 square removes isolated specks.
   - A close with a 15×15 square fills the holes inside a body.

   > ⚠ **Bug.** The 4th argument (`valid`) lands in the `threshold` slot, so the effective threshold is
   > **1** instead of 30. Almost any texture or noise gets flagged, and the masks are much too large.
   > The intended code is `foreground_mask(matched, background, TOLERANCE)` followed by
   > `mask[valid == 0] = 0`.

4. **Cost of the frame:** `mean(|matched − background|)` over the valid pixels **+ 100 × the fraction
   of the frame that is masked**.
   - Example: an empty frame might cost about 4.
   - A frame where a person fills 15% of the view costs about 4 + extra difference + 15 ≈ 25.

**OUT:** `masks`, 240 masks `540×960` (0 or 255), and `costs`, an array of 240 numbers.

**PICTURE IT:** for each photo, hold a transparent copy of the empty scene on top of it. Everything
that does not line up within ±8 px gets **coloured in red**. That red is the mask. The amount of red
gives the cost.

---

### C3. `strip_sources(M, widest, shape, costs)` — choose photographers without people

**CALL:** once. It starts the same way as B2: 14 evenly spaced targets, and for each target the
nearest frame of `widest`. Then **one extra rule** applies to each target:

```
nearest = argmin over ALL 240 frames of   cost[j] + 0.15 × |centre_j − centre_nearest|
```

- Moving 100 px away from the ideal spot costs **15 points**.
- So the code will replace the ideal frame with a frame up to ≈ 100 px away if that frame has
  ≈ 15% less of its area covered by people.
- The replacement can come **from any sweep**. If, on the way back, the person had left that spot,
  the frame from the way back wins.

**OUT:** `sources`, ≈ 14 frame indices, now chosen to be **as empty as possible**.

**PICTURE IT:** for each band of the canvas, the photographer looks through the 240 snapshots of that
spot and picks one where nobody is in the way. They are allowed to stand a little to the side to get
it.

---

### C4. `background_support(cyl, valid, M, sources)` — which parts of each chosen photo are really background?

**CALL:** once. It loops over the **≈ 14 sources**. For each source i:

1. **Find neighbours.** These are the frames whose canvas centre is **within 288 px** (0.3·w) of
   the source's centre. They see almost the same view, from both sweeps.
2. **Shrink the source twice** with `pyrDown`, from 960×540 to 240×135. At that size it is cut into
   a grid of **TILE = 8 px squares**: 30 × 17 = 510 tiles. Each tile covers 32×32 px of the real
   frame.
3. **Pick witnesses.** It goes through the neighbours from nearest to furthest and **skips any frame
   less than 3 frames (0.75 s) away in time** from a frame already picked, so that people have moved
   between witnesses. It stops after **9 witnesses**.
4. For **each witness j**, it does three things.

   **a. Align j onto the source.** It recomputes ORB on both frames and calls `view_homography(j → i)`.
   This gives a precise 3×3 alignment. If that fails, it falls back to the pinning matrices
   (`inv(M_i)·M_j`). It then calls `warpPerspective` on the witness and on its valid mask.

   **b. `recurring_tiles(source, witness, visible)`.** It loops over the **510 tiles**. For each
   visible tile:
   - It cuts the tile from the source with a 4-px margin, which gives a 16×16 patch.
   - It searches for the patch in the witness, **±8 px around the same place** (±32 px in the
     real frame), using `matchTemplate(TM_SQDIFF)`.
   - If the best match lies entirely inside the witness's valid area and its RMS error is **below
     16 grey levels**, the tile gets **1 vote**.
   - Each visible tile also gets 1 in `seen`.

   **c.** `votes += agree` and `seen += observed`.
5. **Decide.** A tile is background if `votes ≥ 2` **and** `votes ≥ seen / 3`. In other words, at
   least 2 other moments, and at least a third of the witnesses who could see it, show the same
   thing.
6. It resizes the 30×17 grid of 0/1 values back to 960×540. Because the resize is bilinear, the
   edges become soft ramps.

**OUT:** `support`, a dict from frame id to a `540×960` float map with values 0 to 1.

- **1** means "this patch of the photo is seen again at other moments, so it is background".
- **0** means "only this moment has it, so it is probably a person".

**PICTURE IT:** cut the photo into 510 stamps. For each stamp, ask 9 other photos, taken at
different moments: "can you find this stamp near the same place?"

- A stamp of brick wall gets "yes" from almost everyone.
- A stamp with half of someone's head gets "no", because the person was elsewhere in the other
  photos.

The stamps that get enough "yes" answers are kept.

---

### C5. `stitch(..., support)` — assemble the clean panorama

**CALL:** once. It is the same as B3: the same 14 pins, the same 13 `join_column` cuts, and the same
20-px fades. Two masks are added to each source's weight.

**Before the loop**, it builds the **novel-colour test** once:

- `radius = round(0.035·960) = 34 px`, which gives a 69×69 window.
- `lower = erode(reference) − 30` and `upper = dilate(reference) + 30`. For each canvas pixel, this
  is the range of colours the median panorama has **anywhere within 34 px**, widened by ±30.

**Inside the loop**, for each source:

1. `weight *= support[i]`, after pinning the support map onto the canvas. The parts of the photo that
   are not confirmed get weight 0.
2. **Novel colour.**
   - `inRange(view, lower, upper)` flags pixels whose colour is **outside** the local range. These
     are colours that appear nowhere near that spot in the median. A red coat in front of a grey wall
     is a typical example.
   - An open with a 5×5 square removes specks, and a dilate with a 5×5 square grows the result by
     2 px.
   - `weight *= (not novel)`.
3. Then, as in B3: `total += view × weight` and `weights += weight`.

**Fill.** Everywhere the photos were vetoed, the weights are < 1, so the **median** fills in.

**OUT:** `clean`, `H×W×3`.

- It is **sharp** wherever a photo showed empty background.
- It is **slightly blurred (median)** just where a person was standing in the chosen photo.

**PICTURE IT:** the 14 taped photos of Phase 2. But on each one, the people have been **cut out with
scissors** (by the support map and the novel-colour test), and the holes show the median panorama
underneath.

---

### C6. `ghost_panorama(cyl, valid, M, clean, masks, ghost_frames)` — put the people back as ghosts

**CALL:** once.

- `ghost_frames = range(0, 240, round(1.2 / 0.25) = 5)` gives **48 frames**: one every 1.2 s.
- `margin = erode(valid, 21×21)`. This is the frame's valid area shrunk by about 10 px, so that the
  feathered edge of a ghost never reaches the black border.

It loops over the **48 frames**, from oldest to newest. For each frame t:

1. `foreground = masks[t] ∩ margin`, the red regions from C2, kept away from the border.
2. It pins that mask onto the canvas (`warpAffine` with `M[t]`, nearest-neighbour).
3. `select_regions(warped, occupied, visible_area)`:
   - `connectedComponentsWithStats` splits the mask into separate **blobs**.
   - A blob is kept only if its area is **between 0.035% and 50%** of a frame's visible area. Below
     that it is a speck; above that it is a lighting change or a bad alignment.
   - It must also have **≤ 20% overlap** with ghosts already placed, so that ghosts do not pile up
     on top of each other.
4. If something is kept, it pins the frame t itself, stores (pinned frame, kept blobs), and marks
   those pixels as `occupied`.

Then `ghost_image(chosen, clean)` pastes the stored blobs onto the clean panorama, **from oldest to
newest**:

- The opacity grows linearly from **0.3** (oldest) to **1.0** (newest).
- Each blob's edge is softened by a 21×21 Gaussian blur.

**OUT:** `ghosts`, `H×W×3`.

**PICTURE IT:** a stroboscopic photo. The walker appears every 1.2 s along their path. The early
copies are faint, the last one is solid, all on top of the empty scene.

> Because of the bug in C2, the masks also contain textured background, such as foliage and noise.
> So "ghosts" of trees or walls can appear. Fixing the threshold removes them.

---

### C7. Crop and save

- `covered = coverage(valid, M)`, the union of all 240 frame masks.
- `box = crop_box(covered)`. Phase 3 uses only this simpler crop: it has **no** `preferred` /
  `expand_crop` step as in B4. The same box is applied to both images.
- It writes `*_panorama.png` (clean) and `*_ghosts.png`.

---

## Summary table: how many times each thing runs (1-min example)

| Step | Function | Runs | Works on |
|---|---|---|---|
| A1 | decode + resize | 240 | full frames |
| A2 | ORB / `view_homography` / 61 focals | 25 / 24 / 24×61 | full frames |
| A3 | `remap` | 240 | full frames |
| A4 | ORB / `find_motion` / `lstsq` | 240 / ≈239+≤720 / 2 | cylindrical frames |
| A7 | thumbnail + warp, gain | 240 + 240 | 1/8 size |
| B1 | warp into 128-px strips + median | ≈31 strips × ≈65 frames | canvas strips |
| B2/C3 | `strip_sources` | 1 | frame centres |
| B3/C5 | warp sources / `join_column` | ≈14 / ≈13 | full canvas |
| C2 | inverse warp + `foreground_mask` | 240 | full frames |
| C4 | homography + `recurring_tiles` | ≈14 sources × ≤9 witnesses × 510 tiles | 1/4 size |
| C6 | `select_regions` | 48 | canvas |

---

## The decisions in one sentence each

| Question | Who answers | Rule |
|---|---|---|
| How zoomed is the camera? | `estimate_focal` | The f that makes frame-to-frame motions most like pure rotations; otherwise 0.8·w. |
| Where does frame i go? | `estimate_motion` + `fit_poses` | The positions that best satisfy all the pairwise shifts (springs relaxing). |
| Is a pairwise shift trustworthy? | `find_motion` / loop check | ≥ 20 RANSAC inliers; a loop shift must be within 0.1·w of the chain. |
| Where does a sweep end? | `split_sweeps` | Where the camera has come back more than 0.1·w from its furthest point. |
| Which frames are used? | `strip_sources` | One per 0.25·w along the widest sweep (Phase 3: the cheapest within reach, at 0.15 per px). |
| Where do we cut between two frames? | `join_column` | The column (±35% around the midpoint) where the two frames disagree the least. |
| Is this pixel of a frame used? | `stitch` | Phase 2: always, inside its band. Phase 3: only if its tile is confirmed by ≥ 2 other moments and its colour exists nearby in the median. |
| What fills the rest? | `stitch` | The median panorama. |
| Is this blob a ghost? | `select_regions` | Area between 0.035% and 50% of the frame, and ≤ 20% overlap with earlier ghosts. |
