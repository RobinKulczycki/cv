# 06 — Justifying every design choice and parameter (Phases 2 and 3)

This guide prepares you for "**why did you do it this way?**" and "**why this value?**" questions.
Each answer gives:

- **the reason** for the choice;
- **what goes wrong if the value is smaller or larger**, which is the best way to show a value was
  not picked at random;
- **the honest limit**, when there is one. A teacher respects "this is a heuristic, and here is its
  weakness" much more than a made-up justification.

---

## 0. Four arguments that answer half the questions

Most questions can be answered with one of these four general arguments.

1. **Sizes are fractions of the image width `w`, not pixels.** Examples: `TURN = 0.1·w`, strip spacing
   `0.25·w`, `RANSAC_THRESHOLD` relative to 960 px. The same code then behaves the same way on any
   resolution. 0.1·w always means "a tenth of the field of view", whatever the camera.

2. **Durations are in seconds, then converted to frames with `STEP`.** Examples: `LOOP_GAP = 2 s`,
   `GHOST_EVERY = 1.2 s`. A person walks a certain distance in 1.2 s, whatever the sampling rate.

3. **Every threshold is a trade-off between two failure modes.** Example: too low a threshold means
   noise is flagged as motion; too high means real people are missed. The value sits between the
   noise level and the size of the signal. If you can name both failure modes, the value is defended.

4. **Robust statistics everywhere: median, RANSAC, votes.** The data contains outliers (people,
   wrong matches, saturated pixels). A mean or a plain least-squares fit is pulled by one bad value.
   A median tolerates up to 50% bad values, and RANSAC tolerates even more.

---

## PART A — Alignment (`align_video`, shared by Phases 2 and 3)

### A1. Reading the video

**Why resize to `WIDTH = 960`?**
- **Speed and memory.** 240 frames at 960×540×3 is ≈ 370 MB. At 4K it would be ≈ 6 GB.
- **Enough detail.** ORB finds plenty of corners at 960 px, and the output panorama is still several
  thousand pixels wide.
- **Less noise.** `INTER_AREA` averages pixels while shrinking, which reduces sensor noise and
  compression artefacts.
- *Smaller:* fewer features, and blurry results. *Larger:* slower, more memory, and no real gain in
  alignment accuracy.

**Why keep only one frame every `STEP = 0.25 s`?**
- Consecutive video frames (1/30 s apart) are almost identical: 30× more work for no new
  information.
- At a typical pan speed of about 20°/s with a 64° field of view, frames 0.25 s apart move by about
  5°. They still overlap by **≈ 90%**, which is plenty for matching.
- **Fewer frames means fewer chain links**, so less accumulated drift.
- *Larger step:* too little overlap during fast pans, and the matching fails. *Smaller step:* slower
  and more memory, with more links in the chain.

**Why `min_samples = 60`?**
- On a short clip (say 8 s), a 0.25-s step would give only 32 frames. Each spot would then be seen by
  too few frames for the median to remove people.
- So the step is lowered until there are at least 60 frames.

### A2. Focal length

**Why estimate the focal length instead of fixing it?**
- Phones have very different lenses: the main camera covers about 64°, the ultra-wide (0.5×) about
  96°. A wrong focal length bends the cylinder projection the wrong way.
- Then a pure camera rotation no longer becomes a pure shift. The alignment error grows towards
  the frame edges and at the ends of the sweeps.

**Why `FOCAL = 0.8·w` as the default?**
- It gives a horizontal field of view of 2·atan(0.5/0.8) ≈ **64°**, typical of a phone's main
  camera. It is used whenever the estimate is not trustworthy.

**Why the condition number of `K⁻¹HK`?**
- For a camera that only rotates, H = K·R·K⁻¹. With the right K, K⁻¹HK is a rotation matrix,
  whose condition number is exactly 1.
- The worse the guess for f, the further the matrix is from a rotation. The log of the condition
  number makes 0 the ideal value and keeps the scores comparable.

**Why test focal lengths from `0.3·w` to `1.5·w`, in 61 steps?**
- This covers fields of view from about 118° down to about 37°, i.e. from ultra-wide to a mild
  zoom.
- The step is 0.02·w (≈ 19 px). That is finer than the precision the estimate can actually reach.

**Why only 25 frames for the focal estimate?**
- Only a robust median score is needed, not every pair. 24 pairs are enough, and the cost stays low.

**Why skip pairs where the camera moved less than `0.07·w`?**
- With a tiny rotation, H is almost the identity for **every** f. Such a pair cannot tell the
  candidates apart (the focal length is unobservable), and it would only flatten the score curve.

**Why the acceptance rules?** These are: at least 3 valid pairs, the minimum not at either end of the
range, a score below 0.12, and a score at least 20% better than the default.
- They all say the same thing: **only trust a clear, well-defined minimum**.
  - A minimum at the edge of the range means the true value is outside it, or the curve is flat.
  - A score that is not clearly better than the default means the data cannot really distinguish
    the candidates.
- In doubt, the safe default (0.8·w) is used.

**Why the filters in `view_homography`?**
- **Matches with Hamming distance below 56 only** (out of 256 bits, i.e. at most 22% of the bits
  differ). This keeps clearly similar descriptors.
- **At least 20 inliers, and at least 30% of the matches.** This ensures a real consensus, not a
  lucky RANSAC fit.
- **The inliers must span at least 35% of the width and height.** Points bunched in one corner give a
  badly conditioned H, because the perspective part is undetermined.
- **No corner may move by more than half the width.** A larger motion is not plausible between
  frames this close, so it must be a wrong fit.

### A3. Cylinder projection

**Why a cylinder? Why not a plane or a sphere?**
- **Plane:** beyond about 90–120° of pan, a plane stretches the sides to infinity. A plane only works
  for narrow panoramas.
- **Cylinder:** a horizontal rotation becomes **a pure horizontal shift**. The motion model is then
  very simple (a shift plus a small rotation) instead of a homography with 8 unknowns. This is the
  standard choice for a horizontal pan.
- **Sphere:** only needed when the camera also tilts a lot up and down. That is not our case, since
  the pan is horizontal.
- *Honest limit:* a strong up/down tilt is only approximately a shift on the cylinder. There is also
  no 360° wrap-around: the two ends of a full turn would not be joined.

**Why erode the valid mask by 5×5?**
- The border pixels are interpolated half from the image and half from the replicated edge, so they
  are unreliable. Eroding the mask by 2 px drops them.

**Why `BORDER_REPLICATE` when remapping?**
- It avoids black creeping into the interpolated edge pixels. The invalid area is handled by the
  `valid` mask anyway.

### A4. Motion estimation

**Why ORB? Why not SIFT or SURF?**
- ORB is fast, free and built into OpenCV. It is invariant to rotation, and it handles scale through
  its image pyramid.
- Consecutive frames differ only slightly (≈ 90% overlap, almost no change of scale), so ORB's
  lower distinctiveness compared with SIFT does not matter here.

**Why `N_FEATURES = 2000`?**
- There must still be more than 20 correct matches when:
  - only part of the frame overlaps (loop closures can overlap by just 50%);
  - people hide part of the scene;
  - texture is poor.
- *Fewer:* the matching fails on weak textures. *More:* slower matching (brute force is
  quadratic), for little gain.

**Why brute-force matching with cross-check?**
- A match is kept only if A's best match is B **and** B's best match is A. This removes many
  ambiguous matches cheaply, and RANSAC cleans up the rest.
- Lowe's ratio test would be an equally valid alternative.

**Why `estimateAffinePartial2D` (rotation + shift + scale), not a homography?**
- On the cylinder, the motion between frames *is* essentially a shift (from the pan), plus a small
  rotation (roll) and a small vertical shift (tilt).
- **Fewer unknowns means more stable estimates and less drift:** 4 unknowns instead of 8. A
  homography would also fit noise.
- The scale (which should be 1) is estimated but then ignored.

**Why RANSAC with `RANSAC_THRESHOLD = 3 px`?**
- Matches on moving people, or on repeated patterns, are outliers. RANSAC fits the motion that most
  matches agree with, so the outliers do not count.
- 3 px is above the precision of the keypoints (about 1 px) plus the residual distortion, and well
  below the size of a real mismatch.
- *Smaller:* correct matches get rejected. *Larger:* wrong matches are accepted, and the estimate is
  less precise.

**Why `MIN_MATCHES = 20`?**
- The model has 4 unknowns and needs only 2 points. RANSAC can find a "consensus" of a handful of
  points by chance.
- 20 agreeing matches is far too many to be a coincidence. Below that, we prefer to say "unknown".

**Why reuse the previous motion with weight 0.05 when matching fails?**
- **Keep the chain connected.** Without that pair, the frames after the failure would have no link
  to the ones before. The least-squares system would then be underdetermined (rank-deficient).
- **"Constant velocity" is the best guess** for one missing step of a smooth pan.
- **Weight 0.05** means "a guess": any real measurement involving those frames (for example a loop
  closure) overrides it.

### A5. Loop closures

**Why loop closures at all?**
- Chaining adds up the small errors of every step: the error grows like a random walk. After 180
  steps, the return sweep can be tens of pixels off, and the panorama shows doubled edges.
- One direct measurement between two frames that show the same place resets that error.

**Why `LOOP_GAP = 2 s` (8 frames)?**
- Frames closer than that are already linked by a short chain that carries almost no drift. Measuring
  them again adds cost but no information.
- 2 s is clearly shorter than one sweep, so the return sweep always passes the test.

**Why "nearby" means `0.5·w` apart, according to the chain?**
- Two frames need to overlap by about half a frame to share enough features.
- The chain's own drift (tens of pixels) is much smaller than 480 px, so the chain is reliable enough
  to decide *where to look*.

**Why `LOOP_PAIRS = 3`?**
- Several independent measurements per frame, so one bad one is outvoted by the others.
- Each pair costs a full matching, and 3 × 240 is a reasonable budget.
- The 3 **closest** frames are taken, because they overlap the most and give the most precise
  measurements.

**Why reject a loop closure that differs from the chain by more than `0.1·w`?**
- Real drift is a few tens of pixels. A wrong match on a repeated pattern (identical windows,
  tiles) typically jumps by one period of the pattern, which is much more.
- RANSAC cannot catch this case, because all the matches can consistently point to the wrong window.
- *Honest limit:* if the real drift were larger than 0.1·w (≈ 96 px), the correct closures would be
  rejected too.

### A6. Global fit (`fit_poses`)

**Why least squares instead of just chaining?**
- Chaining uses each measurement once and keeps all its error.
- Least squares uses **every** measurement (neighbours + loop closures) and **spreads** the
  inconsistencies over all the frames. The result is the positions that disagree the least with
  everything.

**Why solve for the angles first, then the positions?**
- Each shift `t` is measured inside frame j's own (slightly rotated) view, so `rot(angle_j)·t` is
  needed.
- With the angles known, the positions become a **linear** problem: one call to `lstsq`, no iterative
  solver.
- The angles are tiny (fractions of a degree), so splitting the problem in two loses almost nothing.

**Why the extra row "frame 0 at 0"?**
- Measurements only give *differences*. The whole map could slide anywhere and still fit them
  equally well (a gauge freedom).
- One anchor fixes it.

**Why subtract the mean angle (levelling)?**
- Anchoring frame 0 at angle 0 would make the whole panorama inherit frame 0's tilt.
- The average tilt over all frames is a better estimate of "level".

**Why `√weight` in the rows?**
- Least squares minimises the sum of `(√w · error)² = w · error²`. Each row then counts with weight w,
  as intended.

**Honest limit:** this is a plain least-squares fit, with no robust loss and no full bundle
adjustment. A wrong loop closure that slips past the 0.1·w test pulls on everything.

### A7. Sweeps and exposure

**Why `TURN = 0.1·w` to detect a new sweep?**
- It acts as hysteresis. A hand wobble of a few pixels back and forth is not a turn. A real turn
  comes back by hundreds of pixels.
- 96 px is far above the wobble and far below a real return.

**Why build the panorama from the *widest* sweep?**
- It covers the most scene, so fewer holes have to be filled by the blurry median.
- Within one sweep, neighbouring frames were taken a fraction of a second apart. Same light, same
  exposure, and the people barely moved, so the cuts between frames are invisible.

**Why compensate the exposure?**
- Phones change the exposure automatically during a pan, for example when a window enters the
  view. Without correction, each cut between two frames shows a step in brightness.

**Why one gain per colour channel?**
- The white balance also changes, not just the brightness. One gain per channel corrects both, with
  only 3 numbers.

**Why compare against a median reference instead of chaining the ratios between neighbours?**
- Chained ratios drift, just like chained positions. Comparing every frame with one common reference
  does not drift.

**Why only mid-tones (between 16 and 240)?**
- A saturated pixel (255) or a crushed black (0) no longer changes with the exposure, so its ratio is
  meaningless.

**Why the median of the ratios?**
- Moving people and misaligned edges give wild ratios. The median ignores them.

**Why clip the gains to 0.67–1.5 (about ±0.6 stop)?**
- Real automatic exposure changes stay well inside that range. A larger gain means the estimate
  is wrong, so it is capped.

**Why require at least 32 usable pixels?**
- With fewer, the median ratio is not reliable, and the frame is left unchanged.

**Why work at 1/8 size?**
- Brightness is a large-scale property. 1/8 size is 64× cheaper and averages away noise and small
  misalignments.

**Why only when there is more than one sweep?**
- With a single sweep, every spot is seen only by frames taken within a few seconds of each other, so
  the exposure barely changes.
- *Honest limit:* this is a heuristic. A single long sweep that passes a window would still benefit
  from compensation.

---

## PART B — Phase 2 composition

### B1. The median panorama

**Why a median and not a mean?**
- It is robust. A value seen in fewer than 50% of the frames does not affect the result at all, while
  a mean is pulled by every outlier: people, glare, a bad alignment.

**Why ignore the missing observations (the 256 sentinel)?**
- Near the frame borders, a pixel is seen by only some of the frames. Counting "no data" as black
  would darken the median.

**Why compute it in strips of `STRIP = 128` columns?**
- **Memory.** Warping 240 frames onto the whole canvas at once needs 240 × W × H × 3 bytes, ≈ 1.7 GB
  for a 3960 × 600 canvas.
- Strip by strip, only the frames that reach the current strip are warped, and only onto 128
  columns.
- The value 128 is a compromise: wide enough to keep the per-strip overhead low, narrow enough to
  keep the memory small.

**Why not just output the median as the panorama?**
- It is **blurry**: residual misalignments and parallax average out into softness.
- The final panorama uses **real frames** for sharpness, and the median only as a filler.

### B2. Choosing the source frames (`strip_sources`)

**Why one source every `0.25·w` or less?**
- Each source only shows a band about 240 px wide around its centre. That is the sharpest part
  of a cylindrical frame, the least stretched, and the least affected by lens distortion.
- Neighbouring sources overlap by about 720 px, which leaves `join_column` plenty of room to choose a
  good cut.
- *Larger spacing:* the bands reach the distorted frame edges, and there are fewer frames to choose
  from. *Smaller spacing:* more cuts, so more chances of a visible seam, for no gain.

**Why only frames from one sweep?**
- See A7: consistent time, light and exposure within one sweep.

### B3. Cuts and blending (`join_column`, `stitch`)

**Why choose the cut column instead of always cutting at the midpoint?**
- Where two frames disagree (parallax, misalignment, something that moved), a cut is visible.
- Cutting where they agree best, such as a plain wall, hides the join.

**Why limit the search to `±0.35 ×` the spacing around the midpoint?**
- **The cuts can never cross.** Cut k−1 is at most at midpoint(k−1) + 0.35d. Cut k is at least at
  midpoint(k) − 0.35d. The two midpoints are d apart, so at least 0.3d (≈ 70 px) separates the cuts.
  That is more than the 20-px fade.
- **Each source stays close to its centre,** where it is sharp.

**Why take the maximum over the colour channels as the per-pixel error?**
- A difference in one channel only (for example red against grey) is still a visible difference.
  Averaging the channels would hide it.

**Why count 255 (the maximum) where the two frames do not both exist?**
- It forbids cutting where one of the two frames has no data. Otherwise there would be a hole at the
  join.

**Why smooth the cost over `2·taper + 1` columns?**
- The cross-fade covers about 20 columns, so the whole fade zone must be calm, not just one lucky
  column.

**Why add the `0.03 × distance` penalty?**
- It is a tie-breaker. On a uniform wall, many columns cost the same, and the penalty picks the one
  nearest the middle.
- It is small (at most ≈ 2.5 grey levels over the band), so it never overrides a real difference.

**Why a fade of `taper = 0.01·w` (≈ 10 px each side, so 20 px in total)?**
- **Short enough** that a small misalignment does not appear as a doubled edge. Long fades create
  ghosting.
- **Long enough** to hide a small exposure difference that would show as a hard step.

**Why fill with the median where the weights add up to less than 1?**
- At the black corners of the cylinder and at the top and bottom borders, the source frame may have
  no data, but another frame did see that spot. The median holds the best estimate there, so there is
  no black hole.

**Honest limit:** this is not multi-band blending (Laplacian pyramid) nor a graph-cut seam. The
simple choice of a cut column plus a short linear fade is fast, and works well when the alignment
is good.

### B4. Crop

**Why crop at all?**
- The canvas is the bounding box of all the frames, but the filmed area is not a rectangle. The
  black, ragged borders are areas that nobody filmed, so the crop removes them.

**Why the greedy shaving rule ("always remove the edge with the most black")?**
- It is simple and fast, and it always shrinks the worst edge first.
- It is not guaranteed to find the largest possible rectangle, but it gives a good one.

**Why crop to the widest sweep first (`preferred`), then grow back with `expand_crop`?**
- The sources come from the widest sweep, so its coverage is where the panorama is made of sharp
  frames.
- Growing back over any covered area recovers extra rows and columns that are still free of black
  (filled by the median).

---

## PART C — Phase 3 additions

**Why reuse Phase 2's alignment unchanged?**
- RANSAC treats matches on moving people as outliers, as long as the background takes up most of the
  frame. So the camera motion is still estimated from the static scene.

**Why is the median still the reference?**
- At each spot, a walking person is visible for much less than half of the ≈ 65 frames that see
  it, so the median keeps the background.
- *Honest limit:* someone who stays in one spot for more than half the time remains in the median.

### C1. Finding the foreground (`find_foreground`)

**Why compare each frame with the median cut back into its view, instead of comparing frames with each
other?**
- The median is a single reference with no people, and it is already aligned with the frame thanks
  to the frame's matrix.

**Why `match_brightness` with gains limited to 0.8–1.25?**
- Exposure has already been compensated, so only a small residual difference is left. The tighter
  limits stop a large person from biasing the gain.
- Mid-tones only (12–245), as in A7.

**Why `TOLERANCE = 8` (compare with the colour range in a 17×17 window)?**
- Even after alignment, edges can be off by a few pixels (parallax, residual error). A straight
  pixel-by-pixel difference would flag every edge.
- Comparing with the *range* of nearby background colours lets a pixel that is misaligned by up to
  8 px pass.
- *Smaller:* edges get flagged as motion. *Larger:* a person whose colour exists somewhere nearby in
  the background is missed.

**Why a difference threshold of 30, and the morphology steps?**
- **Threshold of 30** (out of 255): above sensor noise and compression artefacts (a few levels),
  below the usual contrast between a person and the background.
- **Opening with a 5×5 square:** removes isolated specks.
- **Closing with a 15×15 square:** fills the holes inside a body (for example a shirt the same
  colour as the wall).
- ⚠ **Know this one before your teacher finds it.** In `phase3.py:34`, `valid` is passed in the
  `threshold` slot, so the effective threshold is 1, not 30. The masks therefore flag noise and
  texture. The fix is `foreground_mask(matched, background, TOLERANCE)` followed by
  `mask[valid == 0] = 0`.

**Why the cost formula `mean difference + 100 × moving fraction`?**
- **Mean difference:** the overall disagreement with the background (people, blur, misalignment).
- **Moving fraction:** how much of the frame is foreground. Multiplying it by 100 turns it into a
  **percentage**, which is roughly the same order of magnitude as the mean difference in grey levels
  (0–30). Neither term dominates the other.

### C2. Choosing cleaner source frames

**Why `cost + 0.15 × distance`?**
- It is a trade-off between **cleanliness** and **staying close to the ideal position**.
- Moving 100 px away costs 15 points, which is about the cost of 15% of the frame being covered by a
  person. A clearly cleaner frame wins; a marginally cleaner one far away does not.
- Moving a little is cheap, because neighbouring sources overlap by about 720 px, so a shifted source
  still covers its band.

**Why search all sweeps, not only the widest?**
- The point is to find a moment when the spot was empty. That moment may be on the return sweep.

### C3. `background_support`

**Why this test exists at all, when the foreground masks already exist:** see C1.
- The masks come from comparison with the **blurry median**. They give false alarms on edges and
  textures, and they miss people who stood still.
- `background_support` compares **sharp frames with sharp frames** and asks several moments to
  agree.

**Why witnesses within `0.3·w` of the source?**
- A witness must overlap most of the source (≥ 70%) to vote on most of its tiles.

**Why witnesses at least 3 frames (0.75 s) apart?**
- A walking person (≈ 1.4 m/s) moves about 1 m in that time, out of their previous position.
- Witnesses taken too close together would show the person at the same spot and "confirm" them as
  background.

**Why at most 9 witnesses?**
- To keep the cost bounded: each witness needs ORB, a homography, and 510 template searches.
- 9 is enough for the voting rule to be meaningful.

**Why re-align each witness with a homography, when the frames are already placed?**
- The tile comparison needs pixel-level agreement. The global alignment can be a few pixels off
  locally.
- A homography computed directly between the two frames is more precise *locally*. If it fails,
  the code falls back to the global poses.

**Why work at 1/4 size (`pyrDown` × 2)?**
- **16× fewer pixels**, so it is fast.
- `pyrDown` blurs as it shrinks, so noise is reduced.
- A 4-px misalignment becomes 1 px.
- A person is much larger than 4 px, so nothing important is lost.

**Why `TILE = 8` (32 px at full size)?**
- It is roughly the scale of a person's head or limb.
- *Smaller tiles:* less texture inside each tile, so ambiguous matches; a flat tile matches
  anything. *Larger tiles:* coarse, blocky holes, and more good background thrown away around each
  person.

**Why a 4-px margin around each tile?**
- More context makes the patch more distinctive, so the template match is more reliable.

**Why search `±TILE` (±8 px at 1/4 size, i.e. ±32 px at full size)?**
- To absorb the residual error of the alignment and the parallax.
- Too small, and good background gets rejected. Too large, and a tile could be matched to a similar
  patch somewhere else.

**Why an RMS error below 16 grey levels?**
- Above the noise and above the small differences due to resampling.
- Below the difference between a person and the background.

**Why must the match lie entirely in the witness's valid area?**
- Otherwise the patch would be compared with black or replicated border pixels, which is meaningless.

**Why `votes ≥ 2` and `votes ≥ seen / 3`?**
- **At least 2:** one agreeing witness could be a coincidence. For example, a person in grey in front
  of a grey wall.
- **At least 1/3 of the witnesses that saw the tile:** some witnesses may have a person at that spot
  too, or be slightly misaligned. Unanimity, or even a majority, would reject too much real
  background.

**Why a soft (bilinear) map instead of a binary one?**
- In `stitch`, the map is a **weight**. A soft map fades from the sharp frame to the median over
  about 32 px, instead of leaving visible square edges.

### C4. Novel-colour veto in `stitch`

**Why this second test?**
- It catches what the tiles miss, especially colours that **do not exist anywhere nearby** in the
  background. A red coat in front of a grey wall is the typical case.

**Why a radius of `0.035·w` (≈ 34 px, i.e. a 69×69 window) and ±30?**
- **Very lenient on purpose.** A pixel is vetoed only if its colour appears nowhere within 34 px in
  the median, even with ±30 of margin.
- A misaligned edge or a shadow is not vetoed; a clearly new object is.

**Why open with a 5×5 square, then dilate with a 5×5 square?**
- The opening removes isolated vetoed pixels (noise).
- The dilation grows the veto slightly, to cover the soft outline of the object.

### C5. Ghosts

**Why `GHOST_EVERY = 1.2 s`?**
- A walking person moves about 1.7 m in 1.2 s, so successive copies barely overlap. It is also the
  same spacing as Phase 1 (`GHOST_STEP`), for a consistent look.
- *Smaller:* the copies overlap and become an unreadable smear. *Larger:* too few copies to show
  the path.

**Why erode the margin by `FEATHER = 21`?**
- The ghost edges are blurred over 21 px. Without the margin, the blur would reach the black border
  of the frame and paste black into the panorama.

**Why `MIN_BLOB = 0.035%`?**
- That is ≈ 180 px, about 13×13. Smaller blobs are noise specks.

**Why `MAX_BLOB = 50%`?**
- A blob covering half the frame is a lighting change or a bad alignment, not a person.

**Why `MAX_OVERLAP = 20%`?**
- Two ghosts on top of each other cannot be read. A blob that is mostly on top of an earlier ghost is
  skipped.

**Why opacity from 0.3 (oldest) to 1.0 (newest)?**
- It shows the **direction of time**. The person fades in along their path, and the last position is
  solid.

**Why a Gaussian feather?**
- A hard edge around a pasted person looks cut out. A soft edge blends into the background.

### C6. Crop in Phase 3

**Why only `crop_box(covered)`, without Phase 2's `preferred` and `expand_crop` steps?**
- In Phase 3, the sources can come from **any** sweep, so "the coverage of the widest sweep" no longer
  tells you where the sharp frames are.
- The crop uses the coverage of all the frames.
- *Honest limit:* the two phases are inconsistent here. Be ready to say so.

---

## PART D — Weak points to own before you are asked

| Weak point | What to say |
|---|---|
| Parallax (the camera moves, it does not only rotate) | The model assumes a pure rotation. Near objects shift relative to far ones and cannot be aligned exactly. `join_column` cuts where frames agree and the median hides some of it. `TOLERANCE` and the ±32 px tile search absorb the rest in Phase 3. |
| No 360° wrap-around, no strong vertical tilt | A horizontal cylinder; the two ends of a full turn are not joined. |
| No lens-distortion correction | Barrel distortion of wide lenses remains. Using only the centre of each frame (bands 0.25·w wide) reduces its effect. |
| Plain least squares | No robust loss, so a bad loop closure that passes the 0.1·w test pulls on everything. A robust loss (Huber) or bundle adjustment would be the next step. |
| Threshold bug in `phase3.py:34` | Effective threshold 1 instead of 30. Masks too large, costs dominated by noise, false ghosts. One-line fix. |
| People who stand still for more than half the time | They stay in the median, and are therefore treated as background. Inherent to median-based methods. |
| Fixed parameters | Values chosen by reasoning about the trade-offs, not learned (if you tuned some of them on your videos, say so). Most are relative to w or expressed in seconds, so they carry over to other resolutions and frame rates. |

---

## How to answer a question about any value you have not prepared

Answer in three sentences:

1. **"It's relative to ___"** (the image width, the frame rate, the grey-level range), so it works at
   any resolution.
2. **"If it were smaller, ___ would happen; if larger, ___"** (the two failure modes).
3. **"So it sits between ___ and ___"** (for example, between the noise level and the size of a
   person). Then add: "It's a heuristic" and, if true, "which we checked on our videos".
