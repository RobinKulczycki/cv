# Computer Vision Project: Tourist Removal

ELEN-0016 Computer Vision · Group 5

This project reconstructs a static scene from smartphone video. It produces clean backgrounds and panoramas by using observations from multiple frames, then shows the movement of people and objects as motion trails in Phases 1 and 3. The implementation uses classical computer vision with OpenCV and NumPy.

## Inputs and outputs

Use landscape color MP4 recordings. The course capture protocol specifies 1920 × 1080, at least 30 FPS, and about one minute per video. The scripts downsample wide frames to 960 pixels for processing.

| Phase | Camera and scene | Example input | Output PNG suffixes |
| --- | --- | --- | --- |
| 1 | Fixed camera with moving people or objects | `group_5_phase1_static_indoor.mp4` | `_background.png`, `_ghosts.png` |
| 2 | Horizontal pan over a static scene | `group_5_phase2_pan_indoor.mp4` | `_panorama.png` |
| 3 | Horizontal pan with moving people or objects | `group_5_phase3_pan_dynamic_indoor.mp4` | `_panorama.png`, `_ghosts.png` |

Each output keeps the input filename without its extension. For example, Phase 1 produces `group_5_phase1_static_indoor_background.png` and `group_5_phase1_static_indoor_ghosts.png`.

## Setup and usage

Use Python 3. From the project directory, install the dependencies in your Python environment:

```bash
python3 -m pip install numpy opencv-python
```

Place your recordings in a local folder such as `videos/`. Run one phase at a time:

```bash
python3 phase1.py videos/group_5_phase1_static_indoor.mp4 --out outputs
python3 phase2.py videos/group_5_phase2_pan_indoor.mp4 --out outputs
python3 phase3.py videos/group_5_phase3_pan_dynamic_indoor.mp4 --out outputs
```

Run every video directly inside a folder using the phase in its filename:

```bash
python3 run_all.py videos outputs
```

If all videos in the folder belong to a single phase and their names lack phase labels, specify it explicitly:

```bash
python3 run_all.py challenge_videos challenge_outputs --phase 3
```

The batch runner processes MP4, MOV, AVI, and MKV files. Run it separately for each folder if your recordings are split across multiple folders. The scripts create the output directory as needed.

## How the pipelines work

### Phase 1 · Fixed camera

[`phase1.py`](phase1.py) samples frames across the video and estimates the background by taking the median at each pixel and color channel over time. It also tries to remove small camera shake using ORB feature matches and a RANSAC-based transform to the middle frame. It uses the aligned frames if alignment reduces the differing-pixel fraction by at least 10% on comparable areas. The aligned median excludes pixels outside a warped source frame and falls back to the unaligned median where no valid observation exists.

The script estimates color gains from median pixel-wise brightness ratios in valid, midtone areas. It compares each corrected ghost candidate with the background to build a foreground mask. It removes small specks, fills small gaps, and rejects connected components that are unusually small, unusually large, or overlap too much with earlier copies. The selected foreground regions are blended from oldest to newest, with softened edges and increasing opacity.

### Phase 2 · Panorama of a static scene

[`phase2.py`](phase2.py) samples frames and projects them onto a cylinder so that a horizontal camera rotation approximately becomes a horizontal shift. ORB matches and RANSAC estimate motion between neighboring frames. Additional matches between frames that revisit the same area help a least-squares fit reduce accumulated drift. If a neighboring match fails, the fit keeps a low-weight motion estimate based on the last available estimate.

The script compensates for exposure differences using median brightness ratios in overlapping midtone regions, with limits on the final gains. It prefers frames from the widest sweep and uses other sweeps where that sweep provides no data. It selects source pixels near the horizontal center of a frame. The crop starts with the widest sweep and expands wherever other sweeps provide fully covered rows or columns.

### Phase 3 · Panorama of a dynamic scene

[`phase3.py`](phase3.py) reuses the Phase 2 alignment. It computes a reference panorama using the median of valid observations at each position. Each frame is compared with this reference. The comparison uses the local range of reference colors to tolerate small misalignments. It keeps the original foreground masks and expands copies of them to exclude a margin around moving objects during clean reconstruction.

The final clean panorama prioritizes unmasked observations, with a preference for frames from the widest sweep. Masked pixels remain a fallback where a position has no unmasked observation. For the ghost panorama, the script checks candidate regions against nearby aligned frames. It drops regions that are well observed but show little motion, then warps the remaining masks and blends the selected copies over the clean reconstruction.

## Troubleshooting

The defaults are defined near the top of each script. Change one setting at a time and compare outputs on both indoor and outdoor recordings.

| Symptom | What to check |
| --- | --- |
| Too few matches during a fast pan | Reduce `phase2.STEP` to keep more frames. This increases processing time. |
| Rounded geometry or alignment errors on ultra-wide footage | Review `phase2.FOCAL`, the assumed focal length as a fraction of frame width. |
| Parts of moving objects remain in the Phase 3 panorama | Check alignment and whether another frame sees the background. If the mask misses the object boundary, review `phase3.DILATE` and `phase1.DIFF_THRESHOLD`. |
| Static edges or shadows appear as ghosts | Check exposure and alignment. A higher `phase1.DIFF_THRESHOLD` or `phase3.TOLERANCE` can help, with a risk of missing subtle motion. |
| Ghosts are too crowded | Increase `phase1.GHOST_STEP` for Phase 1 or `phase3.GHOST_EVERY` for Phase 3 to space candidate frames farther apart. |

Objects that hide a background point in most of its observations can remain in the median. Camera translation during a pan can shift nearby and distant objects by different amounts, causing doubled edges or visible seams. Shadows and moving clouds can also be detected as foreground.

## AI assistance

The original group README records that Claude (Anthropic) assisted with the initial drafts of `phase2.py`, `phase3.py`, and `run_all.py`, and with the `tolerance` and `step` arguments added to `phase1.py`. Codex drafted the README and the challenge-robustness changes on this branch. The final technical report should record how the group reviewed and modified any AI-assisted work it submits.
