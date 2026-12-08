# 04 · `run_all.py`: the batch runner

Code: `run_all.py` (194 lines). It contains no computer vision. It finds the videos in a folder, works out which phase each one belongs to, and runs the right `process_video` on several videos in parallel.

---

## 1. Usage (`run_all.py:1-10`)

```bash
python3 run_all.py                                   # videos/ → outputs/, phase from file names, 12 threads
python3 run_all.py my_videos my_results              # custom folders
python3 run_all.py phase3_videos out --phase 3       # force the phase for every video
python3 run_all.py --threads 4                       # fewer parallel videos (less RAM)
```

---

## 2. Module-level setup (`run_all.py:12-36`)

```python
import argparse, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import phase1, phase2, phase3            # importing does not run them (the __main__ guard, 01_phase1.md §4.13)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}       # a set: fast membership test

PHASES = {1: phase1.process_video, 2: phase2.process_video, 3: phase3.process_video}
```

- `PHASES` is a **dispatch table**: a dictionary from phase number to the function to call. `PHASES[phase](video, output)` replaces an `if/elif` chain.
- Functions are objects in Python, so they can be stored in a dictionary without being called.

```python
PRINT_LOCK = Lock()

def safe_print(*args, **kwargs):
    with PRINT_LOCK:                         # only one thread prints at a time
        print(*args, **kwargs, flush=True)   # flush: show the line immediately
```

- **Why a lock**: several threads printing at the same time can mix their characters on one line. The `with` block acquires the lock and releases it at the end, even if an exception occurs.
- **Limitation**: only `run_all.py`'s own messages use `safe_print`. The phase scripts call plain `print`, so their progress lines ("Reading frames…") from different videos **interleave** in the console, with no indication of which video they belong to.

---

## 3. `guess_phase(name)` (`run_all.py:39-60`)

```python
name = name.lower()                                          # case-insensitive
explicit = re.search(r"phase([123])(?!\d)", name)
if explicit:
    return int(explicit[1])                                  # the captured digit
if "dynamic" in name and "pan" in name: return 3
if "pan" in name: return 2
if "static" in name: return 1
if "dynamic" in name: return 3
return None
```

**The regular expression** `phase([123])(?!\d)`:

- `phase`: the literal text.
- `([123])`: one digit among 1, 2, 3, **captured** as group 1 (`explicit[1]`).
- `(?!\d)`: a **negative lookahead**: the next character must not be a digit. It checks without consuming anything. It stops `phase10` or `phase12` from being read as phase 1.
- `re.search` finds the pattern anywhere in the string. `re.match` would only look at the start.

**Keyword fallback** (when no `phaseN` appears), checked in this order:

| File name | Result | Why |
| --- | --- | --- |
| `group_5_phase1_static_indoor.mp4` | 1 | explicit `phase1` |
| `test_phase12.mp4` | None | `phase1` followed by `2`: the lookahead fails, and no keywords |
| `my_pan_dynamic.mp4` | 3 | "dynamic" and "pan" |
| `pan_left.mp4` | 2 | "pan" |
| `static_cam.mp4` | 1 | "static" |
| `dynamic.mp4` | 3 | "dynamic" alone |
| `company_static.mp4` | **2** | caution: "com**pan**y" contains "pan", which is checked before "static" |

The last row is a quirk of substring matching: words like *company*, *Japan* or *panel* count as "pan". It only matters for files without an explicit `phaseN`, and `--phase` overrides it.

---

## 4. `process_single_video(video, output, forced_phase)` (`run_all.py:63-83`)

```python
phase = forced_phase or guess_phase(video.name)     # --phase wins; None → guess from the name
if phase is None:
    safe_print(f"[SKIPPED] {video.name}: phase not found, use --phase")
    return False
safe_print(f"[STARTED] {video.name} -> phase {phase}")
try:
    PHASES[phase](video, output)                    # run the phase (writes the PNGs)
    return True
except Exception as error:
    safe_print(f"[FAILED] {video.name}: {error}")
    return False
```

- `forced_phase or …`: `--phase` can only be 1, 2 or 3 (never 0, which is falsy), so `or` is safe here.
- **Errors are caught per video**: one corrupt video does not stop the batch. The function returns `True` or `False` instead of raising.

---

## 5. `main()` (`run_all.py:86-190`)

### 5.1 Arguments (`run_all.py:87-122`)

| Argument | Default | Notes |
| --- | --- | --- |
| `input` (positional, optional: `nargs="?"`) | `videos` | folder of videos |
| `output` (positional, optional) | `outputs` | results folder |
| `--phase` | none | `type=int, choices=[1, 2, 3]`: argparse rejects anything else |
| `--threads` | 12 | checked to be ≥ 1 with `parser.error`, which prints usage and exits |

### 5.2 Collecting the videos (`run_all.py:124-138`)

```python
in_dir = Path(args.input)
if not in_dir.is_dir(): raise SystemExit(f"Folder not found: {in_dir}")
videos = sorted(p for p in in_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
if not videos: raise SystemExit(f"No video found in {in_dir}")
Path(args.output).mkdir(parents=True, exist_ok=True)
```

- `iterdir()` is **not recursive**: only files directly in the folder. The README says to run the script once per folder.
- `p.suffix.lower()` accepts `.MP4` as well as `.mp4`.
- `raise SystemExit("message")` prints the message and exits with status 1.

### 5.3 Running in parallel (`run_all.py:149-181`)

```python
with ThreadPoolExecutor(max_workers=args.threads) as executor:
    futures = {executor.submit(process_single_video, video, args.output, args.phase): video
               for video in videos}
    for k, future in enumerate(as_completed(futures), start=1):
        video = futures[future]
        try:
            success = future.result()
        except Exception as error:
            safe_print(f"[ERROR] {video.name}: {error}")
            success = False
        if not success: failed.append(video.name)
        status = "DONE" if success else "FAILED"
        safe_print(f"[{k}/{total}] [{status}] {video.name} ({100 * k / total:.1f}%)")
```

- **`ThreadPoolExecutor`**: a pool of up to `max_workers` threads. `submit` schedules a call and immediately returns a **future**, a placeholder for the result.
- **The dictionary `{future: video}`** remembers which video each future belongs to.
- **`as_completed(futures)`** yields futures **in the order they finish**, not the order they were submitted, so progress is reported as soon as each video is done. `k` counts finished videos.
- `future.result()` returns the function's return value, or re-raises its exception. `process_single_video` already catches `Exception` around the phase call, so the `except` here is a second safety net for errors raised **outside** that inner `try` (in `guess_phase` or `safe_print`). In practice it should never trigger.
- The `with` block waits for all threads to finish before continuing.

#### Threads and Python's GIL

CPython has a **Global Interpreter Lock**: only one thread executes Python bytecode at a time. Threads still help here because **NumPy and OpenCV release the GIL** inside their heavy C/C++ routines (video decoding, warping, sorting, matching, template matching). While one thread is inside OpenCV, others can run. The speed-up is real but less than the number of threads. Note also that OpenCV already parallelises many functions internally, so 12 threads on top of that can oversubscribe the CPU.

#### Memory

Each video holds all its frames in RAM at once: about 155 MB for Phase 1, and roughly 370 MB of cylindrical frames for Phases 2–3, **plus** panoramas, masks and temporaries (Phase 3 also keeps up to ~50 full-canvas ghost layers). Twelve videos at once can need several GB. On a laptop, `--threads 2` to `4` is safer.

### 5.4 Summary and exit code (`run_all.py:183-190`)

```python
print(f"\nFinished: {total - len(failed)}/{total} videos processed, results in {args.output}/")
if failed:
    print("Failed:", ", ".join(sorted(failed)))
    raise SystemExit(1)              # non-zero exit status: scripts and CI can detect failure
```

---

## 6. Check yourself (with answers)

1. **How is the phase of a video determined?** `--phase` if given. Otherwise the regex `phase([123])(?!\d)` in the lower-cased name, then the keywords dynamic+pan → 3, pan → 2, static → 1, dynamic → 3.
2. **What does `(?!\d)` do?** It requires that no digit follows, so `phase12` does not count as phase 1.
3. **Why does a thread pool speed things up despite the GIL?** OpenCV and NumPy release the GIL in their heavy native code.
4. **What does `as_completed` change?** Results are processed in finishing order, so progress is reported live.
5. **What happens if one video fails?** Its exception is caught and printed, the others continue, and the script exits with status 1 at the end, listing the failures.
