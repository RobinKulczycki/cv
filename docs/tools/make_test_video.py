"""
Make synthetic panning videos from an existing panorama, to illustrate Phases 2 and 3.

The panorama is treated as a cylindrical "world" seen from its centre. A virtual phone
camera (pinhole, real perspective) rotates inside it: three sweeps, a little hand wobble
(tilt and roll), automatic exposure drift and sensor noise. The dynamic version adds
three walking figures. The camera path is saved so plots can show the ground truth.

Usage:
    python3 docs/tools/make_test_video.py outputs/group_5_phase2_pan_outdoor_panorama.png out_dir
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

FPS = 30
FRAME_W, FRAME_H = 640, 360
FOCAL = 700.0            # focal length of the virtual camera (pixels): 49° x 29° field of view
WORLD_FOCAL = 768.0      # focal length the panorama's cylinder is assumed to have
# camera yaw keyframes, in panorama pixels: (time in s, horizontal position of the view centre)
PATH = [(0, 420), (10, 1560), (19, 520), (26, 1250)]


def ease(a, b, s):
    return a + (b - a) * (1 - np.cos(np.pi * s)) / 2


def camera_at(t):
    """Yaw (panorama px), tilt (panorama px) and roll (radians) at time t."""
    for (t0, x0), (t1, x1) in zip(PATH, PATH[1:]):
        if t <= t1:
            yaw = ease(x0, x1, (t - t0) / (t1 - t0))
            break
    tilt = 7 * np.sin(2 * np.pi * t / 3.7) + 3 * np.sin(2 * np.pi * t / 1.3)
    roll = np.radians(0.6 * np.sin(2 * np.pi * t / 4.9))
    return yaw, tilt, roll


def render(world, yaw, tilt, roll):
    """Perspective view of the cylindrical world for a camera looking at `yaw`."""
    h, w = FRAME_H, FRAME_W
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) - w / 2, np.arange(h, dtype=np.float32) - h / 2)
    c, s = np.cos(roll), np.sin(roll)
    xr, yr = c * x - s * y, s * x + c * y
    theta = np.arctan(xr / FOCAL)
    map_x = (yaw + WORLD_FOCAL * theta).astype(np.float32)
    map_y = (world.shape[0] / 2 + tilt + WORLD_FOCAL * yr / np.sqrt(xr ** 2 + FOCAL ** 2)).astype(np.float32)
    return cv2.remap(world, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


PEOPLE = [  # shirt colour (BGR), start x, end x, feet y, height (all in panorama pixels)
    ((40, 40, 210), 250, 1350, 385, 120),
    ((200, 90, 30), 1400, 300, 360, 100),
    ((30, 200, 230), 700, 1150, 395, 125),
]


def draw_person(img, x, feet, height, shirt, phase):
    """A simple walking figure: head, torso, swinging legs and arms."""
    u = height / 7.0
    head = (int(x), int(feet - 6.4 * u))
    cv2.circle(img, head, int(0.6 * u), (120, 160, 205), -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(x), int(feet - 4.3 * u)), (int(0.9 * u), int(1.7 * u)), 0, 0, 360, shirt, -1, cv2.LINE_AA)
    swing = np.sin(phase) * 0.9 * u
    for sign in (-1, 1):
        cv2.line(img, (int(x), int(feet - 2.7 * u)), (int(x + sign * swing), int(feet)), (45, 40, 40),
                 max(2, int(0.55 * u)), cv2.LINE_AA)
        cv2.line(img, (int(x), int(feet - 5.2 * u)), (int(x - sign * swing * 0.8), int(feet - 3.2 * u)), shirt,
                 max(2, int(0.35 * u)), cv2.LINE_AA)


def world_at(world, t, duration):
    img = world.copy()
    for shirt, x0, x1, feet, height in PEOPLE:
        x = x0 + (x1 - x0) * t / duration
        draw_person(img, x, feet, height, shirt, phase=t * 7.0)
    return img


def make(world, path, dynamic, rng):
    duration = PATH[-1][0]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (FRAME_W, FRAME_H))
    truth = []
    for i in range(int(duration * FPS)):
        t = i / FPS
        yaw, tilt, roll = camera_at(t)
        scene = world_at(world, t, duration) if dynamic else world
        frame = render(scene, yaw, tilt, roll).astype(np.float32)
        frame *= 1 + 0.12 * np.sin(2 * np.pi * t / 11)            # auto-exposure drift
        frame += rng.normal(0, 2.0, frame.shape)                    # sensor noise
        writer.write(np.clip(frame, 0, 255).astype(np.uint8))
        truth.append((t, yaw, tilt, roll))
    writer.release()
    return np.array(truth)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panorama")
    parser.add_argument("out_dir")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    world = cv2.imread(args.panorama)
    rng = np.random.default_rng(0)
    truth = make(world, out / "synthetic_phase2_pan.mp4", False, rng)
    make(world, out / "synthetic_phase3_pan_dynamic.mp4", True, rng)
    np.save(out / "camera_truth.npy", truth)
    cv2.imwrite(str(out / "world.png"), world)
    print("videos written to", out)


if __name__ == "__main__":
    main()
