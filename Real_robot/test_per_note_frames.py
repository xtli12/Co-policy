"""Offline check of the image input used by the per-note execution loop.

No camera, cloud call, robot SDK, or trained weights are needed:
    python test_per_note_frames.py

Default (offline dry run): one image is reused for the whole phrase.
With ``frame_provider``: a fresh frame is requested before every note, both via
``perform_music`` and via the end-to-end ``process_music_creation`` entry point.
"""

import json
import sys

import numpy as np

import music_creation
from music_creation import ConstrainedMusicPlanner, VLMMusicCreator

NOTES = [60, 64, 60, 71, 67, 69, 64, 67]  # duet accompaniment example (4 left-arm, 4 right-arm strikes)
PLAN = json.dumps(
    {
        "intent": "create",
        "style": "peaceful",
        "tempo": 108,
        "human_seed": [64, 67, 69, 67, 64, 62, 67, 60],
        "robot_role": "accompaniment",
        "available_notes": [60, 62, 64, 65, 67, 69, 71],
        "robot_notes": NOTES,
    }
)


class _Policy:
    def __init__(self):
        self.frames = []

    def predict_action(self, image, note, arm=None):
        self.frames.append(float(np.asarray(image).mean()))
        return [0.0] * 6


class _Robot:
    dry_run = True  # offline stub: the live-dispatch guards of perform_music do not apply

    def __init__(self):
        self.sent = {"left": 0, "right": 0}

    def execute_note(self, joint_angles, arm=None):
        self.sent[arm] += 1


class _Conversation:
    def interact_raw(self, user_input, user_image=None, use_history=True):
        return PLAN


def _creator():
    creator = object.__new__(VLMMusicCreator)
    creator.conversation = _Conversation()
    creator.planner = ConstrainedMusicPlanner()
    creator.gmp_policy = _Policy()
    creator.robot = _Robot()
    creator.use_anchors, creator.top_m = False, 0
    return creator


def _camera():
    """Stand-in camera: every read returns a different frame."""
    counter = iter(range(1, 10_000))
    return lambda: np.full((480, 640, 3), next(counter), dtype=np.uint8)


def run():
    music_creation.time.sleep = lambda seconds: None  # no real-time pacing in the test
    failures = []

    def check(name, got, want):
        ok = got == want
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {got}")
        if not ok:
            failures.append(name)

    c = _creator()
    c.perform_music(NOTES, tempo_bpm=108)
    check("default: policy evaluations", len(c.gmp_policy.frames), len(NOTES))
    check("default: distinct input images", len(set(c.gmp_policy.frames)), 1)
    check("default: per-arm dispatch", c.robot.sent, {"left": 4, "right": 4})

    c = _creator()
    c.perform_music(NOTES, tempo_bpm=108, frame_provider=_camera())
    check("frame_provider: distinct input images", len(set(c.gmp_policy.frames)), len(NOTES))
    check("frame_provider: frames in capture order", c.gmp_policy.frames, [float(i) for i in range(1, len(NOTES) + 1)])

    c = _creator()
    c.process_music_creation("Please accompany my melody.")
    check("end-to-end default: distinct input images", len(set(c.gmp_policy.frames)), 1)

    c = _creator()
    c.process_music_creation("Please accompany my melody.", frame_provider=_camera())
    check("end-to-end frame_provider: policy evaluations", len(c.gmp_policy.frames), len(NOTES))
    check("end-to-end frame_provider: distinct input images", len(set(c.gmp_policy.frames)), len(NOTES))
    check("end-to-end frame_provider: per-arm dispatch", c.robot.sent, {"left": 4, "right": 4})

    if failures:
        print(f"\n{len(failures)} check(s) FAILED")
        sys.exit(1)
    print("\nAll per-note frame checks passed.")


if __name__ == "__main__":
    run()
