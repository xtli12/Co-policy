"""Offline check of the fail-closed rules for real-robot dispatch.

No camera, cloud call, robot SDK, or trained weights are needed:
    python test_live_guards.py

Defaults are offline: the performer and the creator start in dry-run mode, and
a missing checkpoint is an error unless an untrained stand-in is requested
explicitly. With a live robot, a phrase is dispatched only if every planned
note has a trained checkpoint and a camera frame is read before each strike.
"""

import inspect
import json
import sys
import tempfile

import numpy as np

import music_creation
from music_creation import (
    ConstrainedMusicPlanner,
    GaussianMixtureVisuomotorPolicy,
    LiveDispatchRefused,
    RoboticMusicPerformer,
    VLMMusicCreator,
)

NOTES = [60, 64, 60, 71, 67, 69, 64, 67]
PLAN = json.dumps({"tempo": 108, "robot_notes": NOTES})


class _Policy:
    """Stand-in policy that reports which checkpoints are missing."""

    def __init__(self, missing=()):
        self.missing = list(missing)
        self.calls = 0

    def missing_checkpoints(self, notes):
        return list(self.missing)

    def predict_action(self, image, note, arm=None):
        self.calls += 1
        return [0.0] * 6


class _LiveRobot:
    dry_run = False

    def __init__(self):
        self.sent = 0

    def execute_note(self, joint_angles, arm=None):
        self.sent += 1


class _UnmarkedRobot:
    """A performer that does not say whether it is a dry run is treated as live."""

    def __init__(self):
        self.sent = 0

    def execute_note(self, joint_angles, arm=None):
        self.sent += 1


class _Conversation:
    def interact_raw(self, user_input, user_image=None, use_history=True):
        return PLAN


def _creator(robot, policy):
    creator = object.__new__(VLMMusicCreator)
    creator.conversation = _Conversation()
    creator.planner = ConstrainedMusicPlanner()
    creator.gmp_policy = policy
    creator.robot = robot
    creator.use_anchors, creator.top_m = False, 0
    return creator


def _camera(bad_at=None, bad_frame=None):
    """Stand-in camera: textured frames, except one bad read at call number ``bad_at`` (1-based)."""
    state = {"n": 0}
    base = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)

    def read():
        state["n"] += 1
        if bad_at is not None and state["n"] == bad_at:
            return bad_frame
        return base + np.uint8(state["n"])

    return read


def _refused(fn):
    try:
        fn()
    except LiveDispatchRefused as exc:
        return str(exc)
    return None


def run():
    music_creation.time.sleep = lambda seconds: None  # no real-time pacing in the test
    failures = []

    def check(name, got, want=True):
        ok = got == want
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {got}")
        if not ok:
            failures.append(name)

    # --- defaults are offline -------------------------------------------------
    check("performer default: dry_run argument", inspect.signature(RoboticMusicPerformer.__init__).parameters["dry_run"].default)
    check("creator default: dry_run_robot argument", inspect.signature(VLMMusicCreator.__init__).parameters["dry_run_robot"].default)
    performer = RoboticMusicPerformer()
    check("performer default: dry run", performer.dry_run)
    performer.execute_note([0.0] * 6, arm="left")
    check("performer default: command only logged", (len(performer.command_log), performer.arms["left"]), (1, None))

    # --- a missing checkpoint is an error, not an untrained network -----------
    with tempfile.TemporaryDirectory() as empty_dir:
        policy = GaussianMixtureVisuomotorPolicy(model_dir=empty_dir)
        check("policy default: allow_untrained", policy.allow_untrained, False)
        check("policy: missing checkpoints listed once per bell", len(policy.missing_checkpoints(NOTES)), 5)
        try:
            policy.load_model(60)
            raised = False
        except FileNotFoundError:
            raised = True
        check("policy default: missing checkpoint raises", raised)

        offline = GaussianMixtureVisuomotorPolicy(model_dir=empty_dir, allow_untrained=True)
        check("policy allow_untrained: stand-in is labelled", offline.load_model(60)[1], "untrained")
        offline.allow_untrained = False
        try:
            offline.load_model(60)
            raised = False
        except FileNotFoundError:
            raised = True
        check("policy: cached stand-in is not reused once it is no longer allowed", raised)

    # --- live dispatch --------------------------------------------------------
    c = _creator(_LiveRobot(), _Policy())
    msg = _refused(lambda: c.perform_music(NOTES, tempo_bpm=108))
    check("live without frame_provider: refused", msg is not None and "frame_provider" in msg)
    check("live without frame_provider: strikes sent", (c.robot.sent, c.gmp_policy.calls), (0, 0))

    c = _creator(_LiveRobot(), _Policy(missing=["models/C4_model.pth"]))
    msg = _refused(lambda: c.perform_music(NOTES, tempo_bpm=108, frame_provider=_camera()))
    check("live with a missing checkpoint: refused", msg is not None and "C4_model.pth" in msg)
    check("live with a missing checkpoint: strikes sent", (c.robot.sent, c.gmp_policy.calls), (0, 0))

    bad_frames = {
        "failed grab (None)": None,
        "blank frame": np.zeros((48, 64, 3), dtype=np.uint8),
        "wrong shape": np.arange(48 * 64, dtype=np.uint8).reshape(48, 64),
        "non-finite values": np.full((48, 64, 3), np.nan, dtype=np.float32),
    }
    for label, frame in bad_frames.items():
        c = _creator(_LiveRobot(), _Policy())
        msg = _refused(lambda: c.perform_music(NOTES, tempo_bpm=108, frame_provider=_camera(bad_at=3, bad_frame=frame)))
        check(f"live, {label} before note 3: refused", msg is not None and "note 3/8" in msg)
        check(f"live, {label} before note 3: strikes sent", (c.robot.sent, c.gmp_policy.calls), (2, 2))

    c = _creator(_LiveRobot(), _Policy())
    c.perform_music(NOTES, tempo_bpm=108, frame_provider=_camera())
    check("live with checkpoints and frames: strikes sent", c.robot.sent, len(NOTES))

    c = _creator(_UnmarkedRobot(), _Policy())
    msg = _refused(lambda: c.perform_music(NOTES, tempo_bpm=108))
    check("performer without a dry_run flag is treated as live", msg is not None and c.robot.sent == 0)

    c = _creator(_LiveRobot(), _Policy())
    reply = c.process_music_creation("Please accompany my melody.")
    check("end-to-end live without frame_provider: failure reported", reply.startswith("Music creation failed"))
    check("end-to-end live without frame_provider: strikes sent", c.robot.sent, 0)

    c = _creator(_LiveRobot(), _Policy())
    reply = c.process_music_creation("Please accompany my melody.", frame_provider=_camera())
    check("end-to-end live with checkpoints and frames: performed", reply.startswith("Created and performed"))
    check("end-to-end live with checkpoints and frames: strikes sent", c.robot.sent, len(NOTES))

    if failures:
        print(f"\n{len(failures)} check(s) FAILED")
        sys.exit(1)
    print("\nAll live-dispatch guard checks passed.")


if __name__ == "__main__":
    run()
