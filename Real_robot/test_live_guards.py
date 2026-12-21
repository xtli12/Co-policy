"""Offline check of the fail-closed rules for real-robot dispatch.

No camera, cloud call, robot SDK, or trained weights are needed:
    python test_live_guards.py

Defaults are dry runs: the performer and the creator start in dry-run mode, and
a missing checkpoint is an error unless an untrained stand-in is requested
explicitly. With a live robot, a phrase is dispatched only if every planned
note has a trained checkpoint and a camera frame is read before each strike.
A motion command that the controller does not accept (any return code other
than 0) stops the phrase and disables further dispatch.
"""

import inspect
import json
import sys
import tempfile
import types

import numpy as np

import music_creation
from music_creation import (
    ConstrainedMusicPlanner,
    GaussianMixtureVisuomotorPolicy,
    LiveDispatchRefused,
    RoboticMusicPerformer,
    StrikeDispatchError,
    VLMMusicCreator,
    _is_valid_live_frame,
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


def _solid(colour):
    """A frame in which every pixel has the same colour."""
    return np.tile(np.array(colour, dtype=np.uint8), (48, 64, 1))


class _FakeArm:
    """Stand-in for the vendor SDK arm object: records motion commands and returns scripted codes."""

    instances = []
    codes = []  # return values of the next rm_movej calls, shared by both arms; 0 once used up

    def __init__(self, mode):
        self.moves = []
        _FakeArm.instances.append(self)

    def rm_create_robot_arm(self, ip, port):
        return types.SimpleNamespace(id=len(_FakeArm.instances))

    def rm_set_arm_max_line_speed(self, speed):
        return 0

    def rm_set_arm_max_line_acc(self, acc):
        return 0

    def rm_movej(self, joint, v, r, connect, block):
        self.moves.append((list(joint), v, r, connect, block))
        return _FakeArm.codes.pop(0) if _FakeArm.codes else 0


def _live_performer(codes=()):
    """A live performer wired to two fake arms (the SDK must already be replaced by ``_FakeArm``)."""
    _FakeArm.instances = []
    _FakeArm.codes = list(codes)
    performer = RoboticMusicPerformer(dry_run=False)
    return performer, sum(len(arm.moves) for arm in _FakeArm.instances)


def _moves():
    return sum(len(arm.moves) for arm in _FakeArm.instances)


def _dispatch_error(fn):
    try:
        fn()
    except StrikeDispatchError as exc:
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

    # --- defaults are dry runs ------------------------------------------------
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
        "solid red frame": _solid([255, 0, 0]),
        "solid colour frame": _solid([14, 65, 90]),
    }
    for label, frame in bad_frames.items():
        c = _creator(_LiveRobot(), _Policy())
        msg = _refused(lambda: c.perform_music(NOTES, tempo_bpm=108, frame_provider=_camera(bad_at=3, bad_frame=frame)))
        check(f"live, {label} before note 3: refused", msg is not None and "note 3/8" in msg)
        check(f"live, {label} before note 3: strikes sent", (c.robot.sent, c.gmp_policy.calls), (2, 2))

    one_channel = np.zeros((48, 64, 3), dtype=np.uint8)
    one_channel[..., 1] = np.arange(64, dtype=np.uint8)
    check("frame that varies in one channel only: valid", _is_valid_live_frame(one_channel))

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

    # --- controller return codes (fake SDK, no network) -----------------------
    sdk = (music_creation.RoboticArm, music_creation.rm_thread_mode_e)
    music_creation.RoboticArm = _FakeArm
    music_creation.rm_thread_mode_e = types.SimpleNamespace(RM_TRIPLE_MODE_E=2)
    try:
        performer, _ = _live_performer()
        check("fake SDK: performer is live with two arms", (performer.dry_run, len(_FakeArm.instances)), (False, 2))
        performer.execute_note([0.0] * 6, arm="left")
        check("accepted strike: three motion commands sent", _moves(), 3)
        check("accepted strike: return codes logged", performer.command_log[-1]["return_codes"], [0, 0, 0])
        check("accepted strike: no fault", performer.fault, None)

        performer, _ = _live_performer(codes=[0, -1])
        msg = _dispatch_error(lambda: performer.execute_note([0.0] * 6, arm="right"))
        check("rejected strike segment: error raised", msg is not None and "returned -1" in msg)
        check("rejected strike segment: return segment not sent", _moves(), 2)
        check("rejected strike segment: return codes logged", performer.command_log[-1]["return_codes"], [0, -1])
        msg = _dispatch_error(lambda: performer.execute_note([0.0] * 6, arm="left"))
        check("after a rejected command: later strike refused on either arm", msg is not None and "disabled" in msg)
        check("after a rejected command: nothing more sent", _moves(), 2)

        for label, value in (("None", None), ("True", True), ("a positive code", 1)):
            performer, _ = _live_performer(codes=[value])
            msg = _dispatch_error(lambda: performer.execute_note([0.0] * 6, arm="left"))
            check(f"return value {label}: treated as not accepted", (msg is not None, _moves()), (True, 1))

        performer, _ = _live_performer(codes=[0] * 6 + [1])
        c = _creator(performer, _Policy())
        msg = _dispatch_error(lambda: c.perform_music(NOTES, tempo_bpm=108, frame_provider=_camera()))
        check("phrase: rejected command at note 3 stops the phrase", msg is not None and c.gmp_policy.calls == 3)
        check("phrase: motion commands sent before the stop", _moves(), 7)
        reply = c.process_music_creation("Please accompany my melody.", frame_provider=_camera())
        check("phrase after a rejected command: failure reported", reply.startswith("Music creation failed"))
        check("phrase after a rejected command: nothing more sent", _moves(), 7)
    finally:
        music_creation.RoboticArm, music_creation.rm_thread_mode_e = sdk

    if failures:
        print(f"\n{len(failures)} check(s) FAILED")
        sys.exit(1)
    print("\nAll live-dispatch guard checks passed.")


if __name__ == "__main__":
    run()
