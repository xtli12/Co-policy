"""Offline check of the speech-loop entry point (co_policy_main.py).

Only the standard library is needed for the checks in this file: no API key,
network, microphone, camera, robot SDK, trained weights, or installed package.
    python test_entry_point.py

Checked here: ``--help`` runs before any dependency is installed; ``--check``
and a start that lacks its prerequisites report instead of failing with a
traceback; a request that contains a stop
word is never routed to music creation; a music request is planned once and
reported as a dry run; a non-music request gets a fixed reply when the
optional chat modules (``prompts``, ``gss_framework``) are absent; and
``handler_chat`` imports without them and opens no camera for text-only chat.
"""

import importlib
import os
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))

CREATED = "Created and performed a constrained co-creative response at 108.0 BPM with 8 notes: [60, 64, 60, 71, 67, 69, 64, 67]"
GREETING = "Hello! I'm ready to create music with you."
GOODBYE = "Goodbye! It was wonderful creating music together."


class _Robot:
    def __init__(self, dry_run=True):
        self.dry_run = dry_run


class _Creator:
    """Stand-in for VLMMusicCreator: records every planning request."""

    def __init__(self, reply=CREATED, dry_run=True):
        self.robot = _Robot(dry_run)
        self.reply = reply
        self.requests = []
        self.speech_handler = None

    def process_music_creation(self, text, frame_provider=None):
        self.requests.append((text, frame_provider))
        return self.reply


class _Speech:
    """Stand-in speech client: scripted recognition results; records what is spoken."""

    def __init__(self, heard=()):
        self.heard = list(heard)
        self.spoken = []
        self.files = []

    def _next(self):
        if not self.heard:
            raise KeyboardInterrupt  # end of the script: leaves the loop
        return self.heard.pop(0)

    def record_audio(self):
        return "recorded.wav"

    def recognize_speech(self, audio_path):
        return self._next()

    def recognize_audio(self):
        return self._next()

    def generate_audio(self, text):
        self.spoken.append(text)
        handle, path = tempfile.mkstemp(suffix=".mp3")
        os.close(handle)
        self.files.append(path)
        return path

    def play_audio(self, audio_file):
        pass

    def cleanup(self):
        for path in self.files:
            if os.path.exists(path):
                os.remove(path)


class _Camera:
    def read_frame(self):
        return None


class _Chat:
    """Stand-in for an installed chat handler."""

    def __init__(self):
        self.calls = []

    def chat(self, query, use_image=True, use_history=True):
        self.calls.append((query, use_image, use_history))
        return "chat reply"


class _Conversation:
    def __init__(self):
        self.requests = []

    def interact(self, user_input, user_image=None, use_history=True):
        self.requests.append((user_input, user_image, use_history))
        return iter(["Hi there.", "END"])


class _MustNotBeBuilt:
    def __init__(self, *args, **kwargs):
        raise AssertionError("a cloud, speech, or camera client was constructed during an offline test")


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


def _cli(*args, isolated=False):
    """Run the entry point in a fresh interpreter; ``isolated`` hides every installed package (-S)."""
    command = [sys.executable] + (["-S"] if isolated else []) + ["co_policy_main.py", *args]
    done = subprocess.run(command, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    return done.returncode, done.stdout, done.stderr


def run():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")  # the Chinese test phrases print on any console
    failures = []

    def check(name, got, want=True):
        ok = got == want
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {got}")
        if not ok:
            failures.append(name)

    # --- command line: usable before anything is installed --------------------
    code, out, err = _cli("--help", isolated=True)
    check("--help without installed packages: exit code", code, 0)
    check("--help lists the three options", [flag for flag in ("--live-robot", "--camera-index", "--check") if flag not in out], [])
    check("--help: no traceback", "Traceback" in err, False)

    for label, isolated in (("without installed packages", True), ("in this environment", False)):
        code, out, err = _cli("--check", isolated=isolated)
        ready = "[ok]       music pipeline modules import" in out
        hint = "pip install -r requirements_music.txt" in out
        check(f"--check {label}: reports instead of failing", ("Traceback" in err, code in (0, 1)), (False, True))
        check(f"--check {label}: exit code matches the report", (code == 0, code == 1), (ready, hint and not ready))

    # With no installed package the loop cannot start; it must say so in one line (no speech,
    # network, or camera module can even be imported in this run).
    with tempfile.TemporaryDirectory() as empty_dir:
        done = subprocess.run([sys.executable, "-S", os.path.join(HERE, "co_policy_main.py")], cwd=empty_dir,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    check("start without installed packages: exit code 1, reason and hint, no traceback",
          (done.returncode, "Could not start the Co-policy loop" in done.stdout, "--check" in done.stdout, "Traceback" in done.stderr),
          (1, True, True, False))

    # --- routing (stand-ins; nothing is imported beyond the standard library) --
    sys.path.insert(0, HERE)
    import co_policy_main
    from co_policy_main import CoPolicyFramework

    co_policy_main.time.sleep = lambda seconds: None

    class _NoConfiguration:
        def __init__(self, **kwargs):
            raise FileNotFoundError("speech_recognition_v2/configs.yaml")

    built = co_policy_main.CoPolicyFramework
    co_policy_main.CoPolicyFramework = _NoConfiguration
    try:
        code = co_policy_main.main([])
    finally:
        co_policy_main.CoPolicyFramework = built
    check("start without the configuration file: exit code 1 instead of a traceback", code, 1)

    creator, speech = _Creator(), _Speech()
    framework = CoPolicyFramework(music_creator=creator, speech_handler=speech)
    loaded = [name for name in ("music_creation", "handler_camera", "handler_chat", "torch", "cv2") if name in sys.modules]
    check("framework built from stand-ins: pipeline modules imported", loaded, [])
    check("default mode: dry run, no camera", (framework.live_robot, framework.camera, framework.frame_provider), (False, None, None))

    judged = {text: framework.judge_voc(text) for text in ("stop the music", "停止音乐", "Goodbye", "hello", "play a melody", "what time is it", "", None)}
    check("judge_voc: stop words win over wake and music words", [judged["stop the music"], judged["停止音乐"], judged["Goodbye"]], [2, 2, 2])
    check("judge_voc: wake, music, other, empty", [judged["hello"], judged["play a melody"], judged["what time is it"], judged[""], judged[None]], [1, 3, 0, 0, 0])

    for text in ("stop the music", "停止音乐", "Please stop playing music"):
        reply = framework.process_music_command(text)
        check(f"stop request {text!r}: fixed reply, nothing planned", (reply, len(creator.requests)), (framework.STOPPED_REPLY, 0))

    reply = framework.process_music_command("Please create a happy melody")
    check("music request: planned once, text forwarded, no frame callback", creator.requests, [("Please create a happy melody", None)])
    check("music request in dry-run mode: reported as a dry run", reply.startswith("Dry run only, no robot motion."))

    failing = _Creator(reply="Music creation failed: no valid camera frame before note 3/8")
    reply = CoPolicyFramework(music_creator=failing, speech_handler=speech).process_music_command("play music")
    check("failed creation: reported as not performed", reply.startswith("I could not perform the music."))

    camera, live_creator = _Camera(), _Creator(dry_run=False)
    live = CoPolicyFramework(live_robot=True, music_creator=live_creator, speech_handler=speech, camera=camera)
    reply = live.process_music_command("play music")
    check("live mode: frames come from the camera that was passed in", live_creator.requests[-1][1] == camera.read_frame)
    check("live mode: performance reported", reply.startswith("I've created and performed"))
    check("live mode: stop request still plans nothing", (live.process_music_command("stop the music"), len(live_creator.requests)), (live.STOPPED_REPLY, 1))

    # --- optional general chat ------------------------------------------------
    _module("handler_api", QwenVLConversation=_MustNotBeBuilt)
    _module("handler_speech", SpeechHandler=_MustNotBeBuilt)
    _module("handler_camera", CameraHandler=_MustNotBeBuilt)
    sys.modules["prompts"] = None        # importing these two raises ImportError,
    sys.modules["gss_framework"] = None  # as on a machine that has only this repository

    creator = _Creator()
    framework = CoPolicyFramework(music_creator=creator, speech_handler=speech)
    reply = framework.process_music_command("What time is it?")
    check("non-music request without chat modules: fixed reply", reply, framework.MUSIC_ONLY_REPLY)
    check("non-music request without chat modules: nothing planned", len(creator.requests), 0)
    check("missing chat modules: reason kept", "prompts" in (framework._chat_error or ""))
    check("second non-music request: same reply", framework.process_music_command("Tell me a joke"), framework.MUSIC_ONLY_REPLY)

    import handler_chat
    check("handler_chat imports without prompts and gss_framework", (handler_chat.MAIN_PROMPT, handler_chat.process_gss_instruction), (None, None))
    try:
        handler_chat.ChatHandler()
        message = None
    except ImportError as exc:
        message = str(exc)
    check("ChatHandler without prompts: clear ImportError", message is not None and "prompts" in message)

    installed = _Chat()
    framework = CoPolicyFramework(music_creator=creator, speech_handler=speech, chat_handler=installed)
    reply = framework.process_music_command("What time is it?")
    check("non-music request with a chat handler: answered by it, without an image in a dry run", (reply, installed.calls), ("chat reply", [("What time is it?", False, False)]))

    _module("prompts", MAIN_PROMPT="{memorys}|{questions}", MEMORYS="memory")
    importlib.reload(handler_chat)
    conversation = _Conversation()
    handler = handler_chat.ChatHandler(conversation=conversation, speech_handler=speech)
    check("ChatHandler with prompts: built without a camera or a second speech client", (handler._camera_handler, handler.speech_handler is speech), (None, True))
    reply = handler.chat("hello", use_image=False, use_history=False)
    check("text-only chat: reply returned", reply, "Hi there.")
    check("text-only chat: prompt built, no image, no camera opened", (conversation.requests, handler._camera_handler), ([("memory|hello", None, False)], None))

    # --- scripted loop --------------------------------------------------------
    creator = _Creator()
    script = _Speech(heard=["hello", "", "Please create a happy melody", "stop the music", "hello", "停止音乐"])
    CoPolicyFramework(music_creator=creator, speech_handler=script).run()
    check("loop: one planning request for six utterances", [text for text, _ in creator.requests], ["Please create a happy melody"])
    check("loop: spoken replies", script.spoken, [GREETING, "Dry run only, no robot motion. " + CREATED, GOODBYE, GREETING, GOODBYE])

    for client in (speech, script):
        client.cleanup()

    if failures:
        print(f"\n{len(failures)} check(s) FAILED")
        sys.exit(1)
    print("\nAll entry-point checks passed.")


if __name__ == "__main__":
    run()
