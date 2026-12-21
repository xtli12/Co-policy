"""Speech-driven Co-policy loop (dry run unless --live-robot is given).

Only the standard library is imported at module level, so ``--help`` and
``--check`` work before any dependency is installed. The speech, planning, and
policy modules are imported when the framework is constructed.
"""

import argparse
import time


class CoPolicyFramework:
    """Main Co-policy framework integrating VLM planning and GMP execution.

    Dry run by default: the planner runs, strike commands are only logged, and
    no robot or camera is contacted. A dry run is not offline: speech
    recognition, speech synthesis, and the planner are cloud services, and the
    loop uses the microphone and the speaker. ``live_robot=True`` connects the two arm
    controllers and opens the camera; a phrase is then dispatched only if every
    planned note has a trained checkpoint and the camera returns a valid frame
    before each strike (see ``VLMMusicCreator.perform_music``).

    This entry point forwards the recognised text only. It does not record
    seed notes and does not carry the seed of an earlier request into a later
    one, so it does not reproduce the seed-based style change shown in the
    demonstration video.

    A request that contains a stop word ends the session before anything is
    planned, even when it also contains a music keyword ("stop the music").
    The loop does not listen while a phrase is being played, so a spoken stop
    cannot interrupt strikes that were already dispatched.
    """

    # Reply to a non-music request when the optional chat modules are not installed.
    MUSIC_ONLY_REPLY = "I can only help with music requests in this demonstration."
    STOPPED_REPLY = "Stopped. No music was created."

    def __init__(
        self,
        live_robot: bool = False,
        camera_index: int = 0,
        music_creator=None,
        speech_handler=None,
        chat_handler=None,
        camera=None,
    ):
        self.live_robot = bool(live_robot)
        self.camera = camera
        self.frame_provider = None
        if self.live_robot:
            # Open the camera first: without live frames the arms are never connected.
            if self.camera is None:
                from handler_camera import CameraHandler
                self.camera = CameraHandler(camera_index=camera_index)
            self.frame_provider = self.camera.read_frame
        if music_creator is None:
            from music_creation import VLMMusicCreator
            music_creator = VLMMusicCreator(dry_run_robot=not self.live_robot)
        self.music_creator = music_creator
        # One speech client (recognition, synthesis, playback) serves the whole loop.
        self.speech_handler = speech_handler if speech_handler is not None else self.music_creator.speech_handler
        # The general-chat handler is optional and is built on first use (see _general_chat).
        self.chat_handler = chat_handler
        self._chat_error = None
        if self.live_robot and self.music_creator.robot.dry_run:
            print("Live robot requested, but the robot SDK is unavailable: staying in dry-run mode.")

        # Stop, wake, and music vocabulary (English and Chinese)
        self.end_vocs = ['goodbye', 'bye', 'stop', '再见', '停止']
        self.wake_vocs = ['hello', 'music', 'create', '你好', '音乐', '创作']
        self.music_keywords = [
            'create', 'play', 'music', 'melody', 'song',
            'energetic', 'peaceful', 'dramatic', 'joyful',
            '音乐', '创作', '演奏', '欢快', '平静', '激昂', '戏剧', '伴奏',
        ]

    def is_stop_request(self, text) -> bool:
        """True when the text contains a stop word; checked before every other keyword."""
        text_lower = (text or "").lower()
        return any(end_word in text_lower for end_word in self.end_vocs)

    def judge_voc(self, text) -> int:
        """Judge voice command type: 2=end, 1=wake, 3=music, 0=other.

        Stop words are checked first, so "stop the music" is an end request
        although it also contains a wake word and a music keyword.
        """
        text_lower = (text or "").lower()

        if self.is_stop_request(text_lower):
            return 2

        for wake_word in self.wake_vocs:
            if wake_word in text_lower:
                return 1

        for music_word in self.music_keywords:
            if music_word in text_lower:
                return 3

        return 0

    def detect_wake(self) -> bool:
        """Detect wake word for system activation"""
        while True:
            audio_path = self.speech_handler.record_audio()
            text = self.speech_handler.recognize_speech(audio_path)
            print(f'Recognition result: {text}')

            voc_type = self.judge_voc(text)
            if voc_type == 1:  # Wake word detected
                self.speech_handler.play_audio('speech_recognition_v2/assets/di_start.mp3')
                return True
            else:
                time.sleep(0.5)

    def _general_chat(self, text: str) -> str:
        """Answer a non-music request with the optional chat handler, if its modules are installed.

        ``handler_chat`` belongs to a general assistant and needs modules that
        are not part of this repository (``prompts``, ``gss_framework``).
        Without them the loop stays usable for music requests. An image is
        attached only when the loop already owns a camera (live mode), so a
        dry run never opens one.
        """
        if self.chat_handler is None and self._chat_error is None:
            try:
                from handler_chat import ChatHandler
                self.chat_handler = ChatHandler(speech_handler=self.speech_handler, camera_handler=self.camera)
            except Exception as exc:
                self._chat_error = str(exc)
                print(f"General chat is unavailable: {exc}")
        if self.chat_handler is None:
            return self.MUSIC_ONLY_REPLY
        return self.chat_handler.chat(text, use_image=self.camera is not None, use_history=False)

    def process_music_command(self, text: str) -> str:
        """Route one recognised request: stop, music creation, or the optional general chat."""
        if self.is_stop_request(text):
            # Stop intent first: nothing is planned or dispatched for this request.
            return self.STOPPED_REPLY
        try:
            # Check if it's a music creation request
            if any(keyword in (text or "").lower() for keyword in ['create', 'play', 'music', '音乐', '创作', '演奏', '伴奏']):
                print(f"Processing music command: {text}")

                # Use semantic anchors, constrained planning, and GMP execution
                result = self.music_creator.process_music_creation(text, frame_provider=self.frame_provider)

                # Generate speech response
                if not result.startswith("Created and performed"):
                    return f"I could not perform the music. {result}"
                if self.music_creator.robot.dry_run:
                    return f"Dry run only, no robot motion. {result}"
                response = f"I've created and performed the music as requested. {result}"
                return response
            else:
                # Optional general chat for non-music commands
                return self._general_chat(text)

        except Exception as e:
            print(f"Error processing music command: {e}")
            return "Sorry, I encountered an error while creating the music."

    def run(self):
        """Main execution loop for the deployed Co-policy pipeline."""
        print("Co-policy Framework Started!")
        print("Say 'hello', 'music', or 'create' to wake up the system")

        begin_chat = False

        while True:
            try:
                if not begin_chat:
                    # Wait for wake word
                    if self.detect_wake():
                        text = 'Hello! I\'m ready to create music with you.'
                        begin_chat = True
                        print(text)
                        # Play greeting
                        audio_file = self.speech_handler.generate_audio(text)
                        self.speech_handler.play_audio(audio_file)
                else:
                    # Listen for user command
                    text = self.speech_handler.recognize_audio()
                    print(f"User said: {text}")
                    if not text:
                        continue

                    voc_type = self.judge_voc(text)

                    if voc_type == 2:  # End conversation; checked before any music routing
                        text = 'Goodbye! It was wonderful creating music together.'
                        begin_chat = False
                        print(text)
                        # Play goodbye
                        audio_file = self.speech_handler.generate_audio(text)
                        self.speech_handler.play_audio(audio_file)
                        continue

                    # Process command (music or regular chat)
                    response = self.process_music_command(text)
                    print(f'System response: {response}')

                    # Generate and play audio response
                    if response:
                        audio_file = self.speech_handler.generate_audio(response)
                        self.speech_handler.play_audio(audio_file)

            except KeyboardInterrupt:
                print("\nShutting down Co-policy Framework...")
                break
            except Exception as e:
                print(f"Error in main loop: {e}")
                time.sleep(1)


def run_check() -> int:
    """Report what this machine can run. Opens no microphone, camera, network connection, or robot.

    Run it from this directory, like the loop itself (configuration and
    checkpoint paths are relative). Returns 0 when the music pipeline modules
    import, which is what the offline tests and the dry run need.
    """
    import importlib
    import os

    print("Co-policy entry-point check (nothing is recorded, sent, or moved)")
    try:
        music_creation = importlib.import_module("music_creation")
    except Exception as exc:
        print(f"[missing]  music pipeline modules: {exc}")
        print("           install the dependencies with: pip install -r requirements_music.txt")
        return 1
    print("[ok]       music pipeline modules import (planner, policy, speech client)")

    config = os.path.join("speech_recognition_v2", "configs.yaml")
    if os.path.isfile(config):
        print(f"[ok]       {config} found (used by the speech loop and the planner)")
    else:
        print(f"[missing]  {config}: copy configs.example.yaml there and add the API keys; "
              "the speech loop and the planner need it, the offline tests do not")

    policy = music_creation.GaussianMixtureVisuomotorPolicy()
    notes = sorted(policy.note_models)
    found = len(notes) - len(policy.missing_checkpoints(notes))
    tag = "[ok]      " if found == len(notes) else "[missing] "
    print(f"{tag} trained checkpoints: {found} of {len(notes)} in {policy.model_dir} "
          "(none are shipped; a live robot needs one per planned note)")

    if music_creation.RoboticArm is None:
        print("[missing]  Realman robot SDK (Robotic_Arm): dry run only")
    else:
        print("[ok]       Realman robot SDK importable")

    absent = []
    for name in ("prompts", "gss_framework"):
        try:
            importlib.import_module(name)
        except Exception:
            absent.append(name)
    if absent:
        print(f"[optional] general chat: not available ({', '.join(absent)} not part of this repository); "
              "music requests are unaffected")
    else:
        print("[optional] general chat modules importable")

    print("Offline tests: python test_stream_json.py, test_per_note_frames.py, test_live_guards.py, test_entry_point.py")
    print("Dry-run speech loop (python co_policy_main.py): also needs the configuration file, network access, "
          "a microphone, and a speaker")
    return 0


def main(argv=None) -> int:
    """Entry point for Co-policy framework (dry run unless --live-robot is given)."""
    parser = argparse.ArgumentParser(
        description=(
            "Co-policy speech-driven music co-creation loop. Dry run by default: strike commands are only "
            "logged, and no robot or camera is contacted. The loop itself still needs the configuration "
            "file, network access, a microphone, and a speaker."
        )
    )
    parser.add_argument(
        "--live-robot",
        action="store_true",
        help="connect the two RM-65 controllers and the camera; without this flag strike commands are only logged",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV index of the egocentric camera")
    parser.add_argument(
        "--check",
        action="store_true",
        help="report which parts can run on this machine and exit; opens no microphone, camera, network connection, or robot",
    )
    args = parser.parse_args(argv)
    if args.check:
        return run_check()
    try:
        framework = CoPolicyFramework(live_robot=args.live_robot, camera_index=args.camera_index)
    except Exception as exc:
        # A missing package, configuration file, network connection, microphone, or camera ends up here.
        print(f"Could not start the Co-policy loop: {type(exc).__name__}: {exc}")
        print("Run `python co_policy_main.py --check` to see what is missing on this machine.")
        return 1
    framework.run()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
