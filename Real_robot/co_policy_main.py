import argparse
import time
import numpy as np
from handler_chat import ChatHandler
from music_creation import VLMMusicCreator

class CoPolicyFramework:
    """Main Co-policy framework integrating VLM planning and GMP execution.

    Offline by default: the planner runs, strike commands are only logged, and
    no robot is contacted. ``live_robot=True`` connects the two arm
    controllers and opens the camera; a phrase is then dispatched only if every
    planned note has a trained checkpoint and the camera returns a valid frame
    before each strike (see ``VLMMusicCreator.perform_music``).

    This entry point forwards the recognised text only. It does not record
    seed notes and does not carry the seed of an earlier request into a later
    one, so it does not reproduce the seed-based style change shown in the
    demonstration video.
    """
    
    def __init__(self, live_robot: bool = False, camera_index: int = 0):
        self.chat_handler = ChatHandler()
        self.live_robot = bool(live_robot)
        self.camera = None
        self.frame_provider = None
        if self.live_robot:
            # Open the camera first: without live frames the arms are never connected.
            from handler_camera import CameraHandler
            self.camera = CameraHandler(camera_index=camera_index)
            self.frame_provider = self.camera.read_frame
        self.music_creator = VLMMusicCreator(dry_run_robot=not self.live_robot)
        if self.live_robot and self.music_creator.robot.dry_run:
            print("Live robot requested, but the robot SDK is unavailable: staying in dry-run mode.")
        
        # Wake and end vocabulary (English and Chinese)
        self.wake_vocs = ['hello', 'music', 'create', '你好', '音乐', '创作']
        self.end_vocs = ['goodbye', 'bye', 'stop', '再见', '停止']
        self.music_keywords = [
            'create', 'play', 'music', 'melody', 'song',
            'energetic', 'peaceful', 'dramatic', 'joyful',
            '音乐', '创作', '演奏', '欢快', '平静', '激昂', '戏剧', '伴奏',
        ]
    
    def judge_voc(self, text: str) -> int:
        """Judge voice command type: 1=wake, 2=end, 3=music, 0=other"""
        text_lower = text.lower()
        
        for wake_word in self.wake_vocs:
            if wake_word in text_lower:
                return 1
                
        for end_word in self.end_vocs:
            if end_word in text_lower:
                return 2
                
        for music_word in self.music_keywords:
            if music_word in text_lower:
                return 3
                
        return 0
    
    def detect_wake(self) -> bool:
        """Detect wake word for system activation"""
        while True:
            audio_path = self.chat_handler.speech_handler.record_audio()
            text = self.chat_handler.speech_handler.recognize_speech(audio_path)
            print(f'Recognition result: {text}')
            
            voc_type = self.judge_voc(text)
            if voc_type == 1:  # Wake word detected
                self.chat_handler.speech_handler.play_audio('speech_recognition_v2/assets/di_start.mp3')
                return True
            else:
                time.sleep(0.5)
    
    def process_music_command(self, text: str) -> str:
        """Process music creation commands through VLM"""
        try:
            # Check if it's a music creation request
            if any(keyword in text.lower() for keyword in ['create', 'play', 'music', '音乐', '创作', '演奏', '伴奏']):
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
                # Use regular chat handler for non-music commands
                return self.chat_handler.chat(text, use_history=False)
                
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
                        audio_file = self.chat_handler.speech_handler.generate_audio(text)
                        self.chat_handler.speech_handler.play_audio(audio_file)
                else:
                    # Listen for user command
                    text = self.chat_handler.recognize_audio()
                    print(f"User said: {text}")
                    
                    voc_type = self.judge_voc(text)
                    
                    if voc_type == 2:  # End conversation
                        text = 'Goodbye! It was wonderful creating music together.'
                        begin_chat = False
                        print(text)
                        # Play goodbye
                        audio_file = self.chat_handler.speech_handler.generate_audio(text)
                        self.chat_handler.speech_handler.play_audio(audio_file)
                        continue
                    
                    # Process command (music or regular chat)
                    response = self.process_music_command(text)
                    print(f'System response: {response}')
                    
                    # Generate and play audio response
                    if response:
                        audio_file = self.chat_handler.speech_handler.generate_audio(response)
                        self.chat_handler.speech_handler.play_audio(audio_file)
                        
            except KeyboardInterrupt:
                print("\nShutting down Co-policy Framework...")
                break
            except Exception as e:
                print(f"Error in main loop: {e}")
                time.sleep(1)

def main():
    """Entry point for Co-policy framework (offline dry run unless --live-robot is given)."""
    parser = argparse.ArgumentParser(description="Co-policy speech-driven music co-creation loop")
    parser.add_argument(
        "--live-robot",
        action="store_true",
        help="connect the two RM-65 controllers and the camera; without this flag strike commands are only logged",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV index of the egocentric camera")
    args = parser.parse_args()
    framework = CoPolicyFramework(live_robot=args.live_robot, camera_index=args.camera_index)
    framework.run()

if __name__ == '__main__':
    main()