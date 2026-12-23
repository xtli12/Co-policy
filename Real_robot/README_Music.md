# Co-policy Real-Robot Music Co-Creation

This directory contains the real-robot implementation skeleton for the paper's Co-policy framework. The code follows the current paper narrative: semantic intent grounding with pre-inference anchors, constrained musical variation, and single-pass Gaussian-Mixture Visuomotor Policy (GMP) execution.

## System Components

1. **Semantic anchors** (`semantic_anchors.json` / `semantic_anchors_schema_example.jsonl`): style, tempo, and robot-playability guardrails used before VLM inference. The paper's experiments queried a 200-entry JSON-L anchor bank with Top-3 cosine retrieval. `SemanticAnchorDB` re-implements that retrieval here: given a JSON-L bank (e.g., `semantic_anchors_200.jsonl`), `retrieve_top_k(..., top_k=3)` ranks anchors by cosine similarity over bilingual (English/Chinese) text, tempo, and seed pitch-contour features (no image features). Corpus `reference_notes` in JSON-L entries are used exclusively for retrieval indexing and are **never** injected into the VLM prompt. Because third-party score/audio corpora (Mutopia, GTZAN, GEMS) are not redistributed in this lightweight repository, `semantic_anchors.json` provides a 4-mood standalone demo preset alongside the JSON-L schema example (`semantic_anchors_schema_example.jsonl`).
2. **VLM planner** (`music_creation.py`): queries frozen `qwen-vl-plus` (no weight fine-tuning) to produce a structured JSON co-creation plan instead of unconstrained prose. Pass `use_anchors=True, top_m=3` for the anchored **A-Qwen** planner, or `use_anchors=False` / `top_m=0` for the unanchored **Qwen-VL** baseline (which directly bypasses anchor retrieval and omits all `Style anchor` and `Robot playability constraints` lines while keeping the identical JSON schema and C4-B4 pitch projection; this re-implements the Table 1 configuration and is not the archived experiment script, see below).
3. **Constrained music planner**: projects generated MIDI notes onto playable C4-B4 chime bells and keeps the response physically executable. If the VLM returns an empty note list, the planner returns `[]` cleanly rather than falling back to copying the human seed.
4. **GMP execution policy**: `GaussianMixtureVisuomotorPolicy` predicts executable six-DoF actions in one forward pass. The target note selects a bell-specific checkpoint (`C4_model.pth` ... `B4_model.pth`), and the network input is the camera image alone; the note sequence and the playability constraints are not network inputs. A trained GMP head outputs mixture weights, means, and per-dimension scales (diagonal covariance) over `K = 6` latent action modes for one six-dimensional joint target per strike, and the default decoding executes the mixture expectation (`selection="mode"` executes the mean of the highest-weight component instead). Older 6D GSA checkpoints are supported as a deterministic compatibility fallback. A missing checkpoint raises an error; only `allow_untrained=True`, meant for offline dry runs, substitutes an untrained network, whose output is not a learned action.
5. **Robot performer**: dispatches strike commands to two independent Realman RM-65 arm controllers (`left_robot_ip` for `C4-E4`, `right_robot_ip` for `F4-B4`, replacing the earlier single-arm demo stub while keeping `robot_ip` backward compatibility). Dry run is the default: strike commands are recorded as arm-tagged payloads in `command_log`, and no controller is contacted. The controllers are contacted only when `dry_run=False` is passed explicitly (`--live-robot` in `co_policy_main.py`) and the robot SDK is importable; the return code of every motion command is then checked. See *Running on the real robot* below.

## Relation to the Paper's Experiments

- **Experiment script.** The Table 1 plans in the paper were generated with a laboratory experiment script, not with this repository. That script called the hosted `qwen-vl-plus` model. Both planner conditions used the same version of the DashScope client at the time (the `handler_api.py` in this repository is a later revision and is not claimed to be identical to it), passed no `temperature` argument (service default), and were run in the same period. Both conditions used the same base prompt template, the same seven JSON fields, and the same C4-B4 projection; the anchored request additionally carried the retrieved style/tempo descriptions and playability tags. The request and response logs of those runs were not archived, so this is the authors' account of the configuration rather than archived evidence.
- **Repository history.** This repository was first published in June 2026 as a single-style demonstration: a request for the seven JSON fields with one style-anchor line from the four-mood preset, no unanchored switch, seed replay when the model returned no notes, one placeholder image per phrase, a fixed 0.2 s pause between notes, and one arm controller. The unanchored switch, JSON-L Top-M retrieval, the revised reply parser (see *Reply parsing* below; the first release already read `robot_notes` from a JSON reply and otherwise took the integers found in the text), an empty plan instead of seed replay, temperature forwarding, tempo-based pacing, register-based dual-arm routing, and the per-note `frame_provider` callback were added in December 2026. They re-implement selected parts of the pipeline for new runs; they are not the archived experiment script and do not guarantee identical outputs. The entry points were also changed in December 2026: they are dry runs by default, the speech loop no longer requires the general-chat modules, a stop word takes priority over a music keyword, a camera frame of one solid colour is rejected, and the return codes of motion commands are checked (see *Quick Start* and *Running on the real robot*). One known difference: the experiment script enforced the 8-16 note phrase limit in code, whereas the released projection only keeps at most 16 notes and does not enforce the lower bound of 8.
- **Planner inputs.** The planning request is text only: the transcribed instruction, the seed pitches, the available bells, and (for A-Qwen) the retrieved anchor lines. No camera image is sent to the planner, and no lead-tempo value is written into the prompt: the tempo estimated from the seed is used only for anchor retrieval, and the robot plays at the `tempo` returned in the plan. Camera frames are used only by the per-note striking policy. In the paper's experiments, bell availability was annotated by hand before each session; occlusion and residual ringing are not detected online.
- **Reply parsing.** The prompt asks for seven JSON fields, but `parse_vlm_music_plan` reads only `robot_notes` and `tempo`, taken from the first returned JSON object that contains `robot_notes`. It does not check that the other five fields are present. The tempo is clamped to 40-220 BPM, and 120 BPM is used when no valid tempo is returned. The parser scans the reply for a complete JSON object that contains `robot_notes`. When a malformed or truncated reply contains no such object, or the returned object has no `robot_notes`, the plan is empty. When only the outer object is cut off, a complete inner object is still used (for example, `{"tempo":108,"plan":{"robot_notes":[60,64]}` gives two notes at the default 120 BPM). A reply with no JSON structure or schema keys is accepted as a plain-text note list (`60 64 67`), whereas a bare JSON array (`[60,64,67]`) gives an empty plan.
- **Policy setting in the paper's experiments.** Each of the seven bells had its own weights (GSA encoder and mixture head, trained jointly on that bell's 50 demonstrations, 350 in total). The policy output one six-dimensional joint target per strike with diagonal covariances, and the mixture expectation was executed. The class in `music_creation.py` follows the same structure, but no trained checkpoints are shipped here.

## Installation

```bash
pip install -r requirements_music.txt
```

Expected local resources:

- `speech_recognition_v2/configs.yaml`: Qwen/DashScope and Baidu Speech API configuration; copy from `speech_recognition_v2/configs.example.yaml`. The example sets `temperature: 0.5` for new runs. The paper's Table 1 runs passed no `temperature` argument, so the service default applied to both planner conditions, and the initial `handler_api.py` (commit `a7c805f` on `main`; the identical file is in `a91c125` on `paper-aligned-copolicy`) likewise called Alibaba Cloud DashScope's hosted `MultiModalConversation` API without one, with the model name read from the local configuration file. Setting a temperature documents a configuration; it does not make hosted-model outputs identical across runs.
- `models/`: trained GMP checkpoints, or legacy GSA-compatible 6D checkpoints, one per bell (`C4_model.pth` ... `B4_model.pth`). None are shipped. Without them the dry run substitutes an untrained network, and live dispatch is refused.
- `Robotic_Arm/`: Realman robotic arm SDK or interface package.

## Quick Start

Nothing in this section contacts a robot or opens a camera: strike commands are only logged. That is all "dry run" means here. Whether a command also works without network access is stated for each block.

**Fully offline** (no API key, network access, microphone, camera, robot SDK, or weights):

```bash
python co_policy_main.py --help    # needs no installed package
python co_policy_main.py --check   # reports what this machine can run and what is missing
python test_stream_json.py
python test_per_note_frames.py
python test_live_guards.py
python test_entry_point.py         # needs no installed package
```

**Dry-run speech loop** (needs `speech_recognition_v2/configs.yaml`, network access for the cloud speech and VLM services, a microphone, and a speaker):

```bash
python co_policy_main.py
```

If one of these is missing, the loop exits with a one-line reason and points to `--check`.

A request that contains a stop word ("stop", "goodbye", "停止", "再见") ends the session before anything is planned, even when it also contains a music keyword ("stop the music"). The loop does not listen while a phrase is being played, so a spoken stop cannot interrupt strikes that were already dispatched.

A request without a music keyword goes to an optional general-chat handler (`handler_chat.py`). That handler needs two modules that are not part of this repository (`prompts` and `gss_framework`). Without them the loop answers such a request with a fixed sentence, and music requests are unaffected.

Run component demos without a full robot setup:

```bash
python example_usage.py
```

Run a direct VLM prompt test (needs the configuration file and network access):

```bash
python test_vlm_music.py
```

### Running on the real robot

```bash
python co_policy_main.py --live-robot
```

`--live-robot` opens the egocentric camera (`--camera-index`, default 0) and connects the two RM-65 controllers. A phrase is dispatched only if all of the following hold:

- the Realman SDK is importable (otherwise the loop stays in dry-run mode and says so);
- `models/` holds a trained checkpoint for every planned note;
- the camera returns a valid frame (an H x W x 3 image of finite values whose pixels are not all one colour) before each strike.

If the frame callback or a checkpoint is missing, `perform_music` raises `LiveDispatchRefused` before the first strike; if a frame read fails during a phrase, it stops before that strike and sends no later one.

Each strike is sent as three non-blocking `rm_movej` commands, and each return code is checked. Any value other than 0 raises `StrikeDispatchError`: the phrase stops, and the performer refuses further strikes until it is re-created. Segments that were queued before the rejected command may still be pending in the controller, so check the arm before continuing. A return code of 0 means that the controller accepted the command; it does not confirm that the mallet reached the bell.

Check the workspace, the controller addresses (`left_robot_ip`, `right_robot_ip`), and the emergency stop before using this mode. A spoken stop request does not interrupt a phrase that is being played.

`co_policy_main.py` forwards the recognised text only. It does not record seed notes, does not carry the seed of an earlier request into a later one, and routes a request to music creation only when it contains one of the keywords listed in `process_music_command` (for example, "Please change the style" contains none of them, so no music is planned for it). It therefore does not reproduce the seed-based style change shown in the demonstration video. For seed-conditioned requests, call `VLMMusicCreator.process_music_creation(text, audio_data=<seed recording>, frame_provider=<camera callback>)` directly.

## Current Inference Flow

1. The user provides speech and optionally live musical seed notes.
2. `MusicNoteExtractor` converts audio into high-level note events after onset/pitch filtering. It is not a full acoustic source-separation system for servo noise or chime reverberation.
3. `SemanticAnchorDB` retrieves the Top-$M$ ($M=3$) style and playability anchors via cosine similarity (`retrieve_top_k`) from a JSON-L anchor bank (or falls back to the 4-mood lightweight preset `semantic_anchors.json` for standalone demos). Setting `use_anchors=False` or `top_m=0` bypasses retrieval completely (`[]`) to run the unanchored `Qwen-VL` configuration.
4. Frozen Qwen-VL receives the structured prompt (injecting only retrieved style descriptors, technical annotations, and playability tags in A-Qwen mode—never `reference_notes`) and is asked to return a JSON co-creation plan with seven fields (`intent`, `style`, `tempo`, `human_seed`, `robot_role`, `available_notes`, `robot_notes`); the parser then reads `robot_notes` and `tempo` (see *Reply parsing* above).
5. `ConstrainedMusicPlanner` projects generated `robot_notes` onto reachable/playable C4-B4 chime notes without falling back to copying the human seed on empty outputs, and performs deterministic post-processing: register-based bimanual arm routing (`C4-E4` [MIDI 60-64] to the left RM-65 controller; `F4-B4` [MIDI 65-71] to the right RM-65 controller) and elapsed-time-compensated beat pacing (`max(0, 60 / tempo - elapsed)`).
6. `GaussianMixtureVisuomotorPolicy` is evaluated once per note in a single forward pass, with the checkpoint selected by that note's target bell, to produce a six-DoF action. In the paper's real-robot experiments, the control loop reads the latest egocentric camera frame immediately before each strike. This released demonstration defaults to offline dry-run input instead: `perform_music` uses a single image for the whole phrase (a `.npy` array passed as `image_path`, or a zero-filled placeholder when no image is supplied) unless `frame_provider=<callable returning the current RGB frame>` is passed to `perform_music` or `process_music_creation`, which feeds a fresh camera observation before every note. With a live robot, `frame_provider` is required. After each evaluation, `RoboticMusicPerformer.execute_note(joint_angles, arm=arm)` sends the predicted joint target, followed by a preset wrist strike and rebound (a 7-degree offset of the last joint and back), to the corresponding left or right RM-65 controller without requiring per-note duration, velocity, or hand fields inside the 7-field VLM JSON.
7. `RoboticMusicPerformer` executes the strike and returns to the nominal posture.

## Notes on Paper Alignment

- GSA is treated as the visual encoder/backbone for the action policy, not as a standalone initial-action regressor.
- GMP is a conditional mixture-density policy over full action vectors or short trajectory segments.
- Mixture components are latent action modes, not individual robot joints.
- Online execution uses one forward pass through the policy and does not perform mixture re-estimation or distance-based post-processing.
- Post-command action frequency measures the visuomotor execution loop, not full speech-to-action latency. Its reciprocal is a cycle time of that loop: it is not the time of model inference alone, and it does not measure sound onset.

## Limitations

The current implementation uses high-level audio note events and limited contact feedback. Servo noise, chime reverberation, and mis-strikes are not fully handled by a low-level tactile/force feedback loop. These limitations match the discussion in the paper and should be addressed with acoustic source separation, contact sensing, and recovery policies in future work.
