# Co-policy for Responsive Human-Robot Co-Creation in Musical Performances

Co-policy is a modular embodied AI framework for human-robot musical co-creation. The project pairs semantic intent grounding, constrained musical variation, and low-latency visuomotor execution so that a robot can transform an incomplete human musical seed into a complementary, physically executable response.

This repository contains three parts:

- `Real_robot/`: real-robot music co-creation code for Qwen-VL prompting, semantic anchors, constrained planning, and GMP-based chime execution.
- `maniskill2_learn/` and `configs/`: ManiSkill2-based imitation/RL infrastructure used as a secondary visuomotor generalization sanity check.
- `docs/`: a static promotional page for the paper, designed for GitHub Pages-style deployment.

## Demonstrations

The chime-striking videos with sound are provided in the supplementary materials submitted with the paper.

| Semantic music co-creation |
| :--: |
| <img src="figs/Co-create/Semantic3x.gif" width="680" height="300"/> |

| Duet accompaniment |
| :--: |
| <img src="figs/Co-create/concerto2_5x.gif" width="680" height="383"/> |

| GMP generalization |
| :--: |
| <img src="figs/Co-create/generalization.gif" width="680" height="383"/> |

## Paper-Aligned Architecture

1. **Semantic intent grounding**: pre-inference semantic anchors expose style descriptors, technical annotations, and robot-playability tags to Qwen-VL.
2. **Constrained musical variation**: the response is designed around motif consistency, harmonic validity, novelty, and playability. The first three are left to the prompted model and are not checked by the program. Playability is enforced in code: each returned pitch is projected onto the nearest available bell (C4-B4), and the phrase length is limited (8-16 notes in the paper's experiment script; at most 16 notes in the released code).
3. **Single-pass GMP execution**: for each planned note, the target note selects the weights trained for that bell. From the pre-strike camera frame alone, the Gaussian-Mixture Visuomotor Policy predicts a mixture over six-joint targets in one forward pass. The mixture expectation is executed by default, and the arm controller then performs a preset wrist strike and rebound.
4. **Latent action modes**: each mixture component is a distribution over six-joint targets and can represent an alternative striking posture or approach direction. Components do not correspond to individual joints, and because the wrist strike is preset, they do not represent contact timing.

The current code preserves backward compatibility with earlier 6D GSA checkpoints, but the paper-level policy is expressed as a conditional mixture-density GMP. Legacy GSA outputs are treated only as deterministic fallback actions when no trained GMP head is available.

## Real-Robot Music Co-Creation

```bash
cd Real_robot
pip install -r requirements_music.txt
python co_policy_main.py --check       # reports what this machine can run; opens no microphone, camera, network connection, or robot
python co_policy_main.py               # dry run: commands are logged, no robot or camera is contacted
python co_policy_main.py --live-robot  # real robot: needs the SDK, a checkpoint per planned note, and a camera
```

The loop is a dry run by default: no robot or camera is contacted, but speech recognition, speech synthesis, and the planner are cloud services, so the loop needs the configuration file, network access, a microphone, and a speaker. The test scripts listed in `Real_robot/README_Music.md` are fully offline. With `--live-robot`, a phrase is dispatched only when every planned note has a trained checkpoint in `models/` and the camera returns a valid frame before each strike; no checkpoints are shipped in this repository. See `Real_robot/README_Music.md` for the full rules.

Useful files:

- `music_creation.py`: Top-3 cosine-similarity semantic anchor retrieval (`SemanticAnchorDB`), constrained planner, GMP action policy, and robot performer.
- `semantic_anchors.json`: lightweight 4-mood default anchor preset for standalone offline demonstration (pass `anchor_db_path="semantic_anchors_200.jsonl"` to run Top-3 retrieval over a full 200-entry JSON-L anchor bank; see `semantic_anchors_schema_example.jsonl` for the JSON-L schema).
- `co_policy_main.py`: interactive speech loop (dry run unless `--live-robot` is given).
- `example_usage.py`: offline component demos.
- `README_Music.md`: detailed real-robot usage notes.

## ManiSkill2 Generalization Check

The ManiSkill2 portion is retained as a secondary visuomotor generalization sanity check, not the central claim of the paper.

```bash
pip install mani-skill2
conda install pytorch==1.11.0 torchvision==0.12.0 cudatoolkit=11.3 -c pytorch
pip install -r requirements.txt
pip install -e .
```

Example BC evaluation command:

```bash
python maniskill2_learn/apis/run_rl.py configs/brl/bc/pointnet_soft_body.py --work-dir {YOUR_DIR} --gpu-ids 0 --cfg-options \
"env_cfg.env_name=Pour-v0" "env_cfg.obs_mode=pointcloud" "env_cfg.n_points=1200" "eval_cfg.num=100" "eval_cfg.save_video=True"
```

## Acoustic and Feedback Limitations

The real-robot pipeline extracts high-level note events from audio. It does not fully solve servo-noise suppression, chime reverberation removal, or tactile/force-based recovery after mis-strikes. These are documented limitations and future work items in the paper.

## Citation

The manuscript is currently **under review** and has not been published. Until a published version exists, please cite it as an unpublished manuscript:

```bibtex
@unpublished{li2026copolicy,
  title={Co-policy for responsive human-robot co-creation in musical performances},
  author={Li, Xuetao and Liu, Sheng and Li, Miao},
  note={Manuscript under review},
  year={2026}
}
```
