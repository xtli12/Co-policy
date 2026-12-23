import hashlib
import json
import math
import os
import re
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import librosa
import numpy as np
import torch
import torch.nn.functional as F

from handler_api import QwenVLConversation
from handler_speech import SpeechHandler
from GSA import SwinTransformer

try:
    from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e
except Exception:  # pragma: no cover - robot SDK is optional for offline tests.
    RoboticArm = None
    rm_thread_mode_e = None


_PITCH_CLASS_OFFSETS: Dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_SCHEMA_KEY_PATTERN = re.compile(
    r'"(?:intent|style|tempo|human_seed|robot_role|available_notes|robot_notes)"\s*:',
    re.IGNORECASE,
)


def _parse_note_token(token: object) -> Optional[int]:
    """Parse a single MIDI note token (strict int, integer str, 'Note64', or pitch like 'C4').

    Non-integer floats/decimals (e.g., 72.5) are strictly rejected so continuous
    values such as tempo, durations, or frequencies are never rounded into MIDI pitches.
    """
    if isinstance(token, bool) or token is None:
        return None
    if isinstance(token, (int, np.integer)):
        val = int(token)
        return val if 20 <= val <= 108 else None
    if isinstance(token, (float, np.floating)):
        return None

    text = str(token).strip().strip("\"'")
    if not text:
        return None
    if re.fullmatch(r"-?\d+", text):
        val = int(text)
        return val if 20 <= val <= 108 else None

    m_note = re.fullmatch(r"(?:note|midi)\s*[:#_-]?\s*(\d{2,3})", text, flags=re.IGNORECASE)
    if m_note:
        val = int(m_note.group(1))
        return val if 20 <= val <= 108 else None

    m_pitch = re.fullmatch(r"([A-Ga-g])([#b]?)(-?\d)", text)
    if m_pitch:
        letter, accidental, oct_str = m_pitch.groups()
        midi = (int(oct_str) + 1) * 12 + _PITCH_CLASS_OFFSETS[letter.upper()]
        if accidental == "#":
            midi += 1
        elif accidental == "b":
            midi -= 1
        return midi if 20 <= midi <= 108 else None
    return None


def _parse_note_sequence(raw_notes: object) -> List[int]:
    """Convert a robot_notes JSON array or delimited string into valid MIDI ints."""
    if raw_notes is None:
        return []
    if isinstance(raw_notes, str):
        tokens = [t for t in re.split(r"[\s,|;/]+", raw_notes.strip()) if t]
    elif isinstance(raw_notes, (list, tuple)):
        tokens = list(raw_notes)
    else:
        return []
    parsed: List[int] = []
    for tok in tokens:
        val = _parse_note_token(tok)
        if val is not None:
            parsed.append(val)
    return parsed


def _clamp_tempo(raw_tempo: object, default_tempo: float) -> float:
    if isinstance(raw_tempo, bool) or raw_tempo is None:
        return float(default_tempo)
    try:
        val = float(raw_tempo)
        if math.isfinite(val):
            return float(np.clip(val, 40.0, 220.0))
    except (TypeError, ValueError):
        pass
    return float(default_tempo)


def parse_vlm_music_plan(response: str, default_tempo: float = 120.0) -> Tuple[List[int], float]:
    """Safely parse (robot_notes, tempo_bpm) from a VLM JSON response.

    Never harvests numbers from ``tempo``, ``human_seed``, or ``available_notes``
    when JSON is malformed, truncated, or missing ``robot_notes``.
    """
    tempo_bpm = float(default_tempo)
    if not response or not str(response).strip():
        return [], tempo_bpm

    cleaned = re.sub(r"```(?:json)?", "", str(response), flags=re.IGNORECASE).replace("```", "")
    decoder = json.JSONDecoder()
    candidates: List[Dict] = []

    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        snippet = cleaned[idx:]
        try:
            obj, _ = decoder.raw_decode(snippet)
            if isinstance(obj, dict):
                candidates.append(obj)
        except json.JSONDecodeError:
            continue

    if candidates:
        # Prefer a decoded JSON dict explicitly containing 'robot_notes', else any schema dict.
        chosen = None
        for obj in candidates:
            if "robot_notes" in obj:
                chosen = obj
                break
        if chosen is None:
            schema_keys = {"intent", "style", "tempo", "human_seed", "robot_role", "available_notes"}
            for obj in candidates:
                if schema_keys.intersection(obj.keys()):
                    chosen = obj
                    break
        if chosen is None:
            chosen = candidates[0]

        tempo_bpm = _clamp_tempo(chosen.get("tempo"), default_tempo)
        if "robot_notes" not in chosen:
            return [], tempo_bpm
        return _parse_note_sequence(chosen.get("robot_notes")), tempo_bpm

    # Reject any truncated, malformed, or incomplete JSON payload rather than executing partial notes.
    if any(sym in cleaned for sym in ("{", "}", "[", "]")) or _SCHEMA_KEY_PATTERN.search(cleaned):
        return [], tempo_bpm

    # Legacy plain-text note list (no JSON structure or schema keys): e.g., "Note60 | Note64 | Note67"
    return _parse_note_sequence(cleaned), tempo_bpm


class MusicNoteExtractor:
    """Extract symbolic note events from acoustic streams.

    The paper treats audio as high-level note events. This extractor performs
    onset and pitch estimation with simple filtering, but it is not a full
    source-separation system for servo noise or chime reverberation.
    """

    def __init__(self, sample_rate: int = 44100, hop_length: int = 512):
        self.sample_rate = sample_rate
        self.hop_length = hop_length

    def extract_notes(self, audio_data: np.ndarray) -> List[Tuple[int, float, float]]:
        """Return a list of (midi_pitch, duration, onset_time) note events."""
        if audio_data is None or len(audio_data) == 0:
            return []

        audio_data = np.asarray(audio_data, dtype=np.float32)
        onset_frames = librosa.onset.onset_detect(
            y=audio_data,
            sr=self.sample_rate,
            hop_length=self.hop_length,
            backtrack=True,
        )
        onset_times = librosa.frames_to_time(
            onset_frames,
            sr=self.sample_rate,
            hop_length=self.hop_length,
        )

        pitches, magnitudes = librosa.piptrack(
            y=audio_data,
            sr=self.sample_rate,
            hop_length=self.hop_length,
        )

        notes: List[Tuple[int, float, float]] = []
        for idx, onset_frame in enumerate(onset_frames):
            if onset_frame >= pitches.shape[1]:
                continue
            pitch_candidates = pitches[:, onset_frame]
            magnitude_candidates = magnitudes[:, onset_frame]
            if magnitude_candidates.size == 0 or magnitude_candidates.max() <= 0:
                continue

            max_idx = int(np.argmax(magnitude_candidates))
            freq = float(pitch_candidates[max_idx])
            if freq <= 0:
                continue

            midi_note = int(round(librosa.hz_to_midi(freq)))
            if not 20 <= midi_note <= 108:
                continue

            if idx < len(onset_times) - 1:
                duration = float(onset_times[idx + 1] - onset_times[idx])
            else:
                duration = 0.5
            notes.append((midi_note, duration, float(onset_times[idx])))

        return notes


class SemanticAnchorDB:
    """Semantic anchor bank with Top-M cosine-similarity retrieval before VLM inference.

    Full paper experiments query a 200-entry JSON-L anchor bank (e.g.,
    ``semantic_anchors_200.jsonl``) via Top-M (M = 3) cosine similarity over
    multimodal query/anchor embeddings (Eq. 12). When a full JSON-L bank is not
    present locally, this class falls back cleanly to the bundled four-mood
    lightweight demo preset (``semantic_anchors.json``) while keeping the same
    Top-M retrieval API.
    """

    def __init__(
        self,
        db_path: Optional[str] = None,
        embedding_model: Optional[str] = None,
        feature_dim: int = 512,
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        if db_path is None:
            full_bank = os.path.join(base_dir, "semantic_anchors_200.jsonl")
            demo_bank = os.path.join(base_dir, "semantic_anchors.json")
            self.db_path = full_bank if os.path.exists(full_bank) else demo_bank
        else:
            self.db_path = db_path
        self.feature_dim = feature_dim
        self._st_encoder = None
        if embedding_model:
            try:
                from sentence_transformers import SentenceTransformer

                self._st_encoder = SentenceTransformer(embedding_model)
            except Exception:
                self._st_encoder = None

        self.anchors, self.records = self._load_anchors()
        self._record_embeddings = self._build_index(self.records)

    def _default_anchors(self) -> Dict[str, Dict]:
        return {
            "joyful": {
                "score_id": "DEMO_JOYFUL",
                "mood": "joyful",
                "style_descriptor": "joyful melody",
                "technical_annotation": "allegro moderato, 4/4 time",
                "tempo_range": [120, 140],
                "robot_playability_tags": ["short motif", "clear onset", "reachable bells"],
            },
            "energetic": {
                "score_id": "DEMO_ENERGETIC",
                "mood": "energetic",
                "style_descriptor": "energetic rhythm",
                "technical_annotation": "vivace, syncopated rhythm",
                "tempo_range": [140, 180],
                "robot_playability_tags": ["limited leaps", "strong onsets", "stable tempo"],
            },
            "peaceful": {
                "score_id": "DEMO_PEACEFUL",
                "mood": "peaceful",
                "style_descriptor": "peaceful harmony",
                "technical_annotation": "andante, legato phrasing",
                "tempo_range": [60, 80],
                "robot_playability_tags": ["slow tempo", "gentle strike", "small interval"],
            },
            "dramatic": {
                "score_id": "DEMO_DRAMATIC",
                "mood": "dramatic",
                "style_descriptor": "dramatic expression",
                "technical_annotation": "forte, staccato expression",
                "tempo_range": [100, 120],
                "robot_playability_tags": ["accented strike", "clear rhythm", "safe reach"],
            },
        }

    def _load_anchors(self) -> Tuple[Dict[str, Dict], List[Dict]]:
        if not os.path.exists(self.db_path):
            defaults = self._default_anchors()
            return defaults, list(defaults.values())

        if self.db_path.lower().endswith(".jsonl"):
            records: List[Dict] = []
            with open(self.db_path, "r", encoding="utf-8") as f:
                for idx, raw_line in enumerate(f):
                    line = raw_line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    rec.setdefault("score_id", f"A{idx + 1:03d}")
                    records.append(rec)
            by_key = {str(r.get("mood", r["score_id"])): r for r in records}
            return by_key, records

        with open(self.db_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            records = []
            for idx, rec in enumerate(data):
                rec = dict(rec)
                rec.setdefault("score_id", f"A{idx + 1:03d}")
                records.append(rec)
            by_key = {str(r.get("mood", r["score_id"])): r for r in records}
            return by_key, records

        by_key = dict(data)
        records = []
        for key, rec in by_key.items():
            entry = dict(rec)
            entry.setdefault("mood", key)
            entry.setdefault("score_id", f"DEMO_{key.upper()}")
            records.append(entry)
        return by_key, records

    _BILINGUAL_MUSICAL_LEXICON: Tuple[Tuple[Tuple[str, ...], str], ...] = (
        (
            ("欢快", "快乐", "开心", "喜悦", "愉快", "轻快", "明亮", "活泼"),
            "joyful melody allegro moderato bright short motif clear onset",
        ),
        (
            ("平静", "安静", "宁静", "柔和", "舒缓", "温柔", "悠扬", "慢板", "安详", "恬静"),
            "peaceful harmony tranquil andante adagio slow tempo gentle strike legato small interval",
        ),
        (
            ("激昂", "活力", "动感", "热烈", "快速", "奔放", "紧凑", "切分", "欢腾", "快板"),
            "energetic rhythm vivace syncopated fast strong onsets stable tempo",
        ),
        (
            ("戏剧", "强烈", "紧张", "激越", "庄重", "磅礴", "有力", "重音", "断奏", "深沉"),
            "dramatic expression tension forte marcato staccato accented strike",
        ),
        (
            ("伴奏", "协奏", "合奏", "对奏", "双人", "配合", "和声"),
            "accompaniment broken chord consonant thirds fifths sixths bimanual dyads",
        ),
    )

    @classmethod
    def _normalize_multilingual_text(cls, text: str) -> str:
        """Append canonical English musical descriptors for Chinese musical cues."""
        if not text:
            return ""
        extras: List[str] = []
        for keywords, expansion in cls._BILINGUAL_MUSICAL_LEXICON:
            if any(kw in text for kw in keywords):
                extras.append(expansion)
        if not extras:
            return text
        return f"{text} {' '.join(extras)}"

    @staticmethod
    def _extract_pitch_features(pitches: Sequence[int]) -> Tuple[np.ndarray, str]:
        """Compute 16-D pitch/contour features and symbolic melodic contour cues."""
        p_vec = np.zeros(16, dtype=np.float32)
        if not pitches:
            return p_vec, ""

        vals = [int(p) for p in pitches]
        pc = np.zeros(12, dtype=np.float32)
        for p in vals:
            pc[p % 12] += 1.0
        pc_norm = float(np.linalg.norm(pc))
        if pc_norm > 1e-12:
            pc /= pc_norm
        p_vec[:12] = pc * 0.55

        mean_pitch = float(np.mean(vals))
        span = float(max(vals) - min(vals))
        diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        abs_diffs = [abs(d) for d in diffs]
        mean_abs_diff = float(np.mean(abs_diffs)) if abs_diffs else 0.0
        max_abs_diff = float(max(abs_diffs)) if abs_diffs else 0.0
        net_dir = float(vals[-1] - vals[0]) if len(vals) >= 2 else 0.0

        p_vec[12] = float(np.clip((mean_pitch - 60.0) / 12.0, 0.0, 1.0)) * 0.45
        p_vec[13] = float(np.clip(span / 12.0, 0.0, 1.0)) * 0.45
        p_vec[14] = float(np.clip(mean_abs_diff / 7.0, 0.0, 1.0)) * 0.50
        p_vec[15] = float(np.clip(net_dir / 12.0, -1.0, 1.0)) * 0.35

        cues: List[str] = []
        if mean_abs_diff <= 2.2 and span <= 5.0:
            cues.append("small interval stepwise legato gentle")
        elif mean_abs_diff <= 4.5 and span < 8.0:
            if net_dir >= 0.0:
                cues.append("short motif broken chord joyful bright")
            else:
                cues.append("peaceful harmony cadence gentle")
        else:
            if net_dir < 0.0:
                cues.append("dramatic expression accented strike forte")
            else:
                cues.append("energetic rhythm syncopated strong onsets")

        if mean_pitch >= 67.5:
            cues.append("bright energetic")
        elif mean_pitch <= 63.0:
            cues.append("peaceful gentle")
        else:
            cues.append("moderato melody")

        return p_vec, " ".join(cues)

    @staticmethod
    def _anchor_prototype_pitches(anchor: Dict) -> Optional[List[int]]:
        """Return reference_notes for indexing only (never injected into VLM prompts),
        or deterministic tag-derived prototype contours for lightweight presets."""
        ref_notes = anchor.get("reference_notes")
        if isinstance(ref_notes, list) and len(ref_notes) > 0:
            return [int(n) for n in ref_notes]
        mood = str(anchor.get("mood", "")).lower()
        tags = " ".join(str(t).lower() for t in anchor.get("robot_playability_tags", []))
        if "peaceful" in mood or "small interval" in tags:
            return [60, 62, 64, 62, 60]
        if "energetic" in mood or "syncopated" in str(anchor.get("technical_annotation", "")).lower():
            return [60, 67, 64, 71, 69, 67]
        if "dramatic" in mood or "accented strike" in tags:
            return [69, 64, 60, 71, 64]
        if "joyful" in mood or "short motif" in tags:
            return [64, 65, 67, 65, 64, 62]
        return None

    @staticmethod
    def _anchor_text(anchor: Dict) -> str:
        parts = [
            str(anchor.get("mood", "")),
            str(anchor.get("source", "")),
            str(anchor.get("style_descriptor", "")),
            str(anchor.get("technical_annotation", "")),
            " ".join(str(t) for t in anchor.get("robot_playability_tags", [])),
        ]
        tempo_range = anchor.get("tempo_range")
        if isinstance(tempo_range, (list, tuple)) and len(tempo_range) == 2:
            parts.append(f"tempo {tempo_range[0]} {tempo_range[1]} bpm")
        return " ".join(p for p in parts if p).strip().lower()

    def _hash_embed(
        self,
        text: str,
        tempo_bpm: Optional[float] = None,
        pitch_notes: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Deterministic L2-normalized multilingual token + CJK + tempo + pitch embedding."""
        vec = np.zeros(self.feature_dim, dtype=np.float32)
        numeric_dim = 20
        text_dim = self.feature_dim - numeric_dim
        norm_text = self._normalize_multilingual_text(text)

        features: List[Tuple[str, float]] = []
        tokens = re.findall(r"[a-z0-9]+", norm_text.lower())
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append((f"g:{tok[i : i + 3]}", 0.5))

        cjk_uni_w = 0.35 if norm_text != text else 1.5
        cjk_bi_w = 0.50 if norm_text != text else 2.0
        for chunk in re.findall(r"[\u4e00-\u9fff]+", text):
            for ch in chunk:
                features.append((f"c1:{ch}", cjk_uni_w))
            for i in range(len(chunk) - 1):
                features.append((f"c2:{chunk[i : i + 2]}", cjk_bi_w))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % text_dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        if tempo_bpm is not None:
            t_norm = float(np.clip((tempo_bpm - 60.0) / 120.0, 0.0, 1.0))
            vec[text_dim + 0] = 1.0 - t_norm
            vec[text_dim + 1] = t_norm
            vec[text_dim + 2] = math.cos(math.pi * t_norm)
            vec[text_dim + 3] = math.sin(math.pi * t_norm)

        if pitch_notes:
            p_vec, _ = self._extract_pitch_features(pitch_notes)
            vec[text_dim + 4 : text_dim + 20] = p_vec

        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-12 else vec

    def _embed_text(
        self,
        text: str,
        tempo_bpm: Optional[float] = None,
        pitch_notes: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        if self._st_encoder is not None:
            norm_text = self._normalize_multilingual_text(text)
            vec = np.asarray(self._st_encoder.encode(norm_text, normalize_embeddings=True), dtype=np.float32)
            return vec
        return self._hash_embed(text, tempo_bpm=tempo_bpm, pitch_notes=pitch_notes)

    def _build_index(self, records: List[Dict]) -> np.ndarray:
        embs: List[np.ndarray] = []
        for rec in records:
            pre = rec.get("embedding")
            if isinstance(pre, list) and len(pre) > 0:
                v = np.asarray(pre, dtype=np.float32)
                n = float(np.linalg.norm(v))
                embs.append(v / n if n > 1e-12 else v)
                continue
            tempo_range = rec.get("tempo_range")
            mid_tempo = None
            if isinstance(tempo_range, (list, tuple)) and len(tempo_range) == 2:
                mid_tempo = 0.5 * (float(tempo_range[0]) + float(tempo_range[1]))
            proto_pitches = self._anchor_prototype_pitches(rec)
            anchor_text = self._anchor_text(rec)
            if proto_pitches:
                _, contour_cues = self._extract_pitch_features(proto_pitches)
                if contour_cues:
                    anchor_text = f"{anchor_text} {contour_cues}"
            embs.append(self._embed_text(anchor_text, tempo_bpm=mid_tempo, pitch_notes=proto_pitches))
        return np.vstack(embs) if embs else np.zeros((0, self.feature_dim), dtype=np.float32)

    def retrieve_top_k(
        self,
        user_command: str,
        seed_notes: Optional[List[Tuple[int, float, float]]] = None,
        top_k: int = 3,
    ) -> List[Dict]:
        """Retrieve Top-M anchors by cosine similarity cos(phi(q_t), phi(a_j))."""
        if not self.records or int(top_k) <= 0:
            return []
        query_parts = [user_command]
        est_tempo: Optional[float] = None
        seed_pitches: Optional[List[int]] = None
        if seed_notes:
            seed_pitches = [int(p) for (p, _, _) in seed_notes]
            if seed_pitches:
                _, contour_cues = self._extract_pitch_features(seed_pitches)
                if contour_cues:
                    query_parts.append(contour_cues)
            durations = [float(d) for (_, d, _) in seed_notes if float(d) > 0.05]
            if durations:
                est_tempo = float(np.clip(60.0 / float(np.median(durations)), 60.0, 180.0))
                if est_tempo >= 135.0:
                    query_parts.append("vivace fast energetic rhythm")
                elif est_tempo <= 85.0:
                    query_parts.append("andante slow peaceful legato")
                else:
                    query_parts.append("allegro moderato clear rhythm")
        query_str = " ".join(query_parts)
        q_vec = self._embed_text(query_str, tempo_bpm=est_tempo, pitch_notes=seed_pitches)
        if self._record_embeddings.shape[1] != q_vec.shape[0]:
            q_vec = self._hash_embed(query_str, tempo_bpm=est_tempo, pitch_notes=seed_pitches)
        scores = self._record_embeddings @ q_vec
        k = min(int(top_k), len(self.records))
        ranked = np.argsort(-scores)[:k]
        results: List[Dict] = []
        for idx in ranked:
            item = dict(self.records[int(idx)])
            item["retrieval_score"] = round(float(scores[int(idx)]), 4)
            results.append(item)
        return results

    def get_anchor(self, style_key: str) -> Dict:
        if style_key in self.anchors:
            return self.anchors[style_key]
        if "joyful" in self.anchors:
            return self.anchors["joyful"]
        return self.records[0]


class ConstrainedMusicPlanner:
    """Project planned notes onto the playable bells and keep at most 16 of them.

    Motif consistency, harmonic validity, and novelty are left to the prompted
    model; nothing here checks them.
    """

    def __init__(self, available_notes: Optional[List[int]] = None):
        self.available_notes = available_notes or [60, 62, 64, 65, 67, 69, 71]

    def constrain(
        self,
        generated_notes: List[int],
        human_seed: Optional[List[Tuple[int, float, float]]] = None,
    ) -> List[int]:
        """Project generated MIDI notes onto playable C4-B4 chimes without echoing human_seed."""
        if not generated_notes or not self.available_notes:
            return []
        playable = [self._nearest_available(int(n)) for n in generated_notes]
        return playable[:16]

    @staticmethod
    def assign_arms(midi_notes: Sequence[int]) -> List[str]:
        """Deterministic register-based arm routing: C4-E4 (<=64) -> left arm, F4-B4 (>=65) -> right arm."""
        return ["left" if int(n) <= 64 else "right" for n in midi_notes]

    def _nearest_available(self, note: int) -> int:
        return min(self.available_notes, key=lambda candidate: abs(candidate - note))


class GaussianMixtureVisuomotorPolicy:
    """Single-pass conditional mixture-density visuomotor policy.

    The expected trained GMP head outputs [logits, means, log_scales] for K
    latent action modes. For backward compatibility with earlier checkpoints,
    6D deterministic GSA weights are accepted as a legacy fallback.

    A missing checkpoint is an error by default. ``allow_untrained=True`` is
    meant for offline dry runs only: it substitutes a randomly initialised
    network so that the pipeline can be exercised without weights. Its
    output is not a learned action and must never be sent to a robot.
    """

    def __init__(
        self,
        model_dir: str = "models/",
        num_modes: int = 6,
        action_dim: int = 6,
        allow_untrained: bool = False,
    ):
        self.model_dir = model_dir
        self.num_modes = num_modes
        self.action_dim = action_dim
        self.allow_untrained = bool(allow_untrained)
        self.mdn_output_dim = num_modes * (1 + 2 * action_dim)
        self.models: Dict[object, Tuple[torch.nn.Module, str]] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.note_models = {
            60: "C4_model.pth",
            62: "D4_model.pth",
            64: "E4_model.pth",
            65: "F4_model.pth",
            67: "G4_model.pth",
            69: "A4_model.pth",
            71: "B4_model.pth",
        }

    def _build_backbone(self, num_classes: int) -> torch.nn.Module:
        return SwinTransformer(
            hidden_dim=96,
            layers=(2, 2, 6, 2),
            heads=(3, 6, 12, 24),
            num_classes=num_classes,
        )

    def checkpoint_path(self, note: int) -> str:
        """Path of the checkpoint that the target note selects."""
        return os.path.join(self.model_dir, self.note_models.get(note, "default_model.pth"))

    def missing_checkpoints(self, notes: Sequence[int]) -> List[str]:
        """Checkpoint files that the given notes need and that are not on disk."""
        missing: List[str] = []
        for note in notes:
            path = self.checkpoint_path(int(note))
            if not os.path.isfile(path) and path not in missing:
                missing.append(path)
        return missing

    def load_model(self, note: int) -> Tuple[torch.nn.Module, str]:
        model_path = self.checkpoint_path(note)
        cached = self.models.get(note)
        # A cached untrained placeholder is kept only while it is still permitted and no checkpoint exists.
        if cached is not None and not (
            cached[1] == "untrained" and (os.path.isfile(model_path) or not self.allow_untrained)
        ):
            return cached

        if not os.path.isfile(model_path):
            if not self.allow_untrained:
                raise FileNotFoundError(
                    f"No trained checkpoint for MIDI {note}: {model_path}. "
                    "Refusing to act with an untrained network; pass allow_untrained=True "
                    "only for offline dry runs."
                )
            model = self._build_backbone(self.action_dim).to(self.device).eval()
            self.models[note] = (model, "untrained")
            return self.models[note]

        checkpoint = torch.load(model_path, map_location=self.device)
        state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

        for output_dim, kind in ((self.mdn_output_dim, "mixture_density"), (self.action_dim, "legacy_deterministic")):
            model = self._build_backbone(output_dim)
            try:
                model.load_state_dict(state_dict, strict=True)
                model.to(self.device).eval()
                self.models[note] = (model, kind)
                return self.models[note]
            except RuntimeError:
                continue

        raise RuntimeError(f"Checkpoint {model_path} does not match GMP or legacy GSA output dimensions")

    def predict_action(
        self,
        image: np.ndarray,
        note: int,
        selection: str = "expectation",
        arm: Optional[str] = None,
    ) -> List[float]:
        """Predict one executable six-DoF action in a single forward pass.

        When ``arm`` overrides the note's nominal register arm (``left`` for
        C4-E4 <= 64, ``right`` for F4-B4 >= 65), applies bilateral mirroring
        across the symmetric dual-arm mounting plane (joints J1, J4, J6).
        """
        model, kind = self.load_model(note)
        image_tensor = self._preprocess_image(image)

        with torch.no_grad():
            output = model(image_tensor).view(-1)

        if kind == "mixture_density":
            action = self._decode_mixture(output, selection=selection)
        else:
            action = output[: self.action_dim].detach().cpu().numpy().astype(float).tolist()

        if arm is not None:
            arm_key = str(arm).strip().lower()
            nominal_arm = "left" if int(note) <= 64 else "right"
            if arm_key in ("left", "right") and arm_key != nominal_arm and len(action) >= 6:
                action = [
                    -action[0],
                    action[1],
                    action[2],
                    -action[3],
                    action[4],
                    -action[5],
                ] + action[6:]
        return action

    def _preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        if image.shape != (384, 384, 3):
            import cv2
            image = cv2.resize(image, (384, 384))
        image_tensor = torch.from_numpy(image).float().permute(2, 0, 1).unsqueeze(0)
        if image_tensor.max() > 1.0:
            image_tensor = image_tensor / 255.0
        return image_tensor.to(self.device)

    def _decode_mixture(self, output: torch.Tensor, selection: str = "expectation") -> List[float]:
        k = self.num_modes
        d = self.action_dim
        logits = output[:k]
        means = output[k : k + k * d].view(k, d)
        # log_scales are retained for likelihood training/calibration; online
        # control only needs a mode or the mixture expectation.
        _log_scales = output[k + k * d : k + 2 * k * d].view(k, d)
        weights = F.softmax(logits, dim=0)
        if selection == "mode":
            action = means[int(torch.argmax(weights))]
        else:
            action = torch.sum(weights[:, None] * means, dim=0)
        return action.detach().cpu().numpy().astype(float).tolist()


# Backward-compatible alias for older scripts.
GSAMusicModel = GaussianMixtureVisuomotorPolicy


class RoboticMusicPerformer:
    """Dual-arm Realman RM-65 controller dispatcher for chime performance.

    Dry run is the default: commands are only recorded in ``command_log``.
    The arm controllers are contacted only when ``dry_run=False`` is passed
    explicitly and the Realman SDK is importable.

    With a live robot the return code of every motion command is checked
    (``rm_movej`` returns 0 on success). Any other value raises
    ``StrikeDispatchError``, and the performer then refuses all further strikes
    until it is re-created, because segments queued with ``connect=1`` may still
    be pending in the controller. The commands are non-blocking: a zero code
    means that the controller accepted the command, not that the mallet reached
    the bell.
    """

    def __init__(
        self,
        robot_ip: str = "192.168.1.19",
        robot_port: int = 8080,
        dry_run: bool = True,
        left_robot_ip: str = "192.168.1.18",
        right_robot_ip: Optional[str] = None,
    ):
        self.robot_port = int(robot_port)
        self.controller_ips: Dict[str, str] = {
            "left": str(left_robot_ip),
            "right": str(right_robot_ip or robot_ip),
        }
        self.dry_run = bool(dry_run) or RoboticArm is None
        self.command_log: List[Dict[str, object]] = []
        self.fault: Optional[str] = None
        self.arms: Dict[str, object] = {"left": None, "right": None}
        self.handles: Dict[str, object] = {"left": None, "right": None}
        if self.dry_run:
            self.arm = None
            self.handle = None
            if dry_run:
                print("Dual-arm dry-run mode: strike commands are recorded, no robot is contacted.")
            else:
                print("Robot SDK not available; falling back to dual-arm dry-run mode.")
            return
        for side, ip in self.controller_ips.items():
            arm_iface = RoboticArm(rm_thread_mode_e.RM_TRIPLE_MODE_E)
            handle = arm_iface.rm_create_robot_arm(ip, self.robot_port)
            arm_iface.rm_set_arm_max_line_speed(100)
            arm_iface.rm_set_arm_max_line_acc(100)
            self.arms[side] = arm_iface
            self.handles[side] = handle
            print(f"Connected {side} arm ({ip}) with handle ID: {handle.id}")
        self.arm = self.arms["right"]
        self.handle = self.handles["right"]

    def execute_note(self, joint_angles: List[float], arm: str = "right"):
        """Dispatch a single chime strike to the selected left or right RM-65 controller."""
        arm_key = str(arm).strip().lower()
        if arm_key not in self.controller_ips:
            raise ValueError(f"Unsupported arm '{arm}'; expected 'left' or 'right'.")

        approach = [float(a) for a in joint_angles]
        strike = approach.copy()
        if strike:
            # Opposite wrist strike signs for bilaterally mounted left/right mallets
            strike[-1] += 7.0 if arm_key == "left" else -7.0

        if self.fault is not None:
            raise StrikeDispatchError(
                f"dispatch is disabled after an earlier controller error ({self.fault}); "
                "check the arm, clear its trajectory queue, and re-create the performer"
            )

        record = {
            "arm": arm_key,
            "controller_ip": self.controller_ips[arm_key],
            "approach_angles": approach,
            "strike_angles": strike,
        }
        self.command_log.append(record)

        if self.dry_run:
            print(
                f"[dry-run] dispatch {arm_key} arm ({record['controller_ip']}): "
                f"approach={approach} -> strike={strike}"
            )
            return

        target_arm = self.arms[arm_key]
        # (joint target, velocity %, blend radius %, connect, block): the first two segments are
        # queued (connect=1) and the third starts the motion; all three calls are non-blocking.
        segments = (
            ("approach", approach, (100, 50, 1, 0)),
            ("strike", strike, (100, 50, 1, 0)),
            ("return", approach, (100, 1, 0, 0)),
        )
        codes: List[object] = []
        record["return_codes"] = codes
        for name, joints, args in segments:
            code = target_arm.rm_movej(joints, *args)
            codes.append(code)
            if isinstance(code, bool) or code != 0:
                self.fault = f"{arm_key} arm rm_movej ({name}) returned {code!r}"
                raise StrikeDispatchError(
                    f"{self.fault}; the phrase is stopped and no later strike is sent"
                )


class StrikeDispatchError(RuntimeError):
    """Raised when an arm controller does not accept a motion command."""


class LiveDispatchRefused(RuntimeError):
    """Raised before a strike is sent when a live-robot precondition is not met."""


def _is_valid_live_frame(frame: object) -> bool:
    """A usable camera frame: an H x W x 3 array of finite values whose pixels are not all one colour."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        return False
    if not np.isfinite(frame).all():
        return False
    # Spatial variation in at least one channel. The global maximum and minimum are not enough:
    # a solid colour such as [255, 0, 0] differs between channels but not between pixels.
    pixels = frame.reshape(-1, 3)
    return bool((pixels.max(axis=0) > pixels.min(axis=0)).any())


class VLMMusicCreator:
    """Co-policy pipeline: semantic anchors, constrained planning, and GMP execution.

    The robot is in dry-run mode unless ``dry_run_robot=False`` is passed. In
    dry-run mode a missing checkpoint is replaced by an untrained network, so
    the pipeline can be exercised without a robot. With a live robot, ``perform_music``
    refuses to dispatch unless every planned note has a trained checkpoint and
    a ``frame_provider`` returns a valid camera frame before each strike.
    """

    def __init__(
        self,
        dry_run_robot: bool = True,
        anchor_db_path: Optional[str] = None,
        top_m: int = 3,
        use_anchors: bool = True,
        model_dir: str = "models/",
    ):
        self.conversation = QwenVLConversation()
        self.speech_handler = SpeechHandler()
        self.note_extractor = MusicNoteExtractor()
        self.anchor_db = SemanticAnchorDB(db_path=anchor_db_path)
        self.top_m = max(0, int(top_m))
        self.use_anchors = bool(use_anchors) and (self.top_m > 0)
        self.planner = ConstrainedMusicPlanner()
        self.robot = RoboticMusicPerformer(dry_run=dry_run_robot)
        # Untrained placeholder networks are allowed only while no robot can move.
        self.gmp_policy = GaussianMixtureVisuomotorPolicy(
            model_dir=model_dir, allow_untrained=self.robot.dry_run
        )

    def create_music_prompt(
        self,
        user_command: str,
        notes: List[Tuple[int, float, float]],
        style_anchor: Optional[Union[Dict, Sequence[Dict]]] = None,
        available_notes: Optional[List[int]] = None,
    ) -> str:
        """Create a structured prompt for co-creation planning.

        Accepts ``None`` / empty sequence (unanchored Qwen-VL baseline bypassing
        anchor injection), a single anchor dict (lightweight single-anchor demo),
        or a sequence of Top-M retrieved anchor dicts (A-Qwen pipeline, Eq. 12).
        Anchor ``reference_notes`` are indexing metadata only and are never
        injected into the VLM prompt.
        """
        notes_str = " | ".join([f"Note{n[0]}" for n in notes]) or "None"
        if isinstance(style_anchor, dict) and available_notes is None:
            playability = ", ".join(style_anchor.get("robot_playability_tags", []))
            return f"""You are a musical co-creator for a physical chime-playing robot.
Generate a complementary response rather than copying the human seed.
Return JSON with fields: intent, style, tempo, human_seed, robot_role, available_notes, and robot_notes.

Style anchor: {style_anchor['style_descriptor']} - {style_anchor['technical_annotation']}
Robot playability constraints: {playability}
Current human seed notes: [{notes_str}]
User command: {user_command}
"""

        if style_anchor is None:
            anchors: List[Dict] = []
        elif isinstance(style_anchor, dict):
            anchors = [style_anchor]
        else:
            anchors = list(style_anchor)

        anchor_lines: List[str] = []
        tags: List[str] = []
        for idx, anc in enumerate(anchors, start=1):
            # Only stylistic/tempo descriptors and playability tags enter the prompt;
            # corpus reference_notes are never exposed to the VLM.
            anchor_lines.append(
                f"Style anchor {idx}: {anc['style_descriptor']} - {anc['technical_annotation']}"
            )
            for tag in anc.get("robot_playability_tags", []):
                if tag not in tags:
                    tags.append(tag)

        avail = available_notes if available_notes is not None else self.planner.available_notes
        prompt_lines = [
            "You are a musical co-creator for a physical chime-playing robot.",
            "Generate a complementary response rather than copying the human seed.",
            "Return strict JSON with fields: intent, style, tempo, human_seed, "
            "robot_role, available_notes, and robot_notes.",
            "",
        ]
        if anchor_lines:
            prompt_lines.extend(anchor_lines)
            if tags:
                prompt_lines.append(f"Robot playability constraints: {', '.join(tags)}")
        prompt_lines.extend(
            [
                f"Available chime notes (MIDI C4-B4): {avail}",
                f"Current human seed notes: [{notes_str}]",
                f"User command: {user_command}",
            ]
        )
        return "\n".join(prompt_lines) + "\n"

    def extract_plan_from_response(self, response: str, default_tempo: float = 120.0) -> Tuple[List[int], float]:
        """Extract robot MIDI notes and planned tempo (BPM) safely from a VLM JSON response."""
        return parse_vlm_music_plan(response, default_tempo=default_tempo)

    def extract_music_from_response(self, response: str) -> List[int]:
        """Extract robot MIDI notes safely from a VLM JSON response."""
        notes, _ = parse_vlm_music_plan(response)
        return notes

    @staticmethod
    def _tempo_to_step_delay(tempo_bpm: float) -> float:
        """Convert planned tempo (BPM) to inter-strike interval in seconds."""
        bpm = float(np.clip(float(tempo_bpm), 40.0, 220.0))
        return float(np.clip(60.0 / bpm, 0.15, 1.2))

    def _collect_plan_response(self, prompt: str) -> str:
        """Return the VLM's structured reply as one lossless string.

        The JSON plan must not pass through the speech sentence splitter: it
        cuts at '.', and re-joining the pieces with spaces turns a legal
        ``"tempo": 72.5`` into the invalid ``72. 5``. Prefer the raw-chunk path;
        for clients that only expose the sentence stream, re-join the pieces
        with no separator, which restores the original text.
        """
        interact_raw = getattr(self.conversation, "interact_raw", None)
        if callable(interact_raw):
            return interact_raw(user_input=prompt, user_image=None, use_history=False)

        response_stream = self.conversation.interact(user_input=prompt, user_image=None, use_history=False)
        pieces = []
        for sentence in response_stream:
            if sentence == "END":
                break
            pieces.append(sentence)
        return "".join(pieces)

    def perform_music(
        self,
        midi_notes: List[int],
        image_path: Optional[str] = None,
        tempo_bpm: float = 120.0,
        frame_provider: Optional[Callable[[], np.ndarray]] = None,
    ):
        """Perform a note sequence with deterministic tempo pacing, register arm routing, and GMP inference.

        The policy is evaluated once per note. The paper's real-robot
        experiments read the latest egocentric camera frame before each strike;
        to do the same here, pass ``frame_provider`` (a callable returning the
        current HxWx3 RGB array, e.g. a camera grab). Without it, this released
        demo reuses ONE image for the whole phrase (``image_path`` as ``.npy``,
        or a zero-filled placeholder when no image is supplied), which is meant
        for offline dry runs without a camera.

        With a live robot (``self.robot.dry_run`` is not True) the phrase is
        refused with ``LiveDispatchRefused`` before any strike unless
        ``frame_provider`` is given and every planned note has a trained
        checkpoint, and it stops at the first frame that is not a valid image
        (a failed grab, a wrong shape, non-finite values, or a single solid
        colour). A motion command that the controller does not accept raises
        ``StrikeDispatchError`` and likewise ends the phrase.
        """
        live = getattr(self.robot, "dry_run", False) is not True
        if live:
            if frame_provider is None:
                raise LiveDispatchRefused(
                    "live robot dispatch needs frame_provider (a callable returning the current camera "
                    "frame); a stored or placeholder image is accepted in dry-run mode only"
                )
            missing = self.gmp_policy.missing_checkpoints(midi_notes)
            if missing:
                raise LiveDispatchRefused(
                    "live robot dispatch needs a trained checkpoint for every planned note; missing: "
                    + ", ".join(missing)
                )

        if image_path is None:
            image = np.zeros((384, 384, 3), dtype=np.float32)
        else:
            image = np.load(image_path) if image_path.endswith(".npy") else np.zeros((384, 384, 3), dtype=np.float32)

        step_delay = self._tempo_to_step_delay(tempo_bpm)
        arms = self.planner.assign_arms(midi_notes)
        print(f"Performing {len(midi_notes)} notes at {tempo_bpm:.1f} BPM (step interval {step_delay:.3f}s)...")
        for idx, (note, arm) in enumerate(zip(midi_notes, arms)):
            t_start = time.perf_counter()
            print(f"Playing note {idx + 1}/{len(midi_notes)}: MIDI {note} [{arm} arm]")
            if frame_provider is not None:
                image = frame_provider()
            if live and not _is_valid_live_frame(image):
                raise LiveDispatchRefused(
                    f"no valid camera frame before note {idx + 1}/{len(midi_notes)}; "
                    "stopped without dispatching this or any later strike"
                )
            joint_angles = self.gmp_policy.predict_action(image, note, arm=arm)
            self.robot.execute_note(joint_angles, arm=arm)
            remaining = max(0.0, step_delay - (time.perf_counter() - t_start))
            if remaining > 0.0:
                time.sleep(remaining)

    def process_music_creation(
        self,
        user_input: str,
        audio_data: Optional[np.ndarray] = None,
        frame_provider: Optional[Callable[[], np.ndarray]] = None,
    ) -> str:
        """Run semantic grounding, constrained planning, and robotic execution.

        ``frame_provider`` is forwarded to ``perform_music``: pass a callable
        returning the current camera frame to observe the scene before every
        note; leave it ``None`` for the offline dry-run default.
        """
        try:
            current_notes = self.note_extractor.extract_notes(audio_data) if audio_data is not None else []
            if self.use_anchors and self.top_m > 0:
                retrieved_anchors = self.anchor_db.retrieve_top_k(
                    user_input, seed_notes=current_notes, top_k=self.top_m
                )
            else:
                retrieved_anchors = []
            prompt = self.create_music_prompt(
                user_input,
                current_notes,
                retrieved_anchors,
                available_notes=self.planner.available_notes,
            )

            full_response = self._collect_plan_response(prompt)

            print(f"VLM Response: {full_response}")
            generated_notes, planned_tempo = self.extract_plan_from_response(full_response)
            midi_notes = self.planner.constrain(generated_notes, current_notes)

            if not midi_notes:
                return "Could not generate valid playable notes from VLM response."

            print(f"Playable MIDI notes ({planned_tempo:.1f} BPM): {midi_notes}")
            self.perform_music(midi_notes, tempo_bpm=planned_tempo, frame_provider=frame_provider)
            return (
                f"Created and performed a constrained co-creative response at {planned_tempo:.1f} BPM "
                f"with {len(midi_notes)} notes: {midi_notes}"
            )
        except Exception as exc:
            print(f"Error in music creation: {exc}")
            return f"Music creation failed: {exc}"

    @staticmethod
    def _infer_style(user_input: str) -> str:
        text = SemanticAnchorDB._normalize_multilingual_text(user_input).lower()
        if "energetic" in text:
            return "energetic"
        if "peaceful" in text:
            return "peaceful"
        if "dramatic" in text:
            return "dramatic"
        return "joyful"


def main():
    creator = VLMMusicCreator(dry_run_robot=True)
    print("Co-policy music co-creation system ready.")
    print("Commands: 'create energetic music', 'play peaceful melody', etc.")
    while True:
        try:
            user_input = input("\nEnter music creation command (or 'quit' to exit): ")
            if user_input.lower() == "quit":
                break
            result = creator.process_music_creation(user_input)
            print(f"Result: {result}")
        except KeyboardInterrupt:
            print("\nShutting down...")
            break
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
