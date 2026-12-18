"""Offline regression test: a streamed JSON plan must reach the parser unbroken.

No cloud call, robot SDK, or trained weights are needed:
    python test_stream_json.py

Covers the case where the speech sentence splitter used to turn a legal
``"tempo": 72.5`` into ``72. 5`` (so the whole plan was rejected), including
chunk boundaries that fall exactly on the decimal point.
"""

import sys
import types

# Stub optional heavy/cloud dependencies so the test runs anywhere.
if "dashscope" not in sys.modules:
    try:
        import dashscope  # noqa: F401
    except Exception:
        stub = types.ModuleType("dashscope")
        stub.MultiModalConversation = type("MultiModalConversation", (), {"call": staticmethod(lambda **kw: iter(()))})
        sys.modules["dashscope"] = stub

import handler_api
from handler_api import QwenVLConversation
from music_creation import VLMMusicCreator, parse_vlm_music_plan

PLAN = (
    '{"intent":"create","style":"peaceful","tempo":%s,"human_seed":[64,67],'
    '"robot_role":"continuation","available_notes":[60,62,64,65,67,69,71],'
    '"robot_notes":[60,62,64,67,64,60]}'
)
NOTES = [60, 62, 64, 67, 64, 60]


def _chunks(text, cuts):
    """Split text at the given indices to emulate streamed increments."""
    out, prev = [], 0
    for c in sorted(cuts) + [len(text)]:
        if c > prev:
            out.append({"output": {"choices": [{"message": {"content": [{"text": text[prev:c]}]}}]}})
            prev = c
    return out


def _conversation(text, cuts):
    conv = object.__new__(QwenVLConversation)
    conv.MODEL_NAME, conv.API_KEY, conv.TEMPERATURE, conv.messages = "mock", "mock", 0.5, []
    handler_api.MultiModalConversation = type(
        "Mock", (), {"call": staticmethod(lambda **kw: iter(_chunks(text, cuts)))}
    )
    return conv


class _SentenceOnlyClient:
    """A client exposing only the sentence stream (no interact_raw)."""

    def __init__(self, conv):
        self._conv = conv

    def interact(self, **kw):
        return self._conv.interact(**kw)


def _creator(conversation):
    creator = object.__new__(VLMMusicCreator)
    creator.conversation = conversation
    return creator


def run():
    failures = []

    def check(name, got, want):
        ok = got == want
        print(f"[{'OK' if ok else 'FAIL'}] {name}: {got}")
        if not ok:
            failures.append((name, got, want))

    for tempo_txt, tempo in (("72", 72.0), ("72.0", 72.0), ("72.5", 72.5), ("108.25", 108.25)):
        text = PLAN % tempo_txt
        dot = text.find(".")
        cut_sets = [[], [len(text) // 2], list(range(1, len(text)))]
        if dot >= 0:
            cut_sets += [[dot], [dot + 1], [dot, dot + 1]]  # boundary exactly at the decimal point
        for cuts in cut_sets:
            label = f"tempo={tempo_txt} cuts={len(cuts)}"
            raw = _creator(_conversation(text, cuts))._collect_plan_response("p")
            check(f"raw path lossless   {label}", raw == text, True)
            check(f"raw path parse      {label}", parse_vlm_music_plan(raw), (NOTES, tempo))
            via_sentences = _creator(_SentenceOnlyClient(_conversation(text, cuts)))._collect_plan_response("p")
            check(f"sentence-path parse {label}", parse_vlm_music_plan(via_sentences), (NOTES, tempo))

    # Truncated / corrupted payloads must still be rejected (no partial execution).
    good = PLAN % "72.5"
    for name, bad in (
        ("truncated array", good[: good.rfind(",64,60")]),
        ("missing closing brace", good[:-1]),
    ):
        raw = _creator(_conversation(bad, [len(bad) // 3]))._collect_plan_response("p")
        check(f"reject {name}", parse_vlm_music_plan(raw)[0], [])

    if failures:
        print(f"\n{len(failures)} check(s) FAILED")
        sys.exit(1)
    print("\nAll streamed-JSON regression checks passed.")


if __name__ == "__main__":
    run()
