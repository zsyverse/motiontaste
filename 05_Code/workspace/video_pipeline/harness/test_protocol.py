import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from . import feedback, protocol, run, three
from .replay import REQUIRED


def call(name, args):
    return {"id": "1", "type": "function", "function": {
        "name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def response(name, args, *, tokens=100, reason="tool_calls", reasoning=None):
    msg = {"content": "", "tool_calls": [call(name, args)]}
    if reasoning is not None:
        msg["reasoning"] = reasoning
    data = {"choices": [{"message": msg, "finish_reason": reason}],
            "usage": {"prompt_tokens": 50, "completion_tokens": tokens}}
    return SimpleNamespace(status_code=200, json=lambda: data)


def parse(*calls, **kwargs):
    return protocol.decode({"tool_calls": list(calls)}, REQUIRED, **kwargs)


WRITE = {"items": [{"path": "src/Shared.tsx", "content": "export {};"}]}


class ProtocolTests(unittest.TestCase):
    def reject(self, kind, *calls, **kwargs):
        with self.assertRaises(protocol.InvalidCall) as caught:
            parse(*calls, **kwargs)
        self.assertEqual(kind, caught.exception.kind)
        self.assertLess(len(str(caught.exception)), 300)
        return caught.exception

    def test_truncated_tool_calls_despite_reason(self):
        broken = '{"path":"src/Shared.tsx","content":"' + "canary" * 15000
        for value in (broken, {"items": broken}, {"items": []}, None):
            error = self.reject("truncated", call("write", value), tokens=16384, limit=16384,
                                finish_reason="tool_calls")
            self.assertNotIn("canary", str(error))
        self.reject("truncated", call("write", WRITE), finish_reason="length")
        self.assertEqual(parse(call("write", WRITE), limit=8, tokens=8)[0][0]["arguments"], WRITE)

    def test_typed_fields_paths_duplicates_and_preflight(self):
        for a in ([], None, {}, {"items": None}, {"items": []}, {"items": [1]}, {"items": [{"path": 1}]},
                  {"items": [{"path": "src/Shared.tsx", "content": 2}]}, {"items": [{"path": "video_plan.json", "content": ""}]}):
            self.reject("schema", call("write", WRITE), call("write", a))
        for path in ("../file", "src/Segment_0.tsx", "src/Segment_01.tsx", "src/Root.tsx", "src/Shared.tsx\n"):
            self.reject("path", call("write", {"items": [{"path": path, "content": "a"}]}))
        self.reject("duplicate_path", call("write", {"items": WRITE["items"] * 2}))
        self.reject("schema", call("edit", {"items": [{"path": "src/Shared.tsx", "old": "", "new": "a"}]}))
        self.reject("schema", call("finish", {"summary": 42}))
        self.reject("schema", call("finish", {"summary": "ok"}), call("write", WRITE))
        self.reject("invalid_json", call("write", '{"items":[],"items":null}'))
        self.reject("invalid_json", call("write", {"items": "broken"}))
        self.reject("missing_call")
        self.reject("schema", None)
        self.assertEqual(len(parse(call("write", WRITE), call("write", WRITE))[0]), 2)

    def test_unknown_tool_never_copies_input(self):
        error = self.reject("unknown_tool", call("read", {"path": "src/Shared.tsx", "arg": "large" * 10000}))
        self.assertEqual(error.path, "src/Shared.tsx")
        self.assertNotIn("large", str(error))
        self.assertIsNone(self.reject("unknown_tool", call("read", {"path": "../../.ssh/config"})).path)

    def test_normalize_only_complete_unambiguous_values(self):
        values = [{"items": json.dumps(WRITE["items"])}, json.dumps(WRITE) + "]}",
                  json.dumps(WRITE)[:-1] + "]}",
                  json.dumps(dict(WRITE, path="src/Shared.tsx")) + "]}",
                  {"items": [dict(WRITE["items"][0], content_note="shared")]}]
        for value in values:
            calls, changed = parse(call("write", value))
            self.assertTrue(changed)
            self.assertEqual(calls[0]["arguments"], WRITE)
        self.reject("invalid_json", call("write", json.dumps(dict(WRITE, path="src/Segment_1.tsx")) + "]}"))
        self.reject("invalid_json", call("write", json.dumps(WRITE)[:-2]))
        self.reject("truncated", call("write", json.dumps(WRITE) + "]}"), tokens=100, limit=100)
        self.reject("schema", call("edit", {"items": [
            {"path": "src/Shared.tsx", "old": "a", "new": "b", "replace_all": True}]}))

    def test_excessive_repetition(self):
        s = "export const clamp01 = (v: number) => Math.max(0, Math.min(1, v));\n"
        self.reject("repetition", call("write", {"items": [{"path": "src/Shared.tsx", "content": s * 590}]}))

    def test_sampler_is_model_specific(self):
        a = SimpleNamespace(base_url="local", model="qwen-agent-v2", temperature=0.4, max_tokens=16384,
                            no_thinking=False, repetition_penalty=1.1, seed=5, reasoning_effort=None,
                            api_key="", one_observation=False)
        with three.profile(), patch.object(run.requests, "post", return_value=response("write", WRITE)) as api:
            run.ask([], a)
            body = api.call_args.kwargs["json"]
            self.assertTrue(body["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(body["repetition_penalty"], 1.10)
            self.assertEqual(body["seed"], 5)
            a.model, a.no_thinking = "deepseek-flash", True
            run.ask([], a)
            body = api.call_args.kwargs["json"]
            self.assertEqual(body["thinking"], {"type": "disabled"})
            for key in ("seed", "reasoning_effort", "chat_template_kwargs", "repetition_penalty"):
                self.assertNotIn(key, body)

    def test_inline_thinking_and_inert_text_only(self):
        parts = [{"type": "text", "text": "<think>\nrecorded\n</think>\n\n"},
                 {"type": "text", "text": "visible"}]
        self.assertEqual(protocol.assistant_text({"content": parts}), ("visible", "recorded"))
        self.assertEqual(protocol.assistant_text({"content": "ok", "reasoning": " \n "}), ("ok", ""))
        for bad in ({"content": "<think>incomplete"}, {"content": "<think>A</think>", "reasoning": "B"},
                    {"content": [{"type": "image", "file": "calls.jsonl"}]}, {"reasoning_content": ["raw"]}):
            with self.assertRaises(protocol.InvalidCall):
                protocol.assistant_text(bad)


class LoopTests(unittest.TestCase):
    def test_changing_opacity_does_not_fix_color_errors(self):
        p = feedback.Progress()
        for i in range(6):
            op = dict(tool="edit", args={"new": str(.95 - i*.01)}, state_hash=str(i),
                      result="Saved file.\nverdict: REJECT\n- [must fix] Render failed: Non-numeric strings")
            self.assertEqual(p.observe(op), "unchanged_error" if i >= 3 else None)
            self.assertEqual(p.stuck, i == 5)
        self.assertIsNone(p.observe(dict(tool="write", args={}, result="Saved file.\nverdict: ACCEPT")))
        self.assertFalse(p.stuck)

    def test_fewer_errors_count_as_progress(self):
        p = feedback.Progress()
        for n in range(8, 0, -1):
            op = dict(tool="edit", args={"version": n}, result="Saved file.\nFAILED:\n" +
                      "- src/Shared.tsx(1,2): error TS2304: undefined\n" * n)
            self.assertIsNone(p.observe(op))
            self.assertFalse(p.stuck)

    def test_repeated_failure_then_new_error(self):
        p = feedback.Progress()
        for i in range(5):
            op = dict(tool="edit", args=WRITE, result="Saved file.\nFAILED:\n- src/Shared.tsx(3,2): error TS2304: Cannot find name\n" + str(i))
            self.assertTrue(feedback.failed(op["result"]))
            self.assertEqual(bool(p.observe(op)), i >= 2)
            self.assertEqual(p.stuck, i >= 4)
        op["result"] = "Saved file.\nverdict: ACCEPT"
        self.assertFalse(p.observe(op))
        self.assertFalse(p.stuck)

    def test_state_oscillation(self):
        p = feedback.Progress()
        for i, state in enumerate("ababab"):
            warning = p.observe(dict(tool="write", args={"file": i}, result="Saved x.\nverdict: ACCEPT", state_hash=state))
            self.assertEqual(warning, "alternating_versions" if i >= 3 else None)
            self.assertEqual(p.stuck, i == 5)
        self.assertIsNone(p.observe(dict(tool="write", args={}, result="Saved x.\nverdict: ACCEPT", state_hash="c")))
        self.assertFalse(p.stuck)
