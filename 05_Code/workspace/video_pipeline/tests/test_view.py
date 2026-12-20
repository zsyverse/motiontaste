"""Read-only inspection, version isolation and exact supervision boundaries."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harness import (
    context,
    export_steps,
    feedback,
    four,
    protocol,
    results,
    run,
    three,
    view,
)
from harness.test_protocol import WRITE, call, response

SHARED = "src/Shared.tsx"
FRAME = {"frame": 0}
PATH = {"path": SHARED}


def turn(args, receipt):
    return {"text": "", "ops": [{"tool": "view", "args": args, **receipt}]}


class ViewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name) / "work"
        run.setup(self.d, "Test inspection", 640, 360, 3)
        self.trace = self.d / "trace"
        self.shared = self.d / SHARED
        self.plan = self.d / "video_plan.json"
        self.ws = four.Studio(self.d, 1)

    def test_profiles_and_protocol_are_isolated(self):
        old = run.REQUIRED
        with three.profile():
            with self.assertRaises(protocol.InvalidCall):
                protocol.decode({"tool_calls": [call("view", FRAME)]}, run.REQUIRED)
            with four.profile():
                self.assertTrue(context.studio_mode())
                self.assertTrue(context.view_enabled())
                self.assertEqual(list(run.REQUIRED), ["write", "edit", "view", "finish"])
                for args in (FRAME, PATH, {"path": "video_plan.json"}, {"path": "src/Segment_12.tsx"}):
                    calls, changes = protocol.decode({"tool_calls": [call("view", args)]}, run.REQUIRED)
                    self.assertEqual(calls, [{"name": "view", "arguments": args}])
                    self.assertFalse(changes)
                invalid = [
                    {},
                    {**FRAME, **PATH},
                    {"frame": True},
                    {"frame": -1},
                    {"frame": 0.5},
                    {"frame": "1"},
                    {**FRAME, "line": 2},
                    {"path": None},
                    {"path": "src/theme.ts"},
                    {"path": "/src/Shared.tsx"},
                    {"path": "src/Segment_0.tsx"},
                    {"path": "trace/agent.json"},
                    {"path": "../video_plan.json"},
                    {"path": "out/final.mp4"},
                ]
                for args in invalid:
                    with self.subTest(args=args):
                        with self.assertRaises(protocol.InvalidCall):
                            protocol.decode({"tool_calls": [call("view", args)]}, run.REQUIRED)
                        self.assertTrue(self.ws.execute("view", args)["result"].startswith("error:"))
                for calls in (
                    [call("write", WRITE), call("view", PATH)],
                    [call("view", FRAME), call("view", PATH)],
                    [call("view", '{"frame":0,"frame":1}')],
                    [call("finish", {"summary": "ok", "path": SHARED})],
                ):
                    with self.assertRaises(protocol.InvalidCall):
                        protocol.decode({"tool_calls": calls}, run.REQUIRED)
            self.assertFalse(context.view_enabled())
            self.assertIs(run.Workspace, three.Studio)
        self.assertIs(run.REQUIRED, old)

    def test_source_keeps_whitespace_and_never_reads_a_symlink(self):
        self.assertIn("missing", self.ws.execute("view", PATH)["result"])
        content = "  // Write in one batch: read the file, or keep whitespace\r\n\texport {};\r\n"
        self.shared.write_bytes(content.encode())
        result = self.ws.execute("view", PATH)
        self.assertEqual(result["result"].partition("\n")[2], content)
        self.assertIn("complete, lines 1-2", result["result"])
        history = [turn(PATH, result)]
        with four.profile():
            self.assertEqual(context.safe_turns(history), history)
        self.assertEqual(results.decision_verdict(history[0]["ops"]), "view")
        self.assertIsNone(results.omit_reason(history[0]["ops"]))
        self.shared.unlink()
        outside = self.d.parent / "other.tsx"
        outside.write_text("private")
        self.shared.symlink_to(outside)
        error = self.ws.execute("view", PATH)["result"]
        self.assertTrue(error.startswith("error:"))
        self.assertNotIn("private", error)

    def test_long_source_tracks_last_compile_error_and_failed_edit(self):
        text = "a line\n" * 1300 + "const target = 10;\n" + "another line\n" * 700
        self.shared.write_text(text)
        self.ws.last_check = f"FAILED:\n- {SHARED}(1301,8): error TS123: example"
        result = self.ws.execute("view", PATH)["result"]
        self.assertIn("excerpt, lines", result)
        self.assertIn("const target = 10;", result)
        body = result.partition("\n")[2]
        self.assertLessEqual(len(body), view.SOURCE_LIMIT)
        self.assertIn(body, text)
        self.ws.last_check = ""
        error = self.ws.execute(
            "edit", {"items": [{**PATH, "old": "const target = 11;", "new": "fix"}]}
        )
        self.assertIn("matches 0", error["result"])
        self.assertIn("const target = 10;", self.ws.execute("view", PATH)["result"])
        self.assertEqual(self.shared.read_text(), text)

    def test_frames_require_current_files_and_a_free_slot(self):
        with patch.object(view, "render_one") as render:
            self.assertIn("missing", self.ws.execute("view", FRAME)["result"])
            self.assertIn("0 to 89", self.ws.execute("view", {"frame": 90})["result"])
            self.ws.max_images = 0
            self.assertIn("image slot", self.ws.execute("view", FRAME)["result"])
            render.assert_not_called()
        self.plan.write_text("{}")
        self.ws.max_images = 1
        error = self.ws.execute("view", FRAME)
        self.assertTrue(error["result"].startswith("error:"), error)
        self.assertNotIn("images", error)
        self.assertEqual(results.omit_reason(turn(FRAME, error)["ops"]), "tool_error")
        self.assertFalse((self.d / "out/final.mp4").exists())

    def test_cached_frame_and_failed_rebuild_cannot_leak_stale_pixels(self):
        self.plan.write_text("{}")
        self.shared.write_text("before")
        old = self.d / "out/audit/frame_00000.jpeg"
        old.parent.mkdir()
        old.write_bytes(b"stale")
        data = b"\xff\xd8one\xff\xd9"
        with patch.object(
            view, "render_one", side_effect=[data, ValueError("broken revision")]
        ) as render:
            first = self.ws.execute("view", FRAME)
            second = self.ws.execute("view", FRAME)
            self.assertEqual(first["view"]["origin"], "render")
            self.assertEqual(second["view"]["origin"], "cache")
            self.assertEqual(render.call_count, 1)
            self.shared.write_text("broken")
            error = self.ws.execute("view", FRAME)
            self.assertNotIn("images", error)
            self.assertIn("broken revision", error["result"])
            self.assertEqual(render.call_count, 2)
        self.assertEqual((self.trace / first["images"][0]["snap"]).read_bytes(), data)
        self.assertEqual(old.read_bytes(), b"stale")
        self.assertEqual(self.shared.read_text(), "broken")

    def test_observation_does_not_clear_failures_or_invent_a_verdict(self):
        self.shared.write_text("export {};")
        self.plan.write_text('{"segments":[{}]}')
        (self.d / "src/Segment_1.tsx").write_text("segment")
        op = {"tool": "write", "args": WRITE, "result": "Saved src/Shared.tsx.\nverdict: ACCEPT"}
        seen = turn(PATH, self.ws.execute("view", PATH))
        with four.profile():
            state = context.studio_state([{"ops": [op]}, seen], self.trace, 3)
            self.assertIn("finish", state["next_action"])
            prompt = context.add_memory("test", state, 2)
            self.assertNotIn("Only write, edit and finish", prompt)
            self.assertIn("view", prompt)
            self.assertNotIn("export {};", prompt)
        progress = feedback.Progress()
        faulty = {**op, "result": "error: no changes"}
        for _ in range(5):
            progress.observe(faulty)
            progress.observe(seen["ops"][0])
        self.assertTrue(progress.stuck)

    def test_tight_context_keeps_latest_view_or_stops(self):
        self.shared.write_text("export {};")
        history = [turn(PATH, self.ws.execute("view", PATH))]
        args = SimpleNamespace(
            max_steps=15,
            history_steps=4,
            max_tokens=4096,
            context_budget=4096,
            no_thinking=False,
            max_images=1,
            model="qwen-fixture",
        )
        with four.profile(), patch.object(context, "length", return_value=2400):
            messages, stats = context.select(history, "task", self.trace, args, run.snapshot)
            self.assertEqual(stats["kept_steps"], 1)
            self.assertEqual(messages[-1]["role"], "tool")
            self.assertIn("export {};", messages[-1]["content"])
        with four.profile(), patch.object(context, "length", return_value=3900):
            with self.assertRaises(OverflowError):
                context.select(history, "task", self.trace, args, run.snapshot)

    def test_reference_and_latest_frame_displace_earlier_preview(self):
        self.plan.write_text("{}")
        asset = self.d / "public/reference.jpeg"
        asset.write_bytes(b"initial reference")
        contract = json.loads((self.d / "contract.json").read_text())
        contract["assets"] = [{"sandbox_path": asset.name}]
        (self.d / "contract.json").write_text(json.dumps(contract))
        reference = self.ws._snapshot("reference.jpeg", asset.read_bytes())
        user = [{"type": "text", "text": "Match this"}, {"type": "image", "file": reference["snap"]}]
        with patch.object(view, "render_one", return_value=b"\xff\xd8shot\xff\xd9") as render:
            before = turn({"frame": 1}, self.ws.execute("view", {"frame": 1}))
            latest = turn(FRAME, self.ws.execute("view", FRAME))
            asset.write_bytes(b"other reference")
            self.assertEqual(self.ws.execute("view", FRAME)["view"]["origin"], "render")
            self.assertEqual(render.call_count, 3)
        messages = run.snapshot([before, latest], user, 2)
        self.assertIn("omitted", messages[3]["content"])
        self.assertEqual(messages[1]["content"][1]["file"], reference["snap"])
        self.assertEqual(messages[-1]["content"][-1]["file"], latest["ops"][0]["images"][0]["snap"])
        sent = run.wire(messages, self.trace)
        self.assertEqual(sent[1]["content"][1]["type"], "image_url")
        self.assertEqual(sent[-1]["content"][-1]["type"], "image_url")

    def test_receipt_validation_catches_tampered_frame_and_source(self):
        self.plan.write_text("{}")
        self.shared.write_text("export {};")
        with patch.object(view, "render_one", return_value=b"\xff\xd8one\xff\xd9"):
            frame = turn(FRAME, self.ws.execute("view", FRAME))
        op = frame["ops"][0]
        msgs = run.snapshot([frame], "task", 1)
        export_steps.check_view(self.trace, op, msgs)
        file = self.trace / op["images"][0]["snap"]
        file.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "digest"):
            export_steps.check_view(self.trace, op, msgs)
        with self.assertRaisesRegex(ValueError, "Missing viewed frame"):
            export_steps.check_view(self.trace, op, run.snapshot([frame], "task", 0))
        seen = turn(PATH, self.ws.execute("view", PATH))
        messages = run.snapshot([seen], "task", 1)
        messages[-1]["content"] = "new source"
        with self.assertRaisesRegex(ValueError, "source differs"):
            export_steps.check_view(self.trace, seen["ops"][0], messages)

    def test_loop_with_no_image_slot_and_no_model_service(self):
        replies = [
            response("view", {"frame": 5}, reasoning="fixture"),
            response("view", PATH, reasoning="fixture"),
        ]
        with four.profile(), patch.object(run.requests, "post", side_effect=replies) as transport:
            run.main(
                [
                    "--prompt",
                    "Test inspection",
                    "--project-dir",
                    str(self.d),
                    "--model",
                    "deepseek-flash",
                    "--width",
                    "640",
                    "--height",
                    "360",
                    "--duration",
                    "3",
                    "--max-steps",
                    "2",
                    "--max-images",
                    "0",
                ]
            )
        summary = json.loads((self.d / "run_summary.json").read_text())
        self.assertEqual(summary["view_counts"], {"error": 2})
        self.assertEqual(summary["failed_checks"], 0)
        self.assertFalse(summary["accepted"])
        self.assertEqual(summary["settings"]["reasoning_effort"], "low")
        self.assertEqual(transport.call_count, 2)
        self.assertIn("image slot", transport.call_args.kwargs["json"]["messages"][-1]["content"])
