import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import context, feedback, run, three
from .checkpoint import PendingStep
from .export_steps import export, qwen_pair
from .replay import check_training, matches_mode
from .test_protocol import response, WRITE


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name) / "test"
        run.setup(self.d, "Motion", 640, 360, 4)
        self.studio = three.Studio(self.d, 2)
        self.shared = self.d / "src/Shared.tsx"
        self.trace = self.d / "trace"

    def cli(self, *extra):
        with three.profile():
            run.main(["--prompt", "Motion", "--project-dir", str(self.d), "--model", "qwen-agent-v2",
                      "--width", "640", "--height", "360", "--duration", "4", "--max-steps", "3", *extra])
        return json.loads((self.d / "run_summary.json").read_text())

    def test_bounded_unique_match_and_roll_back_whole_edit(self):
        text = "filler\n" * 8000 + "const animationTime = 2;\n"
        self.shared.write_text(text)
        args = {"items": [{"path": "src/Shared.tsx", "old": "animationTime", "new": "t"},
                          {"path": "src/Shared.tsx", "old": "const animationTime = 3;", "new": "x"}]}
        result = self.studio.execute("edit", args)["result"]
        self.assertIn("const animationTime = 2;", result)
        self.assertLess(len(result), 1450)
        self.assertEqual(text, self.shared.read_text())
        args["items"][1]["old"] = "filler"
        self.assertIn("8000 times", self.studio.execute("edit", args)["result"])
        args["items"][1].update(old="const t = 2;", new="const t = 7;")
        with patch.object(three.Studio, "feedback", return_value={"result": "verdict: ACCEPT"}) as check:
            out = self.studio.execute("edit", args)
            self.assertEqual(out["state_hash"], feedback.fingerprint(self.d))
            self.assertTrue(self.shared.read_text().endswith("const t = 7;\n"))
            noop = self.studio.execute("write", {"items": [{"path": "src/Shared.tsx", "content": self.shared.read_text()}]})
            self.assertIn("no changes", noop["result"])
            self.assertEqual(check.call_count, 1)

    def test_unknown_tool_and_unsafe_paths(self):
        external = self.d.parent / "private"
        external.write_text("sentinel")
        self.shared.symlink_to(external)
        for tool, args in [("write", WRITE), ("write", {"items": "broken"}), ("read_file", {"path": "src/Shared.tsx"}),
                           ("run", {"command": "./compile.sh"}), ("_init__", {}), ("finish", {"summary": ""})]:
            response_ = self.studio.execute(tool, args)
            self.assertNotIn("sentinel", str(response_))
            self.assertIn("error:", response_["result"])
        self.assertEqual(external.read_text(), "sentinel")
        self.assertEqual(feedback.excerpt(self.d, "src/Shared.tsx"), "")

    def test_rollback_after_rename_failure(self):
        self.shared.write_text("old")
        (self.d / "video_plan.json").write_text('{"segments":[{}]}')
        original = Path.replace
        target = (self.d / "src/Segment_1.tsx").resolve()
        def replace(src, dest):
            if dest == target:
                raise OSError("synthetic disk error")
            return original(src, dest)
        with patch.object(Path, "replace", replace):
            result = self.studio.execute("write", {"items": WRITE["items"] + [{"path": "src/Segment_1.tsx", "content": "new"}]})
        self.assertIn("error:", result["result"])
        self.assertEqual(self.shared.read_text(), "old")
        self.assertFalse(target.exists())

    def test_ambiguous_overlapping_matches_are_not_applied(self):
        self.shared.write_text("aaaaa")
        result = self.studio.execute("edit", {"items": [{"path": "src/Shared.tsx", "old": "aaa", "new": "bbb"}]})
        self.assertIn("no changes", result["result"])
        self.assertEqual(self.shared.read_text(), "aaaaa")

    def test_cross_file_declarations_and_duplicate_names(self):
        self.shared.write_text("export const COUNT = 5;\nconst POINTS = [];\nexport const COUNT = 5;\n")
        status = ("FAILED:\n- src/Segment_1.tsx(11,1): error TS2552: Cannot find name 'POINTS'.\n"
                  "- src/Shared.tsx(3,14): error TS2451: Cannot redeclare block-scoped variable 'COUNT'.")
        hint = feedback.diagnose(self.d, status)
        self.assertIn("Export it here and import POINTS", hint)
        self.assertIn("Line 1:", hint)
        self.assertIn("Line 3:", hint)

    def test_out_of_plan_segment_cannot_block_later_progress(self):
        bad = {"items": [{"path": "src/Segment_2.tsx", "content": "oops"}]}
        self.assertIn("no changes", self.studio.execute("write", bad)["result"])
        (self.d / "video_plan.json").write_text('{"segments":[{}]}')
        self.assertIn("must match", self.studio.execute("write", bad)["result"])
        self.assertFalse((self.d / "src/Segment_2.tsx").exists())

    def test_cross_file_feedback_includes_unique_anchors(self):
        self.shared.write_text("const r=0;\n\nexport const N = 3;\n\nconst POINTS = [N];\n\nexport const N = 3;\n\nconst s=1;")
        scene = self.d / "src/Segment_1.tsx"
        scene.write_text("import { N } from './Shared';\nconsole.log(POINTS);")
        result = feedback.diagnose(self.d, "FAILED:\n- src/Segment_1.tsx(2,1): error TS2304: Cannot find name 'POINTS'.\n"
                                   "- src/Shared.tsx(3,7): error TS2451: Cannot redeclare block-scoped variable 'N'.")
        for token in ("import { N } from './Shared'", "const r=0;", "const s=1;", "Export it here"):
            self.assertIn(token, result)
        scene.write_text("transform: `scale(${size}),\n" + "\n" * 16 + "fill={`url(#grad)`}")
        hint = feedback.diagnose(self.d, "FAILED:\n- src/Segment_1.tsx(18,7): error TS1005: ',' expected.")
        self.assertIn("template string", hint)
        self.assertIn("line 1:", hint)

    def test_tsc_fail_closed_and_clean_workspace(self):
        self.shared.write_text("export {};")
        with patch("harness.tools.tsc_check", return_value=(False, "tsc timed out")):
            self.assertIn("timed out", self.studio.type_errors()[0])
        marker = self.d / "verify/precious"
        marker.parent.mkdir()
        marker.write_text("keep")
        (self.d / "video_plan.json").write_text("[]")
        (self.d / "out/final.mp4").write_bytes(b"old")
        self.assertIn("Invalid video_plan", self.studio.feedback()["result"])
        self.assertFalse(self.studio.verify()["accepted"])
        self.assertEqual(marker.read_text(), "keep")
        self.assertFalse((self.d / "out/final.mp4").exists())

    def test_diagnostics_focus_near_error(self):
        self.shared.write_text("x\n" * 6000 + "const c = interpolate(f,[0,1],['#aaa','#bbb']);")
        result = feedback.diagnose(self.d, "FAILED:\n- src/Shared.tsx(6001,14): error TS2322: Type 'string' is not assignable to type 'number'.")
        self.assertIn("const c =", result)
        self.assertIn("interpolateColors", result)
        self.assertLess(len(result), 1750)

    def test_plan_syntax_excerpt_uses_error_location(self):
        (self.d / "video_plan.json").write_text('{"notes": "' + "a" * 7200 + '",\n"segments": [oops]}')
        failure = self.studio.feedback()["result"]
        self.assertIn("FAILED", failure)
        self.assertIn("[oops]", failure)
        self.assertLess(len(failure), 1600)

    def test_color_ranges_are_located_before_render(self):
        prefix = "import {interpolate} from 'remotion';\n" + ("// note\n" * 120)
        numeric = "const x = interpolate(f, [0, 1], [3, 9]);\n"
        color = "const c = interpolate(f, [0, 1], ['#ffffff', '#000000']);\n"
        self.shared.write_text(prefix + numeric + color)
        issues = feedback.literal_color_errors(self.d)
        self.assertEqual(len(issues), 1)
        self.assertIn("src/Shared.tsx(123,11)", issues[0])
        for status in (issues[0], "Render failed: Non-numeric strings can only be interpolated using Easing.step1"):
            help_ = feedback.diagnose(self.d, status)
            self.assertIn("interpolateColors", help_)
            self.assertIn("const c =", help_)
        self.shared.write_text(prefix + numeric + "// " + color)
        self.assertEqual(feedback.literal_color_errors(self.d), [])

    def test_partial_shared_check_combines_repairs(self):
        self.shared.write_text("import {interpolate} from 'remotion';\nconst a = Math.random();\n"
                               "const c = interpolate(f,[0,1],['#fafafa','#000000']);")
        with patch("harness.tools.tsc_check", return_value=(False, "src/Shared.tsx(3,23): error TS2304: Cannot find name 'f'.")):
            errors = "\n".join(self.studio.code_errors(complete=False))
        self.assertIn("Math.random", errors)
        self.assertIn("interpolateColors", errors)
        self.assertIn("TS2304", errors)

    def test_color_pattern_alone_cannot_reject_valid_code(self):
        self.shared.write_text("import {interpolate} from 'remotion';\n"
                               "const unused=()=>interpolate(1,[0,1],['#fee','#eef']);")
        with patch("harness.tools.tsc_check", return_value=(True, "")):
            self.assertEqual(self.studio.code_errors(complete=False), [])

    def test_external_build_runs_under_project_dependencies(self):
        self.shared.write_text("export {};")
        with self.studio.local_build(("stills",)) as build:
            self.assertTrue(build.d.is_relative_to(run.ROOT))
            self.assertEqual((build.d / "src/Shared.tsx").read_text(), "export {};")
            (build.d / "out/stills").mkdir()
            (build.d / "out/stills/frame_00001.jpeg").write_bytes(b"sample")
        self.assertFalse(build.d.exists())
        self.assertEqual((self.d / "out/stills/frame_00001.jpeg").read_bytes(), b"sample")

    def test_qwen_thinking_history_keeps_actions_only(self):
        old = {"text": "old thought", "reasoning_content": "old thought", "content": "visible",
               "ops": [{"tool": "write", "args": WRITE, "result": "Saved src/Shared.tsx.\nOK"}]}
        args = SimpleNamespace(model="qwen-agent-v3", history_steps=4, max_steps=15, max_images=4,
                               max_tokens=49152, context_budget=65536, no_thinking=False)
        with three.profile():
            inputs, stats = context.select([old], "test", self.trace, args, run.snapshot)
        self.assertNotIn("old thought", str(inputs))
        self.assertIn("visible", str(inputs))
        self.assertIn("export {};", str(inputs))
        self.assertEqual(stats["reply_limit"], 49152)
        self.assertEqual(old["reasoning_content"], "old thought")

    def test_legacy_context_drops_partial_calls(self):
        args = SimpleNamespace(history_steps=4, max_steps=15, max_images=2, max_tokens=2048,
                               context_budget=8192, no_thinking=True)
        bad = {"ops": [{"tool": "write", "args": {"items": "canary" * 8500}, "result": "error: TypeError"}], "text": ""}
        with three.profile():
            inputs, stats = context.select([bad], "test", self.trace, args, run.snapshot)
            legacy = run.recent_history([bad], "test", 0)
            for text in (str(inputs), str(legacy)):
                self.assertNotIn("canary", text)
                self.assertNotIn("Read current files", text)
            self.assertIn("video_plan.json", str(inputs))
            self.assertEqual(stats["kept_steps"], 0)
        self.assertFalse(context.studio_mode())

    def test_mixed_modality_brief_is_not_parsed_as_a_template(self):
        prompt = "## Your tools\n## How to check\n{content}"
        text = three.brief(prompt, 1080, 1920, 3, [{"asset_id": "a", "width": 3, "height": 2,
                                                  "role": "photo", "sandbox_path": "a.png"}])
        self.assertIn(prompt, text)
        self.assertIn("a.png", text)
        self.assertNotIn("./validate.sh", text)
        self.assertNotIn("read_file", text)
        self.assertNotIn("ALL segment files", text)
        users = [{"type": "image", "file": "image.png"}]
        history = [{"text": "", "ops": [{"tool": "write", "args": WRITE, "images": [{"snap": "s.jpg"}]}]}]
        result = run.snapshot(history, users, 1)
        self.assertIn("omitted", result[-1]["content"])

    def test_input_images_share_budget_with_latest_preview(self):
        users = [{"type": "image", "file": "asset.png"}]
        tool = {"tool": "write", "args": WRITE, "result": "verdict: REVIEW",
                "images": [{"snap": f"s{i}.jpg"} for i in range(4)]}
        history = [{"text": "", "ops": [tool]}] * 2
        result = run.snapshot(history, users, 4)
        self.assertIn("omitted", result[-3]["content"])
        self.assertEqual([x["file"] for x in result[-1]["content"] if x["type"] == "image"],
                         ["s0.jpg", "s2.jpg", "s3.jpg"])
        self.assertIn("verdict: REVIEW", str(result[-1]["content"]))
        self.assertEqual(result[1]["content"], users)
        self.assertEqual(context.frame_indices(12, 1), [6])
        with self.assertRaisesRegex(ValueError, "reference images"):
            run.snapshot(history, users, 0)

    def test_truncation_unknown_read_then_valid_submit_boundary(self):
        bad = {"items": "canary" * 16000}
        replies = [response("write", bad, tokens=16384), response("write", WRITE),
                   response("read", {"path": "src/Shared.tsx"}),
                   response("write", {"items": json.dumps([{"path": "src/Shared.tsx", "content": "export const x=3;"}])}),
                   response("finish", {"summary": "done"})]
        verified = {"rendered": True, "accepted": True, "verdict": "accept", "report": "ok", "artifact": "out/final.mp4"}
        def verify(ws):
            ws.verification = verified
            return verified
        with (patch.object(run.requests, "post", side_effect=replies) as api,
              patch.object(three.Studio, "feedback", return_value={"result": "verdict: ACCEPT"}),
              patch.object(three.Studio, "verify", verify)):
            result = self.cli("--no-thinking")
        self.assertTrue(result["accepted"])
        self.assertEqual((result["steps"], result["model_calls"]), (3, 5))
        self.assertEqual(result["normalizations"], {"encoded_items": 1})
        self.assertEqual(result["format_error_kinds"], {"truncated": 1, "unknown_tool": 1})
        self.assertIn("invalid_tool_calls", result["exclusions"])
        self.assertFalse((self.trace / "steps.jsonl").exists())
        self.assertIn("canary", (self.trace / "calls.jsonl").read_text())
        requests = [call.kwargs["json"] for call in api.call_args_list]
        self.assertIn("cut off", str(requests[1]))
        self.assertIn("Current src/Shared.tsx", str(requests[3]))
        self.assertEqual(requests[0]["repetition_penalty"], 1.10)
        self.assertFalse(requests[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertNotIn("canary", str(requests))
        self.assertNotIn("canary", (self.trace / "turns.json").read_text())
        row = json.loads((self.trace / "decisions/0002.json").read_text())
        self.assertIsInstance(row["target"]["tool_calls"][0]["arguments"]["items"], list)
        self.assertEqual(requests[3]["messages"], run.wire(row["messages"], self.trace))

    def test_three_strikes_and_no_fallback(self):
        with (patch.object(run.requests, "post", return_value=response("read", {"path": "video_plan.json"})) as api,
              patch.object(three.Studio, "verify") as verify):
            result = self.cli("--context-budget", "0", "--repetition-penalty", "1.0")
        self.assertEqual(api.call_count, 3)
        self.assertEqual(result["stop"], "bad_format")
        self.assertFalse(result["submitted"] or result["accepted"] or result["rendered"])
        self.assertEqual(result["steps"], 0)
        verify.assert_not_called()
        self.assertFalse((self.trace / "decisions").exists())
        self.assertEqual(api.call_args.kwargs["json"]["repetition_penalty"], 1.0)

    def test_step_limit_does_not_export(self):
        with (patch.object(run.requests, "post", return_value=response("write", WRITE)) as api,
              patch.object(three.Studio, "verify") as verify):
            result = self.cli("--max-steps", "1", "--context-budget", "0")
        self.assertEqual(result["stop"], "step_limit")
        self.assertEqual(result["final_verdict"], "unsubmitted")
        self.assertFalse(result["rendered"])
        self.assertNotIn("Read current files", str(api.call_args))
        verify.assert_not_called()

    def test_restart_after_interrupted_edit_uses_paid_reply_once(self):
        replies = [response("write", WRITE), response("edit", {"items": [
            {"path": "src/Shared.tsx", "old": "export {};", "new": "export const n=7;"}]})]
        with (patch.object(run.requests, "post", side_effect=replies) as api,
              patch.object(three.Studio, "feedback", side_effect=[{"result": "OK"}, KeyboardInterrupt(), {"result": "OK"}])):
            with self.assertRaises(KeyboardInterrupt):
                self.cli("--max-steps", "2")
            self.assertTrue((self.trace / "pending_step.json").exists())
            result = self.cli("--max-steps", "2")
        self.assertEqual(result["model_calls"], api.call_count)
        self.assertEqual(api.call_count, 2)
        self.assertEqual(result["tool_errors"], 0)
        self.assertEqual(self.shared.read_text(), "export const n=7;")
        self.assertFalse((self.trace / "pending_step.json").exists())
        self.assertEqual(len(json.loads((self.trace/"turns.json").read_text())), 2)

    def test_external_change_during_interruption_survives(self):
        journal = PendingStep(self.d)
        journal.begin(1, 1, [], {})
        journal.before_commit({"src/Shared.tsx": "mine"}, {"src/Shared.tsx": None})
        self.shared.write_text("user edits")
        with self.assertRaisesRegex(ValueError, "External change"):
            journal.recover(0, [{"step": 1, "call": 1}])
        self.assertEqual(self.shared.read_text(), "user edits")

    def test_recover_partial_call_log_without_billing_again(self):
        def interrupted(trace, record):
            (trace / "calls.jsonl").write_bytes(b'{"call": 1, "step":')
            raise KeyboardInterrupt
        with (patch.object(run.requests, "post", return_value=response("write", WRITE)) as api,
              patch.object(three.Studio, "feedback", return_value={"result": "OK"})):
            with patch.object(run, "append_call", interrupted), self.assertRaises(KeyboardInterrupt):
                self.cli("--max-steps", "1")
            result = self.cli("--max-steps", "1")
        self.assertEqual((api.call_count, result["model_calls"], result["steps"]), (1, 1, 1))
        self.assertEqual(self.shared.read_text(), "export {};")
        self.assertEqual(len((self.trace / "calls.jsonl").read_text().splitlines()), 1)
        self.assertTrue((self.trace / "calls.partial").exists())

    def test_model_error_resume_never_overwrites_finished_runs(self):
        error = run.requests.ConnectionError("disconnected")
        more = response("edit", {"items": [{"path": "src/Shared.tsx", "old": "export {};",
                                             "new": "export const n=7;"}]})
        with (patch.object(run.requests, "post", side_effect=[response("write", WRITE), error, error, error, more]) as api,
              patch.object(run.time, "sleep"),
              patch.object(three.Studio, "feedback", return_value={"result": "OK"})):
            first = self.cli("--max-steps", "2")
            self.assertTrue(first["stop"].startswith("model_error:"))
            self.assertEqual(first["steps"], 1)
            self.assertEqual(self.cli("--max-steps", "2"), first)
            with self.assertRaisesRegex(ValueError, "original settings"):
                self.cli("--max-steps", "2", "--retry-model-errors", "--no-thinking")
            self.assertEqual(json.loads((self.d / "run_summary.json").read_text()), first)
            second = self.cli("--max-steps", "2", "--retry-model-errors")
            self.assertEqual(self.cli("--max-steps", "2", "--retry-model-errors"), second)
            self.assertEqual(api.call_count, 5)
        self.assertEqual((second["steps"], second["model_calls"]), (2, 2))
        self.assertEqual(self.shared.read_text(), "export const n=7;")
        self.assertEqual([json.loads(f.read_text()) for f in self.trace.glob("interrupted-*.json")], [first])

    def test_only_local_snapshot_paths_can_be_sent(self):
        asset = self.trace / "snaps/00007_preview.jpeg"
        asset.write_bytes(b"test")
        link = self.trace / "snaps/link.jpeg"
        link.symlink_to(self.d / "task.json")
        self.assertEqual(three.Studio(self.d, 1).seq, 7)
        for name in ("../task.json", str(self.d / "task.json"), "snaps/link.jpeg", "snaps/missing"):
            with self.assertRaises(ValueError):
                run.wire([{"role": "user", "content": [{"type": "image", "file": name}]}], self.trace)
        self.assertEqual(context.image_path(self.trace, "snaps/00007_preview.jpeg"), asset)
        (self.trace / "private.jpeg").write_bytes(b"other")
        with self.assertRaises(ValueError):
            context.image_path(self.trace, "private.jpeg")
        with self.assertRaises(ValueError):
            run.wire([{"role": "assistant", "content": [{"type": "image", "file": "snaps/00007_preview.jpeg"}]}], self.trace)

    def test_data_export_failure_keeps_the_video_result(self):
        def verify(ws):
            ws.verification = {"accepted": True, "rendered": True, "verdict": "accept", "report": "ok"}
            return ws.verification
        with (patch.object(run.requests, "post", return_value=response("finish", {"summary": "ok"})) as api,
              patch.object(three.Studio, "verify", verify),
              patch("harness.export_steps.export", side_effect=ValueError("missing test image"))):
            result = self.cli()
            self.assertTrue(result["accepted"])
            self.assertIn("missing test image", result["sft_error"])
            self.cli()
            self.assertEqual(api.call_count, 1)

    def test_reasoning_modes_and_export(self):
        def verify(ws):
            ws.verification = {"accepted": True, "rendered": True, "verdict": "accept", "report": "ok"}
            return ws.verification
        with (patch.object(run.requests, "post", return_value=response("finish", {"summary": "ok"}, reasoning="recorded")),
              patch.object(three.Studio, "verify", verify)):
            result = self.cli()
        self.assertEqual(result["steps_with_reasoning"], 1)
        stats = export(self.d, 49152, pairs=True)
        self.assertEqual(stats["targets_with_reasoning"], 1)
        row = json.loads((self.trace / "qwen_source.jsonl").read_text())
        self.assertTrue(row["prompt"].endswith("<think>\n"))
        self.assertTrue(row["answer"].startswith("recorded\n</think>"))
        report = check_training(self.trace / "qwen_source.jsonl")
        self.assertEqual((report["valid_rows"], report["targets_with_reasoning"]), (1, 1))
        self.assertNotIn("thinking_mismatch", report)
        self.assertTrue(matches_mode(report, "on"))
        self.assertFalse(matches_mode(report, "off"))
        mismatched = self.trace / "mismatched.jsonl"
        mismatched.write_text(json.dumps(dict(row, answer=row["answer"].replace("recorded", ""))))
        self.assertEqual(check_training(mismatched)["thinking_mismatch"], 1)
        self.assertEqual(export(self.d, 49152, pairs=True, thinking="off")["targets_with_reasoning"], 0)
        row = json.loads((self.trace / "qwen_off.jsonl").read_text())
        self.assertTrue(row["prompt"].endswith("<think>\n\n</think>\n\n"))
        self.assertNotIn("recorded", row["answer"])
        report = check_training(self.trace / "qwen_off.jsonl")
        self.assertEqual((report["empty_think_prefix"], report["targets_with_reasoning"]), (1, 0))
        self.assertNotIn("thinking_mismatch", report)
        self.assertTrue(matches_mode(report, "off"))
        self.assertFalse(matches_mode(report, "on"))
        with self.assertRaises(ValueError):
            qwen_pair({"messages": [], "target": {}}, three.TOOLS, True)
        result["final_verdict"] = "review"
        with self.assertRaises(ValueError):
            export(self.d, 49152, result)

    def test_export_omissions_and_atomic_strict_failure(self):
        def verify(ws):
            ws.verification = {"accepted": True, "rendered": True, "verdict": "accept", "report": "ok"}
            return ws.verification
        invalid = response("edit", {"items": [{"path":"src/Shared.tsx", "old":"missing", "new":"x"}]},
                           reasoning="declined")
        with (patch.object(run.requests, "post", side_effect=[
                  invalid, response("write", WRITE), response("finish", {"summary": "ok"}, reasoning="recorded")]),
              patch.object(three.Studio, "feedback", return_value={"result": "OK"}),
              patch.object(three.Studio, "verify", verify)):
            self.cli()
        stats = export(self.d, 49152, pairs=True)
        self.assertEqual(stats["saved"], 1)
        self.assertEqual(stats["omitted"], [{"step": 1, "reason": "tool_error"}, {"step": 2, "reason": "missing_reasoning"}])
        dest = self.trace / "strict.jsonl"
        dest.write_text("unchanged")
        with self.assertRaisesRegex(ValueError, "no recorded reasoning"):
            export(self.d, 49152, output=dest, pairs=True, thinking="on")
        self.assertEqual(dest.read_text(), "unchanged")
        self.assertEqual(export(self.d, 49152, pairs=True, thinking="off")["saved"], 2)
