"""No model service or network is needed for these checks."""

import json
import multiprocessing
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest import TestCase, mock

from harness import context, export_steps, four, run, short, three
from harness.results import decision_verdict
from harness.test_render import PLAN
from motion1000.view1k import (
    audit,
    challenge,
    episodes,
    generate,
    inspect_set,
    ledger,
    meter,
    pack,
    release,
    rollout,
    score_actions,
    thought_cap,
    write_probe,
)


class BriefTest(TestCase):
    def test_supported_durations_compile(self):
        for secs in range(4, 16):
            plan = short.plan_shape(1080, 1920, secs)
            self.assertIn("65–90 English words", plan["design_notes"])
            plan["design_notes"] = PLAN["design_notes"]
            with tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp) / "project"
                run.setup(d, "An orange satellite", 1080, 1920, secs)
                ws = short.Studio(d, 4)
                result = ws.execute(
                    "write", {"items": [{"path": "video_plan.json", "content": json.dumps(plan)}]}
                )
                self.assertIn("OK:", result["result"])
                self.assertIn("both together", result["result"])

    def test_resume_keeps_exact_original_brief(self):
        task = {"prompt": "A ball", "canvas": {"width": 1920, "height": 1080, "durationInFrames": 180}}
        previous = short.brief_v1("A ball", 1920, 1080, 6)
        self.assertEqual(generate.brief_for(task, previous), (short.brief_v1, previous))
        self.assertIn('{"items":[{"path":"src/Segment_1.tsx","old"', generate.brief_for(task)[1])
        with self.assertRaises(ValueError):
            generate.brief_for(task, "Unrecognized teacher")

    def test_profile_isolation(self):
        old = run.SHORT_REASONING
        with three.profile():
            self.assertFalse(context.view_enabled())
            with short.profile():
                self.assertTrue(context.view_enabled())
                self.assertEqual(run.AGENT_TOOLS, four.TOOLS)
                self.assertEqual(run.SHORT_REASONING, short.REASONING)
                self.assertEqual(run.Workspace, short.Studio)
                self.assertIn("exactly 8 seconds", run.user_message("Text", 1080, 1080, 8))
                self.assertEqual(
                    run.user_message("Text", 1080, 1080, 18), four.brief("Text", 1080, 1080, 18)
                )
            self.assertFalse(context.view_enabled())
            self.assertEqual(run.SHORT_REASONING, old)

    def test_feedback_is_compact_but_classifiable(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "w"
            run.setup(d, "Two triangles", 1080, 1080, 5)
            ws = short.Studio(d, 4)
            msg = (
                "OK: generated files.\nMissing files: src/Shared.tsx, src/Segment_1.tsx. "
                "Write src/Shared.tsx next.\nTHEME excerpt"
            )
            with mock.patch.object(four.Studio, "feedback", return_value={"result": msg}):
                result = ws.feedback()["result"]
            self.assertIn("both together", result)
            self.assertNotIn("THEME excerpt", result)
            op = {"tool": "write", "result": "Saved video_plan.json.\n" + result}
            self.assertEqual(decision_verdict([op]), "partial")
            with mock.patch.object(four.Studio, "feedback", return_value={"result": "verdict: REJECT"}):
                self.assertEqual(ws.feedback()["result"], "verdict: REJECT")

    def test_reminder_changes_only_the_feedback_after_an_applied_edit(self):
        original = "Saved src/Segment_1.tsx.\nverdict: ACCEPT"
        with tempfile.TemporaryDirectory() as tmp:
            ws = short.Studio(Path(tmp), 4)
            with mock.patch.object(four.Studio, "_edit", return_value={"result": original}):
                result = ws._edit({})
            self.assertEqual(result["result"], original + short.EDIT_REMINDER)
            self.assertEqual(decision_verdict([dict(tool="edit", **result)]), "accept")
            with mock.patch.object(four.Studio, "_edit", return_value={"result": "error: no match"}):
                self.assertEqual(ws._edit({}), {"result": "error: no match"})
            with short.profile(repeat_edit_path=False):
                self.assertIs(run.Workspace, short.OriginalStudio)
            with short.profile():
                self.assertIs(run.Workspace, short.Studio)


class MeterTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "usage.jsonl"

    def test_partial_reservation_is_not_refunded(self):
        event = {"id": "x", "task": "t", "pending": True, "micro_cny": 115000}
        meter.append(self.path, event)
        self.assertEqual(meter.charges(self.path)[0]["micro_cny"], 115000)
        meter.append(self.path, dict(event, pending=False, micro_cny=2100))
        self.assertEqual(meter.charges(self.path)[0]["micro_cny"], 2100)
        meter.append(self.path, dict(event, pending=False))
        with self.assertRaises(ValueError):
            meter.charges(self.path)

    def test_settlement_charges_probes_failures_and_accepted_videos_once(self):
        data = self.path.parent
        (data / "cards").mkdir()
        names = ["passed", "failed"]
        for tid in ["probe", *names]:
            event = {"id": tid, "task": tid, "pending": True, "micro_cny": 115000}
            meter.append(self.path, event)
            meter.append(
                self.path,
                dict(
                    event,
                    pending=False,
                    model="deepseek-flash",
                    status=200,
                    uncertain=False,
                    input=121,
                    hit=51,
                    output=25,
                    reasoning=5,
                    micro_cny=172,
                ),
            )
            if tid == "probe":
                continue
            eligible = tid == "passed"
            card = {
                "task": tid,
                "eligible": eligible,
                "accepted": eligible,
                "time": 1,
                "mp4_sha256": tid,
                "stop": "finished" if eligible else "bad_format",
                "micro_cny": 172,
                "saved": 1,
                "steps": 1,
            }
            ledger.atomic(data / "cards" / f"{tid}.json", card)
            trace = data / "videos" / tid / "trace"
            trace.mkdir(parents=True)
            ledger.atomic(trace / "teacher.json", {"brief": "planning"})
            meter.append(
                trace / "calls.jsonl", {"reply": {"tool_calls": [{"function": {"name": "write"}}]}}
            )
        meter.append(data / "jobs.jsonl", {"eligible": 1, "paused": False, "micro_cny": 516})
        with (
            mock.patch.object(ledger, "PROBE_IDS", ("probe",)),
            mock.patch.object(ledger, "queue", return_value=[{"task_id": tid} for tid in names]),
            mock.patch.object(meter.requests, "post") as request,
        ):
            bill = ledger.reconcile(data, data / "out", 1)
            self.assertEqual(bill["estimated_micro_cny"], 516)
            self.assertEqual(
                [bill[k + "_micro_cny"] for k in ("probe", "included", "excluded")], [172] * 3
            )
            self.assertEqual(bill["provider_thought_by_action"]["write"]["total"], 5)
            meter.append(self.path, {"id": "last", "task": "probe", "pending": True, "micro_cny": 10})
            with self.assertRaisesRegex(ValueError, "Unsettled"):
                ledger.reconcile(data, data / "out", 1)
            request.assert_not_called()

    def test_no_request_after_cap(self):
        m = meter.Meter(multiprocessing.get_context(), self.path, 130000)
        m.task = "task"
        with (
            mock.patch.object(meter, "datetime") as dt,
            mock.patch.object(meter.requests, "post") as post,
        ):
            dt.now.return_value = datetime(2026, 12, 20, tzinfo=meter.CST)
            post.return_value.status_code = 200
            post.return_value.json.return_value = {
                "model": "deepseek-flash",
                "usage": {
                    "prompt_tokens": 8888,
                    "prompt_cache_hit_tokens": 2000,
                    "completion_tokens": 6800,
                },
            }
            payload = {"model": "deepseek-flash", "reasoning_effort": "low", "max_tokens": 8192}
            m.post(meter.URL, json=payload)
            self.assertEqual(m.spent.value, 8888 - 2000 + 40 + 4 * 6800)
            self.assertEqual(m.held.value, 0)
            with self.assertRaises(run.ModelError):
                m.post(meter.URL, json=payload)
            self.assertEqual(post.call_count, 1)

    def test_refuse_disabled_thinking(self):
        m = meter.Meter(multiprocessing.get_context(), self.path, 300000)
        with self.assertRaises(ValueError):
            m.post(
                meter.URL,
                json={
                    "model": "deepseek-flash",
                    "reasoning_effort": "low",
                    "thinking": {"type": "disabled"},
                },
            )


class ManifestTest(TestCase):
    def test_probe_and_duplicate_sources_excluded(self):
        directory = Path(__file__).resolve().parents[1] / "motion1000/view1k_queue"
        if not directory.is_dir():
            self.skipTest("The task manifest lives separately from code")
        queue = generate.queue(directory)
        self.assertFalse(set(generate.PROBE_IDS) & {t["task_id"] for t in queue})
        extra = generate.EXTENSION_SIZE if (directory / "extension.jsonl").is_file() else 0
        self.assertEqual(len(queue), 1350 + extra - len(generate.PROBE_IDS))
        from motion1000.choose import canon

        self.assertEqual(len({canon(t["prompt"]) for t in queue}), len(queue))
        self.assertEqual(len({t["prompt"] for t in queue}), len(queue))
        refs = Counter(i for t in queue for i in set(t["meta"]["source_ids"]))
        self.assertEqual(max(refs.values()), 1)
        self.assertTrue(all(t["mode"] == "T2V" and not t.get("assets") for t in queue))
        self.assertTrue(all(120 <= t["canvas"]["durationInFrames"] <= 450 for t in queue))
        self.assertTrue(all(t["meta"]["licence_class"] == "open" for t in queue))

    def test_reject_changed_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "main.jsonl").write_text(json.dumps({"task_id": "unreviewed"}))
            with self.assertRaises(ValueError):
                generate.queue(path)


class IndependentEvaluationTest(TestCase):
    def test_cap_affects_only_unfinished_reasoning_in_new_reply(self):
        try:
            import torch
        except ImportError:
            self.skipTest("The optional decoding check needs torch")
        cap = thought_cap.ThoughtCap(3, 4, 5, limit=3)
        ids = torch.tensor(
            [[4, 5, 0, 1, 1, 1], [1, 1, 1, 1, 4, 2], [0, 0, 0, 1, 5, 1], [0, 0, 0, 1, 2, 3]]
        )
        original = torch.arange(24).reshape(4, 6).float()
        original[3, 4] = 99
        early = cap(ids[:, :5], original.clone())
        self.assertTrue(torch.equal(early, original))
        result = cap(ids, original.clone())
        self.assertEqual(result.argmax(-1).tolist(), [4, 5, 5, 4])
        self.assertTrue(torch.equal(result[1:3], original[1:3]))
        self.assertEqual(cap.forced, {0})
        after = cap(torch.cat([ids, ids[:, :1]], 1), original.clone())
        self.assertTrue(torch.equal(after, original))

    def test_second_reply_probe_only_reads_the_initial_plan(self):
        trial = mock.Mock()
        trial.name = "probe"
        op = {"tool": "write", "args": {"items": [{"path": "video_plan.json"}]}, "result": "Saved plan"}
        turn = {"ops": [op]}
        first = {"step": 1, "tools": ["write"], "verdict": "partial", "stopped": True}
        score = {"task": "probe", "actions": [first, {"step": 2}]}
        trial.workspace.execute.return_value = {"result": "Saved plan"}
        with mock.patch.object(write_probe, "read", return_value=[turn, {"ops": []}]):
            write_probe.restore_plan(trial, Path("source"), score)
            self.assertEqual(trial.usage, [first])
            self.assertEqual(trial.turns, [turn])
            trial.workspace.execute.return_value = {"result": "Changed"}
            with self.assertRaisesRegex(ValueError, "feedback changed"):
                write_probe.restore_plan(trial, Path("source"), score)
            op["args"]["items"].append({"path": "src/Shared.tsx"})
            with self.assertRaisesRegex(ValueError, "isolated plan"):
                write_probe.restore_plan(trial, Path("source"), score)

    def test_file_write_coverage_does_not_count_edits_as_new_code(self):
        def operation(tool, path):
            return {"name": tool, "arguments": {"items": [{"path": path}]}}

        scene = "src/Segment_1.tsx"
        plan = operation("write", "video_plan.json")
        write = operation("write", scene)
        edit = operation("edit", scene)
        ignored = {"ignore": "reject"}
        ok = {"ignore": None}
        last = {"ignore": None, "verdict": "finish"}
        turns = [
            {"tool_calls": [plan]},
            {"tool_calls": [write]},
            {"tool_calls": [plan, edit]},
            {"tool_calls": [{"name": "finish"}]},
        ]
        masked = [ok, ignored, ok, last]
        a = inspect_set.scene_supervision(turns, masked, [8, 17, 21, 24])
        b = inspect_set.scene_supervision(turns, [ok, ok, ok, last], [8, 2049, 21, 24])
        turns[2] = {"tool_calls": [edit, write]}
        c = inspect_set.scene_supervision(turns, masked, [8, 17, 2048, 24])
        result = inspect_set.scene_coverage([{"i": n, "scene": s} for n, s in enumerate([a, b, c], 1)])
        self.assertEqual(result["edits_only"], [1])
        self.assertEqual(result["first"], [2])
        self.assertEqual(result["rewrite"], [3])
        self.assertEqual(result["first_masked"], {"reject": 2})
        self.assertEqual(result["thought_le2048"], 1)
        self.assertEqual(result["with_plan_and_finish"], 2)
        with self.assertRaisesRegex(ValueError, "No supervised scene"):
            inspect_set.scene_supervision(turns, [ok, ignored, ignored, last], [8, 17, 21, 24])

    def test_coverage_drops_orphan_plans_and_keeps_complete_context(self):
        plan = {
            "kind": "write",
            "files": ["video_plan.json"],
            "stage": "plan_only",
            "targets": 600,
            "cot": 100,
        }
        scene = {"kind": "edit+write", "files": ["src/Segment_1.tsx"], "targets": 4100, "cot": 2049}
        rows = [
            {"length": 8193, "targets": 4700, "positive": [(99, plan), (2048, scene)]},
            {"length": 8192, "targets": 4700, "positive": [(99, plan), (2049, scene)]},
        ]
        result = inspect_set.coverage(rows)
        self.assertEqual(result["contexts"][0], {"limit": 8192, "videos": 1, "targets": 4700})
        masks = {r["limit"]: r for r in result["masks"]}
        self.assertEqual(masks[1024]["plans"], 0)
        self.assertEqual(masks[2048]["videos"], 1)
        self.assertEqual(masks[2048]["targets"], 4700)
        self.assertEqual(masks[10000]["targets"], 9400)
        self.assertEqual(masks[10000]["scenes"], 2)

    def test_disjoint_student_test_prompts(self):
        closed, writes = map(set, (challenge.CLOSED, challenge.WRITES))
        self.assertEqual((len(closed), len(writes)), (4, 6))
        self.assertTrue(closed.isdisjoint(writes))
        self.assertTrue((closed | writes) <= set(range(501, 551)))

    def test_timeout_continuation_requires_identical_feedback_and_original_budget(self):
        trial = rollout.Trial.__new__(rollout.Trial)
        trial.name = "case"
        trial.workspace = mock.Mock()
        reply = {
            "result": "Saved src/Segment_1.tsx.\nverdict: ACCEPT",
            "images": [{"snap": "snaps/frame.jpeg"}],
        }
        trial.workspace.execute.return_value = reply
        step = {"ops": [{"tool": "write", "args": {"items": []}, **reply}]}
        actions = [
            {"step": n, "tools": ["write"], "verdict": "accept", "stopped": True, "output": 3000}
            for n in range(1, 7)
        ]
        score = {"task": "case", "actions": actions, "stop": "step_limit", "accepted": False}
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp) / "original"
            trace = parent / trial.name / "trace"
            trial.directory = Path(tmp) / "replay"
            for path in (trace, trial.directory / "trace"):
                (path / "snaps").mkdir(parents=True)
                (path / "snaps/frame.jpeg").write_bytes(b"observed")
            (trace / "turns.json").write_text(json.dumps([step] * 6))
            status = trial.restore(parent, score)
            self.assertEqual(len(status["images"]), 6)
            self.assertEqual(status["remaining"], 24576 - 18000)
            self.assertEqual(trial.usage, actions)
            trial.usage.append({})
            self.assertEqual(len(actions), 6)
            for bad in (
                dict(score, stop="bad_format"),
                dict(score, accepted=True),
                dict(score, actions=actions[:-1]),
            ):
                with self.assertRaisesRegex(ValueError, "timeout"):
                    trial.restore(parent, bad)
            (trace / "snaps/frame.jpeg").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed image"):
                trial.restore(parent, score)
            trial.workspace.execute.return_value = {"result": "error: changed"}
            with self.assertRaisesRegex(ValueError, "changed tool feedback"):
                trial.restore(parent, score)

    def test_student_gets_only_the_plan_and_earlier_feedback(self):
        header = episodes.HEADER
        prompt = (
            "system<|im_end|>user<|im_end|>"
            + header
            + "plan</think>video_plan.json<|im_end|>observation<|image_pad|><|im_end|>"
            + header
        )
        plan = {
            "stage": "plan_only",
            "files": ["video_plan.json"],
            "verdict": "partial",
            "ignore": None,
        }
        scene = {"kind": "write", "stage": "segment", "step": 2, "ignore": None}
        example = {
            "task": "test",
            "text": prompt + "teacher-code<|im_end|>later<|image_pad|>",
            "images": ["before.jpg", "after.jpg"],
            "turns": [plan, scene],
        }
        for reason in (None, "long"):
            plan["ignore"] = reason
            request = challenge.prefix(example)
            self.assertEqual(request["text"], prompt)
            self.assertEqual(request["images"], ["before.jpg"])
            self.assertNotIn("turns", request)
        for plan["ignore"], scene["ignore"] in [("failed", None), (None, "long"), (None, "review")]:
            with self.assertRaisesRegex(ValueError, "clean first code write"):
                challenge.prefix(example)

    def test_multi_operation_scene_must_have_a_valid_loss_mask(self):
        for kind in ("edit+write", "write+edit", "edit", "write"):
            row = {"kind": kind, "files": ["src/shared.ts", "src/Segment_1.tsx"]}
            self.assertTrue(pack.supervises_scene(row))
            self.assertFalse(pack.supervises_scene(dict(row, ignore="failed")))
            self.assertFalse(pack.supervises_scene(dict(row, files=["video_plan.json"])))
            self.assertFalse(pack.supervises_scene(dict(row, kind="view+" + kind)))

    def test_freeze_by_approval_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "cards").mkdir()
            tasks = []
            for name, finished, eligible in [("a", 4, True), ("b", 2, False), ("c", 1, True)]:
                tasks.append({"task_id": name, "prompt": name, "meta": {"source_ids": [name]}})
                card = {
                    "task": name,
                    "time": finished,
                    "eligible": eligible,
                    "accepted": eligible,
                    "mp4_sha256": name,
                }
                (path / "cards" / f"{name}.json").write_text(json.dumps(card))
            with mock.patch.object(episodes, "queue", return_value=tasks):
                records = episodes.chronological(path)
                self.assertEqual([c["task"] for task, c in records], ["c", "a"])
                tasks[0]["meta"]["source_ids"] = ["c"]
                with self.assertRaisesRegex(ValueError, "Repeated source"):
                    episodes.chronological(path)

    def test_keep_full_history_and_mask_failed_turn(self):
        with tempfile.TemporaryDirectory() as tmp, short.profile():
            project = Path(tmp) / "camera"
            trace = project / "trace"
            trace.mkdir(parents=True)
            (project / "src").mkdir()
            code = "export const SegmentScene = () => null;"
            (project / "src/Segment_1.tsx").write_text(code)
            write = {"items": [{"path": "src/Segment_1.tsx", "content": code}]}
            ops = [
                {"tool": "write", "args": write, "result": "Saved src/Segment_1.tsx.\nFAILED: example"},
                {"tool": "write", "args": write, "result": "Saved src/Segment_1.tsx.\nverdict: ACCEPT"},
                {"tool": "finish", "args": {"summary": "Ready."}},
            ]
            turns = [
                {"ops": [op], "content": "", "text": "", "reasoning_content": f"Recorded fixture {i}."}
                for i, op in enumerate(ops, 1)
            ]
            conversation = run.to_messages(turns, "A blue circle")
            (trace / "agent.json").write_text(
                json.dumps({"messages": conversation, "tools": four.TOOLS})
            )
            (trace / "turns.json").write_text(json.dumps(turns))
            decisions = []
            with (trace / "qwen_source.jsonl").open("w") as out:
                for i, op in enumerate(ops, 1):
                    verdict = decision_verdict([op])
                    decisions.append(
                        {
                            "kind": op["tool"],
                            "verdict": verdict,
                            "context_only": "failed" if i == 1 else None,
                        }
                    )
                    if i == 1:
                        continue
                    index = [k for k, m in enumerate(conversation) if m["role"] == "assistant"][i - 1]
                    pair = export_steps.qwen_pair(
                        {"messages": conversation[:index], "target": conversation[index]},
                        four.TOOLS,
                        True,
                    )
                    pair.update(step=i, action_verdict=verdict)
                    out.write(json.dumps(pair) + "\n")
            sample = {"task_id": "camera", "meta": {"source_ids": ["x"]}, "prompt": "A blue circle"}
            evidence = {"steps": 3, "decisions": decisions, "mp4_sha256": "sample"}
            row = episodes.make_episode(project, sample, evidence, project / "images")
            self.assertEqual(row["text"].count(episodes.HEADER), 3)
            self.assertEqual(row["text"].count("Recorded fixture"), 3)
            self.assertEqual([t["ignore"] for t in row["turns"]], ["failed", None, None])
            self.assertNotIn("targets", row["turns"][0])
            self.assertTrue(all(t["cot"] > 0 for t in row["turns"][1:]))
            turns[1]["reasoning_content"] = "A different record"
            (trace / "turns.json").write_text(json.dumps(turns))
            with self.assertRaisesRegex(ValueError, "Changed thinking text"):
                episodes.make_episode(project, sample, evidence, project / "images")

    def test_validation_follows_fixed_video_ids_and_checks_media(self):
        keys = ["trained", "held", "reserve"]
        assets = {k: {k} for k in keys}
        self.assertEqual(
            release.partition(keys, 1, {"trained"}, assets, fixed=["held"])["val"], ["held"]
        )
        with self.assertRaisesRegex(ValueError, "Non-independent"):
            release.partition(keys, 1, {"trained"}, assets, fixed=["trained"])
        assets["trained"].add("held")
        with self.assertRaisesRegex(ValueError, "Non-independent"):
            release.partition(keys, 1, {"trained"}, assets, fixed=["held"])

    def test_validation_omits_warmup_and_duplicate_image_bytes(self):
        ids = ["warmup", "first", "dup", "val", "other"]
        assets = {k: {k} for k in ids}
        assets["dup"].add("first")
        split = release.partition(ids, 2, {"warmup"}, assets)
        self.assertEqual(split["val"], ["val", "other"])
        self.assertEqual(split["train"], ["warmup", "first", "dup"])
        self.assertEqual(split["max_len"], 49152)
        self.assertEqual(
            set(release.partition(ids[::-1], 1, {"warmup"}, assets)["val"]),
            set(release.partition(ids, 1, {"warmup"}, assets)["val"]),
        )

    def test_require_complete_audit_and_fixed_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "cards").mkdir()
            for key in ("a", "extra"):
                (root / "cards" / f"{key}.json").write_text(
                    json.dumps({"eligible": True, "mp4_sha256": key})
                )
            record = {
                "task": "a",
                "steps": 2,
                "pairs": 1,
                "frames": 180,
                "verified_states": 1,
                "verified_snapshots": 2,
            }
            output = root / "results.jsonl"
            with (
                mock.patch.object(audit, "queue", return_value=[{"task_id": "a"}]),
                mock.patch.object(audit, "check_video", return_value=record),
            ):
                with self.assertRaisesRegex(ValueError, "snapshot changed"):
                    audit.audit(root, output)
                self.assertFalse(output.exists())
                with self.assertRaisesRegex(ValueError, "Incomplete audit sample"):
                    audit.audit(root, output, sample=2)
                audit.audit(root, output, sample=1)
                self.assertEqual(json.loads(output.read_text()), record)

    def test_scoring_valid_actions_without_assuming_any_paths(self):
        def action(name, key, value):
            return (
                f"<tool_call>\n<function={name}>\n<parameter={key}>\n{value}\n"
                "</parameter>\n</function>\n</tool_call>"
            )

        valid = action("view", "frame", "41")
        calls, normalizations = score_actions.parse(valid)
        self.assertEqual(calls, [{"name": "view", "arguments": {"frame": 41}}])
        self.assertFalse(normalizations)
        self.assertEqual(
            score_actions.parse("All done.\n" + action("finish", "summary", "Ready."))[0][0]["name"],
            "finish",
        )
        for invalid in (
            valid + valid,
            valid[:-8],
            valid + "extra",
            action("edit", "items", '[{"old":"a","new":"b"}]'),
            action("view", "path", "../bad"),
            action("view", "frame", "-1"),
        ):
            with self.subTest(case=invalid), self.assertRaises(ValueError):
                score_actions.parse(invalid)

    def test_skip_truncated_or_unreasoned_candidates_before_execution(self):
        row = {"task": "a", "step": 1, "stage": "segment", "kind": "write", "images": []}
        for reasoned, stopped, reason in [(True, False, "length"), (False, True, "no_thought")]:
            pred = {"thinking": reasoned, "stopped": stopped, "cot": 0, "tokens": 4}
            out = score_actions.inspect(row, pred, {}, None)
            self.assertEqual(out["verdict"], reason)
            self.assertFalse(out["parsed"] or out["stage_pass"])
