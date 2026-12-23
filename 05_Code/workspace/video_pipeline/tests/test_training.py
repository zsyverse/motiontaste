"""Four-stage lineage, split guards and an offline first-failure replay. No model or teacher API."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harness import short
from motion1000.training import data, lineage, mix, repair, rollout, tasks

from tests.test_rl import PLAN, SCENE, TASK, Studio, call, said


class ChainTests(unittest.TestCase):
    def test_parent_lineage_and_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(lineage.source("single", None, False))
            with self.assertRaises(ValueError):
                lineage.source("agent", None, False)
            model = root / "model"
            model.mkdir()
            weights = model / "model.safetensors"
            weights.write_bytes(b"mock weights")
            record = dict(
                files=lineage.artifacts(model),
                stage="single",
                probe=True,
                method="full",
                archives=data.ARCHIVES,
            )
            data.write(root / "complete.json", record)
            self.assertEqual(
                lineage.source("agent", root, True), data.digest(root / "complete.json")
            )
            with self.assertRaisesRegex(ValueError, "smoke"):
                lineage.source("agent", root, False)
            with self.assertRaisesRegex(ValueError, "stage"):
                lineage.source("repair", root, True)
            weights.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "weights"):
                lineage.source("agent", root, True)

    def test_no_cross_partition_or_future_supervision(self):
        a = data.subject_keys([{"task": "a", "source_ids": ["s"], "brief": "Draw a moon."}])
        b = data.subject_keys([{"task": "b", "source_ids": ["t"], "brief": "Draw A Moon!"}])
        with self.assertRaisesRegex(ValueError, "prompt"):
            data.disjoint(a, b, "test")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            path.write_text(json.dumps(TASK))
            with patch.object(rollout, "student_tasks", return_value=([TASK], {})) as choose:
                self.assertEqual(rollout.task_set(None, path, "repair"), [TASK])
                choose.assert_called_with(None, count=None, split="train")
                with (
                    patch.object(rollout, "student_tasks", return_value=([], {})),
                    self.assertRaises(ValueError),
                ):
                    rollout.task_set(None, path, "validation")

    def test_repair_dedup_is_by_prompt_even_on_another_canvas(self):
        first = {"task": "new", "brief": "A sunrise over a pier.", "split": "train"}
        old = dict(first, task="past", canvas={"width": 640})
        similar = dict(old, brief="A sunrise over a pier with three boats.")
        tasks.check_repair_split([first], [("single", [similar])])
        for previous in ("single", "agent"):
            with self.subTest(previous=previous), self.assertRaisesRegex(ValueError, previous):
                tasks.check_repair_split([first], [(previous, [old])])
        with self.assertRaisesRegex(ValueError, "prompt"):
            tasks.check_repair_split([first, old], [])
        with self.assertRaisesRegex(ValueError, "Non-training"):
            tasks.check_repair_split([dict(first, split="validation")], [])

    def test_repair_bank_is_pinned_and_mix_cannot_restore_old_tasks(self):
        fresh = dict(
            task="one",
            brief="A tea kettle",
            split="train",
            language="en",
            video_type=1,
            canvas={**TASK["canvas"], "durationInFrames": 150},
        )
        second = dict(fresh, task="two", brief="A tea kettle on a moving tray")
        old = dict(fresh, task="old", brief="Other training brief")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bank = root / "bank.jsonl"
            bank.write_text("".join(json.dumps(t) + "\n" for t in (fresh, second)))
            path = root / "tasks.jsonl"
            digest = data.digest(bank)
            with (
                patch.dict(os.environ, MT_REPAIR_BANK=str(bank)),
                patch.object(tasks, "REPAIR_SHA256", digest),
                patch.object(tasks, "REPAIR_SIZE", 2),
                patch.object(mix, "REPAIR_SHA256", digest),
                patch.object(tasks, "subjects", return_value=[old]),
            ):
                pilot, stats = tasks.student_tasks(root, count=1)
                self.assertEqual(pilot, [tasks.short_task(fresh)])
                self.assertEqual(stats["eligible"], 2)
                path.write_text(json.dumps(pilot[0]) + "\n")
                config = {"tasks": data.digest(path), "count": 1}
                self.assertEqual(mix.repair_metadata(root, path, config, {"one"}), {"one": fresh})
                with self.assertRaisesRegex(ValueError, "outside"):
                    mix.repair_metadata(root, path, config, {"two"})
                with self.assertRaisesRegex(ValueError, "must match"):
                    mix.repair_metadata(root, path, dict(config, tasks="changed"), {"one"})
                facts = {"counts": {"student": 1}, "bank_sha256": digest}
                (root / "subjects.jsonl").write_text(json.dumps(fresh) + "\n")
                mix.verify_selection(root, root, facts)
                with self.assertRaisesRegex(ValueError, "Only distinct"):
                    mix.verify_selection(
                        root, root, dict(facts, counts={"student": 1, "regular": 1})
                    )
                (root / "subjects.jsonl").write_text(json.dumps(old) + "\n")
                with self.assertRaisesRegex(ValueError, "Only distinct"):
                    mix.verify_selection(root, root, facts)
                path.write_text(json.dumps(tasks.short_task(old)) + "\n")
                with self.assertRaisesRegex(ValueError, "forbidden"):
                    rollout.task_set(root, path, "repair")
                with self.assertRaisesRegex(ValueError, "forbidden"):
                    mix.repair_metadata(root, path, config, {"old"})
                bank.write_text("")
                with self.assertRaisesRegex(ValueError, "Wrong repair bank"):
                    tasks.student_tasks(root)

    def test_sampling_and_metrics(self):
        items = [
            {"task": str(i), "language": "zh" if i < 5 else "en", "video_type": 1}
            for i in range(10)
        ]
        chosen = tasks.sample(items, 4, 23)
        self.assertEqual(chosen, tasks.sample(list(reversed(items)), 4, 23))
        self.assertEqual(sum(r["language"] == "zh" for r in chosen), 2)
        summary = rollout.summarize(
            [
                dict(
                    verdicts=["failed", "accept", "reject"],
                    tokens=33,
                    stop="step_limit",
                    delivered=False,
                )
            ]
        )
        self.assertEqual((summary["explicit_failures"], summary["next_accept"]), (2, 1))


class FailureStudio(Studio):
    def execute(self, name, args):
        from PIL import Image

        if "Segment" not in args["items"][0]["path"]:
            return super().execute(name, args)
        failed = args["items"][0].get("content") == "broken"
        tag = "REJECT" if failed else "ACCEPT"
        snap = "snaps/" + tag + ".png"
        path = self.directory / "trace" / snap
        path.parent.mkdir(exist_ok=True)
        Image.new("RGB", (128, 128), "black" if failed else "white").save(path)
        return {"result": "Saved src/Segment_1.tsx.\nverdict: " + tag, "images": [{"snap": snap}]}


@unittest.skipUnless(os.environ.get("QWEN_BASE"), "Needs the pinned offline processor")
class ReplayTests(unittest.TestCase):
    def test_processor_export(self):
        from motion1000.training.processor import reference
        from motion1000.training.sft import save_processor

        with tempfile.TemporaryDirectory() as tmp:
            save_processor(reference(), Path(tmp))

    def test_failure_to_new_batch(self):
        data.use_encoder()
        import encode_full

        with (
            tempfile.TemporaryDirectory() as tmp,
            short.profile(),
            patch.object(short, "Studio", FailureStudio),
        ):
            root = Path(tmp)
            work = root / "student"
            dest = rollout.folder(root, TASK)
            broken = [dict(SCENE[0], content="broken")]
            calls = iter([said(call("x", "write", "items", item)) for item in (PLAN, broken)])
            metrics = rollout.play(
                TASK, work, lambda *_: next(calls), purpose="repair", parent="S2"
            )
            self.assertEqual(metrics["stop"], "first_failure")
            data.write(work / "metrics.json", metrics)
            record = repair.student_state(TASK, work, "S2")
            ep, messages = repair.replay(TASK, work, record, dest)
            proc = encode_full.processor()
            with self.assertRaises(ValueError):
                repair.student_state(TASK, work, "wrong")
            self.assertIsNone(
                repair.correction(ep, messages, said("incomplete", stopped=False), proc.tokenizer)
            )
            self.assertIsNone(
                repair.correction(
                    ep, messages, said(call("x", "finish", "summary", "done")), proc.tokenizer
                )
            )
            row = repair.correction(
                ep, messages, said(call("y", "write", "items", SCENE)), proc.tokenizer
            )
            self.assertEqual(row["images"], ["trace/snaps/REJECT.png"])
            self.assertEqual([bool(t["ignore"]) for t in row["turns"]], [True, True, False])
            self.assertNotIn("verdict: ACCEPT", row["text"])
            self.assertIn("verdict: REJECT", row["text"])
            data.write(dest / "target.json", row)
            data.write(
                dest / "result.json",
                {
                    "accepted": True,
                    "task": TASK["task_id"],
                    "target": data.digest(dest / "target.json"),
                    "images": {n: data.digest(dest / n) for n in row["images"]},
                },
            )
            pack = root / "mix"
            (pack / "agent/images").mkdir(parents=True)
            verified = {TASK["task_id"]: data.digest(dest / "result.json")}
            hashes = {}
            rows = mix.examples(root, verified, pack / "agent", hashes)
            subjects = {
                TASK["task_id"]: {
                    "task": TASK["task_id"],
                    "split": "train",
                    "brief": TASK["prompt"],
                    "canvas": TASK["canvas"],
                }
            }
            info = mix.pack(pack, rows, subjects, hashes, {"counts": {"student": 1}})
            self.assertEqual((info["rows"], info["images"], info["supervised"]), (1, 1, 1))
            dataset = mix.MotionSFT(pack, "agent", "repair")
            start = dataset.items[0][-1]["spans"][0][0]
            x = dataset[0]
            self.assertTrue((x["labels"][0, :start] == -100).all())
            self.assertTrue((x["labels"][0, start:] == x["input_ids"][0, start:]).all())
            (work / row["images"][0]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "preview"):
                repair.replay(TASK, work, record, root / "stale")


@unittest.skipUnless(
    os.environ.get("HARNESS_RENDER_TEST") == "1" and os.environ.get("QWEN_BASE"),
    "Opt in to real rendering with an offline tokenizer",
)
class RenderReplayTests(unittest.TestCase):
    def test_rebuild_and_correct(self):
        from harness.test_render import PLAN as MOVIE
        from harness.test_render import SOURCE

        tag = '<svg width={640} height={360} viewBox="0 0 640 360">'
        broken = SOURCE.replace(tag, "<div>").replace("</svg>", "</div>")
        task = {
            **TASK,
            "canvas": {**TASK["canvas"], "durationInFrames": 90},
            "prompt": "A moving planet with an orbiting satellite.",
        }
        with tempfile.TemporaryDirectory() as tmp, short.profile():
            work = Path(tmp) / "student"
            actions = iter(
                [
                    said(
                        call(
                            "fixture 1",
                            "write",
                            "items",
                            [
                                {"path": "video_plan.json", "content": json.dumps(MOVIE)},
                            ],
                        )
                    ),
                    said(
                        call(
                            "fixture 2",
                            "write",
                            "items",
                            [
                                {"path": "src/Shared.tsx", "content": "export {};"},
                                {"path": "src/Segment_1.tsx", "content": broken},
                            ],
                        )
                    ),
                ]
            )
            metrics = rollout.play(
                task, work, lambda *_: next(actions), purpose="repair", parent="S2"
            )
            self.assertEqual(metrics["stop"], "first_failure")
            data.write(work / "metrics.json", metrics)
            record = repair.student_state(task, work, "S2")
            ep, messages = repair.replay(task, work, record, Path(tmp) / "corrected")
            answer = said(
                call(
                    "fixture 3",
                    "edit",
                    "items",
                    [
                        {"path": "src/Segment_1.tsx", "old": "<div>", "new": tag},
                        {"path": "src/Segment_1.tsx", "old": "</div>", "new": "</svg>"},
                    ],
                )
            )
            data.use_encoder()
            import encode_full

            row = repair.correction(ep, messages, answer, encode_full.processor().tokenizer)
            self.assertIsNotNone(row)
            self.assertEqual(row["turns"][-1]["verdict"], "accept")
            self.assertEqual((ep.directory / "src/Segment_1.tsx").read_text(), SOURCE)
            self.assertEqual((work / "src/Segment_1.tsx").read_text(), broken)
            self.assertFalse((ep.directory / "out/final.mp4").exists())


if __name__ == "__main__":
    unittest.main()
