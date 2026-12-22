"""Stage 4: the rollout environment, the group reward and the training file."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from harness import context, short
from motion1000.rl import episode, group, prepare, reward, trial
from posttraining.files import IntegrityError

DATA = Path(__file__).resolve().parents[2]
NEEDS_DATASET = unittest.skipUnless(
    (DATA / "dataset/split_index.tsv").is_file(), "requires the benchmark split index"
)
CANVAS = {"width": 640, "height": 360, "fps": 30, "durationInFrames": 108}
TASK = {
    "task_id": "case",
    "mode": "T2V",
    "prompt": "A red dot crosses the frame.",
    "canvas": CANVAS,
    "meta": {"checks": ["a red dot is visible", "the dot moves left to right"]},
}
BUDGET = {"steps": 6, "total": 24576, "reply": 12288}
PLAN = [{"path": "video_plan.json", "content": '{"segments": []}\n'}]
SCENE = [{"path": "src/Segment_1.tsx", "content": "export const SegmentScene = () => null;\n"}]


def call(thought, name, key, value, **style):
    body = json.dumps(value, ensure_ascii=False, **style) if key in ("items", "frame") else value
    return (
        f"{thought}\n</think>\n\n<tool_call>\n<function={name}>\n<parameter={key}>\n{body}\n"
        "</parameter>\n</function>\n</tool_call>"
    )


VIEW = (
    "\n<tool_call>\n<function=view>\n<parameter=frame>\n1\n</parameter>\n</function>\n</tool_call>"
)


def said(text, stopped=True):
    return {"text": text, "stopped": stopped, "output": len(encode(text)) + int(stopped)}


def encode(text):
    return context.resources()[0].encode(text, add_special_tokens=False).ids


class Studio:
    """Canned tool results in the wording the real workspace uses."""

    def __init__(self, directory, images):
        self.directory = directory

    def execute(self, name, args):
        if name == "finish":
            (self.directory / "out/quality_gate.json").write_text('{"verdict": "accept"}')
            return {}
        if name == "view":
            return {
                "result": f"Viewed source {args['path']} (1 line)",
                "view": {"origin": "source"},
            }
        paths = ", ".join(item["path"] for item in args["items"])
        if "Segment" not in paths:
            return {"result": f"Saved {paths}.\nOK"}
        snap = self.directory / "trace/snaps/frame_000001.jpeg"
        snap.parent.mkdir(exist_ok=True)
        snap.write_bytes(b"preview")
        return {
            "result": f"Saved {paths}.\nverdict: ACCEPT",
            "images": [{"snap": "snaps/frame_000001.jpeg"}],
        }


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for item in (short.profile(), mock.patch.object(short, "Studio", Studio)):
            item.__enter__()
            self.addCleanup(item.__exit__, None, None, None)

    def play(self, replies, **budget):
        ep = episode.Episode(TASK, self.root / "run", **{**BUDGET, **budget})
        answers = [ep.observe(reply) for reply in replies]
        return ep.record(), answers

    def test_delivered_rollout_returns_what_the_model_reads_next(self):
        replies = [
            said(call("Plan the dot.", "write", "items", PLAN)),
            said(call("Draw it.", "write", "items", SCENE)),
            said(call("Matches the brief.", "finish", "summary", "A red dot crosses.")),
        ]
        record, answers = self.play(replies)
        self.assertEqual((record["stop"], record["state"]), ("accept", "accept"))
        self.assertEqual([t["verdict"] for t in record["turns"]], ["partial", "accept", "finish"])
        self.assertEqual(record["replies"], [r["text"] for r in replies])
        self.assertEqual(json.loads((self.root / "run/rollout.json").read_text()), record)
        self.assertEqual(
            [[m["role"] for m in new] for new in answers[:2]], [["assistant", "tool"]] * 2
        )
        self.assertIsNone(answers[2])
        self.assertEqual(answers[0][1]["content"], "Saved video_plan.json.\nOK")
        shown = answers[1][1]["content"]
        self.assertEqual([part["type"] for part in shown], ["text", "image"])
        self.assertEqual(shown[1]["image"], str(self.root / "run/trace/snaps/frame_000001.jpeg"))
        call_ = answers[0][0]["tool_calls"][0]
        self.assertEqual(
            (call_["type"], call_["function"]),
            ("function", {"name": "write", "arguments": {"items": PLAN}}),
        )
        # The messages render to the text the closed-loop evaluation feeds the model.
        opening = episode.conversation([], TASK)
        self.assertEqual([m["role"] for m in opening], ["system", "user"])
        self.assertIn("3.6 seconds (108 frames)", opening[1]["content"])
        text = context.resources()[1].render(
            messages=opening + answers[0] + answers[1],
            tools=episode.TOOLS,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        self.assertTrue(text.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n"), text[-200:])
        self.assertEqual(text.count("<|image_pad|>"), 1)
        for reply in replies[:2]:
            self.assertIn("<|im_start|>assistant\n<think>\n" + reply["text"] + "<|im_end|>\n", text)

    def test_unexecuted_last_reply_ends_the_rollout(self):
        cut = said("Plan the dot.\n</think>\n\n<tool_call>\n<function=write>", stopped=False)
        cases = [
            (cut, "length"),
            (said("", stopped=False), "context_limit"),
            (said("<tool_call>\n<function=finish>"), "no_thought"),
            (said("Plan.\n</think>\n\nI will write the plan next."), "bad_format"),
            (said(call("Both.", "finish", "summary", "x") + VIEW), "bad_format"),
        ]
        for n, (reply, stop) in enumerate(cases):
            ep = episode.Episode(TASK, self.root / str(n), **BUDGET)
            self.assertIsNone(ep.observe(reply))
            record = ep.record()
            self.assertEqual((record["stop"], record["replies"]), (stop, [reply["text"]]))
            self.assertEqual(json.loads((self.root / str(n) / "trace/turns.json").read_text()), [])
            with self.assertRaises(IntegrityError):
                ep.observe(reply)

    def test_budgets_end_the_rollout(self):
        first = said(call("Plan the dot.", "write", "items", PLAN))
        ep = episode.Episode(TASK, self.root / "a", **{**BUDGET, "total": first["output"] + 5})
        self.assertEqual(ep.cap(), first["output"] + 5)
        self.assertIsNotNone(ep.observe(first))
        self.assertEqual(ep.cap(), 5)
        self.assertIsNone(ep.observe(said("Draw", stopped=False)))
        self.assertEqual(ep.record()["stop"], "length")
        record, _ = self.play([first, said(call("Draw.", "write", "items", SCENE))], steps=2)
        self.assertEqual((record["stop"], record["state"]), ("step_limit", "accept"))
        ep = episode.Episode(TASK, self.root / "b", **{**BUDGET, "total": first["output"]})
        self.assertIsNone(ep.observe(first))
        self.assertEqual(ep.record()["stop"], "total_limit")

    def test_served_over_a_pipe(self):
        import io

        first = said(call("Plan the dot.", "write", "items", PLAN))
        start = {
            "task": TASK,
            "directory": str(self.root / "piped"),
            "budget": BUDGET,
            "extra": {"group": 8},
        }
        lines = [start, first, said("no thought")]
        source = io.StringIO("".join(json.dumps(x) + "\n" for x in lines))
        wire = io.StringIO()
        episode.serve(source, wire)
        answers = [json.loads(line) for line in wire.getvalue().splitlines()]
        self.assertEqual([sorted(a) for a in answers], [["cap", "messages"], ["record"]])
        self.assertEqual(answers[0]["cap"], 12288)
        self.assertEqual(
            (answers[1]["record"]["stop"], answers[1]["record"]["group"]), ("no_thought", 8)
        )
        wire = io.StringIO()
        episode.serve(io.StringIO("not json\n"), wire)
        self.assertIn("JSONDecodeError", json.loads(wire.getvalue())["error"])
        with self.assertRaisesRegex(IntegrityError, "empty workspace"):
            episode.Remote(TASK, self.root / "piped")


class Judge:
    """Accepts the first check only. Prefers the movie that comes first in `ranking`."""

    def __init__(self, ranking=None, fail=None):
        self.ranking, self.fail, self.calls = ranking, fail, []

    def __call__(self, content, tag, name, need):
        self.calls.append((tag, name))
        if tag == self.fail:
            raise RuntimeError("judge unavailable")
        shown = [part["image_url"] for part in content if part["type"] == "image_url"]
        if tag == "rl_checklist":
            return {
                "checks": [
                    {"n": 1, "holds": True},
                    {"n": 2, "holds": "yes"},
                    {"n": 9, "holds": True},
                ]
            }
        if self.ranking is None:
            return {"winner": "tie"}
        first, second = shown[0], shown[len(shown) // 2]
        return {"winner": "1" if self.ranking.index(first) < self.ranking.index(second) else "2"}


def protocol():
    return SimpleNamespace(
        JUDGE="evaluation-judge",
        timestamps=lambda seconds: [0.5, 1.5, 2.5, 3.5],
        frames_at=lambda movie, times, tmp, tag: [movie] * len(times),
        img=lambda movie: {"type": "image_url", "image_url": movie.parent.parent.name},
        validity=lambda task, movie: {
            "valid": movie.read_bytes() == b"movie",
            "why": "blank frames",
        },
        ask=lambda content, model, tag, name, need: {"model": model},
    )


class RewardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patch = mock.patch.object(reward, "protocol", protocol)
        patch.start()
        self.addCleanup(patch.stop)

    def group(self, *kinds):
        rollouts = []
        self.root = Path(tempfile.mkdtemp(dir=self.root))
        for k, kind in enumerate(kinds):
            d = self.root / str(k)
            (d / "out").mkdir(parents=True)
            brief = {"prompt": TASK["prompt"], "width": 640, "height": 360}
            if kind == "other":
                brief["prompt"] = "Another brief."
            (d / "task.json").write_text(json.dumps(brief))
            if kind != "missing":
                (d / "out/final.mp4").write_bytes(b"still" if kind == "blank" else b"movie")
            stop, _, state = kind.partition(":")
            if stop not in ("review", "step_limit", "bad_format"):
                stop, state = "accept", "accept"
            rollouts.append((d, {"stop": stop, "state": state or None}))
        return rollouts

    def test_every_delivered_movie_beats_every_undelivered_one(self):
        judge = Judge()
        rows = reward.score_group(
            TASK,
            self.group("ok", "review:review", "step_limit:accept", "missing", "blank", "other"),
            judge,
        )
        self.assertEqual([r["reward"] for r in rows], [0.75, 0.3, 0.4, 0, 0.2, 0])
        self.assertEqual(rows[0]["checks"], [True, False])
        self.assertEqual(
            (rows[0]["checklist"], rows[0]["preference"], rows[0]["games"]), (0.5, 0.5, 0)
        )
        self.assertEqual(
            [r["why"] for r in rows[1:]],
            [
                "review",
                "step_limit",
                "no final movie",
                "blank frames",
                "workspace belongs to another brief",
            ],
        )
        self.assertEqual(judge.calls, [("rl_checklist", "case")])
        self.assertGreater(reward.DELIVERY, max(reward.PROGRESS.values()))
        self.assertAlmostEqual(reward.DELIVERY + reward.CHECKLIST + reward.PREFERENCE, 1)

    def test_a_group_without_delivery_is_ranked_by_progress_and_needs_no_judge(self):
        judge = Judge()
        kinds = (
            "bad_format",
            "step_limit:plan",
            "step_limit:failed",
            "step_limit:reject",
            "bad_format:accept",
        )
        rows = reward.score_group(TASK, self.group(*kinds), judge)
        self.assertEqual([r["reward"] for r in rows], [0, 0.1, 0.1, 0.2, 0.4])
        self.assertEqual(judge.calls, [])

    def test_progress_is_the_state_left_behind(self):
        def saved(check):
            return {"tool": "write", "result": "Saved src/Segment_1.tsx.\n" + check}

        plan, broken = (
            saved("OK"),
            saved("FAILED:\n- src/Segment_1.tsx(1,1): error TS1005: ';' expected."),
        )
        accept, reject = saved("verdict: ACCEPT"), saved("verdict: REJECT\n- [must fix] text")
        refused = {"tool": "edit", "result": "error: no changes applied. old text not found"}
        cases = [
            ([], None),
            ([broken], None),
            ([plan, broken], "failed"),
            ([plan, accept, refused], "accept"),
            ([plan, accept, reject], "reject"),
            ([plan, accept, broken], "failed"),
            ([plan, saved("something new")], "failed"),
        ]
        for ops, state in cases:
            self.assertEqual(episode.settled(None, ops), state)
            self.assertIn(state, reward.PROGRESS)

    def test_preference_is_the_win_rate_among_delivered_movies(self):
        for ranking in ("013", "310", "103"):
            judge = Judge(ranking)
            rows = reward.score_group(TASK, self.group("ok", "ok", "bad_format", "ok"), judge)
            wins = {k: rows[int(k)]["preference"] for k in "013"}
            self.assertEqual(wins, dict(zip(ranking, (1.0, 0.5, 0.0), strict=True)))
            self.assertEqual([r["reward"] for r in rows][2], 0)
            self.assertEqual([r.get("games") for r in rows], [2, 2, None, 2])
            for k, a in wins.items():
                self.assertAlmostEqual(rows[int(k)]["reward"], 0.5 + 0.35 * 0.5 + 0.15 * a)
            self.assertEqual(
                judge.calls[3:],
                [("rl_pair", "case:0:1"), ("rl_pair", "case:0:3"), ("rl_pair", "case:1:3")],
            )
        tie = reward.score_group(TASK, self.group("ok", "ok"), Judge())
        self.assertEqual([r["preference"] for r in tie], [0.5, 0.5])
        limited = reward.score_group(TASK, self.group(*["ok"] * 6), Judge("012345"), opponents=2)
        self.assertEqual([r["games"] for r in limited], [2] * 6)
        self.assertEqual([r["preference"] for r in limited], [1.0, 0.5, 0.5, 0.5, 0.5, 0.0])

    def test_missing_judgement_is_an_error_and_judges_stay_separate(self):
        for tag in ("rl_checklist", "rl_pair"):
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                reward.score_group(TASK, self.group("ok", "ok"), Judge(fail=tag))
        with self.assertRaisesRegex(IntegrityError, "differ"):
            reward.judge("evaluation-judge")
        self.assertEqual(reward.judge("reward-judge")([], "t", "n", "k"), {"model": "reward-judge"})

    def test_comparison_schedule(self):
        self.assertEqual(len(reward.pairs(8)), 28)
        self.assertEqual(reward.pairs(1), [])
        self.assertEqual(reward.pairs(3, 2), [(0, 1), (0, 2), (1, 2)])
        for n, k in ((8, 2), (8, 4), (7, 4)):
            games = reward.pairs(n, k)
            self.assertEqual(len(set(games)), n * k // 2)
            self.assertTrue(all(sum(i in g for g in games) == k for i in range(n)))
        with self.assertRaises(IntegrityError):
            reward.pairs(8, 3)

    @NEEDS_DATASET
    def test_only_rl_training_briefs_are_eligible(self):
        index = DATA / "dataset/split_index.tsv"
        rows = [
            json.loads(line)
            for line in (DATA / "dataset/train/coder_rl_2k/coder_rl_2k_all.jsonl")
            .read_text()
            .splitlines()
        ]
        kept = reward.eligible(rows, index)
        self.assertEqual(len(rows), 2000)
        self.assertTrue(0 < len(kept) < len(rows))
        self.assertTrue(
            all(t["mode"] == "T2V" and not t["assets"] and reward.seconds(t) <= 15 for t in kept)
        )
        held = (DATA / "dataset/benchmark/benchmark_lite_100.jsonl").read_text().splitlines()[0]
        with self.assertRaisesRegex(IntegrityError, "is not in"):
            reward.eligible([json.loads(held)], index)


class GroupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patch = mock.patch.object(reward, "protocol", protocol)
        patch.start()
        self.addCleanup(patch.stop)

    def members(self, *kinds, error=None):
        out = []
        root = Path(tempfile.mkdtemp(dir=self.root))
        for k, kind in enumerate(kinds):
            d = root / str(k)
            (d / "out").mkdir(parents=True)
            (d / "task.json").write_text(
                json.dumps({"prompt": TASK["prompt"], "width": 640, "height": 360})
            )
            (d / "out/final.mp4").write_bytes(b"movie")
            out.append(
                {
                    "task": TASK,
                    "directory": str(d),
                    "stop": kind,
                    "state": "accept" if kind == "accept" else "plan",
                    "error": None,
                }
            )
        if error:
            out[-1].update(stop=None, error=error)
        return out

    def test_settled_group_is_saved_next_to_each_rollout(self):
        members = self.members("accept", "accept", "length")
        rows = group.score(members, Judge("01"), opponents=None)
        self.assertEqual([r["reward"] for r in rows], [0.825, 0.675, 0.1])
        self.assertEqual([r["skipped"] for r in rows], [""] * 3)
        saved = json.loads(Path(members[1]["directory"], "reward.json").read_text())
        self.assertEqual(
            (saved["reward"], saved["preference"], saved["group"], saved["task"]),
            (0.675, 0.0, ["0", "1", "2"], "case"),
        )

    def test_lost_environment_or_judge_leaves_the_group_without_a_gradient(self):
        cases = [
            (
                self.members("accept", "accept", error="RuntimeError: renderer crashed"),
                Judge(),
                "renderer crashed",
            ),
            (self.members("accept", "accept"), Judge(fail="rl_pair"), "unavailable"),
        ]
        for members, judge, reason in cases:
            rows = group.score(members, judge)
            self.assertEqual([r["reward"] for r in rows], [0.0, 0.0])
            self.assertTrue(all(reason in r["skipped"] for r in rows))
            self.assertIn(
                reason,
                json.loads(Path(members[0]["directory"], "reward.json").read_text())["skipped"],
            )

    def test_a_judge_that_keeps_failing_stops_the_run(self):
        def played(skipped="", delivered=True, error=None):
            return [{"error": error, "row": {"skipped": skipped, "delivered": delivered}}]

        guard = group.Guard(lambda members: [m["row"] for m in members], limit=2)
        for members in (
            played("quota"),
            played(),  # an answer resets the count
            played("quota"),
            played("crash", error="crash"),  # the judge was not asked
            played(delivered=False),
        ):
            guard(members)
        with self.assertRaisesRegex(RuntimeError, "2 groups in a row: quota"):
            guard(played("quota"))

    def test_trial_reports_order_and_judge_agreement(self):
        def row(checks, points):
            return {"checks": checks, "points": points, "seconds": 8}

        report = trial.summary(
            {
                "x": {
                    "1": row([[True, True], [True, False]], [1, 1]),
                    "2": row([[True], [True]], [1, 0]),
                },
                "y": {"1": row([[True, True], [True, True]], [1, 1])},
            }
        )
        self.assertEqual(report["judges"]["x"]["same_answer_in_both_orders"], 0.5)
        self.assertEqual(report["judges"]["x"]["seconds_per_call"], 2)
        self.assertEqual(
            report["agreement"]["x / y"], {"briefs": 1, "checks": 0.75, "preference": 1}
        )

    def test_rewards_wait_for_the_whole_group(self):
        settled = []

        def settle(members):
            settled.append(list(members))
            return [{"reward": float(m)} for m in members]

        async def play():
            groups = group.Groups(3, settle, jobs=1, wait=5)
            early = [asyncio.ensure_future(groups.join("a", m)) for m in (1, 2)]
            other = asyncio.ensure_future(groups.join("b", 7))
            await asyncio.sleep(0.05)
            self.assertFalse(any(f.done() for f in [*early, other]))
            self.assertEqual(settled, [])
            last = await groups.join("a", 3)
            rest = await asyncio.gather(*early)
            again = await asyncio.gather(*(groups.join("a", m) for m in (4, 5, 6)))
            other.cancel()
            return [*rest, last], again

        first, again = asyncio.run(play())
        self.assertEqual(first, [{"reward": 1.0}, {"reward": 2.0}, {"reward": 3.0}])
        self.assertEqual(again, [{"reward": 4.0}, {"reward": 5.0}, {"reward": 6.0}])
        self.assertEqual(settled, [[1, 2, 3], [4, 5, 6]])

    def test_incomplete_group_and_broken_scoring_stop_the_run(self):
        async def short_group():
            await group.Groups(2, lambda members: [], wait=0.05).join("a", 1)

        with self.assertRaisesRegex(RuntimeError, "Only 1 of 2 rollouts of a arrived"):
            asyncio.run(short_group())

        async def broken():
            groups = group.Groups(2, lambda members: 1 / 0, wait=5)
            return await asyncio.gather(
                groups.join("a", 1), groups.join("a", 2), return_exceptions=True
            )

        self.assertEqual([type(x) for x in asyncio.run(broken())], [ZeroDivisionError] * 2)


class PrepareTests(unittest.TestCase):
    @NEEDS_DATASET
    def test_rows_carry_the_brief_and_the_estimate_needs_no_parquet(self):
        row = prepare.rows([TASK])[0]
        self.assertEqual((row["agent_name"], row["extra_info"]["index"]), ("four_tool_agent", 0))
        self.assertEqual(json.loads(row["extra_info"]["task"]), TASK)
        self.assertEqual(row["prompt"], episode.conversation([], TASK))
        self.assertIn(
            "four_tool_agent", (Path(episode.__file__).parent / "agent_loop.yaml").read_text()
        )
        tasks = DATA / "dataset/train/coder_rl_2k/coder_rl_2k_all.jsonl"
        with mock.patch("builtins.print"):
            report = prepare.main(["--tasks", str(tasks)])
            fewer = prepare.main(["--tasks", str(tasks), "--group", "4", "--opponents", "2"])
        n = report["eligible_briefs"]
        self.assertEqual((report["briefs"], report["rollouts_per_epoch"]), (2000, n * 8))
        self.assertEqual(report["judge_calls_at_most"], n * (8 + 28))
        self.assertEqual(fewer["judge_calls_at_most"], n * (4 + 4))
        self.assertNotIn("parquet", report)
        with mock.patch("builtins.print"), self.assertRaisesRegex(IntegrityError, "is not in"):
            prepare.main(["--tasks", str(DATA / "dataset/benchmark/benchmark_lite_100.jsonl")])


if __name__ == "__main__":
    unittest.main()
