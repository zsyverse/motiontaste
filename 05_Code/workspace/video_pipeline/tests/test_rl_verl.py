"""Stage 4 inside verl: the trained token stream and the reward manager.

Needs verl and the Qwen3.5-9B processor files (QWEN_BASE). Skipped elsewhere.
"""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from harness import context, short
from PIL import Image

from tests.test_rl import BUDGET, PLAN, SCENE, TASK, Studio, call

try:
    from motion1000.rl import agent_loop, episode, group, reward, reward_manager
    from omegaconf import OmegaConf
    from transformers import AutoProcessor
    from verl import DataProto
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap
    from verl.utils.dataset.rl_dataset import RLHFDataset
    from verl.workers.rollout.replica import TokenOutput
except ImportError as missing:
    raise unittest.SkipTest(f"verl is not installed here: {missing}") from None
if not os.environ.get("QWEN_BASE"):
    raise unittest.SkipTest("QWEN_BASE is not set")

PROCESSOR = AutoProcessor.from_pretrained(os.environ["QWEN_BASE"], local_files_only=True)
TOKENIZER = PROCESSOR.tokenizer
END = TOKENIZER.convert_tokens_to_ids("<|im_end|>")
PAD = TOKENIZER.convert_tokens_to_ids("<|image_pad|>")


def encode(text):
    return TOKENIZER.encode(text, add_special_tokens=False)


class Pictures(Studio):
    """The canned workspace, with a real preview image."""

    def execute(self, name, args):
        result = super().execute(name, args)
        for image in result.get("images", []):
            Image.new("RGB", (640, 360), (200, 30, 30)).save(
                self.directory / "trace" / image["snap"]
            )
        return result


class Local:
    """The environment in this process, behind the interface of episode.Remote."""

    def __init__(self, task, directory):
        self.episode = episode.Episode(task, directory, **BUDGET)

    def step(self, reply):
        new = self.episode.observe(reply)
        if new is None:
            return {"record": self.episode.record()}
        return {"messages": json.loads(json.dumps(new)), "cap": self.episode.cap()}

    def close(self):
        pass


class Server:
    """Plays scripted replies and keeps what the policy was shown."""

    def __init__(self, replies, logprobs=True):
        self.replies, self.logprobs, self.calls = list(replies), logprobs, []

    async def generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, **kwargs):
        self.calls.append((list(prompt_ids), dict(sampling_params), len(image_data or [])))
        text, stopped = self.replies.pop(0)
        ids = encode(text) + ([END] if stopped else [])
        return TokenOutput(
            token_ids=ids,
            log_probs=[-0.5] * len(ids) if self.logprobs else None,
            stop_reason="completed" if stopped else "length",
        )


def loop(server, response_length=45056):
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {"prompt_length": 4096, "response_length": response_length}
            },
            "data": {
                "apply_chat_template_kwargs": {"enable_thinking": True},
                "truncation": "error",
            },
        }
    )
    return agent_loop.FourToolAgentLoop(
        trainer_config=DictConfigWrap(config),
        server_manager=server,
        tokenizer=TOKENIZER,
        processor=PROCESSOR,
        dataset_cls=RLHFDataset,
        data_config=DictConfigWrap(config.data),
        hf_model_type="qwen3_5",
    )


class StreamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        patches = (
            short.profile(),
            mock.patch.object(short, "Studio", Pictures),
            mock.patch.object(agent_loop.FourToolAgentLoop, "environment", Local),
            mock.patch.dict(os.environ, {"MOTION_RL_OUT": str(self.root)}),
        )
        for item in patches:
            item.__enter__()
            self.addCleanup(item.__exit__, None, None, None)

    def play(self, replies, **options):
        server = Server(replies)
        row = {"extra_info": {"task_id": TASK["task_id"], "task": json.dumps(TASK)}}

        async def rollout():  # verl binds an agent loop to the event loop it is created in
            return await loop(server, **options).run({"temperature": 1.0}, **row)

        return asyncio.run(rollout()), server

    def reference(self, directory, last):
        """The conversation as SFT and the closed-loop evaluation encode it."""
        turns = json.loads((directory / "trace/turns.json").read_text())
        messages = episode.conversation(turns[:-1], TASK, directory / "trace")
        text = context.resources()[1].render(
            messages=[json.loads(json.dumps(m)) for m in messages],
            tools=episode.TOOLS,
            enable_thinking=True,
            add_generation_prompt=True,
        )
        images = []
        for message in messages:
            for part in message["content"] if isinstance(message["content"], list) else []:
                if part["type"] == "image":
                    with Image.open(part["image"]) as im:
                        images.append(im.convert("RGB"))
        data = PROCESSOR(
            text=[text + last + "<|im_end|>"], images=images or None, add_special_tokens=False
        )
        return list(data["input_ids"][0]), len(images)

    def test_stream_equals_the_sft_encoding_and_only_sampled_tokens_are_trained(self):
        replies = [
            call("Plan the dot.", "write", "items", PLAN),
            call("Draw it.", "write", "items", SCENE),
            call("Matches the brief.", "finish", "summary", "A red dot crosses."),
        ]
        output, server = self.play([(r, True) for r in replies])
        self.assertEqual(
            (
                output.extra_fields["stop"],
                output.extra_fields["state"],
                output.extra_fields["error"],
            ),
            ("accept", "accept", None),
        )
        directory = Path(output.extra_fields["directory"])
        expected, images = self.reference(directory, replies[-1])
        stream = output.prompt_ids + output.response_ids
        self.assertEqual(stream, expected)
        self.assertEqual((images, len(output.multi_modal_data["images"])), (1, 1))
        self.assertGreater(stream.count(PAD), 1)
        sampled = [t for t, m in zip(output.response_ids, output.response_mask, strict=True) if m]
        self.assertEqual(sampled, [t for r in replies for t in [*encode(r), END]])
        self.assertEqual(len(output.response_logprobs), len(output.response_ids))
        self.assertEqual(sum(1 for p in output.response_logprobs if p), len(sampled))
        # Each request continues the stream so far, with the images shown up to then.
        for (ids, _params, shown), before in zip(server.calls, (0, 0, 1), strict=True):
            self.assertEqual((ids, shown), (stream[: len(ids)], before))
        self.assertEqual(server.calls[0][1]["max_tokens"], 12288)
        self.assertEqual(server.calls[0][0], output.prompt_ids)

    def test_reply_the_template_would_rewrite_is_trained_as_sampled(self):
        compact = call("Plan.", "write", "items", PLAN, separators=(",", ":"))
        cut = "Draw it.\n</think>\n\n<tool_call>\n<function=write>"
        output, server = self.play([(compact, True), (cut, False)])
        self.assertEqual(output.extra_fields["stop"], "length")
        sampled = [t for t, m in zip(output.response_ids, output.response_mask, strict=True) if m]
        self.assertEqual(sampled, [*encode(compact), END, *encode(cut)])
        self.assertEqual(output.response_ids[-len(encode(cut)) :], encode(cut))

    def test_tool_messages_that_do_not_fit_end_the_rollout(self):
        first = call("Plan the dot.", "write", "items", PLAN)
        output, server = self.play([(first, True)], response_length=len(encode(first)) + 8)
        self.assertEqual((output.extra_fields["stop"], len(server.calls)), ("context_limit", 1))
        self.assertEqual(output.response_ids, [*encode(first), END])

    def test_reply_ended_by_another_stop_token_is_a_format_error(self):
        class Other(Server):
            async def generate(self, request_id, **kwargs):
                output = await super().generate(request_id, **kwargs)
                output.token_ids[-1] = TOKENIZER.convert_tokens_to_ids("<|endoftext|>")
                return output

        row = {"extra_info": {"task_id": TASK["task_id"], "task": json.dumps(TASK)}}

        async def rollout():
            server = Other([(call("Plan.", "write", "items", PLAN), True)])
            return await loop(server).run({"temperature": 1.0}, **row)

        output = asyncio.run(rollout())
        self.assertEqual(
            (output.extra_fields["stop"], output.extra_fields["error"]), ("bad_format", None)
        )

        class Aborted(Server):
            async def generate(self, request_id, **kwargs):
                return TokenOutput(token_ids=[], stop_reason="aborted")

        async def aborted():
            return await loop(Aborted([])).run({"temperature": 1.0}, **row)

        output = asyncio.run(aborted())
        self.assertEqual(output.extra_fields["error"], "RuntimeError: generation aborted")
        self.assertEqual((output.response_ids, output.response_mask), ([], []))

    def test_environment_failure_keeps_the_rollout_and_reports_it(self):
        class Broken(Local):
            def step(self, reply):
                raise RuntimeError("renderer crashed")

        with mock.patch.object(agent_loop.FourToolAgentLoop, "environment", Broken):
            output, _ = self.play([(call("Plan.", "write", "items", PLAN), True)])
        self.assertEqual(output.extra_fields["error"], "RuntimeError: renderer crashed")
        self.assertEqual(sum(output.response_mask), len(output.response_ids))


class RewardManagerTests(unittest.TestCase):
    def test_group_is_scored_together_and_reported_per_rollout(self):
        config = OmegaConf.create(
            {"reward": {"num_workers": 1}, "actor_rollout_ref": {"rollout": {"n": 2}}}
        )
        seen = []

        def score(members, ask, opponents):
            seen.append(([m["directory"] for m in members], opponents))
            return [
                {
                    "delivered": True,
                    "checklist": 1.0,
                    "preference": 1.0,
                    "reward": 1.0,
                    "skipped": "",
                },
                {"delivered": False, "progress": 0.3, "reward": 0.3, "skipped": ""},
            ]

        def item(directory, stop):
            fields = {"directory": directory, "stop": stop, "state": "review", "error": None}
            info = {"task_id": "case", "task": json.dumps(TASK)}
            return DataProto.from_dict(
                tensors={"responses": __import__("torch").zeros(1, 1)},
                non_tensors={"extra_info": [info], "tool_extra_fields": [fields]},
            )

        async def both():
            with (
                mock.patch.dict(
                    os.environ, {"MOTION_RL_JUDGE": "reward-judge", "MOTION_RL_OPPONENTS": "2"}
                ),
                mock.patch.object(group, "score", score),
                mock.patch.object(
                    reward, "protocol", lambda: SimpleNamespace(JUDGE="eval-judge", ask=None)
                ),
            ):
                manager = reward_manager.GroupRewardManager(config, TOKENIZER, None)
            return await asyncio.gather(
                manager.run_single(item("a", "accept")), manager.run_single(item("b", "length"))
            )

        first, second = asyncio.run(both())
        self.assertEqual(seen, [(["a", "b"], 2)])
        self.assertEqual(first["reward_score"], 1.0)
        self.assertEqual(
            first["reward_extra_info"],
            {
                "delivered": 1.0,
                "progress": 0.0,
                "checklist": 1.0,
                "preference": 1.0,
                "skipped": 0.0,
            },
        )
        self.assertEqual(
            (second["reward_score"], second["reward_extra_info"]["progress"]), (0.3, 0.3)
        )


if __name__ == "__main__":
    unittest.main()
