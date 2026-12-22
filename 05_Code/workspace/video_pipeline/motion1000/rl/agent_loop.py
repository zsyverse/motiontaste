"""verl agent loop: one rollout of the four-tool agent.

    sample a reply -> run its tools in the environment -> append the tool messages -> repeat

Everything goes into one token sequence. Sampled tokens stay as they were sampled and get
mask 1, tool messages get mask 0, so the trained sequence is exactly what the policy read
and wrote. The environment (episode.py, its own process) decides when the rollout ends.

Registered through agent_loop.yaml. Settings come from the environment:
MOTION_RL_OUT (rollout root) and MOTION_RL_WORKERS (rollouts rendering at once).
"""

import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from motion1000.rl import episode
from PIL import Image
from posttraining.files import require
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

STEP_SECONDS = 1800  # one tool step includes at most one render and one clean rebuild
POOL = None


def pool():
    """Threads that wait for the environments. Their number bounds the renders at once."""
    global POOL
    if POOL is None:
        POOL = ThreadPoolExecutor(int(os.environ.get("MOTION_RL_WORKERS", "8")))
    return POOL


def with_images(messages):
    """Open the image files of tool messages the way SFT encoded them."""
    images = []
    for message in messages:
        if isinstance(message["content"], list):
            for part in message["content"]:
                if part["type"] == "image":
                    with Image.open(part["image"]) as im:
                        part["image"] = im.convert("RGB")
                    images.append(part["image"])
    return images


@dataclass
class Rollout:
    """The token sequence of one rollout and what is reported about it."""

    messages: list  # the conversation behind ids
    ids: list  # prompt and response tokens
    start: int  # length of the prompt
    limit: int  # longest ids allowed
    fields: dict  # handed to the reward manager
    mask: list = field(default_factory=list)  # one entry per response token, 1 = sampled
    logprobs: list = field(default_factory=list)
    scored: bool | None = (
        None  # whether the server returns log-probabilities, known after one reply
    )
    images: list = field(default_factory=list)
    request: str = field(default_factory=lambda: uuid4().hex)
    timing: dict = field(default_factory=lambda: {"generate_sequences": 0.0, "tool_calls": 0.0})


class FourToolAgentLoop(AgentLoopBase):
    merges_context_messages = True  # verl checks its token builder against the chat template
    environment = episode.Remote

    def __init__(self, *args, tools=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.end = self.tokenizer.convert_tokens_to_ids(episode.END)
        require(
            self.apply_chat_template_kwargs.get("enable_thinking") is True, "Set enable_thinking"
        )

    async def run(self, sampling_params, **kwargs):
        task = json.loads(kwargs["extra_info"]["task"])
        rollout = await self._open(task)
        cap = min(episode.BUDGET["total"], episode.BUDGET["reply"])
        env = None
        try:
            while True:
                reply = await self._sample(rollout, cap, sampling_params)
                if env is None:
                    env = self.environment(task, rollout.fields["directory"])
                answer = await self._act(rollout, env, reply)
                if "record" in answer:  # the rollout has ended
                    rollout.fields.update(
                        stop=answer["record"]["stop"], state=answer["record"]["state"]
                    )
                    break
                cap = answer["cap"]
                await self._read(rollout, answer["messages"])
        except (TimeoutError, RuntimeError, OSError) as exc:
            # A failure of the environment or the server says nothing about the policy.
            # The reward manager leaves the whole group without a gradient.
            rollout.fields["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        finally:
            if env is not None:
                env.close()
        return self._output(rollout)

    async def _open(self, task):
        """The prompt, and a new directory name for the workspace."""
        directory = (
            Path(os.environ["MOTION_RL_OUT"])
            / task["task_id"]
            / f"{time.time_ns()}-{uuid4().hex[:6]}"
        )
        messages = episode.conversation([], task)
        ids = await self.ct_build_initial_tokens(messages, tools=episode.TOOLS)
        return Rollout(
            messages=messages,
            ids=ids,
            start=len(ids),
            limit=min(episode.CONTEXT, len(ids) + self.rollout_config.response_length),
            fields={"directory": str(directory), "stop": None, "state": None, "error": None},
        )

    async def _sample(self, rollout, cap, sampling_params):
        """Sample one reply, append its tokens, and return it in the form the environment reads."""
        room = min(cap, rollout.limit - len(rollout.ids))
        if room < 1:  # no space left: the environment ends the rollout as context_limit
            return {"text": "", "stopped": False, "output": 0}
        began = time.monotonic()
        output = await self.server_manager.generate(
            request_id=rollout.request,
            prompt_ids=rollout.ids,
            sampling_params={**sampling_params, "max_tokens": room},
            image_data=rollout.images or None,
        )
        rollout.timing["generate_sequences"] += time.monotonic() - began
        if output.stop_reason not in ("completed", "length") or not output.token_ids:
            raise RuntimeError(f"generation {output.stop_reason}")  # e.g. aborted by the server
        require(len(output.token_ids) <= room, "The server ignored the reply limit")

        first = rollout.scored is None
        if first:
            rollout.scored = bool(output.log_probs)
        require(
            bool(output.log_probs) == rollout.scored, "Log-probabilities came for some replies only"
        )
        for key, value in output.extra_fields.items():
            if first or key == "max_global_steps":
                rollout.fields[key] = value

        merged, rollout.mask, rollout.logprobs = await self.ct_merge_assistant_token(
            rollout.ids,
            output.token_ids,
            rollout.mask,
            rollout.logprobs if rollout.scored else None,
            assistant_logprobs=output.log_probs if rollout.scored else None,
        )
        rollout.ids = merged.token_ids
        # Only the regular end token is removed. A reply ended by another stop token keeps it in
        # its text, which the environment rejects as a format error.
        text = self.tokenizer.decode(output.token_ids, skip_special_tokens=False)
        return {
            "text": text.removesuffix(episode.END),
            "stopped": output.stop_reason == "completed",
            "output": len(output.token_ids),
        }

    async def _act(self, rollout, env, reply):
        """Let the environment run the tools of one reply without blocking the other rollouts."""
        began = time.monotonic()
        try:
            return await asyncio.wait_for(
                self.loop.run_in_executor(pool(), env.step, reply), STEP_SECONDS
            )
        finally:
            rollout.timing["tool_calls"] += time.monotonic() - began

    async def _read(self, rollout, turn):
        """Append the tool messages of a turn and the header of the next reply, all with mask 0.

        `turn` starts with the assistant message. Its tokens are already in the sequence as sampled.
        """
        require(rollout.ids[-1] == self.end, "A rollout continued after an unfinished reply")
        known, new = [*rollout.messages, turn[0]], turn[1:]
        images = with_images(new)
        merged, mask, logprobs = await self.ct_merge_context_msg(
            known,
            known + new,
            rollout.ids,
            rollout.mask,
            rollout.logprobs if rollout.scored else None,
            tools=episode.TOOLS,
        )
        if len(merged.token_ids) >= rollout.limit:
            rollout.limit = len(rollout.ids)  # they do not fit: the next _sample() finds no room
            return
        rollout.ids, rollout.mask, rollout.logprobs = merged.token_ids, mask, logprobs
        rollout.messages, rollout.images = known + new, rollout.images + images

    def _output(self, rollout):
        return AgentLoopOutput(
            prompt_ids=rollout.ids[: rollout.start],
            response_ids=rollout.ids[rollout.start :],
            response_mask=rollout.mask,
            response_logprobs=rollout.logprobs if rollout.scored else None,
            multi_modal_data={"images": rollout.images} if rollout.images else {},
            mm_processor_kwargs=self._get_mm_processor_kwargs(None),
            num_turns=len(rollout.messages),
            metrics=rollout.timing,
            extra_fields=rollout.fields,
        )
