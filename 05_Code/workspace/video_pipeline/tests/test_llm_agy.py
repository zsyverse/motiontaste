"""The Antigravity client accepts an answer only when every image was opened."""

import base64
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from pipeline import llm

IMAGE = {
    "type": "image_url",
    "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b"x").decode()},
}
MESSAGES = [{"role": "user", "content": [{"type": "text", "text": "Judge."}, IMAGE, IMAGE]}]


def stream(*tools, status="SUCCESS"):
    events = [
        {
            "event": "step_update",
            "step_update": {
                "step_type": "tool",
                "state": "DONE",
                "tool_name": name,
                "tool_info": {"parameters": {"Path": "/w/" + path}},
            },
        }
        for name, path in tools
    ]
    result = {
        "status": status,
        "response": '{"ok": 1}',
        "error": "quota",
        "usage": {"total_tokens": 9},
    }
    return "\n".join(json.dumps(e) for e in [*events, {"event": "result", "result": result}])


class AgyTests(unittest.TestCase):
    def ask(self, out):
        done = SimpleNamespace(stdout=out, stderr="", returncode=0)
        with mock.patch("subprocess.run", return_value=done) as run:
            answer = llm._agy_chat(MESSAGES, "agy-gemini-4-carbon-medium", 5)
        self.assertEqual(run.call_args.args[0][3:5], ["--model", "gemini-4-carbon-medium"])
        return answer

    def test_every_image_must_be_opened_and_nothing_else_used(self):
        both = [("read_file", "image_01.jpg"), ("read_file", "image_02.jpg")]
        text, usage = self.ask(stream(*both))
        self.assertEqual((text, usage["total_tokens"]), ('{"ok": 1}', 9))
        for out, why in (
            (stream(both[0]), "did not open"),
            (stream(*both, ("run_command", "x")), "other tools"),
            (stream(*both, status="ERROR"), "quota"),
        ):
            with self.assertRaisesRegex(RuntimeError, why):
                self.ask(out)


if __name__ == "__main__":
    unittest.main()
