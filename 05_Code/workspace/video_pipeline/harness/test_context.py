import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
from types import SimpleNamespace
from . import run, context
from .export_steps import export, target_labels


def step(tool, args, result="ok", text=""):
    return {"text":text,"ops":[{"tool":tool,"args":args,"result":result}]}


class TestContext(TestCase):
    def test_mask(self):
        self.assertEqual(target_labels([1,2],[1,2,3,4]),[-100,-100,3,4])
        with self.assertRaises(ValueError):
            target_labels([1],[2,3])
        with self.assertRaises(ValueError):
            target_labels([1],[1,2,3],2)

    def test_state(self):
        t = [step("write_file",{"path":"video_plan.json","content":'{"segments":[],"design_notes":"old"}'}),
             step("run",{"command":"./audit.sh"},"verdict: REJECT"),
             step("edit_file",{"path":"video_plan.json","old":"old","new":"new"}),
             step("edit_file",{"path":"video_plan.json","old":"new","new":"bad"},"error: failed")]
        m = context.memory(t,56)
        self.assertEqual(m["plan"]["design"],"new")
        self.assertTrue(m["latest_checks"]["./audit.sh"]["recheck_after_edits"])
        self.assertEqual(m["file_last_modified_step"]["video_plan.json"],3)
        t.append(step("run",{"command":"./audit.sh"},"verdict: ACCEPT"))
        self.assertNotIn("REJECT",str(context.memory(t,55)))

    def test_compact(self):
        a = SimpleNamespace(max_steps=60,history_steps=4,context_budget=32768,max_tokens=65536,max_images=4,no_thinking=False)
        t = [step("read_file",{"path":"src/x.ts"},"huge "*30000),step("run",{"command":"./audit.sh"},"verdict: REJECT")]
        inputs,stats = context.select(t,"brief",Path("."),a,run.snapshot)
        self.assertEqual(stats["kept_steps"],1)
        self.assertLessEqual(stats["qwen_prompt_estimate"]+stats["reply_limit"],32768)
        self.assertEqual(inputs[-1]["tool_call_id"],inputs[-2]["tool_calls"][0]["id"])
        self.assertNotIn("huge",str(inputs))

    def test_images(self):
        t = [{"text":"","ops":[{"tool":"view_images","args":{},"images":[{"snap":f"{i}.jpeg"}]}]} for i in range(5)]
        msgs = run.snapshot(t,"brief",2)
        self.assertEqual([m["content"][-1]["file"] for m in msgs if isinstance(m["content"],list)],["3.jpeg","4.jpeg"])

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"sample"
            def response(name,arguments):
                r={"message":{"content":"","reasoning_content":"test-"+name,"tool_calls":[
                  {"id":"test","function":{"name":name,"arguments":json.dumps(arguments)}}]},"finish_reason":"tool_calls"}
                return SimpleNamespace(status_code=200,json=lambda:{"choices":[r],"usage":{}})
            with patch.object(run.requests,"post",side_effect=[response("read_file",{"path":"src/index.ts"}),response("finish",{"summary":"done"})]) as api, patch.object(run,"Workspace") as ws, patch("sys.argv",["run","--prompt","brief","--project-dir",str(d),"--model","deepseek-flash"]):
                ws.return_value.execute.side_effect=[{"result":"previous-tool-output"},{}]
                ws.return_value.verification={"accepted":True,"rendered":True,"verdict":"accept","report":"ok"}
                run.main()
            rows=[json.loads(x) for x in (d/"trace/steps.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows),2)
            for i,row in enumerate(rows):
                request=api.call_args_list[i].kwargs["json"]
                self.assertEqual(request["reasoning_effort"],"low")
                self.assertEqual(request["messages"],run.wire(row["messages"],d/"trace"))
                self.assertNotIn(row["target"]["reasoning_content"],str(row["messages"]))
                self.assertEqual(row["loss_on"],"target")
            self.assertNotIn("previous-tool-output",str(rows[0]))
            self.assertIn("previous-tool-output",str(rows[1]))
            self.assertEqual(export(d,49152)["saved"],2)
