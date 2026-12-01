import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
from extract_session import summarize, to_markdown


def export_doc():
    return {
        "info": {"id": "ses_x", "title": "t", "cost": 0, "tokens": {}},
        "messages": [
            {"type": "user", "text": "Create hello.txt containing hi, then reply DONE."},
            {"type": "assistant", "content": [
                {"type": "reasoning", "text": "one write is enough, then confirm"},
                {"type": "tool", "name": "write", "state": {
                    "input": {"path": "hello.txt", "content": "hi"},
                    "status": "completed", "content": "Created file successfully: hello.txt"}},
            ]},
            {"type": "assistant", "content": [
                {"type": "text", "text": "DONE"},
            ]},
            {"type": "assistant", "content": [
                {"type": "tool", "name": "edit", "state": {
                    "input": {"path": "missing.txt"}, "status": "error",
                    "error": "no such file"}},
            ]},
            {"type": "idle", "outcome": "succeeded"},
        ],
    }


class OpencodeExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_export(self, doc):
        path = self.root / "export.json"
        path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        return path

    def test_export_auto_detected_with_user_turn(self):
        s = summarize(self.write_export(export_doc()))
        self.assertEqual(s["format"], "opencode-export")
        self.assertEqual(s["task"], "Create hello.txt containing hi, then reply DONE.")
        self.assertEqual(s["user_turns"], 1)
        self.assertEqual(s["final"], "DONE")
        self.assertEqual(s["tool_calls"], 2)
        self.assertEqual(s["tool_errors"], 1)
        # files_from() collects paths from write/edit inputs regardless of
        # tool status (matches the claude/codex/omp parsers' behavior).
        self.assertEqual(s["files_written"], ["hello.txt", "missing.txt"])
        self.assertTrue(any(step.startswith("**thought:**") for step in s["steps"]))
        self.assertIn("no such file", json.dumps(s["failures"]))

    def test_export_compact_markdown_bounded(self):
        doc = export_doc()
        for i in range(400):
            doc["messages"].insert(1, {"type": "assistant", "content": [
                {"type": "tool", "name": "write", "state": {
                    "input": {"path": f"file-{i}.txt", "content": "x" * 900},
                    "status": "completed", "content": "unrelated output " * 50}},
            ]})
        s = summarize(self.write_export(doc))
        self.assertEqual(s["tool_calls"], 402)
        md = to_markdown(s, compact=True)
        self.assertLess(len(md), 4000)
        self.assertIn("Create hello.txt", s["task"])
        self.assertNotIn("unrelated output", md)

    def test_jsonl_stream_still_detected_as_opencode(self):
        trace = self.root / "run.jsonl"
        rows = [
            {"type": "step_start", "sessionID": "s", "part": {}},
            {"type": "tool_use", "sessionID": "s", "part": {"tool": "write", "state": {
                "input": {"path": "a.txt"}, "status": "completed", "output": "ok"}}},
            {"type": "text", "sessionID": "s", "part": {"text": "done"}},
        ]
        trace.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        s = summarize(trace)
        self.assertEqual(s["format"], "opencode")
        self.assertEqual(s["tool_calls"], 1)


if __name__ == "__main__":
    unittest.main()
