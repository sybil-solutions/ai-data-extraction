import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from extract_antigravity import extract_root


def write_transcript_brain(root, uuid="conv-1"):
    brain = root / "brain" / uuid
    logs = brain / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    rows = [
        {"source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "hi",
         "step_index": 0, "created_at": "2026-01-01T00:00:00Z"},
        {"source": "MODEL", "type": "PLANNER_RESPONSE", "content": "hello",
         "step_index": 1, "created_at": "2026-01-01T00:00:01Z",
         "tool_calls": [{"name": "read"}]},
    ]
    (logs / "transcript_full.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows) + "{broken\n")
    steps = brain / ".system_generated" / "steps" / "0"
    steps.mkdir(parents=True)
    (steps / "output.txt").write_text("step zero output")
    msgs = brain / ".system_generated" / "messages"
    msgs.mkdir(parents=True)
    (msgs / "sys.json").write_text(json.dumps({"role": "system"}))
    (brain / "plan.md").write_text("# Plan")
    uploads = brain / ".user_uploaded"
    uploads.mkdir()
    (uploads / "note.bin").write_bytes(b"\x00\x01")
    return brain


def write_conversation_db(path, texts):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE trajectory_meta (id TEXT)")
    conn.execute("INSERT INTO trajectory_meta VALUES ('traj-1')")
    conn.execute("CREATE TABLE steps (idx INTEGER, step_type TEXT,"
                 " status TEXT, step_payload BLOB)")
    payload = b"\x0a\x04" + texts[0].encode() + b"\x00\xff"
    conn.execute("INSERT INTO steps VALUES (0,'USER_INPUT','done',?)",
                 (payload,))
    conn.commit()
    conn.close()


class ExtractAntigravityTests(unittest.TestCase):
    def test_brain_transcript_steps_artifacts_and_uploads(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "root"
            write_transcript_brain(root)
            convs, stats = extract_root(root, "antigravity", 0)
        self.assertEqual(len(convs), 1)
        conv = convs[0]
        self.assertEqual([m["role"] for m in conv["messages"]],
                         ["user", "assistant"])
        self.assertEqual(conv["messages"][0]["step_output"],
                         "step zero output")
        self.assertEqual(conv["messages"][1]["tool_calls"],
                         [{"name": "read"}])
        self.assertEqual(conv["artifacts"][0]["content"], "# Plan")
        self.assertEqual(conv["uploads"][0]["path"], "note.bin")
        self.assertNotIn("content", conv["uploads"][0])
        self.assertEqual(conv["system_messages"][0]["data"],
                         {"role": "system"})
        self.assertEqual(stats["bad_lines"], 1)

    def test_conversations_db_fallback_only(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "root"
            (root / "conversations").mkdir(parents=True)
            write_conversation_db(root / "conversations" / "db-only.db",
                                  ["fallback text"])
            convs, _ = extract_root(root, "antigravity", 0)
        self.assertEqual(len(convs), 1)
        self.assertEqual(convs[0]["source"], "antigravity-cli-db")
        self.assertEqual(convs[0]["messages"], [])
        self.assertEqual(convs[0]["trajectory"],
                         {"id": "traj-1"})
        self.assertIn("fallback text",
                      convs[0]["db_steps"][0]["texts"][0])


if __name__ == "__main__":
    unittest.main()
