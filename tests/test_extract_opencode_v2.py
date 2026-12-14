import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from extract_opencode_v2 import extract_legacy, extract_v2


def make_v2_db(path):
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE session_v2 (id TEXT, project_id TEXT, parent_id TEXT,"
        " slug TEXT, directory TEXT, title TEXT, version TEXT, share_url TEXT,"
        " time_created INTEGER, time_updated INTEGER, time_archived INTEGER,"
        " workspace_id TEXT, agent TEXT, cost REAL, tokens_input INTEGER,"
        " tokens_output INTEGER, tokens_reasoning INTEGER,"
        " tokens_cache_read INTEGER, tokens_cache_write INTEGER,"
        " summary_additions INTEGER, summary_deletions INTEGER,"
        " summary_files INTEGER, summary_diffs TEXT, permission TEXT,"
        " revert TEXT, metadata TEXT, model TEXT, path TEXT)")
    conn.execute(
        "CREATE TABLE session_message (id TEXT, session_id TEXT, type TEXT,"
        " seq INTEGER, time_created INTEGER, data TEXT)")
    conn.execute(
        "CREATE TABLE session_part (message_id TEXT, ordinal INTEGER,"
        " time_created INTEGER, data TEXT)")
    conn.execute(
        "INSERT INTO session_v2 VALUES ('ses_1','p1',NULL,'slug','/work',"
        "'Title','2.3.0',NULL,100,200,NULL,NULL,'build',0, 10,20,0,0,0,"
        " 1,2,3,'[]',NULL,NULL,NULL,NULL,'/work')")
    now = 100
    for mid, mtype, seq, data in [
        ("msg_1", "user", 0, {"text": "hello", "time": {"created": now}}),
        ("msg_2", "assistant", 1,
         {"time": {"created": now + 1}, "model": {"id": "m1"}}),
    ]:
        conn.execute(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?)",
            (mid, "ses_1", mtype, seq, now, json.dumps(data)))
    # User text is duplicated as a part; it must not appear twice.
    for mid, ordinal, part in [
        ("msg_1", 0, {"type": "text", "text": "hello"}),
        ("msg_2", 0, {"type": "reasoning", "text": "thinking"}),
        ("msg_2", 1, {"type": "text", "text": "done"}),
        ("msg_2", 2, {"type": "tool", "name": "bash", "callID": "c1",
                      "state": {"input": {"command": "ls"},
                                "output": "a.py"}}),
    ]:
        conn.execute("INSERT INTO session_part VALUES (?,?,?,?)",
                     (mid, ordinal, now, json.dumps(part)))
    conn.commit()
    return conn


def make_embedded_db(path):
    conn = make_v2_db(path)
    conn.execute("DELETE FROM session_part")
    conn.execute(
        "UPDATE session_message SET data=? WHERE id='msg_2'",
        (json.dumps({"time": {"created": 101},
                     "content": [{"type": "text", "text": "embedded"}]}),))
    conn.commit()
    return conn


def make_legacy_db(path):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE session (id TEXT, project_id TEXT,"
                 " parent_id TEXT, slug TEXT, directory TEXT, title TEXT,"
                 " version TEXT, time_created INTEGER, time_updated INTEGER,"
                 " time_archived INTEGER)")
    conn.execute("CREATE TABLE message (id TEXT, session_id TEXT,"
                 " time_created INTEGER, data TEXT)")
    conn.execute("CREATE TABLE part (session_id TEXT, message_id TEXT,"
                 " time_created INTEGER, id TEXT, data TEXT)")
    conn.execute("INSERT INTO session VALUES ('ses_old','p1',NULL,'s',"
                 "'/work','Old','1.0',100,200,NULL)")
    conn.execute("INSERT INTO message VALUES ('msg_1','ses_old',100,?)",
                 (json.dumps({"role": "user", "time": {"created": 100}}),))
    conn.execute("INSERT INTO part VALUES ('ses_old','msg_1',100,'prt_1',?)",
                 (json.dumps({"type": "text", "text": "legacy hi"}),))
    conn.commit()
    return conn


class ExtractOpenCodeV2Tests(unittest.TestCase):
    def test_v2_parts_reasoning_tools_and_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            conn = make_v2_db(Path(d) / "opencode.db")
            conn.row_factory = sqlite3.Row
            tables = {"session_v2", "session_message", "session_part"}
            convs, skipped, total = extract_v2(conn, tables, None, "test", 0)
            conn.close()
        self.assertEqual((total, skipped), (1, 0))
        msgs = convs[0]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant"])
        self.assertEqual(msgs[0]["content"], "hello")
        self.assertEqual(msgs[1]["content"], "done")
        self.assertEqual(msgs[1]["reasoning"], "thinking")
        self.assertEqual(msgs[1]["tool_calls"][0]["name"], "bash")
        self.assertEqual(msgs[1]["tool_results"][0]["output"], "a.py")
        self.assertEqual(convs[0]["session_id"], "ses_1")

    def test_v2_embedded_content_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            conn = make_embedded_db(Path(d) / "opencode.db")
            conn.row_factory = sqlite3.Row
            convs, _, _ = extract_v2(
                conn, {"session_v2", "session_message"}, None, "test", 0)
            conn.close()
        self.assertEqual(convs[0]["messages"][1]["content"], "embedded")

    def test_legacy_schema_branch(self):
        with tempfile.TemporaryDirectory() as d:
            conn = make_legacy_db(Path(d) / "opencode.db")
            convs, skipped, total = extract_legacy(conn, None, "test", 0)
            conn.close()
        self.assertEqual((total, skipped), (1, 0))
        self.assertEqual(convs[0]["messages"][0]["content"], "legacy hi")


if __name__ == "__main__":
    unittest.main()
