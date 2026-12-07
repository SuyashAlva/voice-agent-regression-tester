"""Run history in SQLite: one row per run, one row per call (full call as JSON)."""
import json
import sqlite3

SCHEMA = """
create table if not exists runs (id integer primary key, created text, meta text, summary text);
create table if not exists calls (id integer primary key, run_id integer, scenario text, rep integer,
                                  passed integer, data text);
"""


def connect(path):
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def save(path, meta: dict, summary: dict, calls: list[dict]) -> int:
    """Stores the run and sets each call's "id"."""
    with connect(path) as con:
        run_id = con.execute("insert into runs (created, meta, summary) values (datetime('now'), ?, ?)",
                             (json.dumps(meta), json.dumps(summary))).lastrowid
        for c in calls:
            c["id"] = con.execute("insert into calls (run_id, scenario, rep, passed, data) values (?, ?, ?, ?, ?)",
                                  (run_id, c["scenario"], c["rep"], int(c["passed"]), json.dumps(c))).lastrowid
    return run_id


def load_calls(path, run_id: int) -> list[dict]:
    with connect(path) as con:
        rows = con.execute("select id, data from calls where run_id = ? order by id", (run_id,)).fetchall()
    return [{**json.loads(d), "id": i} for i, d in rows]
