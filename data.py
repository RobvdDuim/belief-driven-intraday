# data.py
import json
import sqlite3
import uuid


class Data:
    def __init__(self, db_path="runs.sqlite"):
        self.con = sqlite3.connect(db_path)
        self.con.execute(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                tag TEXT NOT NULL,
                seed INTEGER NOT NULL,
                system TEXT NOT NULL
            )
            """
        )
        self.con.commit()

    def add_entry(self, tag, seed, system, run_id=None):
        run_id = run_id or str(uuid.uuid4())
        system_json = json.dumps(system, separators=(",", ":"), sort_keys=True)
        self.con.execute(
            "INSERT INTO runs(run_id, tag, seed, system) VALUES(?,?,?,?)",
            (run_id, tag, int(seed), system_json),
        )
        self.con.commit()
        return run_id

    def delete_entries(self, tag):
        cur = self.con.execute("DELETE FROM runs WHERE tag=?", (tag,))
        self.con.commit()
        return cur.rowcount

    def get_entries(self, tag):
        cur = self.con.execute(
            "SELECT run_id, tag, seed, system FROM runs WHERE tag=? ORDER BY rowid ASC",
            (tag,),
        )
        for run_id, tag_val, seed_val, system_json in cur:
            yield {
                "run_id": run_id,
                "tag": tag_val,
                "seed": int(seed_val),
                "system": json.loads(system_json),
            }
