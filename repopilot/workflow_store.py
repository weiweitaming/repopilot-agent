"""SQLite-backed task index and a local execution queue for analyses."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from langgraph.types import Command
from langsmith import tracing_context

from .report_summary import summarize_report
from .workflow_models import AnalysisRequest, WorkflowReply


class WorkflowConflict(ValueError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def configuration(task_id: str) -> dict:
    return {"configurable": {"thread_id": task_id}}


def pending_messages(snapshot) -> list[dict]:
    return [{"id": item.id, **item.value} for item in snapshot.interrupts]


class WorkflowStore:
    def __init__(self, path: Path, graph):
        self.path = path
        self.graph = graph
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="repopilot")
        with closing(self.connect()) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS repopilot_tasks (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    request TEXT NOT NULL,
                    resume TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            pending = db.execute("SELECT id FROM repopilot_tasks WHERE status IN ('queued', 'running')").fetchall()
        for row in pending:
            self.executor.submit(self.run, row["id"])

    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def close(self):
        self.executor.shutdown(wait=True)

    def row(self, task_id: str):
        with closing(self.connect()) as db:
            result = db.execute("SELECT * FROM repopilot_tasks WHERE id = ?", (task_id,)).fetchone()
        if result is None:
            raise KeyError(task_id)
        return result

    @staticmethod
    def summary(row) -> dict:
        request = json.loads(row["request"])
        return {
            "id": row["id"], "status": row["status"], "repository_url": request["repository_url"],
            "goal": request["goal"], "ref": request["ref"],
            "created_at": row["created_at"], "updated_at": row["updated_at"], "error": row["error"],
        }

    def list(self, limit: int) -> list[dict]:
        with closing(self.connect()) as db:
            rows = db.execute("SELECT * FROM repopilot_tasks ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [self.summary(row) for row in rows]

    def create(self, request: AnalysisRequest) -> str:
        task_id = str(uuid4())
        timestamp = now()
        with closing(self.connect()) as db, db:
            db.execute("""
                INSERT INTO repopilot_tasks (id, status, request, created_at, updated_at)
                VALUES (?, 'queued', ?, ?, ?)
            """, (task_id, request.model_dump_json(), timestamp, timestamp))
        self.executor.submit(self.run, task_id)
        return task_id

    def view(self, task_id: str) -> dict:
        row = self.row(task_id)
        snapshot = self.graph.get_state(configuration(task_id))
        values = snapshot.values
        result = self.summary(row)
        result.update({
            "next_nodes": list(snapshot.next),
            "interrupts": pending_messages(snapshot) if row["status"] == "waiting_input" else [],
            "commit": values.get("repository", {}).get("commit"),
            "tool_events": values.get("repository", {}).get("tool_events", []),
            "environments": values.get("environments", []),
            "reproduction_dag": values.get("reproduction_dag"),
            "artifact_resolution": values.get("resolution"),
            "report": values.get("evaluation"),
            "report_summary": summarize_report(values["evaluation"]) if values.get("evaluation") else None,
            "missing_information": values.get("missing_information", []),
            "decision": values.get("decision"),
            "notes": values.get("notes", []),
        })
        return result

    def resume(self, task_id: str, interrupt_id: str, reply: WorkflowReply):
        snapshot = self.graph.get_state(configuration(task_id))
        if interrupt_id not in {item.id for item in snapshot.interrupts}:
            raise WorkflowConflict("The supplied interrupt is no longer pending")
        payload = json.dumps({"id": interrupt_id, "answer": reply.model_dump(mode="json")})
        with closing(self.connect()) as db, db:
            updated = db.execute("""
                UPDATE repopilot_tasks SET status = 'queued', resume = ?, updated_at = ?
                WHERE id = ? AND status = 'waiting_input'
            """, (payload, now(), task_id)).rowcount
        if not updated:
            raise WorkflowConflict("The analysis is not waiting for input")
        self.executor.submit(self.run, task_id)

    def run(self, task_id: str):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE repopilot_tasks SET status = 'running', updated_at = ? WHERE id = ?",
                       (now(), task_id))
        row = self.row(task_id)
        config = configuration(task_id)
        try:
            with tracing_context(enabled=False):
                snapshot = self.graph.get_state(config)
                pending = {item.id for item in snapshot.interrupts}
                if not snapshot.values:
                    self.graph.invoke({"request": json.loads(row["request"])}, config)
                elif row["resume"]:
                    reply = json.loads(row["resume"])
                    if reply["id"] in pending:
                        self.graph.invoke(Command(resume={reply["id"]: reply["answer"]}), config)
                    elif not pending and snapshot.next:
                        self.graph.invoke(None, config)
                elif not pending and snapshot.next:
                    self.graph.invoke(None, config)
                snapshot = self.graph.get_state(config)
            error = snapshot.values.get("error")
            status = "failed" if error else "waiting_input" if snapshot.interrupts else "completed"
        except (ValueError, OSError) as exception:
            status, error = "failed", str(exception)
        except Exception as exception:
            # Expose the failure class without publishing untrusted contents or raw traces.
            status, error = "failed", f"Analysis failed ({type(exception).__name__})"
        with closing(self.connect()) as db, db:
            db.execute("""
                UPDATE repopilot_tasks SET status = ?, error = ?, resume = NULL, updated_at = ? WHERE id = ?
            """, (status, error, now(), task_id))
