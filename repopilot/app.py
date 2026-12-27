"""Local FastAPI service for RepoPilot."""
import argparse
from contextlib import asynccontextmanager
import fcntl
import os
from pathlib import Path
import sqlite3
from uuid import UUID

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite import SqliteSaver
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .artifact_resolver import index_pins
from .environment_inspector import inspect_local, load_environments, parse_environment, probe_command, save_environment
from .intent import suggest_goal
from .master_agent import build_analysis_graph
from .models import RepositoryProfile
from .repo_analyzer import analyze_repository
from .resource_requirements import stage_requirements
from .stage_models import ReproductionDAG
from .workflow_models import AnalysisRequest, TaskSubmission, ProbeSubmission, ResumeRequest, WorkflowReply
from .workflow_store import WorkflowConflict, WorkflowStore, configuration


PROJECT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("web")


def create_app(
    database: Path = PROJECT / "repopilot.sqlite3",
    profiles_dir: Path = PROJECT / "environment_profiles",
    *,
    artifact_root: Path | None = None,
    repository_reader=analyze_repository,
    entry_chooser=None,
    local_probe=inspect_local,
) -> FastAPI:
    artifact_root = artifact_root.resolve(strict=True) if artifact_root else None
    if artifact_root and not artifact_root.is_dir():
        raise ValueError("Artifact root must be an existing directory")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        database.parent.mkdir(parents=True, exist_ok=True)
        with database.with_suffix(database.suffix + ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another RepoPilot server is using this database") from error
            connection = sqlite3.connect(database, timeout=15, check_same_thread=False)
            try:
                graph = build_analysis_graph(SqliteSaver(connection), profiles_dir, artifact_root=artifact_root,
                                             repository_reader=repository_reader, local_probe=local_probe,
                                             entry_chooser=entry_chooser)
                store = WorkflowStore(database, graph)
                app.state.store = store
                try:
                    yield
                finally:
                    store.close()
            finally:
                connection.close()

    app = FastAPI(title="RepoPilot", version="1.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    @app.middleware("http")
    async def reject_cross_origin_writes(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method == "POST" and origin and origin != f"{request.url.scheme}://{request.url.netloc}":
            return JSONResponse(status_code=403, content={"detail": "Cross-origin write is forbidden"})
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        return JSONResponse(status_code=422, content={
            "detail": [{"loc": issue["loc"], "msg": issue["msg"]} for issue in error.errors()],
        })

    def store() -> WorkflowStore:
        return app.state.store

    def profiles():
        return load_environments(profiles_dir) if profiles_dir.is_dir() else []

    def parse_submission(submission: ProbeSubmission):
        if submission.device_id == "local":
            raise ValueError("Device ID local is reserved for the local probe")
        return parse_environment(submission.output, submission.device_id, submission.device_type)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB / "index.html")

    @app.get("/api/analysis-dag")
    def analysis_dag():
        return store().graph.get_graph().to_json()

    @app.get("/api/tasks")
    def list_tasks(limit: int = Query(30, ge=1, le=100)):
        return store().list(limit)

    @app.post("/api/tasks", status_code=202)
    def create_task(submission: TaskSubmission):
        fields = submission.model_dump(exclude_unset=True, exclude={"use_intent_model"})
        try:
            if submission.use_intent_model and submission.goal_text:
                fields["allow_input_advice"] = True
                fields["intent_action"] = suggest_goal(submission.goal_text, entry_chooser)
            request = AnalysisRequest.model_validate(fields)
        except ValueError as error:
            if hasattr(error, "errors"):
                raise HTTPException(422, error.errors()[0]["msg"]) from None
            raise HTTPException(422, str(error)) from None
        if request.artifact_inventory and artifact_root is None:
            raise HTTPException(422, "Local artifact inventory requires a configured artifact root")
        task_id = store().create(request)
        return {"id": task_id, "status": "queued"}

    @app.get("/api/tasks/{task_id}")
    def get_task(task_id: UUID):
        try:
            return store().view(str(task_id))
        except KeyError as error:
            raise HTTPException(404, "Analysis task not found") from error

    @app.get("/api/tasks/{task_id}/report")
    def report(task_id: UUID):
        result = get_task(task_id)
        if result["report"] is None:
            raise HTTPException(409, "The assessment is not ready")
        return result["report"]

    @app.post("/api/tasks/{task_id}/resume", status_code=202)
    def resume_task(task_id: UUID, request: ResumeRequest):
        result = get_task(task_id)
        pending = next((item for item in result["interrupts"] if item["id"] == request.interrupt_id), None)
        if pending is None:
            raise HTTPException(409, "This interrupt is no longer pending")
        try:
            choices = {item["stage_id"] for item in pending.get("options", [])}
            if request.action == "select_stage" and request.stage_id not in choices:
                raise ValueError("Select one of the pending target stages")
            if request.action == "supplement" and pending["kind"] != "missing_information":
                raise ValueError("This request is waiting for a target stage selection")

            if pending.get("local_only") and (request.device_ids or request.probes):
                raise ValueError("仅本机 Mac 模式不能添加其他设备。")
            device_profiles = {}
            if request.device_ids:
                saved = {profile.device_id: profile for profile in profiles()}
                for device_id in request.device_ids:
                    if device_id not in saved:
                        raise ValueError(f"Saved device profile unavailable: {device_id}")
                    device_profiles[device_id] = saved[device_id]
            for submission in request.probes:
                if submission.device_id in device_profiles:
                    raise ValueError(f"Duplicate device in supplement: {submission.device_id}")
                device_profiles[submission.device_id] = parse_submission(submission)

            if request.artifact_inventory:
                if artifact_root is None:
                    raise ValueError("Local artifact inventory requires a configured artifact root")
                index_pins(ReproductionDAG.model_validate(result["reproduction_dag"]), request.artifact_inventory)
            if request.requirements:
                state = store().graph.get_state(configuration(str(task_id))).values
                source = RepositoryProfile.model_validate(state["repository"])
                dag = ReproductionDAG.model_validate(state["reproduction_dag"])
                stage_requirements(source, dag, request.requirements)
            reply = WorkflowReply(action=request.action, stage_id=request.stage_id, devices=list(device_profiles.values()),
                                  artifact_inventory=request.artifact_inventory, requirements=request.requirements)
            store().resume(str(task_id), request.interrupt_id, reply)
        except WorkflowConflict as error:
            raise HTTPException(409, str(error)) from error
        except (ValueError, OSError) as error:
            raise HTTPException(422, str(error)) from error
        return {"id": str(task_id), "status": "queued"}

    @app.get("/api/devices")
    def list_devices():
        try:
            return profiles()
        except (ValueError, OSError) as error:
            raise HTTPException(422, "Could not read the saved environment profiles") from error

    @app.post("/api/devices/local")
    def refresh_local_device():
        try:
            profile = local_probe()
            save_environment(profile, profiles_dir)
            return profile
        except (ValueError, OSError) as error:
            raise HTTPException(422, "Could not refresh the local environment profile") from error

    @app.post("/api/devices/import", status_code=201)
    def import_device(submission: ProbeSubmission):
        try:
            profile = parse_submission(submission)
            save_environment(profile, profiles_dir)
        except (ValueError, OSError) as error:
            raise HTTPException(422, str(error)) from error
        return profile

    @app.get("/api/probe", response_class=PlainTextResponse)
    def remote_probe():
        return probe_command()

    return app


def app_factory():
    from .entry_agent import local_model
    model = os.environ.get("REPOPILOT_OLLAMA_MODEL")
    root = os.environ.get("REPOPILOT_ARTIFACT_ROOT")
    return create_app(Path(os.environ.get("REPOPILOT_DB", PROJECT / "repopilot.sqlite3")),
                      Path(os.environ.get("REPOPILOT_PROFILES", PROJECT / "environment_profiles")),
                      artifact_root=Path(root) if root else None,
                      entry_chooser=local_model(model) if model else None)


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the local RepoPilot application")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()
    uvicorn.run(app_factory(), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
