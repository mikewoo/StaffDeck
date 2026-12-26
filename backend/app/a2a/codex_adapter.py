from __future__ import annotations

import json
import mimetypes
import os
import queue
import re
import subprocess
import threading
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from fastapi import APIRouter, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from sqlmodel import Session, select

from app.config import get_settings
from app.db import engine
from app.git_diff import clip_diff
from app.db.models import A2ATaskEvent, A2ATaskRun, utc_now


router = APIRouter(tags=["a2a-codex"])
_processes: dict[str, subprocess.Popen[str]] = {}
_process_lock = threading.Lock()
_submission_lock = threading.Lock()
_shutting_down = threading.Event()
_TERMINAL = {"completed", "failed", "canceled", "rejected", "input-required"}
_RATE_LIMITED = re.compile(r"\b429\b|too many requests|rate[ _-]?limit", re.IGNORECASE)
_RATE_LIMIT_RESUME_PROMPT = (
    "The previous attempt stopped because the model provider rate-limited the request. "
    "Continue the original task from where you stopped and finish it."
)


@router.get("/.well-known/agent-card.json")
def codex_agent_card(request: Request) -> dict[str, Any]:
    settings = _enabled_settings()
    endpoint = str(request.base_url).rstrip("/") + "/api/a2a/codex"
    return {
        "name": "Codex CLI",
        "description": "Codex CLI exposed as a durable A2A agent.",
        "version": "1.0.0",
        "protocolVersion": "1.0",
        "supportedInterfaces": [
            {"url": endpoint, "protocolBinding": "JSONRPC", "protocolVersion": "1.0"}
        ],
        "capabilities": {"streaming": True, "pushNotifications": False},
        "defaultInputModes": ["text/plain"],
        "defaultOutputModes": ["text/plain", "application/json", "application/octet-stream"],
        "skills": [
            {
                "id": "codex-cli",
                "name": "Codex CLI",
                "description": "Coding and knowledge work with file artifacts.",
                "tags": ["coding", "files", "analysis"],
            }
        ],
        "securitySchemes": ({"bearer": {"type": "http", "scheme": "bearer"}} if settings.codex_a2a_token else {}),
    }


@router.post("/api/a2a/codex")
def codex_a2a_rpc(
    request: Request,
    payload: dict[str, Any],
    authorization: str | None = Header(default=None),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
) -> Response:
    settings = _enabled_settings()
    _authorize(settings.codex_a2a_token, authorization)
    request_id = payload.get("id")
    method = str(payload.get("method") or "")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    try:
        if method in {"SendMessage", "SendStreamingMessage"}:
            task, stream_after = _submit_message(params, request=request)
            if method == "SendStreamingMessage":
                return _stream_task(
                    task.id,
                    request_id=request_id,
                    after_event_id=last_event_id or str(stream_after),
                )
            return JSONResponse(_envelope(request_id, _task_payload(task, request=request)))
        if method == "GetTask":
            task = _require_task(str(params.get("id") or params.get("taskId") or ""))
            return JSONResponse(_envelope(request_id, _task_payload(task, request=request)))
        if method == "CancelTask":
            task = _require_task(str(params.get("id") or params.get("taskId") or ""))
            _cancel(task.id)
            with Session(engine) as db:
                task = db.get(A2ATaskRun, task.id)
                assert task is not None
                return JSONResponse(_envelope(request_id, _task_payload(task, request=request)))
        if method == "SubscribeToTask":
            task = _require_task(str(params.get("id") or params.get("taskId") or ""))
            return _stream_task(task.id, request_id=request_id, after_event_id=last_event_id)
        if method == "ListTasks":
            return JSONResponse(_envelope(request_id, _list_tasks(params, request=request)))
        return JSONResponse(
            _error_envelope(request_id, -32601, f"Unsupported A2A method: {method}"),
            status_code=400,
        )
    except HTTPException:
        raise
    except Exception as exc:
        return JSONResponse(_error_envelope(request_id, -32000, str(exc)), status_code=500)


@router.get("/api/a2a/codex/tasks/{task_id}/artifacts/{artifact_path:path}")
def codex_a2a_artifact(
    task_id: str,
    artifact_path: str,
    authorization: str | None = Header(default=None),
) -> FileResponse:
    settings = _enabled_settings()
    _authorize(settings.codex_a2a_token, authorization)
    task = _require_task(task_id)
    root = Path(str(task.request_json.get("workspace") or "")).resolve()
    target = (root / artifact_path).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(target, filename=target.name)


def recover_codex_a2a_tasks() -> None:
    settings = get_settings()
    if not settings.codex_a2a_enabled:
        return
    _shutting_down.clear()
    with Session(engine) as db:
        tasks = list(
            db.exec(
                select(A2ATaskRun).where(
                    A2ATaskRun.direction == "server",
                    A2ATaskRun.status.in_(["submitted", "working"]),
                )
            ).all()
        )
        ids = [task.id for task in tasks]
    for task_id in ids:
        _launch(task_id, recovery=True)


def stop_codex_a2a_tasks() -> None:
    """Stop CLI children while leaving durable tasks eligible for recovery."""

    _shutting_down.set()
    with _process_lock:
        processes = list(_processes.values())
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for process in processes:
        if process.poll() is not None:
            continue
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()


def _submit_message(params: dict[str, Any], *, request: Request) -> tuple[A2ATaskRun, int]:
    with _submission_lock:
        return _submit_message_locked(params, request=request)


def _submit_message_locked(
    params: dict[str, Any], *, request: Request
) -> tuple[A2ATaskRun, int]:
    message = params.get("message") if isinstance(params.get("message"), dict) else {}
    prompt = _message_text(message)
    if not prompt:
        raise RuntimeError("A2A message has no text part.")
    message_id = str(message.get("messageId") or message.get("message_id") or "").strip()
    if message_id:
        duplicate = _task_for_message_id(message_id)
        if duplicate is not None and duplicate.remote_task_id:
            latest = _latest_event_sequence(duplicate.id)
            return _require_task(duplicate.remote_task_id), max(latest - 1, 0)
    existing_id = str(message.get("taskId") or "").strip()
    if existing_id:
        with Session(engine) as db:
            existing = db.exec(
                select(A2ATaskRun).where(
                    A2ATaskRun.direction == "server",
                    A2ATaskRun.remote_task_id == existing_id,
                )
            ).first()
            if existing is None:
                raise RuntimeError("A2A continuation task was not found.")
            if existing.status not in _TERMINAL:
                raise RuntimeError("A2A task is still running.")
            stream_after = _latest_event_sequence(existing.id, db=db)
            existing.status = "submitted"
            existing.finished_at = None
            existing.cancel_requested = False
            existing.request_json = {**existing.request_json, "prompt": prompt, "resume": True}
            existing.result_json = {}
            existing.error_json = {}
            existing.updated_at = utc_now()
            db.add(existing)
            db.commit()
            db.refresh(existing)
            if message_id:
                _append_event(
                    db,
                    existing,
                    "message_received",
                    {"messageId": message_id},
                    external_event_id=message_id,
                )
            _append_event(db, existing, "submitted", _status_update(existing, "submitted"))
            task_id = existing.id
        _launch(task_id)
        return _require_task(existing_id), stream_after

    settings = get_settings()
    workspace_root = Path(settings.codex_a2a_workspace_root or "/tmp/staffdeck-codex-a2a")
    task_public_id = uuid.uuid4().hex
    git_info: dict[str, str] = {}
    if str(getattr(settings, "codex_a2a_git_repo", "") or "").strip():
        workspace, git_info = _prepare_git_worktree(
            settings,
            workspace_root,
            _message_work_key(message) or task_public_id,
            _message_upstream(message),
        )
    else:
        workspace = (workspace_root / task_public_id).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
    if git_info:
        _ensure_workspace_idle(workspace)
    attachment_paths = _materialize_message_files(
        message,
        workspace,
        subdir=_GIT_ATTACHMENT_DIR if git_info else "attachments",
    )
    if attachment_paths:
        prompt += "\n\nAttached files are available at:\n" + "\n".join(
            f"- {path}" for path in attachment_paths
        )
    context_id = str(message.get("contextId") or uuid.uuid4().hex)
    task = A2ATaskRun(
        direction="server",
        tenant_id="a2a_codex",
        endpoint_url=str(request.base_url).rstrip("/") + "/api/a2a/codex",
        protocol_binding="JSONRPC",
        protocol_version="1.0",
        remote_task_id=task_public_id,
        context_id=context_id,
        invocation_id=message_id or None,
        status="submitted",
        request_json={
            "prompt": prompt,
            "workspace": str(workspace),
            "resume": False,
            **({"git": git_info} if git_info else {}),
        },
        started_at=utc_now(),
    )
    with Session(engine) as db:
        db.add(task)
        db.commit()
        db.refresh(task)
        if message_id:
            _append_event(
                db,
                task,
                "message_received",
                {"messageId": message_id},
                external_event_id=message_id,
            )
        _append_event(db, task, "submitted", _status_update(task, "submitted"))
        task_id = task.id
    _launch(task_id)
    return _require_task(task_public_id), 0


def _launch(task_id: str, *, recovery: bool = False) -> None:
    thread = threading.Thread(
        target=_run_codex_task,
        args=(task_id,),
        kwargs={"recovery": recovery},
        daemon=True,
        name=f"codex-a2a-{task_id[-8:]}",
    )
    thread.start()


@dataclass(frozen=True)
class _CodexAttempt:
    """Outcome of one Codex CLI process run for an A2A task."""

    return_code: int
    final_text: str
    session_id: str | None
    error_message: str
    rate_limited: bool


def _run_codex_task(task_id: str, *, recovery: bool = False) -> None:
    settings = get_settings()
    with Session(engine) as db:
        task = db.get(A2ATaskRun, task_id)
        if task is None or task.cancel_requested:
            return
        prompt = str(task.request_json.get("prompt") or "")
        workspace = Path(str(task.request_json.get("workspace") or "")).resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        raw_git = task.request_json.get("git")
        git_info: dict[str, str] = dict(raw_git) if isinstance(raw_git, dict) else {}
        before = _workspace_snapshot(workspace)
        task.status = "working"
        task.recovery_attempts += 1 if recovery else 0
        task.updated_at = utc_now()
        db.add(task)
        db.commit()
        _append_event(db, task, "working", _status_update(task, "working"))
        codex_session_id = task.codex_session_id
        should_resume = bool(task.request_json.get("resume") or recovery) and codex_session_id

    started = time.monotonic()
    deadline = started + settings.codex_a2a_timeout_seconds
    final_text = ""
    rate_limit_retries = 0
    # The task prompt stays intact for the git commit subject; retries send a resume prompt.
    attempt_prompt = prompt
    try:
        while True:
            command = _codex_command(
                settings,
                workspace=workspace,
                prompt=attempt_prompt,
                session_id=str(codex_session_id) if should_resume else None,
            )
            attempt = _run_codex_attempt(task_id, command, workspace=workspace, deadline=deadline)
            if attempt is None or _shutting_down.is_set():
                return
            final_text = attempt.final_text or final_text
            if attempt.return_code == 0:
                break
            delay = _rate_limit_retry_delay(
                settings,
                attempt,
                retries_used=rate_limit_retries,
                deadline=deadline,
            )
            if delay is None:
                raise RuntimeError(attempt.error_message)
            rate_limit_retries += 1
            _record_rate_limit_retry(
                task_id,
                retry=rate_limit_retries,
                retries=settings.codex_a2a_rate_limit_retries,
                delay=delay,
                error=attempt.error_message,
            )
            _wait_before_retry(task_id, delay)
            codex_session_id = attempt.session_id or codex_session_id
            if codex_session_id:
                # Resume the same Codex session so work done before the limit is kept.
                should_resume = True
                attempt_prompt = _RATE_LIMIT_RESUME_PROMPT

        artifacts = _collect_artifacts(workspace, before)
        git_result: dict[str, Any] = {}
        if git_info:
            try:
                git_result = _commit_worktree(settings, git_info, workspace, prompt)
            except Exception as exc:  # noqa: BLE001 - the Codex run succeeded; report it
                git_result = {**git_info, "error": str(exc)[:2000]}
            final_text = (final_text + _git_summary_text(git_result)).strip()
        with Session(engine) as db:
            task = db.get(A2ATaskRun, task_id)
            if task is None:
                return
            task.status = "completed"
            task.artifacts_json = artifacts
            task.result_json = {
                "text": final_text,
                "artifacts": artifacts,
                **({"git": git_result} if git_result else {}),
            }
            task.finished_at = utc_now()
            task.updated_at = utc_now()
            db.add(task)
            db.commit()
            _append_event(db, task, "completed", _task_payload(task))
    except Exception as exc:
        if _shutting_down.is_set():
            with Session(engine) as db:
                task = db.get(A2ATaskRun, task_id)
                if task is not None and task.status not in _TERMINAL:
                    task.status = "working"
                    task.error_json = {
                        "message": "Service stopped; the durable task will resume on startup."
                    }
                    task.updated_at = utc_now()
                    db.add(task)
                    db.commit()
                    _append_event(
                        db,
                        task,
                        "interrupted",
                        _status_update(task, "working"),
                    )
            return
        with Session(engine) as db:
            task = db.get(A2ATaskRun, task_id)
            if task is None:
                return
            cancelled = task.cancel_requested or "cancel" in str(exc).lower()
            task.status = "canceled" if cancelled else "failed"
            task.error_json = {"message": str(exc)}
            task.finished_at = utc_now()
            task.updated_at = utc_now()
            db.add(task)
            db.commit()
            _append_event(db, task, task.status, _task_payload(task))
    finally:
        with _process_lock:
            _processes.pop(task_id, None)


def _run_codex_attempt(
    task_id: str,
    command: list[str],
    *,
    workspace: Path,
    deadline: float,
) -> _CodexAttempt | None:
    """Run one Codex CLI process and record its JSON events on the task.

    Returns None when the task row disappears; raises on timeout or cancel.
    """

    final_text = ""
    codex_error = ""
    session_id: str | None = None
    process = subprocess.Popen(
        command,
        cwd=workspace,
        # Codex appends piped stdin to the prompt; give it EOF instead of the
        # server's stdin so its "Reading additional input" notice never masks errors.
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=os.environ.copy(),
    )
    with _process_lock:
        _processes[task_id] = process
    try:
        assert process.stdout is not None
        output_queue: queue.Queue[str | None] = queue.Queue()

        def read_output() -> None:
            assert process.stdout is not None
            for output_line in process.stdout:
                output_queue.put(output_line)
            output_queue.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        raw_output: list[str] = []
        while True:
            if time.monotonic() > deadline:
                process.terminate()
                raise TimeoutError("Codex CLI A2A task timed out.")
            with Session(engine) as db:
                current_task = db.get(A2ATaskRun, task_id)
                if current_task is None:
                    process.terminate()
                    return None
                if current_task.cancel_requested:
                    process.terminate()
                    raise RuntimeError("Codex CLI A2A task was cancelled.")
            try:
                line = output_queue.get(timeout=0.25)
            except queue.Empty:
                if process.poll() is not None and not reader.is_alive():
                    break
                continue
            if line is None:
                break
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                raw_output.append(line.rstrip())
                continue
            with Session(engine) as db:
                task = db.get(A2ATaskRun, task_id)
                if task is None:
                    process.terminate()
                    return None
                if task.cancel_requested:
                    process.terminate()
                    raise RuntimeError("Codex CLI A2A task was cancelled.")
                event_session_id = _codex_session_id(event)
                if event_session_id:
                    session_id = event_session_id
                    task.codex_session_id = event_session_id
                text = _codex_text(event)
                if text:
                    final_text = text
                error = _codex_error(event)
                if error:
                    codex_error = error
                task.updated_at = utc_now()
                db.add(task)
                db.commit()
                _append_event(
                    db,
                    task,
                    "codex_event",
                    {
                        "taskId": task.remote_task_id,
                        "contextId": task.context_id,
                        "codexEvent": event,
                    },
                )
        return_code = process.wait(timeout=5)
        diagnostic = "\n".join(raw_output[-20:]).strip()
        return _CodexAttempt(
            return_code=return_code,
            final_text=final_text,
            session_id=session_id,
            error_message=codex_error or diagnostic or f"Codex CLI exited with {return_code}.",
            rate_limited=return_code != 0
            and bool(_RATE_LIMITED.search(f"{codex_error}\n{diagnostic}")),
        )
    finally:
        if process.poll() is None:
            process.terminate()
        with _process_lock:
            _processes.pop(task_id, None)


def _codex_command(
    settings: Any,
    *,
    workspace: Path,
    prompt: str,
    session_id: str | None,
) -> list[str]:
    command = [settings.codex_a2a_command, "exec"]
    if session_id:
        command.extend(["resume", "--json", "--skip-git-repo-check", session_id, prompt])
    else:
        command.extend(
            [
                "--json",
                "--skip-git-repo-check",
                "--sandbox",
                "workspace-write",
                "-C",
                str(workspace),
                prompt,
            ]
        )
    return command


def _rate_limit_retry_delay(
    settings: Any,
    attempt: _CodexAttempt,
    *,
    retries_used: int,
    deadline: float,
) -> float | None:
    """Backoff before the next rate-limited attempt, or None when it must fail now."""

    if not attempt.rate_limited or retries_used >= settings.codex_a2a_rate_limit_retries:
        return None
    base = max(0.0, float(settings.codex_a2a_rate_limit_backoff_seconds))
    cap = max(base, float(settings.codex_a2a_rate_limit_backoff_max_seconds))
    delay = min(cap, base * (2**retries_used))
    if time.monotonic() + delay >= deadline:
        return None
    return delay


def _record_rate_limit_retry(
    task_id: str,
    *,
    retry: int,
    retries: int,
    delay: float,
    error: str,
) -> None:
    with Session(engine) as db:
        task = db.get(A2ATaskRun, task_id)
        if task is None:
            return
        task.updated_at = utc_now()
        db.add(task)
        db.commit()
        payload = _status_update(task, "working")
        payload["statusUpdate"]["status"]["message"] = {
            "role": "agent",
            "parts": [
                {
                    "text": (
                        f"Model provider rate limit; retry {retry}/{retries} "
                        f"in {delay:g}s. {error}"
                    ).strip()
                }
            ],
        }
        _append_event(db, task, "rate_limit_retry", payload)


def _wait_before_retry(task_id: str, delay: float) -> None:
    """Sleep for the backoff; raise early on cancel or shutdown so no new process starts."""

    wake_at = time.monotonic() + delay
    while True:
        if _shutting_down.is_set():
            raise RuntimeError("Codex CLI A2A task interrupted by service shutdown.")
        remaining = wake_at - time.monotonic()
        if remaining <= 0:
            return
        with Session(engine) as db:
            task = db.get(A2ATaskRun, task_id)
            if task is None or task.cancel_requested:
                raise RuntimeError("Codex CLI A2A task was cancelled.")
        _shutting_down.wait(min(remaining, 0.5))


def _stream_task(
    task_id: str,
    *,
    request_id: Any,
    after_event_id: str | None,
) -> StreamingResponse:
    def generate() -> Iterator[str]:
        after = _event_sequence(after_event_id)
        last_heartbeat = time.monotonic()
        while True:
            emitted = False
            with Session(engine) as db:
                events = list(
                    db.exec(
                        select(A2ATaskEvent)
                        .where(A2ATaskEvent.run_id == task_id, A2ATaskEvent.sequence > after)
                        .order_by(A2ATaskEvent.sequence)
                    ).all()
                )
                task = db.get(A2ATaskRun, task_id)
            for event in events:
                after = event.sequence
                emitted = True
                yield f"id: {event.sequence}\ndata: {json.dumps(_envelope(request_id, event.data_json), ensure_ascii=False)}\n\n"
            if task is None or (task.status in _TERMINAL and not events):
                break
            if not emitted and time.monotonic() - last_heartbeat >= 10:
                yield ": keep-alive\n\n"
                last_heartbeat = time.monotonic()
            time.sleep(0.15)

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _latest_event_sequence(task_id: str, *, db: Session | None = None) -> int:
    def find(session: Session) -> int:
        event = session.exec(
            select(A2ATaskEvent)
            .where(A2ATaskEvent.run_id == task_id)
            .order_by(A2ATaskEvent.sequence.desc())
        ).first()
        return event.sequence if event is not None else 0

    if db is not None:
        return find(db)
    with Session(engine) as session:
        return find(session)


def _cancel(task_id: str) -> None:
    with Session(engine) as db:
        task = db.get(A2ATaskRun, task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        task.cancel_requested = True
        task.status = "canceled"
        task.finished_at = utc_now()
        task.updated_at = utc_now()
        db.add(task)
        db.commit()
        _append_event(db, task, "canceled", _task_payload(task))
    with _process_lock:
        process = _processes.get(task_id)
    if process and process.poll() is None:
        process.terminate()


def _require_task(task_public_id: str) -> A2ATaskRun:
    with Session(engine) as db:
        task = db.exec(
            select(A2ATaskRun).where(
                A2ATaskRun.direction == "server",
                A2ATaskRun.remote_task_id == task_public_id,
            )
        ).first()
        if task is None:
            raise HTTPException(status_code=404, detail="Task not found")
        db.expunge(task)
        return task


def _task_for_message_id(message_id: str) -> A2ATaskRun | None:
    with Session(engine) as db:
        event = db.exec(
            select(A2ATaskEvent).where(A2ATaskEvent.external_event_id == message_id)
        ).first()
        task = db.get(A2ATaskRun, event.run_id) if event is not None else None
        if task is None:
            task = db.exec(
                select(A2ATaskRun).where(
                    A2ATaskRun.direction == "server",
                    A2ATaskRun.invocation_id == message_id,
                )
            ).first()
        if task is not None:
            db.expunge(task)
        return task


def _append_event(
    db: Session,
    task: A2ATaskRun,
    event_type: str,
    data: dict[str, Any],
    *,
    external_event_id: str | None = None,
) -> None:
    previous = db.exec(
        select(A2ATaskEvent)
        .where(A2ATaskEvent.run_id == task.id)
        .order_by(A2ATaskEvent.sequence.desc())
    ).first()
    db.add(
        A2ATaskEvent(
            tenant_id=task.tenant_id,
            run_id=task.id,
            sequence=(previous.sequence + 1) if previous else 1,
            external_event_id=external_event_id,
            event_type=event_type,
            data_json=data,
        )
    )
    db.commit()


def _task_payload(task: A2ATaskRun, *, request: Request | None = None) -> dict[str, Any]:
    state = task.status
    message_text = str(task.result_json.get("text") or task.error_json.get("message") or "")
    status: dict[str, Any] = {"state": state}
    if message_text:
        status["message"] = {
            "messageId": uuid.uuid4().hex,
            "role": "ROLE_AGENT",
            "parts": [{"text": message_text}],
        }
    artifacts = []
    for item in task.artifacts_json:
        path = str(item.get("path") or "")
        if not path:
            continue
        file_data = {
            "name": item.get("name") or Path(path).name,
            "mimeType": item.get("mime_type") or "application/octet-stream",
        }
        base_url = _artifact_base_url(task, request=request)
        if base_url:
            file_data["uri"] = (
                base_url
                + f"/api/a2a/codex/tasks/{task.remote_task_id}/artifacts/{quote(path)}"
            )
        artifacts.append(
            {
                "artifactId": str(item.get("artifact_id") or uuid.uuid4().hex),
                "name": file_data["name"],
                "parts": [{"file": file_data}],
            }
        )
    payload: dict[str, Any] = {
        "id": task.remote_task_id,
        "contextId": task.context_id,
        "status": status,
        "artifacts": artifacts,
    }
    git_result = task.result_json.get("git") if isinstance(task.result_json, dict) else None
    if isinstance(git_result, dict) and git_result:
        payload["metadata"] = {"staffdeck_git": _compact_git_result(git_result)}
    return payload


def _compact_git_result(git_result: dict[str, Any]) -> dict[str, Any]:
    """Structured git outcome for A2A clients; the diff is clipped to keep payloads small."""
    keys = (
        "repo",
        "branch",
        "base",
        "base_commit",
        "upstream",
        "commit",
        "committed",
        "diff_stat",
        "error",
    )
    compact = {key: git_result[key] for key in keys if key in git_result}
    files = git_result.get("files")
    if isinstance(files, list):
        compact["files"] = [str(item) for item in files[:200]]
    diff = str(git_result.get("diff") or "")
    if diff:
        clipped, truncated = clip_diff(diff, _GIT_SUMMARY_DIFF_LIMIT)
        compact["diff"] = clipped
        compact["diff_truncated"] = bool(truncated or git_result.get("diff_truncated"))
    return compact


def _status_update(task: A2ATaskRun, state: str) -> dict[str, Any]:
    return {
        "statusUpdate": {
            "taskId": task.remote_task_id,
            "contextId": task.context_id,
            "status": {"state": state},
            "final": state in _TERMINAL,
        }
    }


def _message_text(message: dict[str, Any]) -> str:
    texts = [
        str(part.get("text"))
        for part in message.get("parts") or []
        if isinstance(part, dict) and part.get("text") is not None
    ]
    return "\n".join(texts).strip()


def _materialize_message_files(
    message: dict[str, Any], workspace: Path, *, subdir: str = "attachments"
) -> list[str]:
    import base64

    written: list[str] = []
    target_root = workspace / subdir
    for index, part in enumerate(message.get("parts") or [], start=1):
        if not isinstance(part, dict) or not isinstance(part.get("file"), dict):
            continue
        file_part = part["file"]
        encoded = file_part.get("bytes")
        if not isinstance(encoded, str) or not encoded:
            continue
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise RuntimeError("A2A file part is not valid base64.") from exc
        filename = _safe_name(str(file_part.get("name") or f"attachment-{index}"))
        target_root.mkdir(parents=True, exist_ok=True)
        target = target_root / filename
        suffix = 2
        while target.exists():
            target = target_root / f"{Path(filename).stem}-{suffix}{Path(filename).suffix}"
            suffix += 1
        target.write_bytes(content)
        written.append(target.relative_to(workspace).as_posix())
    return written


_GIT_ATTACHMENT_DIR = ".staffdeck/attachments"
_GIT_EXCLUDE_PATHSPEC = ":(exclude).staffdeck"
_GIT_TIMEOUT_SECONDS = 120
_GIT_DIFF_LIMIT = 20_000
_GIT_SUMMARY_DIFF_LIMIT = 6_000
_GIT_AUTHOR_NAME = "StaffDeck Codex"
_GIT_AUTHOR_EMAIL = "codex-a2a@staffdeck.invalid"
_WORK_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")
_COMMIT_RE = re.compile(r"[0-9a-fA-F]{7,64}")


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_AUTHOR_NAME": _GIT_AUTHOR_NAME,
        "GIT_AUTHOR_EMAIL": _GIT_AUTHOR_EMAIL,
        "GIT_COMMITTER_NAME": _GIT_AUTHOR_NAME,
        "GIT_COMMITTER_EMAIL": _GIT_AUTHOR_EMAIL,
    }
    completed = subprocess.run(
        ["git", *args],
        check=False,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_GIT_TIMEOUT_SECONDS,
        env=env,
    )
    if check and completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"git {args[0]} failed: {detail[:500]}")
    return completed


def _message_work_key(message: dict[str, Any]) -> str:
    """Stable key for reusing one worktree across rework of the same member task."""
    metadata = message.get("metadata")
    if not isinstance(metadata, dict):
        return ""
    for name in ("staffdeck_work_key", "staffdeck_session_id"):
        value = str(metadata.get(name) or "").strip()
        if value:
            return value
    return ""


def _work_key_slug(key: str) -> str:
    slug = _WORK_KEY_RE.sub("-", key).strip(".-_")
    while ".." in slug:
        slug = slug.replace("..", ".")
    return slug[:80].rstrip(".-_") or uuid.uuid4().hex


def _prepare_git_worktree(
    settings: Any,
    workspace_root: Path,
    key: str,
    upstream: list[dict[str, Any]] | None = None,
) -> tuple[Path, dict[str, str]]:
    repo = Path(settings.codex_a2a_git_repo).expanduser().resolve()
    if _git(repo, "rev-parse", "--is-inside-work-tree", check=False).returncode != 0:
        raise RuntimeError("CODEX_A2A_GIT_REPO is not a git repository.")
    slug = _work_key_slug(key)
    prefix = settings.codex_a2a_git_branch_prefix or ""
    branch = f"{prefix}{slug}"
    if _git(repo, "check-ref-format", "--branch", branch, check=False).returncode != 0:
        raise RuntimeError(f"Invalid worktree branch name: {branch}")
    base_ref = settings.codex_a2a_git_base.strip() or "HEAD"
    base_commit = _git(repo, "rev-parse", "--verify", f"{base_ref}^{{commit}}").stdout.strip()
    workspace = (workspace_root / "worktrees" / slug).resolve()
    start_key = f"branch.{branch}.staffdeckstart"
    upstream_key = f"branch.{branch}.staffdeckupstream"
    if (workspace / ".git").exists():
        current = _git(workspace, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        if current != branch:
            raise RuntimeError(f"Worktree {workspace} is on {current}, expected {branch}.")
    else:
        workspace.parent.mkdir(parents=True, exist_ok=True)
        _git(repo, "worktree", "prune")
        branch_exists = (
            _git(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}", check=False)
            .returncode
            == 0
        )
        if branch_exists:
            # Rework keeps building on the existing branch; upstream is fixed at creation.
            _git(repo, "worktree", "add", str(workspace), branch)
        else:
            upstream_commits = _resolve_upstream_commits(repo, upstream or [])
            start = upstream_commits[0][1] if upstream_commits else base_commit
            _git(repo, "worktree", "add", "-b", branch, str(workspace), start)
            if upstream_commits:
                _merge_upstream(repo, workspace, branch, upstream_commits[1:])
                # Remember where this task's own work starts, so its diff excludes the
                # upstream tasks' code even after rework recreates the worktree.
                head = _git(workspace, "rev-parse", "HEAD").stdout.strip()
                _git(repo, "config", start_key, head)
                _git(repo, "config", upstream_key, ",".join(name for name, _ in upstream_commits))
    recorded_start = _git(repo, "config", "--get", start_key, check=False).stdout.strip()
    upstream_names = _git(repo, "config", "--get", upstream_key, check=False).stdout.strip()
    if recorded_start:
        start_commit = recorded_start
    else:
        merge_base = _git(workspace, "merge-base", base_commit, "HEAD", check=False).stdout.strip()
        start_commit = merge_base or base_commit
    info = {
        "repo": str(repo),
        "branch": branch,
        "base": upstream_names or base_ref,
        "base_commit": start_commit,
        "work_key": slug,
    }
    if upstream_names:
        info["upstream"] = upstream_names
    return workspace, info


def _message_upstream(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Finished upstream tasks' git results that a dependent task should build on."""
    metadata = message.get("metadata")
    upstream = metadata.get("staffdeck_git_upstream") if isinstance(metadata, dict) else None
    if not isinstance(upstream, list):
        return []
    return [item for item in upstream if isinstance(item, dict)]


def _resolve_upstream_commits(
    repo: Path, upstream: list[dict[str, Any]]
) -> list[tuple[str, str]]:
    resolved: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in upstream:
        commit = str(item.get("commit") or "").strip()
        if not commit:
            continue
        if not _COMMIT_RE.fullmatch(commit):
            raise RuntimeError("Upstream commit must be a hex object id.")
        found = _git(repo, "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}", check=False)
        if found.returncode != 0:
            raise RuntimeError(f"Upstream commit {commit[:12]} is not in CODEX_A2A_GIT_REPO.")
        sha = found.stdout.strip()
        if sha in seen:
            continue
        seen.add(sha)
        name = str(item.get("branch") or "").strip() or sha[:12]
        resolved.append((name, sha))
    return resolved


def _merge_upstream(
    repo: Path, workspace: Path, branch: str, others: list[tuple[str, str]]
) -> None:
    """Merge the remaining upstream commits; on conflict, drop the half-made branch."""
    try:
        for name, commit in others:
            merged = _git(
                workspace,
                "merge",
                "--no-ff",
                "--no-edit",
                "--no-verify",
                "--no-gpg-sign",
                "-m",
                f"chore(codex): merge upstream {name}",
                commit,
                check=False,
            )
            if merged.returncode != 0:
                _git(workspace, "merge", "--abort", check=False)
                raise RuntimeError(
                    f"Upstream branches conflict when merging {name}; "
                    "resolve them before starting this task."
                )
    except RuntimeError:
        _git(repo, "worktree", "remove", "--force", str(workspace), check=False)
        _git(repo, "branch", "-D", branch, check=False)
        raise


def _ensure_workspace_idle(workspace: Path) -> None:
    """A worktree is shared across rework, so only one Codex run may use it at a time."""
    target = str(workspace)
    with Session(engine) as db:
        active = db.exec(
            select(A2ATaskRun).where(
                A2ATaskRun.direction == "server",
                A2ATaskRun.status.not_in(sorted(_TERMINAL)),
            )
        ).all()
    if any(str((task.request_json or {}).get("workspace") or "") == target for task in active):
        raise RuntimeError("Another Codex task is still running in this worktree.")


def _commit_worktree(
    settings: Any, git_info: dict[str, str], workspace: Path, prompt: str
) -> dict[str, Any]:
    del settings  # identity and limits are fixed; kept for a uniform helper signature
    _git(workspace, "add", "-A", "--", ".", _GIT_EXCLUDE_PATHSPEC)
    has_changes = _git(workspace, "diff", "--cached", "--quiet", check=False).returncode == 1
    if has_changes:
        subject = (prompt.strip().splitlines() or ["update"])[0].strip()[:60] or "update"
        _git(
            workspace,
            "commit",
            "--no-verify",
            "--no-gpg-sign",
            "-m",
            f"chore(codex): {subject}",
            "-m",
            f"StaffDeck work key: {git_info.get('work_key', '')}",
        )
    head = _git(workspace, "rev-parse", "HEAD").stdout.strip()
    base_commit = git_info.get("base_commit") or head
    diff_stat = _git(workspace, "diff", "--stat", base_commit, head).stdout.strip()
    files = [
        line
        for line in _git(workspace, "diff", "--name-only", base_commit, head).stdout.splitlines()
        if line.strip()
    ]
    diff, diff_truncated = clip_diff(_git(workspace, "diff", base_commit, head).stdout, _GIT_DIFF_LIMIT)
    return {
        **git_info,
        "commit": head,
        "committed": has_changes,
        "files": files,
        "diff_stat": diff_stat,
        "diff": diff,
        "diff_truncated": diff_truncated,
    }


def _git_summary_text(git_result: dict[str, Any]) -> str:
    branch = git_result.get("branch") or ""
    if git_result.get("error"):
        return f"\n\n[git] 分支 {branch} 提交失败：{git_result['error']}"
    commit = str(git_result.get("commit") or "")[:12]
    lines = [
        "",
        "",
        f"[git] 分支 {branch} · 提交 {commit} · 基线 {git_result.get('base', '')}",
    ]
    if not git_result.get("committed"):
        lines.append("本次运行没有新的代码改动。")
    diff_stat = str(git_result.get("diff_stat") or "").strip()
    if diff_stat:
        lines.extend(["改动统计（相对基线）：", "```", diff_stat, "```"])
    diff = str(git_result.get("diff") or "")
    if diff:
        clipped, truncated = clip_diff(diff, _GIT_SUMMARY_DIFF_LIMIT)
        lines.extend(["```diff", clipped.rstrip(), "```"])
        if truncated or git_result.get("diff_truncated"):
            lines.append("（diff 已截断，完整改动请查看分支。）")
    return "\n".join(lines)


def _codex_session_id(event: dict[str, Any]) -> str | None:
    if str(event.get("type") or "") in {"thread.started", "session.started"}:
        return str(event.get("thread_id") or event.get("session_id") or event.get("id") or "") or None
    return None


def _codex_error(event: dict[str, Any]) -> str:
    """Error text from Codex `error` / `turn.failed` JSON events, else empty."""

    event_type = str(event.get("type") or "")
    if event_type == "turn.failed":
        error = event.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or "")
        return str(error or event.get("message") or "")
    if event_type == "error":
        return str(event.get("message") or "")
    return ""


def _codex_text(event: dict[str, Any]) -> str:
    item = event.get("item")
    if isinstance(item, dict) and str(item.get("type") or "") in {"agent_message", "message"}:
        return str(item.get("text") or item.get("content") or "")
    if str(event.get("type") or "") in {"message.completed", "turn.completed"}:
        return str(event.get("message") or event.get("text") or "")
    return ""


def _workspace_snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        path.relative_to(root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }


def _collect_artifacts(root: Path, before: dict[str, tuple[int, int]]) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    for path in root.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        relative = path.relative_to(root).as_posix()
        current = (path.stat().st_size, path.stat().st_mtime_ns)
        if before.get(relative) == current:
            continue
        artifacts.append(
            {
                "artifact_id": uuid.uuid4().hex,
                "path": relative,
                "name": path.name,
                "size": current[0],
                "mime_type": _mime_type(path),
            }
        )
    return artifacts


def _mime_type(path: Path) -> str:
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _safe_name(value: str) -> str:
    cleaned = "".join(
        character if character.isalnum() or character in {"-", "_", "."} else "-"
        for character in Path(value.replace("\\", "/")).name
    ).strip(".-")
    return cleaned[:180] or "attachment"


def _artifact_base_url(task: A2ATaskRun, *, request: Request | None) -> str:
    if request is not None:
        return str(request.base_url).rstrip("/")
    parsed = urlsplit(task.endpoint_url)
    if not parsed.scheme or not parsed.netloc:
        return ""
    return urlunsplit((parsed.scheme, parsed.netloc, "", "", "")).rstrip("/")


def _list_tasks(params: dict[str, Any], *, request: Request) -> dict[str, Any]:
    requested_context = str(params.get("contextId") or "").strip()
    limit = min(max(int(params.get("pageSize") or 50), 1), 100)
    with Session(engine) as db:
        statement = select(A2ATaskRun).where(A2ATaskRun.direction == "server")
        if requested_context:
            statement = statement.where(A2ATaskRun.context_id == requested_context)
        tasks = list(db.exec(statement.order_by(A2ATaskRun.created_at.desc()).limit(limit)).all())
    return {"tasks": [_task_payload(task, request=request) for task in tasks]}


def _event_sequence(value: str | None) -> int:
    try:
        return max(int(value or 0), 0)
    except ValueError:
        return 0


def _envelope(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error_envelope(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _enabled_settings():
    settings = get_settings()
    if not settings.codex_a2a_enabled:
        raise HTTPException(status_code=404, detail="Codex A2A adapter is disabled")
    return settings


def _authorize(expected: str, authorization: str | None) -> None:
    if expected and authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Invalid A2A adapter credential")
