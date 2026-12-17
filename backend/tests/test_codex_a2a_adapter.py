from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from app.a2a import codex_adapter
from app.db.models import A2ATaskEvent, A2ATaskRun, TeamTask


def _client(monkeypatch, tmp_path) -> tuple[TestClient, object]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    settings = SimpleNamespace(
        codex_a2a_enabled=True,
        codex_a2a_token="",
        codex_a2a_workspace_root=str(tmp_path / "workspaces"),
        codex_a2a_command="codex",
        codex_a2a_timeout_seconds=30,
        codex_a2a_git_repo="",
        codex_a2a_git_base="",
        codex_a2a_git_branch_prefix="staffdeck/",
    )
    monkeypatch.setattr(codex_adapter, "engine", engine)
    monkeypatch.setattr(codex_adapter, "get_settings", lambda: settings)
    monkeypatch.setattr(codex_adapter, "_launch", lambda *args, **kwargs: None)
    app = FastAPI()
    app.include_router(codex_adapter.router)
    return TestClient(app), engine


def test_codex_a2a_uses_public_task_id_and_supports_continuation(monkeypatch, tmp_path) -> None:
    client, engine = _client(monkeypatch, tmp_path)
    message = {
        "messageId": "message-1",
        "role": "ROLE_USER",
        "parts": [{"text": "First request"}],
    }

    submitted = client.post(
        "/api/a2a/codex",
        json={
            "jsonrpc": "2.0",
            "id": "request-1",
            "method": "SendMessage",
            "params": {"message": message},
        },
    )

    assert submitted.status_code == 200
    task = submitted.json()["result"]
    assert task["status"]["state"] == "submitted"
    assert task["id"]
    with Session(engine) as db:
        stored = db.exec(select(A2ATaskRun)).one()
        assert stored.id != task["id"]
        assert stored.remote_task_id == task["id"]
        stored.status = "input-required"
        db.add(stored)
        db.commit()

    continued = client.post(
        "/api/a2a/codex",
        json={
            "jsonrpc": "2.0",
            "id": "request-2",
            "method": "SendMessage",
            "params": {
                "message": {
                    "messageId": "message-2",
                    "role": "ROLE_USER",
                    "taskId": task["id"],
                    "contextId": task["contextId"],
                    "parts": [{"text": "Follow-up input"}],
                }
            },
        },
    )

    assert continued.status_code == 200
    continued_task = continued.json()["result"]
    assert continued_task["id"] == task["id"]
    assert continued_task["contextId"] == task["contextId"]
    assert continued_task["status"]["state"] == "submitted"

    repeated_first_turn = client.post(
        "/api/a2a/codex",
        json={
            "jsonrpc": "2.0",
            "id": "request-3",
            "method": "SendMessage",
            "params": {"message": message},
        },
    ).json()["result"]
    assert repeated_first_turn["id"] == task["id"]
    with Session(engine) as db:
        stored = db.exec(select(A2ATaskRun)).one()
        assert stored.invocation_id == "message-1"
        message_ids = {
            event.external_event_id
            for event in db.exec(select(A2ATaskEvent)).all()
            if event.external_event_id
        }
        assert message_ids == {"message-1", "message-2"}


def test_codex_a2a_get_cancel_and_list_tasks(monkeypatch, tmp_path) -> None:
    client, _ = _client(monkeypatch, tmp_path)
    submitted = client.post(
        "/api/a2a/codex",
        json={
            "jsonrpc": "2.0",
            "id": "request-1",
            "method": "SendMessage",
            "params": {
                "message": {
                    "messageId": "message-1",
                    "role": "ROLE_USER",
                    "parts": [{"text": "Do work"}],
                }
            },
        },
    ).json()["result"]

    fetched = client.post(
        "/api/a2a/codex",
        json={
            "jsonrpc": "2.0",
            "id": "request-2",
            "method": "GetTask",
            "params": {"id": submitted["id"]},
        },
    )
    assert fetched.status_code == 200
    assert fetched.json()["result"]["id"] == submitted["id"]

    listed = client.post(
        "/api/a2a/codex",
        json={
            "jsonrpc": "2.0",
            "id": "request-3",
            "method": "ListTasks",
            "params": {"contextId": submitted["contextId"]},
        },
    )
    assert [task["id"] for task in listed.json()["result"]["tasks"]] == [submitted["id"]]

    canceled = client.post(
        "/api/a2a/codex",
        json={
            "jsonrpc": "2.0",
            "id": "request-4",
            "method": "CancelTask",
            "params": {"id": submitted["id"]},
        },
    )
    assert canceled.status_code == 200
    assert canceled.json()["result"]["status"]["state"] == "canceled"


def test_codex_a2a_message_id_is_idempotent(monkeypatch, tmp_path) -> None:
    client, engine = _client(monkeypatch, tmp_path)
    payload = {
        "jsonrpc": "2.0",
        "id": "request-idempotent",
        "method": "SendMessage",
        "params": {
            "message": {
                "messageId": "same-message",
                "role": "ROLE_USER",
                "parts": [{"text": "Do work once"}],
            }
        },
    }

    first = client.post("/api/a2a/codex", json=payload).json()["result"]
    second = client.post("/api/a2a/codex", json=payload).json()["result"]

    assert second["id"] == first["id"]
    with Session(engine) as db:
        assert len(list(db.exec(select(A2ATaskRun)).all())) == 1


def _init_repo(path) -> object:
    path.mkdir()
    codex_adapter._git(path, "init", "-q", "-b", "main")
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    codex_adapter._git(path, "add", "README.md")
    codex_adapter._git(path, "commit", "-q", "--no-verify", "--no-gpg-sign", "-m", "init")
    return path


def _git_settings(repo) -> SimpleNamespace:
    return SimpleNamespace(
        codex_a2a_git_repo=str(repo),
        codex_a2a_git_base="",
        codex_a2a_git_branch_prefix="staffdeck/",
    )


def test_codex_git_worktree_commits_and_reuses_branch_across_rework(tmp_path) -> None:
    repo = _init_repo(tmp_path / "repo")
    settings = _git_settings(repo)
    root = tmp_path / "workspaces"

    workspace, info = codex_adapter._prepare_git_worktree(settings, root, "session/abc 1")
    assert info["branch"] == "staffdeck/session-abc-1"
    assert workspace == (root / "worktrees" / "session-abc-1").resolve()
    (workspace / "app.py").write_text("print('v1')\n", encoding="utf-8")
    attachments = workspace / ".staffdeck" / "attachments"
    attachments.mkdir(parents=True)
    (attachments / "spec.txt").write_text("input only\n", encoding="utf-8")

    first = codex_adapter._commit_worktree(settings, info, workspace, "Add app\nwith details")
    assert first["committed"] is True
    assert first["files"] == ["app.py"]
    assert "+print('v1')" in first["diff"]
    assert first["diff_truncated"] is False
    subject = codex_adapter._git(workspace, "log", "-1", "--format=%s").stdout.strip()
    assert subject == "chore(codex): Add app"
    # The repo checkout itself is untouched; work lives on the task branch only.
    assert not (repo / "app.py").exists()

    again, info_again = codex_adapter._prepare_git_worktree(settings, root, "session/abc 1")
    assert again == workspace
    assert info_again["base_commit"] == info["base_commit"]
    (again / "app.py").write_text("print('v2')\n", encoding="utf-8")
    second = codex_adapter._commit_worktree(settings, info_again, again, "Rework app")
    assert second["committed"] is True
    assert second["commit"] != first["commit"]
    # The diff stays cumulative against the base so the lead sees the whole branch.
    assert second["files"] == ["app.py"]
    assert "+print('v2')" in second["diff"]

    unchanged = codex_adapter._commit_worktree(settings, info_again, again, "No-op")
    assert unchanged["committed"] is False
    assert unchanged["commit"] == second["commit"]
    summary = codex_adapter._git_summary_text(second)
    assert "[git] 分支 staffdeck/session-abc-1" in summary
    assert "+print('v2')" in summary
    assert "没有新的代码改动" in codex_adapter._git_summary_text(unchanged)


def test_codex_a2a_submit_uses_session_worktree(monkeypatch, tmp_path) -> None:
    client, engine = _client(monkeypatch, tmp_path)
    repo = _init_repo(tmp_path / "repo")
    settings = SimpleNamespace(
        codex_a2a_enabled=True,
        codex_a2a_token="",
        codex_a2a_workspace_root=str(tmp_path / "workspaces"),
        codex_a2a_command="codex",
        codex_a2a_timeout_seconds=30,
        **vars(_git_settings(repo)),
    )
    monkeypatch.setattr(codex_adapter, "get_settings", lambda: settings)

    def send(message_id: str) -> dict:
        response = client.post(
            "/api/a2a/codex",
            json={
                "jsonrpc": "2.0",
                "id": message_id,
                "method": "SendMessage",
                "params": {
                    "message": {
                        "messageId": message_id,
                        "role": "ROLE_USER",
                        "metadata": {"staffdeck_session_id": "sess-1"},
                        "parts": [{"text": "Build it"}],
                    }
                },
            },
        )
        assert response.status_code == 200
        return response.json()["result"]

    first = send("message-1")
    expected = (tmp_path / "workspaces" / "worktrees" / "sess-1").resolve()
    with Session(engine) as db:
        stored = db.exec(select(A2ATaskRun)).one()
        assert stored.request_json["workspace"] == str(expected)
        assert stored.request_json["git"]["branch"] == "staffdeck/sess-1"
        stored.status = "completed"
        db.add(stored)
        db.commit()

    # A rework turn starts a fresh remote task but lands in the same worktree/branch.
    second = send("message-2")
    assert second["id"] != first["id"]
    with Session(engine) as db:
        workspaces = {run.request_json["workspace"] for run in db.exec(select(A2ATaskRun)).all()}
    assert workspaces == {str(expected)}
    assert (expected / ".git").exists()


def test_codex_compact_git_result_clips_diff_for_clients() -> None:
    limit = codex_adapter._GIT_SUMMARY_DIFF_LIMIT
    compact = codex_adapter._compact_git_result(
        {
            "branch": "staffdeck/sess-1",
            "commit": "abc123",
            "committed": True,
            "files": ["app.py"],
            "diff_stat": " app.py | 1 +",
            "diff": "x" * (limit + 10),
            "work_key": "sess-1",
        }
    )
    assert compact["branch"] == "staffdeck/sess-1"
    assert compact["files"] == ["app.py"]
    assert len(compact["diff"]) == limit
    assert compact["diff_truncated"] is True
    assert "work_key" not in compact


def _memory_db() -> Session:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    return Session(engine)


def _team_task(task_id: str, **fields) -> TeamTask:
    return TeamTask(id=task_id, team_id="team-1", tenant_id="tenant-1", title=task_id, **fields)


def test_a2a_client_message_carries_staffdeck_session_id() -> None:
    from app.tools.a2a_client import A2AClient

    with _memory_db() as db:
        client = object.__new__(A2AClient)
        client.db = db
        client.session_id = "sess-1"
        message = client._message({"text": "hi"}, {})
        assert message["metadata"] == {"staffdeck_session_id": "sess-1"}

        client.session_id = None
        assert "metadata" not in client._message({"text": "hi"}, {})


def test_a2a_client_message_carries_finished_upstream_commits() -> None:
    from app.tools.a2a_client import A2AClient

    def git(branch: str, commit: str, **extra) -> dict:
        return {"git": {"branch": branch, "commit": commit, **extra}}

    with _memory_db() as db:
        db.add(_team_task("dev", status="done", report_json=git("staffdeck/dev", "a" * 40)))
        db.add(_team_task("wip", status="in_progress", report_json=git("staffdeck/wip", "b" * 40)))
        db.add(
            _team_task("broken", status="done", report_json=git("staffdeck/x", "c" * 40, error="x"))
        )
        db.add(_team_task("docs", status="done", report_json={"full_reply": "no code"}))
        other = _team_task("other-team", status="done", report_json=git("staffdeck/o", "d" * 40))
        other.team_id = "team-2"
        db.add(other)
        db.add(
            _team_task(
                "test",
                status="in_progress",
                session_id="sess-test",
                depends_on_task_ids_json=["dev", "wip", "broken", "docs", "other-team", "gone"],
            )
        )
        db.commit()

        client = object.__new__(A2AClient)
        client.db = db
        client.session_id = "sess-test"
        metadata = client._message({"text": "test it"}, {})["metadata"]
        # Only finished, same-team upstream tasks with a clean commit are passed on.
        assert metadata["staffdeck_git_upstream"] == [
            {"task_id": "dev", "branch": "staffdeck/dev", "commit": "a" * 40}
        ]

        client.session_id = "sess-unrelated"
        assert "staffdeck_git_upstream" not in client._message({"text": "hi"}, {})["metadata"]


def _upstream_result(settings, root, key: str, filename: str, content: str) -> dict:
    workspace, info = codex_adapter._prepare_git_worktree(settings, root, key)
    (workspace / filename).write_text(content, encoding="utf-8")
    return codex_adapter._commit_worktree(settings, info, workspace, f"Add {filename}")


def test_codex_dependent_task_builds_on_upstream_branch(tmp_path) -> None:
    repo = _init_repo(tmp_path / "repo")
    settings = _git_settings(repo)
    root = tmp_path / "workspaces"
    dev = _upstream_result(settings, root, "sess-dev", "app.py", "print('app')\n")
    upstream = [{"task_id": "dev", "branch": dev["branch"], "commit": dev["commit"]}]

    workspace, info = codex_adapter._prepare_git_worktree(settings, root, "sess-test", upstream)
    assert (workspace / "app.py").read_text(encoding="utf-8") == "print('app')\n"
    assert info["upstream"] == "staffdeck/sess-dev"
    assert info["base"] == "staffdeck/sess-dev"
    assert info["base_commit"] == dev["commit"]

    (workspace / "test_app.py").write_text("def test_app(): pass\n", encoding="utf-8")
    result = codex_adapter._commit_worktree(settings, info, workspace, "Add tests")
    # The tester's diff covers its own work only, not the developer's code.
    assert result["files"] == ["test_app.py"]

    # Rework recreates the worktree from the existing branch and keeps the same start.
    codex_adapter._git(repo, "worktree", "remove", "--force", str(workspace))
    again, info_again = codex_adapter._prepare_git_worktree(settings, root, "sess-test", [])
    assert again == workspace
    assert info_again["base_commit"] == dev["commit"]
    assert info_again["upstream"] == "staffdeck/sess-dev"


def test_codex_dependent_task_merges_several_upstream_branches(tmp_path) -> None:
    repo = _init_repo(tmp_path / "repo")
    settings = _git_settings(repo)
    root = tmp_path / "workspaces"
    api = _upstream_result(settings, root, "sess-api", "api.py", "api = 1\n")
    web = _upstream_result(settings, root, "sess-web", "web.py", "web = 1\n")
    upstream = [
        {"branch": api["branch"], "commit": api["commit"]},
        {"branch": web["branch"], "commit": web["commit"]},
        {"branch": "dup", "commit": api["commit"]},
    ]

    workspace, info = codex_adapter._prepare_git_worktree(settings, root, "sess-qa", upstream)
    assert (workspace / "api.py").exists()
    assert (workspace / "web.py").exists()
    assert info["upstream"] == "staffdeck/sess-api,staffdeck/sess-web"
    (workspace / "qa.md").write_text("checked\n", encoding="utf-8")
    result = codex_adapter._commit_worktree(settings, info, workspace, "QA notes")
    assert result["files"] == ["qa.md"]


def test_codex_conflicting_upstream_branches_leave_no_half_made_branch(tmp_path) -> None:
    repo = _init_repo(tmp_path / "repo")
    settings = _git_settings(repo)
    root = tmp_path / "workspaces"
    one = _upstream_result(settings, root, "sess-one", "README.md", "one\n")
    two = _upstream_result(settings, root, "sess-two", "README.md", "two\n")
    upstream = [
        {"branch": one["branch"], "commit": one["commit"]},
        {"branch": two["branch"], "commit": two["commit"]},
    ]

    with pytest.raises(RuntimeError, match="conflict"):
        codex_adapter._prepare_git_worktree(settings, root, "sess-merge", upstream)
    assert not (root / "worktrees" / "sess-merge").exists()
    listed = codex_adapter._git(repo, "branch", "--list", "staffdeck/sess-merge").stdout
    assert listed.strip() == ""


def test_codex_rejects_unknown_or_malformed_upstream_commit(tmp_path) -> None:
    repo = _init_repo(tmp_path / "repo")
    settings = _git_settings(repo)
    root = tmp_path / "workspaces"

    with pytest.raises(RuntimeError, match="hex object id"):
        codex_adapter._prepare_git_worktree(
            settings, root, "sess-a", [{"commit": "--upload-pack=evil"}]
        )
    with pytest.raises(RuntimeError, match="not in CODEX_A2A_GIT_REPO"):
        codex_adapter._prepare_git_worktree(settings, root, "sess-b", [{"commit": "f" * 40}])
