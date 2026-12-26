from __future__ import annotations

import json
from datetime import timedelta

import pytest
from fastapi import HTTPException
from sqlalchemy import update
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from app.api import teams as teams_api
from app.channels.adapters.feishu import FeishuAdapter
from app.channels.service_outbox import run_delivery_daemon, stage_channel_delivery
from app.core import AgentLoop
from app.db.models import (
    AgentEvent,
    AgentProfile,
    ChannelBinding,
    ChannelDelivery,
    ChannelInboundEvent,
    ChatSession,
    HarnessInvocationRecord,
    Message,
    Team,
    TeamRun,
    TeamTask,
    TeamTaskEvent,
    TeamWakeEvent,
    Tenant,
    User,
    utc_now,
)
from app.session.session_schema import (
    ChatTurnRequest,
    ChatTurnResponse,
    PlannedTaskFrame,
    SessionPublic,
)
from app.teams import wakeup
from app.teams.schema import (
    ReviewOverrideRequest,
    TeamCreateRequest,
    TeamLeaderUpdateRequest,
    TeamMemberAddRequest,
    TeamPlanConfirmRequest,
    TeamStageConfirmRequest,
    TeamStageReworkRequest,
    TeamTaskCancelRequest,
    TeamTaskCreateRequest,
    TeamTaskResumeRequest,
    TeamTLChatRequest,
    TeamUpdateRequest,
)
from app.teams.service import (
    TeamTaskTransitionError,
    add_member,
    apply_task_transition,
    create_team,
    max_rework_rounds,
    parse_tl_review,
    parse_tl_task_assignments,
    plan_approval_enabled,
    set_leader,
    stage_confirmation_enabled,
    task_activation_state,
    team_run_review_enabled,
)
from app.teams.wakeup import (
    claim_wake_event,
    dispatch_pending_wake_events,
    enqueue_wake_event,
    execute_wake_event,
    recover_orphaned_wake_events,
)


def _test_session() -> Session:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    return Session(engine)


def _admin_user() -> User:
    return User(
        id="user_admin", tenant_id="tenant_demo", username="ops", role="admin", password_hash="test"
    )


def _member_user() -> User:
    return User(
        id="user_member",
        tenant_id="tenant_demo",
        username="member",
        role="member",
        password_hash="test",
    )


def _seed_agents(db: Session) -> None:
    db.add(Tenant(id="tenant_demo", name="Demo"))
    db.add(Tenant(id="tenant_other", name="Other"))
    db.add(AgentProfile(id="agent_tl", tenant_id="tenant_demo", name="TL"))
    db.add(AgentProfile(id="agent_worker", tenant_id="tenant_demo", name="Worker"))
    db.add(AgentProfile(id="agent_worker2", tenant_id="tenant_demo", name="Worker2"))
    db.add(AgentProfile(id="agent_outside", tenant_id="tenant_other", name="Outsider"))
    db.commit()


def _seed_team(db: Session) -> Team:
    _seed_agents(db)
    team = create_team(
        db,
        tenant_id="tenant_demo",
        name="增长团队",
        description=None,
        owner_user_id="user_admin",
    )
    add_member(db, team, agent_id="agent_tl", role="leader")
    add_member(db, team, agent_id="agent_worker")
    return team


def _make_task(db: Session, team: Team, *, status: str = "pending") -> TeamTask:
    task = TeamTask(
        team_id=team.id,
        tenant_id=team.tenant_id,
        title="调研竞品",
        description="输出调研报告",
        status=status,
        created_by_user_id="user_admin",
        created_by_tl=True,
        assignee_agent_id="agent_worker",
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


def _stub_start_wakeup(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """把异步唤醒改成同步收集,避免测试里真的起线程。"""
    started: list[str] = []

    def fake_start(wake_event_id: str, *, db: object) -> bool:
        started.append(wake_event_id)
        return True

    monkeypatch.setattr(wakeup, "start_wakeup_async", fake_start)
    monkeypatch.setattr(teams_api, "start_wakeup_async", fake_start)
    return started


# ---------- 团队与成员 CRUD ----------


def test_team_crud_and_unique_name() -> None:
    with _test_session() as db:
        _seed_agents(db)
        admin = _admin_user()
        team = teams_api.create_team_endpoint(
            TeamCreateRequest(tenant_id="tenant_demo", name="增长团队"), db, admin
        )
        assert team.owner_user_id == "user_admin"
        assert team.status == "active"

        with pytest.raises(HTTPException) as exc_info:
            teams_api.create_team_endpoint(
                TeamCreateRequest(tenant_id="tenant_demo", name="增长团队"), db, admin
            )
        assert exc_info.value.status_code == 409

        teams = teams_api.list_teams("tenant_demo", db, admin)
        assert [item.name for item in teams] == ["增长团队"]

        detail = teams_api.get_team_endpoint(team.id, "tenant_demo", db, admin)
        assert detail.id == team.id

        updated = teams_api.update_team_endpoint(
            team.id,
            TeamUpdateRequest(tenant_id="tenant_demo", description="负责增长"),
            db,
            admin,
        )
        assert updated.description == "负责增长"

        assert teams_api.delete_team_endpoint(team.id, "tenant_demo", db, admin) == {"ok": True}
        assert teams_api.list_teams("tenant_demo", db, admin) == []


def test_delete_team_cascades_members_and_tasks() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        enqueue_wake_event(
            db, team=team, target_agent_id="agent_worker",
            trigger_type="task_assigned", payload={"task_id": task.id},
        )
        db.commit()
        assert teams_api.delete_team_endpoint(team.id, "tenant_demo", db, _admin_user()) == {
            "ok": True
        }
        assert db.get(TeamTask, task.id) is None
        assert db.exec(select(TeamWakeEvent)).all() == []


def test_member_add_remove_and_constraints() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        admin = _admin_user()

        with pytest.raises(HTTPException) as exc_info:
            teams_api.add_member_endpoint(
                team.id,
                TeamMemberAddRequest(tenant_id="tenant_demo", agent_id="agent_worker"),
                db,
                admin,
            )
        assert exc_info.value.status_code == 409

        with pytest.raises(HTTPException) as exc_info:
            teams_api.add_member_endpoint(
                team.id,
                TeamMemberAddRequest(tenant_id="tenant_demo", agent_id="agent_outside"),
                db,
                admin,
            )
        assert exc_info.value.status_code == 404

        member = teams_api.add_member_endpoint(
            team.id,
            TeamMemberAddRequest(tenant_id="tenant_demo", agent_id="agent_worker2"),
            db,
            admin,
        )
        assert member.role == "member"
        assert member.agent_name == "Worker2"

        assert teams_api.remove_member_endpoint(
            team.id, "agent_worker2", "tenant_demo", db, admin
        ) == {"ok": True}


def test_leader_uniqueness_and_reassign() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        add_member(db, team, agent_id="agent_worker2")
        admin = _admin_user()

        leader = teams_api.set_leader_endpoint(
            team.id,
            TeamLeaderUpdateRequest(tenant_id="tenant_demo", agent_id="agent_worker2"),
            db,
            admin,
        )
        assert leader.role == "leader"

        detail = teams_api.get_team_endpoint(team.id, "tenant_demo", db, admin)
        leaders = [item for item in detail.members if item.role == "leader"]
        assert len(leaders) == 1
        assert leaders[0].agent_id == "agent_worker2"
        old_tl = next(item for item in detail.members if item.agent_id == "agent_tl")
        assert old_tl.role == "member"

        # 换任不存在的成员 -> 404
        with pytest.raises(HTTPException) as exc_info:
            set_leader(db, team, "agent_outside")
        assert exc_info.value.status_code == 404


def test_manage_permission_owner_or_admin() -> None:
    with _test_session() as db:
        _seed_agents(db)
        team = teams_api.create_team_endpoint(
            TeamCreateRequest(tenant_id="tenant_demo", name="增长团队"), db, _member_user()
        )
        # 非 owner 非 admin 不可管
        with pytest.raises(HTTPException) as exc_info:
            teams_api.update_team_endpoint(
                team.id,
                TeamUpdateRequest(tenant_id="tenant_demo", description="x"),
                db,
                _admin_user_other(),
            )
        assert exc_info.value.status_code == 403
        # owner(普通成员角色)可管
        updated = teams_api.update_team_endpoint(
            team.id,
            TeamUpdateRequest(tenant_id="tenant_demo", description="y"),
            db,
            _member_user(),
        )
        assert updated.description == "y"


def _admin_user_other() -> User:
    return User(
        id="user_other",
        tenant_id="tenant_demo",
        username="other",
        role="member",
        password_hash="test",
    )


# ---------- 任务状态机 ----------


def test_task_state_machine_transitions() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        kwargs = {"actor_type": "agent", "actor_id": "agent_worker", "event_type": "test"}

        with pytest.raises(TeamTaskTransitionError):
            apply_task_transition(db, task, "done", **kwargs)
        # pending -> bidding 为任务池竞标入口(增量 3 激活)
        apply_task_transition(db, task, "bidding", **kwargs)
        apply_task_transition(db, task, "pending", **kwargs)

        apply_task_transition(db, task, "in_progress", **kwargs)
        apply_task_transition(db, task, "review", **kwargs)
        apply_task_transition(db, task, "rework", **kwargs)
        apply_task_transition(db, task, "in_progress", **kwargs)
        apply_task_transition(db, task, "review", **kwargs)
        apply_task_transition(db, task, "done", **kwargs)
        assert task.version == 8
        with pytest.raises(TeamTaskTransitionError):
            apply_task_transition(db, task, "in_progress", **kwargs)


# ---------- TL 结构化输出解析 ----------


def test_parse_tl_task_assignments_ok() -> None:
    reply = (
        "好的,我来拆解。\n"
        '```json\n{"team_tasks": [{"title": "调研", "description": "竞品分析", '
        '"assignee_agent_id": "agent_worker"}]}\n```'
    )
    tasks = parse_tl_task_assignments(reply)
    assert tasks == [
        {"title": "调研", "description": "竞品分析", "assignee_agent_id": "agent_worker"}
    ]


def test_parse_tl_task_assignments_keeps_dependency_graph_fields() -> None:
    reply = (
        '```json\n{"team_tasks": ['
        '{"client_ref": "source", "title": "收集资料", '
        '"assignee_agent_id": "agent_worker"}, '
        '{"client_ref": "summary", "title": "汇总结论", '
        '"assignee_agent_id": "agent_worker2", "depends_on": ["source"], '
        '"activation_condition": {"type": "minimum_succeeded", "minimum": 1}}'
        "]}\n```"
    )

    assert parse_tl_task_assignments(reply)[1] == {
        "client_ref": "summary",
        "title": "汇总结论",
        "assignee_agent_id": "agent_worker2",
        "depends_on": ["source"],
        "activation_condition": {"type": "minimum_succeeded", "minimum": 1},
    }


def test_parse_tl_task_assignments_no_block_or_bad_json() -> None:
    assert parse_tl_task_assignments("随便聊聊,没有代码块") == []
    assert parse_tl_task_assignments('```json\n{"team_tasks": [坏掉的\n```') == []
    # title 缺失的条目被跳过;assignee 缺省表示投入任务池竞标(增量 3)
    reply = '```json\n{"team_tasks": [{"title": "", "assignee_agent_id": "a"}, {"title": "x"}]}\n```'
    assert parse_tl_task_assignments(reply) == [{"title": "x"}]


def test_parse_tl_review() -> None:
    reply = '验收完毕\n```json\n{"team_review": {"verdict": "rework", "comment": "重做"}}\n```'
    assert parse_tl_review(reply) == {"verdict": "rework", "comment": "重做"}
    assert parse_tl_review("没有块") is None
    assert parse_tl_review('```json\n{"team_review": {"verdict": "unknown"}}\n```') is None


# ---------- TL 对话入口 ----------


def test_tl_chat_creates_tasks_and_wakes(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        started = _stub_start_wakeup(monkeypatch)

        def fake_handle_turn(self, request):
            assert request.interaction_mode == "team_tl"
            assert request.message == "帮我调研竞品"
            # 团队上下文仅注入运行时，不写入可见消息。
            assert "agent_worker" in (request.context_injection or "")
            reply = (
                "收到,派给 Worker。\n"
                '```json\n{"team_tasks": [{"title": "竞品调研", '
                '"assignee_agent_id": "agent_worker"}, '
                '{"title": "外人任务", "assignee_agent_id": "agent_outside"}]}\n```'
            )
            return ChatTurnResponse(
                reply=reply,
                session_id=request.session_id,
                session_state=SessionPublic(
                    session_id=request.session_id, tenant_id=request.tenant_id
                ),
            )

        monkeypatch.setattr(AgentLoop, "handle_turn", fake_handle_turn)

        response = teams_api.tl_chat_endpoint(
            team.id,
            TeamTLChatRequest(tenant_id="tenant_demo", message="帮我调研竞品"),
            db,
            _admin_user(),
        )
        # 非成员 agent 的指派被跳过
        assert len(response.created_tasks) == 1
        task = response.created_tasks[0]
        assert task.status == "pending"
        assert task.assignee_agent_id == "agent_worker"
        assert task.created_by_tl is True
        assert "```json" not in response.reply

        wakes = db.exec(select(TeamWakeEvent)).all()
        assert len(wakes) == 1
        assert wakes[0].trigger_type == "task_assigned"
        assert wakes[0].status == "pending"
        assert wakes[0].payload_json["task_id"] == task.id
        assert started == [wakes[0].id]

        # 审计流水
        detail = teams_api.get_team_task(team.id, task.id, "tenant_demo", db, _admin_user())
        assert [item.event_type for item in detail.events] == ["task_created"]


def test_tl_chat_does_not_repair_natural_language_into_tasks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺少执行输入时的澄清回复不能被关键词启发式转换成成员任务。"""
    with _test_session() as db:
        team = _seed_team(db)
        started = _stub_start_wakeup(monkeypatch)
        requests: list[ChatTurnRequest] = []

        def fake_handle_turn(self, request):
            requests.append(request)
            return ChatTurnResponse(
                reply=(
                    "收到，我负责商品比价与购买，行政负责后续报销。"
                    "请问您具体想购买什么商品？"
                ),
                session_id=request.session_id,
                session_state=SessionPublic(
                    session_id=request.session_id,
                    tenant_id=request.tenant_id,
                    awaiting_input={"question": "具体想购买什么商品？"},
                ),
            )

        monkeypatch.setattr(AgentLoop, "handle_turn", fake_handle_turn)
        response = teams_api.tl_chat_endpoint(
            team.id,
            TeamTLChatRequest(
                tenant_id="tenant_demo",
                message="我想买个东西，然后行政帮我报销一下",
            ),
            db,
            _admin_user(),
        )

        assert len(requests) == 1
        assert response.created_tasks == []
        assert db.exec(select(TeamTask)).all() == []
        assert db.exec(select(TeamWakeEvent)).all() == []
        assert started == []


def test_tl_chat_blocks_dependent_tasks_until_predecessor_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        add_member(db, team, agent_id="agent_worker2")
        started = _stub_start_wakeup(monkeypatch)

        def fake_handle_turn(self, request):
            reply = (
                "已按依赖关系安排。\n"
                '```json\n{"team_tasks": ['
                '{"client_ref": "collect", "title": "收集资料", '
                '"assignee_agent_id": "agent_worker"}, '
                '{"client_ref": "publish", "title": "发布报告", '
                '"assignee_agent_id": "agent_worker2", "depends_on": ["collect"], '
                '"activation_condition": {"type": "all_succeeded"}}'
                "]}\n```"
            )
            return ChatTurnResponse(
                reply=reply,
                session_id=request.session_id,
                session_state=SessionPublic(
                    session_id=request.session_id, tenant_id=request.tenant_id
                ),
            )

        monkeypatch.setattr(AgentLoop, "handle_turn", fake_handle_turn)
        response = teams_api.tl_chat_endpoint(
            team.id,
            TeamTLChatRequest(tenant_id="tenant_demo", message="先收集资料，再发布报告"),
            db,
            _admin_user(),
        )
        by_title = {item.title: item for item in response.created_tasks}
        source = db.get(TeamTask, by_title["收集资料"].id)
        dependent = db.get(TeamTask, by_title["发布报告"].id)
        assert source is not None and dependent is not None
        assert source.status == "pending"
        assert dependent.status == "blocked"
        assert dependent.depends_on_task_ids_json == [source.id]
        assert len(started) == 1

        for status in ("in_progress", "review", "done"):
            apply_task_transition(
                db,
                source,
                status,
                actor_type="agent",
                actor_id="agent_worker",
                event_type=f"test_{status}",
            )
        db.commit()
        activated = wakeup.activate_ready_tasks(db, team)
        db.refresh(dependent)

        assert [task.id for task in activated] == [dependent.id]
        assert dependent.status == "pending"
        assert len(started) == 2
        wakes = [
            item
            for item in db.exec(select(TeamWakeEvent)).all()
            if item.payload_json.get("task_id") == dependent.id
        ]
        assert len(wakes) == 1


def _make_dependent(
    db: Session, team: Team, sources: list[TeamTask], *, title: str = "下游任务"
) -> TeamTask:
    task = TeamTask(
        team_id=team.id,
        tenant_id=team.tenant_id,
        title=title,
        status="blocked",
        created_by_user_id="user_admin",
        created_by_tl=True,
        assignee_agent_id="agent_worker",
        depends_on_task_ids_json=[item.id for item in sources],
    )
    db.add(task)
    db.commit()
    db.refresh(task)
    return task


def _task_event_types(db: Session, task: TeamTask) -> list[str]:
    rows = db.exec(select(TeamTaskEvent).where(TeamTaskEvent.task_id == task.id)).all()
    return [row.event_type for row in rows]


def _wakes_for(db: Session, task: TeamTask) -> list[TeamWakeEvent]:
    return [
        item
        for item in db.exec(select(TeamWakeEvent)).all()
        if item.payload_json.get("task_id") == task.id
    ]


def _override(db: Session, team: Team, task: TeamTask, verdict: str) -> None:
    teams_api.override_task_review(
        team.id,
        task.id,
        ReviewOverrideRequest(tenant_id="tenant_demo", verdict=verdict),
        db,
        _admin_user(),
    )


def test_dependency_failed_task_activates_when_predecessor_is_overridden_to_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        started = _stub_start_wakeup(monkeypatch)
        source = _make_task(db, team, status="escalated")
        dependent = _make_dependent(db, team, [source])
        wakeup.activate_ready_tasks(db, team)
        db.refresh(dependent)
        assert dependent.status == "escalated"

        _override(db, team, source, "approve")
        db.refresh(dependent)

        assert dependent.status == "pending"
        assert "task_dependency_recovered" in _task_event_types(db, dependent)
        wakes = _wakes_for(db, dependent)
        assert len(wakes) == 1
        assert started == [wakes[0].id]


def test_dependency_failed_task_returns_to_blocked_when_predecessor_is_reworked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        started = _stub_start_wakeup(monkeypatch)
        source = _make_task(db, team, status="escalated")
        dependent = _make_dependent(db, team, [source])
        wakeup.activate_ready_tasks(db, team)

        _override(db, team, source, "rework")
        db.refresh(source)
        db.refresh(dependent)

        assert source.status == "rework"
        assert dependent.status == "blocked"
        assert _wakes_for(db, dependent) == []
        assert started == [wake.id for wake in _wakes_for(db, source)]


def test_dependency_failed_recovery_cascades_down_the_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _stub_start_wakeup(monkeypatch)
        first = _make_task(db, team, status="escalated")
        second = _make_dependent(db, team, [first], title="第二步")
        third = _make_dependent(db, team, [second], title="第三步")
        wakeup.activate_ready_tasks(db, team)
        db.refresh(second)
        db.refresh(third)
        assert (second.status, third.status) == ("escalated", "escalated")

        _override(db, team, first, "approve")
        db.refresh(second)
        db.refresh(third)

        assert second.status == "pending"
        assert third.status == "blocked"


def test_dependency_recovery_keeps_tasks_a_person_escalated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _stub_start_wakeup(monkeypatch)
        source = _make_task(db, team, status="escalated")
        dependent = _make_dependent(db, team, [source])
        wakeup.activate_ready_tasks(db, team)
        # 人在系统升级之后又亲自升级了一次：这已经是人的决定，不能被自动恢复。
        _override(db, team, dependent, "escalate")

        _override(db, team, source, "approve")
        db.refresh(dependent)

        assert dependent.status == "escalated"
        assert "task_dependency_recovered" not in _task_event_types(db, dependent)


def test_publish_team_planner_frames_persists_parallel_and_serial_dag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        add_member(db, team, agent_id="agent_worker2")
        started = _stub_start_wakeup(monkeypatch)
        session = ChatSession(
            id="session-team-plan",
            tenant_id=team.tenant_id,
            user_id="user_admin",
            agent_id="agent_tl",
            team_id=team.id,
            title=f"团队 {team.name} · TL 对话",
        )
        db.add(session)
        db.commit()
        frames = [
            PlannedTaskFrame(
                task_id="collect",
                kind="conversation",
                user_intent="收集制度资料",
                requirements=["检索并整理制度原文"],
                execution_target="team_member",
                assignee_agent_id="agent_worker",
            ),
            PlannedTaskFrame(
                task_id="analyze",
                kind="conversation",
                user_intent="分析制度差异",
                requirements=["基于资料给出差异分析"],
                depends_on_task_ids=["collect"],
                execution_target="team_member",
                assignee_agent_id="agent_worker2",
                activation_condition={"type": "all_succeeded"},
            ),
        ]

        result = wakeup.publish_team_planner_frames(
            db,
            team=team,
            session=session,
            source_turn_id="message-source",
            created_by_user_id="user_admin",
            frames=frames,
        )

        assert result is not None
        run = db.get(TeamRun, result.run_id)
        assert run is not None
        assert run.status == "running"
        tasks = list(
            db.exec(
                select(TeamTask)
                .where(TeamTask.team_run_id == run.id)
                .order_by(TeamTask.created_at)
            ).all()
        )
        assert [task.status for task in tasks] == ["pending", "blocked"]
        assert tasks[1].depends_on_task_ids_json == [tasks[0].id]
        assert tasks[1].activation_condition_json == {"type": "all_succeeded"}
        wakes = db.exec(select(TeamWakeEvent)).all()
        assert len(wakes) == 1
        assert wakes[0].payload_json == {
            "task_id": tasks[0].id,
            "team_run_id": run.id,
            "_runtime_context": {"actor_id": "user_admin", "binding": None},
        }
        assert started == [wakes[0].id]

        repeated = wakeup.publish_team_planner_frames(
            db,
            team=team,
            session=session,
            source_turn_id="message-source",
            created_by_user_id="user_admin",
            frames=frames,
        )
        assert repeated == result
        assert len(db.exec(select(TeamTask)).all()) == 2
        assert len(db.exec(select(TeamWakeEvent)).all()) == 1


def test_member_task_message_includes_completed_dependency_outputs() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        source = _make_task(db, team, status="done")
        source.report_json = {
            "full_reply": "已找到采购制度第三版。",
            "citations": [{"title": "采购制度"}],
            "artifacts": [{"path": "results/policy.md"}],
        }
        db.add(source)
        db.commit()
        dependent = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            title="分析制度",
            status="blocked",
            assignee_agent_id="agent_worker",
            depends_on_task_ids_json=[source.id],
        )
        db.add(dependent)
        db.commit()

        message = wakeup.build_member_task_message(db, team, dependent, rework=False)

        assert "已完成的前置任务结果" in message
        assert "已找到采购制度第三版" in message
        assert "采购制度" in message
        assert "results/policy.md" in message


def test_member_task_message_carries_stage_confirmation_comment() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        source = _make_task(db, team, status="done")
        source.report_json = {"full_reply": "需求文档已提交。"}
        source.review_json = {
            "verdict": "approve",
            "stage_comment": "设计阶段请明确撇号如何切分",
        }
        silent = _make_task(db, team, status="done")
        silent.report_json = {"full_reply": "术语表已整理。"}
        silent.review_json = {"verdict": "approve", "stage_comment": "   "}
        db.add(source)
        db.add(silent)
        db.commit()
        dependent = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            title="编写设计文档",
            status="blocked",
            assignee_agent_id="agent_worker",
            depends_on_task_ids_json=[source.id, silent.id],
        )
        db.add(dependent)
        db.commit()

        message = wakeup.build_member_task_message(db, team, dependent, rework=False)

        assert "人工确认意见(请在本任务中落实):设计阶段请明确撇号如何切分" in message
        assert message.count("人工确认意见") == 1


def test_team_progress_message_updates_after_each_member_result() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        tl_session = ChatSession(
            id="session-progress-tl",
            tenant_id=team.tenant_id,
            user_id="user_admin",
            agent_id="agent_tl",
            team_id=team.id,
            title=f"团队 {team.name} · TL 对话",
        )
        run = TeamRun(
            id="team-run-progress",
            team_id=team.id,
            tenant_id=team.tenant_id,
            tl_session_id=tl_session.id,
            source_turn_id="source-turn-progress",
            created_by_user_id="user_admin",
            status="running",
        )
        progress_message = Message(
            id="message-progress",
            tenant_id=team.tenant_id,
            session_id=tl_session.id,
            role="assistant",
            content="已完成 2 个团队任务的拆分与派发。",
            metadata_json={"team_run_id": run.id},
        )
        tasks = [
            TeamTask(
                team_id=team.id,
                tenant_id=team.tenant_id,
                team_run_id=run.id,
                title="查询请假制度",
                status="done",
                assignee_agent_id="agent_worker",
            ),
            TeamTask(
                team_id=team.id,
                tenant_id=team.tenant_id,
                team_run_id=run.id,
                title="查询办公用品制度",
                status="in_progress",
                assignee_agent_id="agent_worker2",
            ),
        ]
        db.add(tl_session)
        db.add(run)
        db.add(progress_message)
        db.add_all(tasks)
        db.commit()

        wakeup._update_team_run_progress_message(db, run, tasks)
        db.commit()

        db.refresh(progress_message)
        assert progress_message.content == "已收到 1/2 项成员回复。"
        assert progress_message.metadata_json["team_progress"] == {
            "phase": "collecting",
            "completed_tasks": 1,
            "total_tasks": 2,
            "status_text": "正在等待其他成员完成",
        }


def test_tl_chat_rejects_cyclic_dependency_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        started = _stub_start_wakeup(monkeypatch)

        def fake_handle_turn(self, request):
            return ChatTurnResponse(
                reply=(
                    '```json\n{"team_tasks": ['
                    '{"client_ref": "a", "title": "A", "depends_on": ["b"]}, '
                    '{"client_ref": "b", "title": "B", "depends_on": ["a"]}'
                    "]}\n```"
                ),
                session_id=request.session_id,
                session_state=SessionPublic(
                    session_id=request.session_id, tenant_id=request.tenant_id
                ),
            )

        monkeypatch.setattr(AgentLoop, "handle_turn", fake_handle_turn)
        response = teams_api.tl_chat_endpoint(
            team.id,
            TeamTLChatRequest(tenant_id="tenant_demo", message="创建循环任务"),
            db,
            _admin_user(),
        )

        assert response.created_tasks == []
        assert db.exec(select(TeamTask)).all() == []
        assert db.exec(select(TeamWakeEvent)).all() == []
        assert started == []


def test_tl_chat_rejects_duplicate_dependency_references(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        started = _stub_start_wakeup(monkeypatch)

        def fake_handle_turn(self, request):
            return ChatTurnResponse(
                reply=(
                    '```json\n{"team_tasks": ['
                    '{"client_ref": "shared", "title": "A"}, '
                    '{"client_ref": "shared", "title": "B"}'
                    "]}\n```"
                ),
                session_id=request.session_id,
                session_state=SessionPublic(
                    session_id=request.session_id, tenant_id=request.tenant_id
                ),
            )

        monkeypatch.setattr(AgentLoop, "handle_turn", fake_handle_turn)
        response = teams_api.tl_chat_endpoint(
            team.id,
            TeamTLChatRequest(tenant_id="tenant_demo", message="创建两项任务"),
            db,
            _admin_user(),
        )

        assert response.created_tasks == []
        assert db.exec(select(TeamTask)).all() == []
        assert db.exec(select(TeamWakeEvent)).all() == []
        assert started == []


@pytest.mark.parametrize(
    ("condition", "source_statuses", "needs_input", "expected"),
    [
        ({"type": "all_succeeded"}, ["done", "done"], [False, False], "ready"),
        ({"type": "any_succeeded"}, ["done", "in_progress"], [False, False], "ready"),
        (
            {"type": "minimum_succeeded", "minimum": 2},
            ["done", "done", "in_progress"],
            [False, False, False],
            "ready",
        ),
        ({"type": "all_terminal"}, ["done", "escalated"], [False, False], "ready"),
        ({"type": "all_succeeded"}, ["done", "escalated"], [False, False], "impossible"),
        ({"type": "all_terminal"}, ["done", "escalated"], [False, True], "blocked"),
    ],
)
def test_task_activation_state_supports_generic_fan_in_conditions(
    condition: dict[str, object],
    source_statuses: list[str],
    needs_input: list[bool],
    expected: str,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        sources: list[TeamTask] = []
        for index, (status, waiting) in enumerate(
            zip(source_statuses, needs_input, strict=True),
            1,
        ):
            source = TeamTask(
                team_id=team.id,
                tenant_id=team.tenant_id,
                title=f"前置任务 {index}",
                status=status,
                created_by_user_id="user_admin",
                created_by_tl=True,
                report_json={"needs_input": True} if waiting else {},
            )
            db.add(source)
            db.flush()
            sources.append(source)
        dependent = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            title="汇聚任务",
            status="blocked",
            created_by_user_id="user_admin",
            created_by_tl=True,
            depends_on_task_ids_json=[item.id for item in sources],
            activation_condition_json=condition,
        )
        db.add(dependent)
        db.flush()

        assert task_activation_state(db, dependent) == expected


def test_tl_chat_requires_leader() -> None:
    with _test_session() as db:
        _seed_agents(db)
        team = create_team(
            db, tenant_id="tenant_demo", name="无TL团队",
            description=None, owner_user_id="user_admin",
        )
        with pytest.raises(HTTPException) as exc_info:
            teams_api.tl_chat_endpoint(
                team.id,
                TeamTLChatRequest(tenant_id="tenant_demo", message="hi"),
                db,
                _admin_user(),
            )
        assert exc_info.value.status_code == 400


# ---------- 唤醒链路:成员执行 + TL 验收 ----------


def test_member_execution_report_then_tl_wake(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_worker",
            trigger_type="task_assigned", payload={"task_id": task.id},
        )
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: "完成报告:已交付")
        monkeypatch.setattr(wakeup, "_team_harness_outcome", lambda *args, **kw: "completed")

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        db.refresh(task)
        assert task.status == "review"
        assert task.report_json["full_reply"] == "完成报告:已交付"
        assert task.session_id is not None

        tl_wakes = db.exec(
            select(TeamWakeEvent).where(TeamWakeEvent.trigger_type == "task_report")
        ).all()
        assert len(tl_wakes) == 1
        assert tl_wakes[0].target_agent_id == "agent_tl"
        assert tl_wakes[0].status == "pending"
        assert started == [tl_wakes[0].id]
        assert db.get(TeamWakeEvent, wake.id).status == "done"


@pytest.mark.parametrize("concurrent_status", ["escalated", "in_progress", "cancelled"])
def test_member_start_does_not_overwrite_concurrent_status_change(
    monkeypatch: pytest.MonkeyPatch, concurrent_status: str
) -> None:
    """执行器读到 pending 之后，别人先提交了新状态：不覆盖，也不执行。

    escalated 代表人或系统已升级；in_progress 代表同一任务的另一条唤醒已经开始执行；
    cancelled 代表取消（含删除故事时的批量取消）先提交，取消不能被覆盖。
    """
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_worker",
            trigger_type="task_assigned", payload={"task_id": task.id},
        )
        db.commit()
        _stub_start_wakeup(monkeypatch)
        turns: list[str] = []

        def fake_turn(*args: object, **kwargs: object) -> str:
            turns.append("called")
            return "不应执行"

        monkeypatch.setattr(wakeup, "run_agent_turn", fake_turn)
        monkeypatch.setattr(wakeup, "_team_harness_outcome", lambda *args, **kw: "completed")

        assert claim_wake_event(db, wake.id) is True
        # 执行器手里的对象是 pending；随后另一方把库里的行改掉，内存对象并不知道。
        stale = db.get(TeamTask, task.id)
        assert stale.status == "pending"
        db.exec(
            update(TeamTask)
            .where(TeamTask.id == task.id)
            .values(status=concurrent_status)
            .execution_options(synchronize_session=False)
        )
        assert stale.status == "pending"

        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        db.refresh(task)
        assert task.status == concurrent_status
        assert turns == []
        events = db.exec(
            select(TeamTaskEvent).where(TeamTaskEvent.task_id == task.id)
        ).all()
        types = [event.event_type for event in events]
        assert "task_started" not in types
        skipped = [event for event in events if event.event_type == "member_execution_skipped"]
        assert len(skipped) == 1
        assert skipped[0].payload_json["reason"] == "task_status_changed"
        assert skipped[0].payload_json["read_status"] == "pending"
        assert skipped[0].payload_json["task_status"] == concurrent_status


def test_planner_member_completion_skips_review_and_enqueues_one_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        tl_session = ChatSession(
            id="session-planner-tl",
            tenant_id=team.tenant_id,
            user_id="user_admin",
            agent_id="agent_tl",
            team_id=team.id,
            title=f"团队 {team.name} · TL 对话",
        )
        run = TeamRun(
            id="team-run-member",
            team_id=team.id,
            tenant_id=team.tenant_id,
            tl_session_id=tl_session.id,
            source_turn_id="source-turn-member",
            created_by_user_id="user_admin",
            status="running",
        )
        task = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            team_run_id=run.id,
            source_turn_id=run.source_turn_id,
            title="完成市场分析",
            status="pending",
            created_by_user_id="user_admin",
            created_by_tl=True,
            assignee_agent_id="agent_worker",
        )
        progress_message = Message(
            id="message-team-progress",
            tenant_id=team.tenant_id,
            session_id=tl_session.id,
            role="assistant",
            content="已完成 1 个团队任务的拆分与派发。",
            metadata_json={
                "team_run_id": run.id,
                "team_progress": {
                    "phase": "collecting",
                    "completed_tasks": 0,
                    "total_tasks": 1,
                    "status_text": "正在等待成员回复",
                },
            },
        )
        db.add(tl_session)
        db.add(run)
        db.add(task)
        db.add(progress_message)
        db.flush()
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_worker",
            trigger_type="task_assigned",
            payload={"task_id": task.id, "team_run_id": run.id},
        )
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: "市场分析完成")
        monkeypatch.setattr(wakeup, "_team_harness_outcome", lambda *args, **kwargs: "completed")

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        db.refresh(task)
        db.refresh(run)
        assert task.status == "done"
        assert task.report_json["full_reply"] == "市场分析完成"
        assert run.status == "synthesizing"
        db.refresh(progress_message)
        assert progress_message.content == "已收到全部 1 项成员回复。"
        assert progress_message.metadata_json["team_progress"] == {
            "phase": "synthesizing",
            "completed_tasks": 1,
            "total_tasks": 1,
            "status_text": "正在整理答案",
        }
        assert db.exec(
            select(TeamWakeEvent).where(TeamWakeEvent.trigger_type == "task_report")
        ).all() == []
        synthesis_wakes = db.exec(
            select(TeamWakeEvent).where(TeamWakeEvent.trigger_type == "team_synthesis")
        ).all()
        assert len(synthesis_wakes) == 1
        assert synthesis_wakes[0].payload_json == {
            "team_run_id": run.id,
            "_runtime_context": {"actor_id": "user_admin", "binding": None},
        }
        assert started == [synthesis_wakes[0].id]
        assert wakeup.maybe_enqueue_team_synthesis(db, team, run.id) is None
        assert len(
            db.exec(
                select(TeamWakeEvent).where(TeamWakeEvent.trigger_type == "team_synthesis")
            ).all()
        ) == 1


def _seed_team_run_task(db: Session, team: Team, *, status: str = "pending") -> tuple[TeamRun, TeamTask]:
    """建一个 TL 规划的 team_run 及其单个成员任务(含 TL 会话与进度消息)。"""
    tl_session = ChatSession(
        id="session-review-tl",
        tenant_id=team.tenant_id,
        user_id="user_admin",
        agent_id="agent_tl",
        team_id=team.id,
        title=f"团队 {team.name} · TL 对话",
    )
    run = TeamRun(
        id="team-run-review",
        team_id=team.id,
        tenant_id=team.tenant_id,
        tl_session_id=tl_session.id,
        source_turn_id="source-turn-review",
        created_by_user_id="user_admin",
        status="running",
    )
    task = TeamTask(
        team_id=team.id,
        tenant_id=team.tenant_id,
        team_run_id=run.id,
        source_turn_id=run.source_turn_id,
        title="实现登录接口",
        status=status,
        created_by_user_id="user_admin",
        created_by_tl=True,
        assignee_agent_id="agent_worker",
    )
    progress_message = Message(
        id="message-team-review-progress",
        tenant_id=team.tenant_id,
        session_id=tl_session.id,
        role="assistant",
        content="已完成 1 个团队任务的拆分与派发。",
        metadata_json={
            "team_run_id": run.id,
            "team_progress": {
                "phase": "collecting",
                "completed_tasks": 0,
                "total_tasks": 1,
                "status_text": "正在等待成员回复",
            },
        },
    )
    db.add(tl_session)
    db.add(run)
    db.add(task)
    db.add(progress_message)
    db.commit()
    db.refresh(task)
    return run, task


def _enable_team_run_review(db: Session, team: Team, **extra: object) -> None:
    team.config_json = {**(team.config_json or {}), "team_run_review": True, **extra}
    db.add(team)
    db.commit()


def _wakes(db: Session, trigger_type: str) -> list[TeamWakeEvent]:
    return list(
        db.exec(select(TeamWakeEvent).where(TeamWakeEvent.trigger_type == trigger_type)).all()
    )


def test_team_run_review_config_parsing() -> None:
    def team_with(config: object) -> Team:
        return Team(tenant_id="tenant_demo", name="t", owner_user_id="u", config_json=config)

    assert team_run_review_enabled(team_with({})) is False
    assert team_run_review_enabled(team_with(None)) is False
    assert team_run_review_enabled(team_with({"team_run_review": True})) is True
    assert team_run_review_enabled(team_with({"team_run_review": "on"})) is True
    assert team_run_review_enabled(team_with({"team_run_review": "false"})) is False
    assert team_run_review_enabled(team_with({"team_run_review": 1})) is False
    assert max_rework_rounds(team_with({})) == 2
    assert max_rework_rounds(team_with({"max_rework_rounds": "3"})) == 3
    assert max_rework_rounds(team_with({"max_rework_rounds": -1})) == 0
    assert max_rework_rounds(team_with({"max_rework_rounds": "abc"})) == 2


def test_team_run_review_routes_member_completion_through_tl_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_team_run_review(db, team)
        run, task = _seed_team_run_task(db, team)
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_worker",
            trigger_type="task_assigned",
            payload={"task_id": task.id, "team_run_id": run.id},
        )
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: "登录接口已实现")
        monkeypatch.setattr(wakeup, "_team_harness_outcome", lambda *args, **kwargs: "completed")

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        # 开启验收后成员完成只进 review,交给 TL,不提前汇总
        db.refresh(task)
        db.refresh(run)
        assert task.status == "review"
        assert run.status == "running"
        report_wakes = _wakes(db, "task_report")
        assert len(report_wakes) == 1
        assert report_wakes[0].target_agent_id == "agent_tl"
        assert _wakes(db, "team_synthesis") == []
        assert started == [report_wakes[0].id]

        approve = '```json\n{"team_review": {"verdict": "approve", "comment": "符合要求"}}\n```'
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: approve)
        assert claim_wake_event(db, report_wakes[0].id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, report_wakes[0].id))

        # TL 通过后任务 done,run 进入汇总且只汇总一次
        db.refresh(task)
        db.refresh(run)
        assert task.status == "done"
        assert task.review_json["verdict"] == "approve"
        assert run.status == "synthesizing"
        synthesis_wakes = _wakes(db, "team_synthesis")
        assert len(synthesis_wakes) == 1
        assert started == [report_wakes[0].id, synthesis_wakes[0].id]


def test_team_run_review_rework_keeps_run_collecting(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_team_run_review(db, team)
        run, task = _seed_team_run_task(db, team, status="review")
        task.report_json = {"summary": "报告", "full_reply": "报告全文"}
        db.add(task)
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_tl",
            trigger_type="task_report", payload={"task_id": task.id},
        )
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        rework = '```json\n{"team_review": {"verdict": "rework", "comment": "缺少单测"}}\n```'
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: rework)

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        db.refresh(task)
        db.refresh(run)
        assert task.status == "rework"
        assert run.status == "running"
        rework_wakes = _wakes(db, "task_rework")
        assert len(rework_wakes) == 1
        assert rework_wakes[0].target_agent_id == "agent_worker"
        assert started == [rework_wakes[0].id]
        assert _wakes(db, "team_synthesis") == []


def test_tl_rework_beyond_limit_escalates_and_unblocks_synthesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_team_run_review(db, team, max_rework_rounds=2)
        run, task = _seed_team_run_task(db, team, status="review")
        task.report_json = {"summary": "报告", "full_reply": "报告全文"}
        db.add(task)
        for _ in range(2):
            db.add(
                TeamTaskEvent(
                    task_id=task.id,
                    team_id=team.id,
                    actor_type="agent",
                    actor_id="agent_tl",
                    event_type="tl_review_rework",
                )
            )
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_tl",
            trigger_type="task_report", payload={"task_id": task.id},
        )
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        rework = '```json\n{"team_review": {"verdict": "rework", "comment": "还是不行"}}\n```'
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: rework)

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        # 第 3 次返工超过上限:升级给人,不再唤醒成员,run 的汇总不再被卡住
        db.refresh(task)
        db.refresh(run)
        assert task.status == "escalated"
        assert task.review_json["verdict"] == "escalate"
        assert task.review_json["comment"] == "还是不行"
        assert task.review_json["rework_limit_reached"] is True
        assert _wakes(db, "task_rework") == []
        escalate_event = db.exec(
            select(TeamTaskEvent).where(
                TeamTaskEvent.task_id == task.id,
                TeamTaskEvent.event_type == "tl_review_escalate",
            )
        ).one()
        assert escalate_event.payload_json["reason"] == "返工次数超限"
        assert escalate_event.payload_json["max_rework_rounds"] == 2
        assert run.status == "synthesizing"
        synthesis_wakes = _wakes(db, "team_synthesis")
        assert len(synthesis_wakes) == 1
        assert started == [synthesis_wakes[0].id]


def test_team_synthesis_publishes_final_answer_on_original_tl_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        tl_session = ChatSession(
            id="session-final-tl",
            tenant_id=team.tenant_id,
            user_id="user_admin",
            agent_id="agent_tl",
            team_id=team.id,
            title=f"团队 {team.name} · TL 对话",
        )
        source = Message(
            id="message-final-source",
            tenant_id=team.tenant_id,
            session_id=tl_session.id,
            role="user",
            content="比较两个方案并给出建议",
        )
        run = TeamRun(
            id="team-run-final",
            team_id=team.id,
            tenant_id=team.tenant_id,
            tl_session_id=tl_session.id,
            source_turn_id=source.id,
            created_by_user_id="user_admin",
            status="synthesizing",
        )
        task = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            team_run_id=run.id,
            source_turn_id=source.id,
            title="比较方案",
            status="done",
            assignee_agent_id="agent_worker",
            report_json={
                "full_reply": "方案 A 成本更低[1]。",
                "citations": [
                    {
                        "label": "[1]",
                        "title": "方案 A 成本表",
                        "source_path": "knowledge://plan-a",
                    }
                ],
            },
        )
        second_task = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            team_run_id=run.id,
            source_turn_id=source.id,
            title="检查风险",
            status="done",
            assignee_agent_id="agent_worker",
            report_json={
                "full_reply": "方案 B 风险更小[1]。",
                "citations": [
                    {
                        "label": "[1]",
                        "title": "方案 B 风险表",
                        "source_path": "knowledge://plan-b",
                    }
                ],
            },
        )
        progress_message = Message(
            id="message-final-progress",
            tenant_id=team.tenant_id,
            session_id=tl_session.id,
            role="assistant",
            content="已收到全部 2 项成员回复。",
            metadata_json={
                "team_run_id": run.id,
                "team_progress": {
                    "phase": "synthesizing",
                    "completed_tasks": 2,
                    "total_tasks": 2,
                    "status_text": "正在整理答案",
                },
            },
        )
        db.add(tl_session)
        db.add(source)
        db.add(run)
        db.add(task)
        db.add(second_task)
        db.add(progress_message)
        db.flush()
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_tl",
            trigger_type="team_synthesis",
            payload={"team_run_id": run.id},
        )
        db.commit()
        synthesis_messages: list[str] = []

        def fake_team_turn(*args: object, **kwargs: object) -> str:
            synthesis_messages.append(str(kwargs["message"]))
            return "综合建议：优先方案 A，并为关键风险设置兜底。"

        monkeypatch.setattr(
            wakeup,
            "run_agent_turn",
            fake_team_turn,
        )

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        db.refresh(run)
        assert run.status == "completed"
        assert run.synthesis_session_id
        final = db.get(Message, run.final_message_id)
        assert final is not None
        assert final.session_id == tl_session.id
        assert final.content == "综合建议：优先方案 A，并为关键风险设置兜底。"
        assert "方案 A 成本更低[1]" in synthesis_messages[0]
        assert "方案 B 风险更小[2]" in synthesis_messages[0]
        assert "最终回答必须严格使用以下 Markdown 版式" in synthesis_messages[0]
        assert "每个团队任务方向使用 `## <方向名称>` 单独成节" in synthesis_messages[0]
        assert "不要输出单独的“参考来源”" in synthesis_messages[0]
        assert "禁止出现“结构化完成报告”" in synthesis_messages[0]
        assert final.metadata_json["team_run_id"] == run.id
        assert final.metadata_json["team_synthesis"] is True
        assert final.metadata_json["user_message_id"] == source.id
        assert [
            citation["title"] for citation in final.metadata_json["knowledge_citations"]
        ] == ["方案 A 成本表", "方案 B 风险表"]
        db.refresh(progress_message)
        assert progress_message.content == "已收到全部 2 项成员回复，汇总已完成。"
        assert progress_message.metadata_json["team_progress"]["phase"] == "completed"


def test_team_synthesis_sends_a_second_reply_to_the_original_feishu_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posts = []

    def post_reply(self, binding, url, *, params, body):
        posts.append((binding.id, url, body))
        return {"data": {"message_id": f"om_reply_{len(posts)}"}}

    monkeypatch.setattr(FeishuAdapter, "_post", post_reply)
    final_reply = "综合建议：优先方案 A。"
    monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: final_reply)

    with _test_session() as db:
        team = _seed_team(db)
        binding = ChannelBinding(
            tenant_id=team.tenant_id,
            agent_id="agent_tl",
            channel="feishu",
            team_id=team.id,
            status="active",
            external_account_key="feishu:app:team",
        )
        target = {"message_id": "om_original", "reply_in_thread": True}
        inbound = ChannelInboundEvent(
            tenant_id=team.tenant_id,
            binding_id=binding.id,
            channel="feishu",
            event_id=target["message_id"],
            target_json=target,
            status="done",
        )
        tl_session = ChatSession(
            id="session-feishu-team",
            tenant_id=team.tenant_id,
            agent_id="agent_tl",
            team_id=team.id,
            channel="feishu",
            channel_binding_id=binding.id,
            channel_account_key=binding.external_account_key,
            channel_target_json=target,
        )
        source = Message(
            tenant_id=team.tenant_id,
            session_id=tl_session.id,
            role="user",
            content="请团队比较方案",
            metadata_json={"client_turn_id": inbound.event_id},
        )
        run = TeamRun(
            team_id=team.id,
            tenant_id=team.tenant_id,
            tl_session_id=tl_session.id,
            source_turn_id=source.id,
            status="synthesizing",
        )
        db.add_all([binding, inbound, tl_session, source, run])
        task = _make_task(db, team, status="done")
        task.team_run_id = run.id
        task.report_json = {"full_reply": "方案 A 成本更低。"}
        db.add(task)
        dispatch_reply = "已完成 1 个团队任务的拆分与派发。"
        AgentLoop(db)._finalize_turn(
            tl_session,
            team.tenant_id,
            dispatch_reply,
            user_message_id=source.id,
            assistant_metadata_override={"team_run_id": run.id},
        )
        db.commit()
        run_delivery_daemon(once=True, db_engine=db.get_bind())
        assert len(posts) == 1

        # A subsequent inbound message updates the session target before synthesis ends.
        tl_session.channel_target_json = {"message_id": "om_newer"}
        db.add(tl_session)
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_tl",
            trigger_type="team_synthesis",
            payload={"team_run_id": run.id},
        )
        db.commit()
        assert claim_wake_event(db, wake.id)
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))
        assert run.status == "completed"

        run_delivery_daemon(once=True, db_engine=db.get_bind())
        assert [json.loads(body["content"])["text"] for _, _, body in posts] == [
            dispatch_reply,
            final_reply,
        ]
        for binding_id, url, body in posts:
            assert binding_id == binding.id
            assert url.endswith("/im/v1/messages/om_original/reply")
            assert body["reply_in_thread"] is True
        assert posts[0][2]["uuid"] != posts[1][2]["uuid"]
        final_delivery = db.exec(
            select(ChannelDelivery).where(ChannelDelivery.message_id == run.final_message_id)
        ).one()
        assert final_delivery.status == "delivered"
        final_message = db.get(Message, run.final_message_id)
        stage_channel_delivery(db, tl_session, final_message)
        db.commit()
        run_delivery_daemon(once=True, db_engine=db.get_bind())
        assert len(posts) == 2


def test_tl_review_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        ("approve", "done", None),
        ("escalate", "escalated", None),
        ("rework", "rework", "task_rework"),
    ]
    for verdict, expected_status, expected_wake in cases:
        with _test_session() as db:
            team = _seed_team(db)
            task = _make_task(db, team, status="review")
            task.report_json = {"summary": "报告", "full_reply": "报告全文"}
            wake = enqueue_wake_event(
                db, team=team, target_agent_id="agent_tl",
                trigger_type="task_report", payload={"task_id": task.id},
            )
            db.commit()
            started = _stub_start_wakeup(monkeypatch)
            reply = f'```json\n{{"team_review": {{"verdict": "{verdict}", "comment": "意见"}}}}\n```'
            monkeypatch.setattr(
                wakeup, "run_agent_turn", lambda *args, _reply=reply, **kw: _reply
            )

            assert claim_wake_event(db, wake.id) is True
            execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

            db.refresh(task)
            assert task.status == expected_status
            assert task.review_json["verdict"] == verdict
            assert task.review_json["comment"] == "意见"
            if expected_wake:
                rework_wakes = db.exec(
                    select(TeamWakeEvent).where(TeamWakeEvent.trigger_type == expected_wake)
                ).all()
                assert len(rework_wakes) == 1
                assert rework_wakes[0].target_agent_id == "agent_worker"
                assert started == [rework_wakes[0].id]
            else:
                assert started == []


def test_tl_review_without_verdict_keeps_review(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="review")
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_tl",
            trigger_type="task_report", payload={"task_id": task.id},
        )
        db.commit()
        _stub_start_wakeup(monkeypatch)
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kw: "我还需要想想")

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))
        db.refresh(task)
        assert task.status == "review"
        assert db.get(TeamWakeEvent, wake.id).status == "done"


def test_failed_turn_escalates_task(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_worker",
            trigger_type="task_assigned", payload={"task_id": task.id},
        )
        db.commit()
        _stub_start_wakeup(monkeypatch)

        def boom(*args, **kwargs):
            raise RuntimeError("LLM 不可用")

        monkeypatch.setattr(wakeup, "run_agent_turn", boom)
        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        db.refresh(task)
        assert task.status == "escalated"
        failed = db.get(TeamWakeEvent, wake.id)
        assert failed.status == "failed"
        assert "LLM 不可用" in (failed.error or "")


# ---------- 人改判(HITL override) ----------


def test_override_verdicts(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="review")
        started = _stub_start_wakeup(monkeypatch)
        admin = _admin_user()

        result = teams_api.override_task_review(
            team.id, task.id,
            ReviewOverrideRequest(tenant_id="tenant_demo", verdict="approve", comment="通过"),
            db, admin,
        )
        assert result.status == "done"
        assert result.review["overridden_by_user_id"] == "user_admin"

        # done 之后不可再改判
        with pytest.raises(HTTPException) as exc_info:
            teams_api.override_task_review(
                team.id, task.id,
                ReviewOverrideRequest(tenant_id="tenant_demo", verdict="rework"),
                db, admin,
            )
        assert exc_info.value.status_code == 409

        # pending 状态不可改判
        task2 = _make_task(db, team)
        with pytest.raises(HTTPException) as exc_info:
            teams_api.override_task_review(
                team.id, task2.id,
                ReviewOverrideRequest(tenant_id="tenant_demo", verdict="approve"),
                db, admin,
            )
        assert exc_info.value.status_code == 409

        # rework:任务退回并唤醒成员
        task3 = _make_task(db, team, status="review")
        result = teams_api.override_task_review(
            team.id, task3.id,
            ReviewOverrideRequest(tenant_id="tenant_demo", verdict="rework", comment="重做"),
            db, admin,
        )
        assert result.status == "rework"
        rework_wakes = db.exec(
            select(TeamWakeEvent).where(TeamWakeEvent.trigger_type == "task_rework")
        ).all()
        assert len(rework_wakes) == 1
        assert rework_wakes[0].payload_json["task_id"] == task3.id
        assert started == [rework_wakes[0].id]

        # escalated 任务也可被人改判回 done
        task4 = _make_task(db, team, status="escalated")
        result = teams_api.override_task_review(
            team.id, task4.id,
            ReviewOverrideRequest(tenant_id="tenant_demo", verdict="approve"),
            db, admin,
        )
        assert result.status == "done"


def test_override_requires_manager() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="review")
        with pytest.raises(HTTPException) as exc_info:
            teams_api.override_task_review(
                team.id, task.id,
                ReviewOverrideRequest(tenant_id="tenant_demo", verdict="approve"),
                db, _admin_user_other(),
            )
        assert exc_info.value.status_code == 403


def test_resume_needs_input_task_with_user_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="escalated")
        task.report_json = {
            "needs_input": True,
            "full_reply": "请提供员工工号和物品清单。",
        }
        db.add(task)
        db.commit()
        started = _stub_start_wakeup(monkeypatch)

        result = teams_api.resume_team_task(
            team.id,
            task.id,
            TeamTaskResumeRequest(
                tenant_id="tenant_demo",
                answer="工号 001，需要 A4 纸 2 包。",
            ),
            db,
            _admin_user(),
        )

        assert result.status == "rework"
        assert result.report["needs_input"] is False
        assert result.review["comment"] == "工号 001，需要 A4 纸 2 包。"
        assert result.events[-1].event_type == "task_input_provided"
        wakes = db.exec(
            select(TeamWakeEvent).where(TeamWakeEvent.trigger_type == "task_rework")
        ).all()
        assert len(wakes) == 1
        assert wakes[0].payload_json["task_id"] == task.id
        assert started == [wakes[0].id]


def test_resume_rejects_task_not_waiting_for_input() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="escalated")

        with pytest.raises(HTTPException) as exc_info:
            teams_api.resume_team_task(
                team.id,
                task.id,
                TeamTaskResumeRequest(tenant_id="tenant_demo", answer="补充信息"),
                db,
                _admin_user(),
            )

        assert exc_info.value.status_code == 409


def test_resume_allows_the_user_who_requested_the_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="escalated")
        task.created_by_user_id = "user_member"
        task.report_json = {"needs_input": True, "full_reply": "请补充信息。"}
        db.add(task)
        db.commit()
        _stub_start_wakeup(monkeypatch)

        result = teams_api.resume_team_task(
            team.id,
            task.id,
            TeamTaskResumeRequest(tenant_id="tenant_demo", answer="补充信息"),
            db,
            _member_user(),
        )

        assert result.status == "rework"


# ---------- 唤醒事件原子认领 ----------


def test_claim_wake_event_only_once() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_worker",
            trigger_type="task_assigned", payload={"task_id": task.id},
        )
        db.commit()
        assert claim_wake_event(db, wake.id) is True
        # 重复认领(并发/重试)只生效一次
        assert claim_wake_event(db, wake.id) is False
        assert db.get(TeamWakeEvent, wake.id).status == "claimed"


def test_recover_orphaned_claimed_wake_records_audit_event() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_worker",
            trigger_type="task_assigned",
            payload={"task_id": task.id},
        )
        stale_at = utc_now() - timedelta(minutes=10)
        wake.status = "claimed"
        wake.updated_at = stale_at
        db.add(wake)
        db.commit()

        recovered = recover_orphaned_wake_events(
            db,
            now=utc_now(),
            lease_timeout_seconds=60,
        )

        db.expire_all()
        stored = db.get(TeamWakeEvent, wake.id)
        assert recovered == [wake.id]
        assert stored is not None
        assert stored.status == "pending"
        audit_rows = db.exec(
            select(TeamTaskEvent).where(
                TeamTaskEvent.task_id == task.id,
                TeamTaskEvent.event_type == "wake_recovered",
            )
        ).all()
        assert len(audit_rows) == 1
        assert audit_rows[0].payload_json["wake_event_id"] == wake.id
        assert audit_rows[0].payload_json["previous_updated_at"].startswith(
            stale_at.replace(tzinfo=None).isoformat(timespec="seconds")
        )


def test_dispatches_abandoned_pending_wake_once(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_worker",
            trigger_type="task_assigned",
            payload={"task_id": task.id},
        )
        wake.updated_at = utc_now() - timedelta(minutes=1)
        db.add(wake)
        db.commit()
        started: list[str] = []
        monkeypatch.setattr(wakeup, "start_wakeup_async", lambda wake_id, *, db: started.append(wake_id) or True)

        dispatched = dispatch_pending_wake_events(db, now=utc_now(), grace_seconds=5)

        assert dispatched == [wake.id]
        assert started == [wake.id]


def test_member_execution_serializes_same_agent_without_blocking_other_agents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同一员工占满额度时仅排队自己，不能误伤其他成员的独立任务。"""
    with _test_session() as db:
        team = _seed_team(db)
        add_member(db, team, agent_id="agent_worker2")
        first = _make_task(db, team, status="in_progress")
        queued = _make_task(db, team)
        queued.title = "同成员排队任务"
        other = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            title="另一成员并行任务",
            status="pending",
            created_by_user_id="user_admin",
            created_by_tl=True,
            assignee_agent_id="agent_worker2",
        )
        db.add(queued)
        db.add(other)
        db.flush()
        queued_wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_worker",
            trigger_type="task_assigned",
            payload={"task_id": queued.id},
        )
        other_wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_worker2",
            trigger_type="task_assigned",
            payload={"task_id": other.id},
        )
        queued_wake.status = "claimed"
        other_wake.status = "claimed"
        db.add(queued_wake)
        db.add(other_wake)
        db.commit()

        executed: list[str] = []

        def fake_execute_member_task(db, event, team, agent):
            executed.append(event.id)

        monkeypatch.setattr(wakeup, "_execute_member_task", fake_execute_member_task)
        monkeypatch.setattr(wakeup, "activate_ready_tasks", lambda *args, **kwargs: [])

        execute_wake_event(db, db.get(TeamWakeEvent, queued_wake.id))
        execute_wake_event(db, db.get(TeamWakeEvent, other_wake.id))

        assert db.get(TeamWakeEvent, queued_wake.id).status == "pending"
        assert db.get(TeamWakeEvent, other_wake.id).status == "done"
        assert executed == [other_wake.id]

        # 首个任务结束后，队列中的同成员任务应被重新派发。
        apply_task_transition(
            db,
            first,
            "review",
            actor_type="agent",
            actor_id="agent_worker",
            event_type="test_review",
        )
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        wakeup._drain_member_queue(db, team, "agent_worker")
        assert started == [queued_wake.id]


def test_export_team_log_contains_raw_model_and_tool_records() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="done")
        session = ChatSession(
            id="session_team_export",
            tenant_id=team.tenant_id,
            user_id="user_admin",
            agent_id="agent_worker",
            team_id=team.id,
            title="团队执行会话",
        )
        task.session_id = session.id
        db.add(session)
        db.add(task)
        db.add(
            Message(
                tenant_id=team.tenant_id,
                session_id=session.id,
                role="assistant",
                content="任务已完成",
            )
        )
        db.add(
            AgentEvent(
                tenant_id=team.tenant_id,
                session_id=session.id,
                event_type="model_exchange_completed",
                payload_json={
                    "model_input": {"messages": [{"role": "user", "content": "完整输入"}]},
                    "model_output": {"content": "完整输出"},
                    "reasoning_content": "内部推理记录",
                },
            )
        )
        db.add(
            HarnessInvocationRecord(
                tenant_id=team.tenant_id,
                session_id=session.id,
                task_id=task.id,
                run_id="run_export",
                call_id="call_export",
                tool_name="knowledge_search",
                request_digest="digest_export",
                status="completed",
                arguments_json={"query": "报销制度"},
                result_json={"items": [{"content": "制度原文"}]},
                finished_at=utc_now(),
            )
        )
        db.commit()

        response = teams_api.export_team_conversation_log(
            team.id,
            team.tenant_id,
            db,
            _admin_user(),
        )
        payload = json.loads(response.body)

        assert payload["schema_version"] == teams_api.TEAM_LOG_EXPORT_SCHEMA
        assert payload["summary"]["session_count"] == 1
        assert payload["sessions"][0]["events"][0]["payload"]["reasoning_content"] == "内部推理记录"
        invocation = payload["sessions"][0]["tool_invocations"][0]
        assert invocation["arguments"] == {"query": "报销制度"}
        assert invocation["result"] == {"items": [{"content": "制度原文"}]}
        assert response.headers["content-disposition"].startswith(
            'attachment; filename="staffdeck-team-log-'
        )


# ---------- 任务列表 ----------


def test_list_tasks_filter_by_status() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _make_task(db, team)
        _make_task(db, team, status="review")
        admin = _admin_user()

        all_tasks = teams_api.list_team_tasks(team.id, "tenant_demo", None, db, admin)
        assert len(all_tasks) == 2
        review_tasks = teams_api.list_team_tasks(team.id, "tenant_demo", "review", db, admin)
        assert len(review_tasks) == 1
        assert review_tasks[0].status == "review"

        with pytest.raises(HTTPException) as exc_info:
            teams_api.list_team_tasks(team.id, "tenant_demo", "nonsense", db, admin)
        assert exc_info.value.status_code == 400


# ---------- 人工关口:计划确认 / 阶段确认 / 取消 ----------


def _enable_gates(db: Session, team: Team, **flags: object) -> None:
    team.config_json = {**(team.config_json or {}), **flags}
    db.add(team)
    db.commit()


def _gate_tl_session(db: Session, team: Team) -> ChatSession:
    session = ChatSession(
        id="session-gate-tl",
        tenant_id=team.tenant_id,
        user_id="user_admin",
        agent_id="agent_tl",
        team_id=team.id,
        title=f"团队 {team.name} · TL 对话",
    )
    db.add(session)
    db.commit()
    return session


def _gate_frames(analyze_intent: str = "分析制度差异") -> list[PlannedTaskFrame]:
    return [
        PlannedTaskFrame(
            task_id="collect",
            kind="conversation",
            user_intent="收集制度资料",
            requirements=["检索并整理制度原文"],
            execution_target="team_member",
            assignee_agent_id="agent_worker",
        ),
        PlannedTaskFrame(
            task_id="analyze",
            kind="conversation",
            user_intent=analyze_intent,
            requirements=["基于资料给出差异分析"],
            depends_on_task_ids=["collect"],
            execution_target="team_member",
            assignee_agent_id="agent_worker2",
        ),
    ]


def _publish_gate_plan(
    db: Session,
    team: Team,
    session: ChatSession,
    source_turn_id: str,
    frames: list[PlannedTaskFrame] | None = None,
) -> wakeup.TeamPlanPublishResult | None:
    return wakeup.publish_team_planner_frames(
        db,
        team=team,
        session=session,
        source_turn_id=source_turn_id,
        created_by_user_id="user_admin",
        frames=frames or _gate_frames(),
    )


def _run_tasks(db: Session, run_id: str) -> list[TeamTask]:
    return list(
        db.exec(
            select(TeamTask).where(TeamTask.team_run_id == run_id).order_by(TeamTask.created_at)
        ).all()
    )


def test_gate_config_flags_default_off() -> None:
    def team_with(config: object) -> Team:
        return Team(tenant_id="tenant_demo", name="t", owner_user_id="u", config_json=config)

    assert plan_approval_enabled(team_with({})) is False
    assert stage_confirmation_enabled(team_with(None)) is False
    assert plan_approval_enabled(team_with({"plan_approval": "on"})) is True
    assert stage_confirmation_enabled(team_with({"stage_confirmation": True})) is True
    assert stage_confirmation_enabled(team_with({"stage_confirmation": "no"})) is False


def test_plan_approval_publishes_draft_and_new_version_supersedes_old(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        add_member(db, team, agent_id="agent_worker2")
        _enable_gates(db, team, plan_approval=True)
        started = _stub_start_wakeup(monkeypatch)
        session = _gate_tl_session(db, team)

        first = _publish_gate_plan(db, team, session, "turn-v1")
        assert first is not None and first.draft is True
        run_v1 = db.get(TeamRun, first.run_id)
        assert run_v1 is not None and run_v1.status == "awaiting_approval"
        tasks_v1 = _run_tasks(db, run_v1.id)
        assert [task.status for task in tasks_v1] == ["draft", "draft"]
        assert tasks_v1[1].depends_on_task_ids_json == [tasks_v1[0].id]
        # 草案既不派发也不汇总
        assert db.exec(select(TeamWakeEvent)).all() == []
        assert started == []
        assert wakeup.maybe_enqueue_team_synthesis(db, team, run_v1.id) is None

        context = wakeup.build_team_planner_context(db, team, tl_session_id=session.id)
        assert context.draft_plan is not None
        assert context.draft_plan.run_id == run_v1.id
        assert context.draft_plan.version == 1
        assert [item.task_id for item in context.draft_plan.tasks] == [t.id for t in tasks_v1]
        assert wakeup.build_team_planner_context(db, team).draft_plan is None

        second = _publish_gate_plan(
            db, team, session, "turn-v2", _gate_frames("按部门对比制度差异")
        )
        assert second is not None and second.draft is True
        assert second.superseded_run_ids == (run_v1.id,)
        db.refresh(run_v1)
        assert run_v1.status == "superseded"
        assert [task.status for task in _run_tasks(db, run_v1.id)] == ["cancelled", "cancelled"]
        assert [task.status for task in _run_tasks(db, second.run_id)] == ["draft", "draft"]
        context = wakeup.build_team_planner_context(db, team, tl_session_id=session.id)
        assert context.draft_plan is not None
        assert context.draft_plan.run_id == second.run_id
        assert context.draft_plan.version == 2
        assert db.exec(select(TeamWakeEvent)).all() == []


def test_confirm_plan_dispatches_draft_once(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        add_member(db, team, agent_id="agent_worker2")
        _enable_gates(db, team, plan_approval=True)
        started = _stub_start_wakeup(monkeypatch)
        session = _gate_tl_session(db, team)
        result = _publish_gate_plan(db, team, session, "turn-confirm")
        assert result is not None
        request = TeamPlanConfirmRequest(tenant_id="tenant_demo")

        with pytest.raises(HTTPException) as exc_info:
            teams_api.confirm_team_plan_endpoint(
                team.id, result.run_id, request, db, _member_user()
            )
        assert exc_info.value.status_code == 403

        response = teams_api.confirm_team_plan_endpoint(
            team.id, result.run_id, request, db, _admin_user()
        )
        assert response.status == "running"
        assert [task.status for task in response.tasks] == ["pending", "blocked"]
        wakes = _wakes(db, "task_assigned")
        assert len(wakes) == 1
        assert wakes[0].target_agent_id == "agent_worker"
        assert wakes[0].payload_json["task_id"] == response.tasks[0].id
        assert started == [wakes[0].id]

        with pytest.raises(HTTPException) as exc_info:
            teams_api.confirm_team_plan_endpoint(
                team.id, result.run_id, request, db, _admin_user()
            )
        assert exc_info.value.status_code == 409
        assert len(_wakes(db, "task_assigned")) == 1


def test_stage_confirmation_holds_member_output_until_user_confirms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_gates(db, team, stage_confirmation=True)
        run, task = _seed_team_run_task(db, team)
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_worker",
            trigger_type="task_assigned",
            payload={"task_id": task.id, "team_run_id": run.id},
        )
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: "登录接口已实现")
        monkeypatch.setattr(wakeup, "_team_harness_outcome", lambda *args, **kwargs: "completed")

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        # 阶段关:成员完成后停在 awaiting_confirmation,不汇总
        db.refresh(task)
        db.refresh(run)
        assert task.status == "awaiting_confirmation"
        assert run.status == "running"
        assert "task_awaiting_confirmation" in _task_event_types(db, task)
        assert _wakes(db, "team_synthesis") == []
        assert started == []

        request = TeamStageConfirmRequest(tenant_id="tenant_demo", comment="接口符合预期")
        with pytest.raises(HTTPException) as exc_info:
            teams_api.confirm_task_stage_endpoint(team.id, task.id, request, db, _member_user())
        assert exc_info.value.status_code == 403

        confirmed = teams_api.confirm_task_stage_endpoint(
            team.id, task.id, request, db, _admin_user()
        )
        assert confirmed.status == "done"
        db.refresh(task)
        db.refresh(run)
        assert task.review_json["stage_comment"] == "接口符合预期"
        assert task.review_json["stage_confirmed_by_user_id"] == "user_admin"
        assert "stage_confirmed" in _task_event_types(db, task)
        assert run.status == "synthesizing"
        synthesis_wakes = _wakes(db, "team_synthesis")
        assert len(synthesis_wakes) == 1
        assert started == [synthesis_wakes[0].id]

        with pytest.raises(HTTPException) as exc_info:
            teams_api.confirm_task_stage_endpoint(team.id, task.id, request, db, _admin_user())
        assert exc_info.value.status_code == 409
        assert len(_wakes(db, "team_synthesis")) == 1


def test_stage_confirmation_applies_after_tl_approval(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_team_run_review(db, team, stage_confirmation=True)
        run, task = _seed_team_run_task(db, team, status="review")
        task.report_json = {"summary": "报告", "full_reply": "报告全文"}
        db.add(task)
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_tl",
            trigger_type="task_report", payload={"task_id": task.id},
        )
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        approve = '```json\n{"team_review": {"verdict": "approve", "comment": "符合要求"}}\n```'
        monkeypatch.setattr(wakeup, "run_agent_turn", lambda *args, **kwargs: approve)

        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        # TL 验收通过也只到 awaiting_confirmation,等人确认
        db.refresh(task)
        db.refresh(run)
        assert task.status == "awaiting_confirmation"
        assert task.review_json["verdict"] == "approve"
        assert run.status == "running"
        assert _wakes(db, "team_synthesis") == []
        assert started == []


def test_stage_rework_returns_task_to_member_with_feedback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_gates(db, team, stage_confirmation=True)
        run, task = _seed_team_run_task(db, team, status="awaiting_confirmation")
        task.review_json = {"verdict": "approve", "input_provided_at": "2026-12-15T00:00:00"}
        db.add(task)
        db.commit()
        started = _stub_start_wakeup(monkeypatch)
        admin = _admin_user()

        with pytest.raises(HTTPException) as exc_info:
            teams_api.request_stage_rework_endpoint(
                team.id, task.id, TeamStageReworkRequest(tenant_id="tenant_demo", comment="  "),
                db, admin,
            )
        assert exc_info.value.status_code == 400

        request = TeamStageReworkRequest(tenant_id="tenant_demo", comment="补充失败场景单测")
        reworked = teams_api.request_stage_rework_endpoint(team.id, task.id, request, db, admin)
        assert reworked.status == "rework"
        db.refresh(task)
        db.refresh(run)
        assert task.review_json["verdict"] == "rework"
        assert task.review_json["comment"] == "补充失败场景单测"
        assert "input_provided_at" not in task.review_json
        assert run.status == "running"
        rework_wakes = _wakes(db, "task_rework")
        assert len(rework_wakes) == 1
        assert rework_wakes[0].target_agent_id == "agent_worker"
        assert started == [rework_wakes[0].id]

        with pytest.raises(HTTPException) as exc_info:
            teams_api.request_stage_rework_endpoint(team.id, task.id, request, db, admin)
        assert exc_info.value.status_code == 409
        assert len(_wakes(db, "task_rework")) == 1


def test_cancel_pending_task_fails_queued_wakes_and_blocks_dependents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_gates(db, team, stage_confirmation=True)
        run, task = _seed_team_run_task(db, team)
        dependent = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            team_run_id=run.id,
            title="后续集成",
            status="blocked",
            created_by_user_id="user_admin",
            created_by_tl=True,
            assignee_agent_id="agent_worker",
            depends_on_task_ids_json=[task.id],
            activation_condition_json={"type": "all_succeeded"},
        )
        db.add(dependent)
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id="agent_worker",
            trigger_type="task_assigned",
            payload={"task_id": task.id, "team_run_id": run.id},
        )
        db.commit()
        _stub_start_wakeup(monkeypatch)
        admin = _admin_user()

        cancelled = teams_api.cancel_team_task_endpoint(
            team.id,
            task.id,
            TeamTaskCancelRequest(tenant_id="tenant_demo", reason="需求撤回"),
            db,
            admin,
        )
        assert cancelled.status == "cancelled"
        assert "task_cancelled" in _task_event_types(db, task)
        db.refresh(wake)
        assert wake.status == "failed"
        assert wake.error == "cancelled"

        # cancelled 对 all_succeeded 依赖不是成功:下游升级为依赖失败
        db.refresh(dependent)
        assert dependent.status == "escalated"
        assert "task_dependency_failed" in _task_event_types(db, dependent)
        db.refresh(run)
        assert run.status == "synthesizing"

        with pytest.raises(HTTPException) as exc_info:
            teams_api.cancel_team_task_endpoint(
                team.id, task.id, TeamTaskCancelRequest(tenant_id="tenant_demo"), db, admin
            )
        assert exc_info.value.status_code == 409


def test_cancel_rejects_in_progress_task() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="in_progress")
        with pytest.raises(HTTPException) as exc_info:
            teams_api.cancel_team_task_endpoint(
                team.id,
                task.id,
                TeamTaskCancelRequest(tenant_id="tenant_demo"),
                db,
                _admin_user(),
            )
        assert exc_info.value.status_code == 409
        db.refresh(task)
        assert task.status == "in_progress"


def test_create_task_with_dependencies_waits_for_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        started = _stub_start_wakeup(monkeypatch)
        source = _make_task(db, team, status="done")
        admin = _admin_user()

        response = teams_api.create_team_task_endpoint(
            team.id,
            TeamTaskCreateRequest(
                tenant_id="tenant_demo",
                title="集成验证",
                assignee_agent_id="agent_worker",
                depends_on_task_ids=[source.id],
            ),
            db,
            admin,
        )
        # 前置已 done:创建后立即激活为 pending 并派发
        assert response.status == "pending"
        assert response.depends_on_task_ids == [source.id]
        wakes = _wakes(db, "task_assigned")
        assert len(wakes) == 1
        assert wakes[0].payload_json["task_id"] == response.id
        assert started == [wakes[0].id]

        pending_source = _make_task(db, team, status="pending")
        waiting = teams_api.create_team_task_endpoint(
            team.id,
            TeamTaskCreateRequest(
                tenant_id="tenant_demo",
                title="再做一轮",
                assignee_agent_id="agent_worker",
                depends_on_task_ids=[pending_source.id],
            ),
            db,
            admin,
        )
        assert waiting.status == "blocked"
        assert len(_wakes(db, "task_assigned")) == 1

        with pytest.raises(HTTPException) as exc_info:
            teams_api.create_team_task_endpoint(
                team.id,
                TeamTaskCreateRequest(
                    tenant_id="tenant_demo",
                    title="坏依赖",
                    depends_on_task_ids=["team_task_missing"],
                ),
                db,
                admin,
            )
        assert exc_info.value.status_code == 404


def test_planner_context_includes_draft_only_for_matching_tl_session() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        add_member(db, team, agent_id="agent_worker2")
        _enable_gates(db, team, plan_approval=True)
        session = _gate_tl_session(db, team)
        other = ChatSession(
            id="session-gate-other",
            tenant_id=team.tenant_id,
            user_id="user_admin",
            agent_id="agent_tl",
            team_id=team.id,
        )
        db.add(other)
        db.commit()
        _publish_gate_plan(db, team, session, "turn-context")

        assert wakeup.build_team_planner_context(
            db, team, tl_session_id=session.id
        ).draft_plan is not None
        assert wakeup.build_team_planner_context(
            db, team, tl_session_id=other.id
        ).draft_plan is None
        _enable_gates(db, team, plan_approval=False)
        assert wakeup.build_team_planner_context(
            db, team, tl_session_id=session.id
        ).draft_plan is None


def test_tl_chat_stage_rework_block_is_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _run, task = _seed_team_run_task(db, team, status="awaiting_confirmation")
        task.report_json = {"full_reply": "登录接口已实现，但缺少失败场景说明"}
        db.add(task)
        db.commit()
        session = db.get(ChatSession, "session-review-tl")
        assert session is not None
        started = _stub_start_wakeup(monkeypatch)
        reply = (
            "我看了产出，确实需要补充失败场景。\n"
            "```json\n"
            '{"team_stage_rework": {"task_id": "' + task.id + '", '
            '"comment": "补充登录失败与锁定场景"}}\n'
            "```"
        )

        affected = wakeup.process_tl_reply(
            db,
            team=team,
            session=session,
            user=_admin_user(),
            user_message="这个结果还不行，让他补一下失败场景",
            reply=reply,
            client_turn_id="teamturn-stage-1",
        )
        assert [item.id for item in affected] == [task.id]
        db.refresh(task)
        assert task.status == "rework"
        assert task.review_json["comment"] == "补充登录失败与锁定场景"
        assert task.review_json["rework_requested_turn_id"] == "teamturn-stage-1"
        assert len(_wakes(db, "task_rework")) == 1
        assert len(started) == 1

        # 同一 TL turn 重复后处理(流式/重试)不得二次退回
        again = wakeup.process_tl_reply(
            db,
            team=team,
            session=session,
            user=_admin_user(),
            user_message="这个结果还不行，让他补一下失败场景",
            reply=reply,
            client_turn_id="teamturn-stage-1",
        )
        assert again == []
        assert len(_wakes(db, "task_rework")) == 1
        assert len(started) == 1

        context = wakeup.build_tl_chat_context(db, team, "继续讨论")
        assert f"task_id={task.id} 标题=实现登录接口 状态=rework" in context


def test_tl_chat_context_includes_stage_output_and_draft_details() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_gates(db, team, plan_approval=True)
        _run, task = _seed_team_run_task(db, team, status="awaiting_confirmation")
        task.report_json = {"full_reply": "登录接口已实现，包含限流处理。"}
        db.add(task)
        db.commit()
        session = db.get(ChatSession, "session-review-tl")
        assert session is not None

        context = wakeup.build_tl_chat_context(
            db, team, "这一版怎么样", tl_session_id=session.id
        )
        assert task.id in context
        assert "登录接口已实现，包含限流处理。" in context
        assert "team_stage_rework" in context
        assert "不得替用户确认" in context

        draft_session = _gate_tl_session(db, team)
        result = _publish_gate_plan(db, team, draft_session, "turn-context-details")
        assert result is not None
        draft_context = wakeup.build_tl_chat_context(
            db, team, "拆分需要调整", tl_session_id=draft_session.id
        )
        assert f"run_id={result.run_id}" in draft_context
        assert "尚未确认、未派发" in draft_context
        assert "收集制度资料" in draft_context


def test_plan_approval_blocks_legacy_team_tasks_json_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        _enable_gates(db, team, plan_approval=True)
        session = _gate_tl_session(db, team)
        started = _stub_start_wakeup(monkeypatch)
        reply = (
            "```json\n"
            '{"team_tasks": [{"title": "绕过关口的任务", "assignee_agent_id": "agent_worker"}]}\n'
            "```"
        )

        created = wakeup.process_tl_reply(
            db,
            team=team,
            session=session,
            user=_admin_user(),
            user_message="开始做",
            reply=reply,
            client_turn_id=None,
        )

        assert created == []
        assert db.exec(select(TeamTask)).all() == []
        assert db.exec(select(TeamWakeEvent)).all() == []
        assert started == []


def test_cancelling_every_draft_task_closes_the_plan_run() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        add_member(db, team, agent_id="agent_worker2")
        _enable_gates(db, team, plan_approval=True)
        session = _gate_tl_session(db, team)
        result = _publish_gate_plan(db, team, session, "turn-cancel-draft")
        assert result is not None
        run = db.get(TeamRun, result.run_id)
        assert run is not None
        admin = _admin_user()
        first, second = _run_tasks(db, run.id)

        teams_api.cancel_team_task_endpoint(
            team.id,
            first.id,
            TeamTaskCancelRequest(tenant_id="tenant_demo", reason="这一项不需要"),
            db,
            admin,
        )
        db.refresh(run)
        assert run.status == "awaiting_approval"

        teams_api.cancel_team_task_endpoint(
            team.id,
            second.id,
            TeamTaskCancelRequest(tenant_id="tenant_demo"),
            db,
            admin,
        )
        db.refresh(run)
        assert run.status == "cancelled"
        assert wakeup.build_team_planner_context(
            db, team, tl_session_id=session.id
        ).draft_plan is None

        with pytest.raises(HTTPException) as exc_info:
            teams_api.confirm_team_plan_endpoint(
                team.id, run.id, TeamPlanConfirmRequest(tenant_id="tenant_demo"), db, admin
            )
        assert exc_info.value.status_code == 409


def test_synthesis_message_states_cancelled_tasks_have_no_output() -> None:
    with _test_session() as db:
        team = _seed_team(db)
        run, done_task = _seed_team_run_task(db, team, status="done")
        done_task.report_json = {"full_reply": "登录接口已实现"}
        cancelled = TeamTask(
            team_id=team.id,
            tenant_id=team.tenant_id,
            team_run_id=run.id,
            title="导出报表",
            status="cancelled",
            created_by_user_id="user_admin",
            created_by_tl=True,
            assignee_agent_id="agent_worker",
            review_json={"cancel_reason": "需求已撤回"},
        )
        db.add(done_task)
        db.add(cancelled)
        db.commit()

        message = wakeup.build_team_synthesis_message(db, team, run, [done_task, cancelled])

        assert "导出报表" in message
        assert "该任务已被用户取消,没有产出" in message
        assert "取消原因:需求已撤回" in message


# ---------- 代码改动(Codex worktree 的 git 结果)进入验收上下文 ----------


def _git_result(**extra: object) -> dict:
    return {
        "branch": "staffdeck/sess-1",
        "base": "HEAD",
        "commit": "abcdef1234567890",
        "committed": True,
        "files": ["app.py"],
        "diff_stat": " app.py | 1 +",
        "diff": "+print('v2')\n",
        **extra,
    }


def _a2a_run(session_id: str, git: dict | None, *, direction: str = "client", age: int = 0):
    from app.db.models import A2ATaskRun

    stamp = utc_now() - timedelta(minutes=age)
    return A2ATaskRun(
        direction=direction,
        tenant_id="tenant_demo",
        session_id=session_id,
        endpoint_url="http://codex.local/api/a2a/codex",
        status="completed",
        result_json={"metadata": {"staffdeck_git": git}} if git else {"text": "ok"},
        created_at=stamp,
        updated_at=stamp,
    )


def test_latest_session_git_changes_uses_newest_client_run() -> None:
    from app.teams.service import latest_session_git_changes

    with _test_session() as db:
        db.add(_a2a_run("sess-1", _git_result(commit="old"), age=10))
        db.add(_a2a_run("sess-1", _git_result(commit="new"), age=1))
        db.add(_a2a_run("sess-1", None, age=0))  # 最近一次没带 git 的调用不覆盖
        db.add(_a2a_run("sess-1", _git_result(commit="server"), direction="server", age=0))
        db.add(_a2a_run("sess-2", _git_result(commit="other"), age=0))
        db.commit()

        assert latest_session_git_changes(db, "sess-1")["commit"] == "new"
        assert latest_session_git_changes(db, "missing") == {}
        assert latest_session_git_changes(db, None) == {}


def test_tl_review_and_open_tasks_include_git_changes() -> None:
    from app.teams.service import git_changes_lines, open_tasks_summary

    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="review")
        task.report_json = {"summary": "做完了", "full_reply": "做完了", "git": _git_result()}
        db.add(task)
        db.commit()

        message = wakeup.build_tl_review_message(db, team, task)
        assert "代码改动(相对基线 HEAD):分支 staffdeck/sess-1 提交 abcdef123456 1 个文件" in message
        assert "改动文件:app.py" in message
        assert "+print('v2')" in message

        summary = "\n".join(open_tasks_summary(db, team))
        assert "代码改动=分支 staffdeck/sess-1 提交 abcdef123456 1 个文件" in summary

    assert git_changes_lines({}) == []
    clipped = git_changes_lines(_git_result(diff="x" * 50), diff_limit=10)
    assert "x" * 10 in clipped and "x" * 11 not in "\n".join(clipped)
    assert clipped[-1] == "(diff 已截断,完整改动以分支为准。)"
    failed = git_changes_lines({"branch": "staffdeck/b", "error": "boom"})
    assert "提交失败:boom" in failed[0]


def _workspace_artifact(path: str) -> dict:
    return {"type": "workspace_file", "path": path, "operation": "workspace_discovery"}


def test_tl_review_states_non_git_member_mode() -> None:
    from app.db.models import AgentResourceBinding, Tool

    no_git_note = "不在 git 模式下工作"
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team, status="review")
        task.report_json = {
            "summary": "设计文档写好了",
            "full_reply": "设计文档写好了",
            "metadata": {
                "harness_artifacts": [
                    _workspace_artifact("docs/design.md"),
                    _workspace_artifact("docs/design.md"),  # 多次返工产生的同路径只列一次
                    {"type": "citation", "path": "ignored.md"},
                    _workspace_artifact("docs/notes.md"),
                ]
            },
        }
        db.add(task)
        db.commit()

        # 成员没接 A2A 工具:写明非 git 模式,列出工作区文件,不要求分支和提交
        message = wakeup.build_tl_review_message(db, team, task)
        assert no_git_note in message
        assert "不要以缺少分支或提交为由要求返工" in message
        assert "成员工作区产出文件:docs/design.md、docs/notes.md" in message
        assert "ignored.md" not in message

        # 绑定的 A2A 工具已停用,仍按非 git 模式处理
        tool = Tool(
            tenant_id="tenant_demo",
            name="codex_cli",
            tool_type="a2a",
            method="POST",
            url="http://codex.local/api/a2a/codex",
            enabled=False,
        )
        db.add(tool)
        db.commit()
        db.refresh(tool)
        binding = AgentResourceBinding(
            tenant_id="tenant_demo",
            agent_id="agent_worker",
            resource_type="tool",
            resource_id=tool.id,
        )
        db.add(binding)
        db.commit()
        assert no_git_note in wakeup.build_tl_review_message(db, team, task)

        # 启用后成员处于 git 模式:即使这次没有 git 结果也不加非 git 说明
        tool.enabled = True
        db.add(tool)
        db.commit()
        message = wakeup.build_tl_review_message(db, team, task)
        assert no_git_note not in message
        assert "成员工作区产出文件" not in message

        # 绑定已删除则回到非 git 模式
        binding.status = "deleted"
        db.add(binding)
        db.commit()
        assert no_git_note in wakeup.build_tl_review_message(db, team, task)

        # 报告带 git 结果时以 git 结果为准,不加非 git 说明
        task.report_json = {**task.report_json, "git": _git_result()}
        db.add(task)
        db.commit()
        message = wakeup.build_tl_review_message(db, team, task)
        assert no_git_note not in message
        assert "分支 staffdeck/sess-1" in message

    assert wakeup.review_workspace_files({}) == []
    assert wakeup.review_workspace_files({"metadata": {"harness_artifacts": "bad"}}) == []
    many = {"metadata": {"harness_artifacts": [_workspace_artifact(f"f{i}.md") for i in range(30)]}}
    assert len(wakeup.review_workspace_files(many)) == wakeup.REVIEW_WORKSPACE_FILES_LIMIT


def test_member_report_carries_session_git_changes(monkeypatch: pytest.MonkeyPatch) -> None:
    with _test_session() as db:
        team = _seed_team(db)
        task = _make_task(db, team)
        wake = enqueue_wake_event(
            db, team=team, target_agent_id="agent_worker",
            trigger_type="task_assigned", payload={"task_id": task.id},
        )
        db.commit()
        _stub_start_wakeup(monkeypatch)

        def fake_turn(turn_db, *args, **kwargs):
            # 成员回复不转述代码改动;git 结果只在本会话的 A2A 调用记录里
            turn_db.add(_a2a_run(kwargs["session_id"], _git_result()))
            turn_db.commit()
            return "已完成"

        monkeypatch.setattr(wakeup, "run_agent_turn", fake_turn)
        monkeypatch.setattr(wakeup, "_team_harness_outcome", lambda *args, **kwargs: "completed")
        assert claim_wake_event(db, wake.id) is True
        execute_wake_event(db, db.get(TeamWakeEvent, wake.id))

        db.refresh(task)
        assert task.report_json["full_reply"] == "已完成"
        assert task.report_json["git"]["branch"] == "staffdeck/sess-1"
        assert task.report_json["git"]["commit"] == "abcdef1234567890"
