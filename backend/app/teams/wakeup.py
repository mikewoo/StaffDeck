from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

from sqlalchemy import update
from sqlmodel import Session, select

from app.core import AgentLoop
from app.teams.module_scope import team_module_enabled
from staffdeck_harness.runtime.staff_directory import optional_staff_profile
from staffdeck_harness.contracts.staff import StaffProfile
from app.db.models import (
    ChatSession,
    HarnessTaskFrameRecord,
    HarnessTurnRecord,
    Message,
    Team,
    TeamRun,
    TeamTask,
    TeamTaskBid,
    TeamTaskEvent,
    TeamWakeEvent,
    User,
    new_id,
    utc_now,
)
from app.session.session_schema import (
    ChatTurnRequest,
    ChatTurnResponse,
    PlannedTaskFrame,
    TeamPlannerContext,
    TeamPlannerDraftPlan,
    TeamPlannerDraftTask,
    TeamPlannerMember,
)
from app.teams.service import (
    BID_HP_INITIAL,
    BID_SCORE_FALLBACK,
    CANCELLABLE_TASK_STATUSES,
    TASK_TERMINAL_STATUSES,
    TEAM_RUN_DRAFT_STATUSES,
    TEAM_RUN_NON_SYNTHESIZABLE_STATUSES,
    TEAM_RUN_SYNTHESIZABLE_STATUSES,
    VERDICT_TARGET_STATUS,
    agent_has_a2a_tool,
    apply_task_transition,
    apply_task_transition_if_current,
    bid_rebuttal_rounds,
    blackboard_context_lines,
    candidate_hp,
    get_team_leader,
    git_changes_lines,
    latest_session_git_changes,
    list_team_members,
    max_rework_rounds,
    member_concurrency,
    open_tasks_summary,
    parse_bid,
    parse_bid_award,
    parse_bid_scores,
    parse_blackboard_suggestions,
    parse_tl_review,
    parse_tl_stage_rework,
    parse_tl_task_assignments,
    plan_approval_enabled,
    record_task_event,
    select_bid_candidates,
    stage_confirmation_enabled,
    team_roster_lines,
    team_run_review_enabled,
    task_activation_state,
    write_blackboard_entries,
)

logger = logging.getLogger(__name__)

# claimed 是一个带租约的执行态，而不是永久锁。后台线程/服务异常退出后，
# sweeper 会依据 updated_at 心跳把事件恢复为 pending 并重新派发。
WAKE_LEASE_TIMEOUT_SECONDS = 180.0
WAKE_HEARTBEAT_SECONDS = 30.0
PENDING_DISPATCH_GRACE_SECONDS = 5.0

TL_ASSIGNMENT_INSTRUCTION = (
    "团队任务由 TurnPlanner 的结构化 TaskFrame 直接创建和分发，不要在回复中输出 "
    "team_tasks JSON 代码块。需要成员执行时，让规划阶段为每个独立方向生成一个 "
    "execution_target=team_member 的 conversation TaskFrame，并选择花名册中的精确 agent_id。"
    "互不依赖的方向保持无依赖以便并行；确有因果关系时使用 TaskFrame 依赖表达。"
    "员工会在自己的 Harness 中继续拆分任务并选择 SOP、技能、知识库和工具。"
    "如果只是讨论或信息不足，应直接说明或向人提问，不要虚构已经分发的任务。"
    "若存在 draft 状态的计划草案:用户要求调整拆分时，由规划阶段重新输出完整的成员 TaskFrame "
    "集合以形成新版本;用户只是讨论时不要重新派发，也不要声称计划已确认。"
    "若存在 awaiting_confirmation 状态的任务，且用户明确要求修改或返工，不要新建任务，"
    "输出一个围栏代码块 ```json,内容形如 "
    '{\"team_stage_rework\": {\"task_id\": \"任务ID\", \"comment\": \"具体修改意见\"}},'
    "系统会把该任务连同意见退回原成员;用户只是讨论时不要输出该代码块。"
    "不得替用户确认计划或确认阶段产出，确认只能由用户明确操作。"
)

TL_REVIEW_INSTRUCTION = (
    "验收结论的唯一生效方式是输出一个围栏代码块 ```json,内容形如:"
    '{"team_review": {"verdict": "approve", "comment": "验收意见"}}。'
    "verdict 只能是 approve(通过)/ rework(退回重做)/ escalate(升级给人处理)。"
    "注意:只有输出该 JSON 代码块,验收结论才会生效;口头宣布结论是无效的。"
)

TL_REVIEW_REPAIR_MESSAGE = (
    "系统提示:你的上一条回复没有包含规定的 ```json 验收代码块,验收结论未生效。"
    "请立即输出规定的 team_review JSON 代码块(可只输出代码块)。"
)

BID_INSTRUCTION = (
    "请为该任务提交竞标陈述,唯一生效方式是输出一个围栏代码块 ```json,内容形如:"
    '{"bid": {"plan": "执行思路", "estimated_cost": "粗估成本", '
    '"confidence": "high|medium|low"}}。'
    "注意:只有输出该 JSON 代码块,你的竞标才会被正式记录并进入 TL 裁决。"
)

BID_REBUTTAL_NOTE = (
    "以上是各候选的当前血条与上一轮其他存活候选的发言。本轮是反驳轮:你可以针对其他候选的"
    "发言进行反驳、指出其方案的风险,或补强自己的方案;输出格式与上一轮相同(bid 代码块语义不变)。"
)

TL_BID_SCORE_INSTRUCTION = (
    "请按任务理解/可行性/能力匹配/预估成本四个维度,为本轮每位候选发言打分(0-10)。"
    "打分的唯一生效方式是输出一个围栏代码块 ```json,内容形如:"
    '{"bid_scores": {"agent_id": {"score": 8.5, "rationale": "打分理由"}}}。'
    "bid_scores 必须覆盖本轮每位候选;分数会扣减候选血条(HP),HP 归零即淘汰。"
    "本轮只打分、不裁决中标者。"
)

TL_BID_SCORE_REPAIR_MESSAGE = (
    "系统提示:你的上一条回复没有包含规定的 ```json 打分代码块,本轮打分未生效。"
    "请立即输出规定的 bid_scores JSON 代码块(可只输出代码块)。"
)

TL_BID_JUDGE_INSTRUCTION = (
    "请按任务理解/可行性/能力匹配/预估成本四个维度为每位候选打分(0-10),并选出中标者。"
    "裁决的唯一生效方式是输出一个围栏代码块 ```json,内容形如:"
    '{"bid_award": {"winner_agent_id": "候选的 agent_id", '
    '"scores": {"agent_id": {"score": 8.5, "rationale": "打分理由"}}, "comment": "裁决说明"}}。'
    "winner_agent_id 必须来自血条列出的存活候选;只有输出该 JSON 代码块,裁决才会生效。"
)

TL_BID_JUDGE_REPAIR_MESSAGE = (
    "系统提示:你的上一条回复没有包含规定的 ```json 裁决代码块,"
    "或 winner_agent_id 不在候选列表中,裁决未生效。"
    "请立即输出规定的 bid_award JSON 代码块(可只输出代码块)。"
)


def build_team_planner_context(
    db: Session, team: Team, *, tl_session_id: str | None = None
) -> TeamPlannerContext:
    """Project the trusted roster boundary used by the TL TurnPlanner.

    plan_approval 开启且给了 TL 会话时,附带该会话里待确认的最新草案,供 TL 按用户意见修订。
    """

    leader = get_team_leader(db, team.id)
    members: list[TeamPlannerMember] = []
    for membership in list_team_members(db, team.id):
        agent = optional_staff_profile(db, team.tenant_id, membership.agent_id)
        if agent is None or agent.tenant_id != team.tenant_id or agent.status != "active":
            continue
        metadata = agent.metadata_json if isinstance(agent.metadata_json, dict) else {}
        raw_capabilities = (
            metadata.get("capabilities")
            or metadata.get("specialties")
            or metadata.get("skills")
            or metadata.get("expertise_tags")
            or []
        )
        capabilities = (
            [str(item).strip() for item in raw_capabilities if str(item).strip()]
            if isinstance(raw_capabilities, list)
            else []
        )
        if agent.description and agent.description.strip():
            capabilities.insert(0, agent.description.strip())
        members.append(
            TeamPlannerMember(
                agent_id=agent.id,
                name=agent.name,
                role=membership.role,
                capabilities=list(dict.fromkeys(capabilities))[:12],
            )
        )
    return TeamPlannerContext(
        team_id=team.id,
        leader_agent_id=leader.agent_id if leader is not None else "",
        members=members,
        draft_plan=(
            _current_draft_plan(db, team, tl_session_id)
            if tl_session_id and plan_approval_enabled(team)
            else None
        ),
    )


def _current_draft_plan(
    db: Session, team: Team, tl_session_id: str
) -> TeamPlannerDraftPlan | None:
    """当前 TL 会话里最新一版待确认草案;version 为本轮讨论里第几版(含已被取代的)。"""

    runs = db.exec(
        select(TeamRun)
        .where(TeamRun.team_id == team.id, TeamRun.tl_session_id == tl_session_id)
        .order_by(TeamRun.created_at)
    ).all()
    version = 0
    current: TeamRun | None = None
    for run in runs:
        if run.status in TEAM_RUN_DRAFT_STATUSES or run.status == "superseded":
            version += 1
            current = run if run.status in TEAM_RUN_DRAFT_STATUSES else current
        else:
            # 已确认派发过的计划之后重新计数
            version = 0
            current = None
    if current is None:
        return None
    tasks = db.exec(
        select(TeamTask)
        .where(TeamTask.team_run_id == current.id, TeamTask.status == "draft")
        .order_by(TeamTask.created_at)
    ).all()
    return TeamPlannerDraftPlan(
        run_id=current.id,
        version=max(version, 1),
        tasks=[
            TeamPlannerDraftTask(
                task_id=task.id,
                title=task.title,
                description=task.description,
                assignee_agent_id=task.assignee_agent_id,
                depends_on_task_ids=list(task.depends_on_task_ids_json or []),
            )
            for task in tasks
        ],
    )


def build_tl_chat_context(
    db: Session, team: Team, user_message: str, *, tl_session_id: str | None = None
) -> str:
    """Build server-only TL context without embedding the visible user message."""

    roster = team_roster_lines(db, team)
    open_tasks = open_tasks_summary(db, team)
    lines = [f"你是团队「{team.name}」的 TL(团队负责人),负责拆解需求并指派给团队成员。"]
    if team.description:
        lines.append(f"团队简介:{team.description}")
    lines.append("团队花名册:")
    lines.extend(roster or ["- (暂无成员)"])
    draft = (
        _current_draft_plan(db, team, tl_session_id)
        if tl_session_id and plan_approval_enabled(team)
        else None
    )
    if draft is not None:
        lines.append(
            f"当前计划草案(run_id={draft.run_id}, 第 {draft.version} 版,尚未确认、未派发):"
        )
        for item in draft.tasks:
            dependency_text = ",".join(item.depends_on_task_ids) or "无"
            lines.append(
                f"- task_id={item.task_id} 标题={item.title} "
                f"负责人={item.assignee_agent_id or '未指派'} 前置任务={dependency_text}"
            )
            if item.description:
                lines.append(f"  说明:{' '.join(item.description.split())[:500]}")
        lines.append(
            "用户正在和你讨论这份草案;需要调整时由规划阶段输出完整的修订后 TaskFrame 集合,"
            "用户明确确认前不得视为已派发。"
        )
    lines.append("当前未闭环任务:")
    lines.extend(open_tasks or ["- (暂无)"])
    blackboard = blackboard_context_lines(db, team, user_message)
    if blackboard:
        lines.append("团队黑板(相关工作记忆):")
        lines.extend(blackboard)
    lines.append(TL_ASSIGNMENT_INSTRUCTION)
    lines.append("人的需求:")
    return "\n".join(lines)


def build_tl_chat_message(db: Session, team: Team, user_message: str) -> str:
    """Compatibility helper returning the complete model input for a TL turn."""

    return f"{build_tl_chat_context(db, team, user_message)}\n{user_message}"


def build_member_task_message(db: Session, team: Team, task: TeamTask, *, rework: bool) -> str:
    """Build the member's user turn from task context without changing its normal prompt."""
    lines = ["请完成以下任务。"]
    lines.append(f"任务标题:{task.title}")
    if task.description:
        lines.append(f"任务描述:{task.description}")
    dependencies = list(task.depends_on_task_ids_json or [])
    if dependencies:
        lines.append("已完成的前置任务结果:")
        for dependency_id in dependencies:
            dependency = db.get(TeamTask, dependency_id)
            if dependency is None:
                continue
            report = dependency.report_json if isinstance(dependency.report_json, dict) else {}
            summary = str(report.get("full_reply") or report.get("summary") or "").strip()
            lines.append(f"- {dependency.title}({dependency.id}):{summary or '(无可用报告)'}")
            citations = report.get("citations")
            if isinstance(citations, list) and citations:
                lines.append(f"  引用:{citations}")
            artifacts = report.get("artifacts")
            if isinstance(artifacts, list) and artifacts:
                lines.append(f"  交付物:{artifacts}")
            # 人在阶段关上确认前置产出时写的意见,往往是给下游的要求,必须带给下游成员
            dependency_review = (
                dependency.review_json if isinstance(dependency.review_json, dict) else {}
            )
            stage_comment = str(dependency_review.get("stage_comment") or "").strip()
            if stage_comment:
                lines.append(f"  人工确认意见(请在本任务中落实):{stage_comment}")
    if rework:
        review = dict(task.review_json or {})
        comment = str(review.get("comment") or "").strip()
        if review.get("input_provided_at"):
            lines.append(
                "用户已回答你上一次提出的补充问题,请沿用原任务继续执行。"
                + (f"用户补充:{comment}" if comment else "")
            )
        else:
            lines.append("该任务已被退回重做。" + (f"退回意见:{comment}" if comment else ""))
    query_text = f"{task.title}\n{task.description or ''}"
    blackboard = blackboard_context_lines(db, team, query_text)
    if blackboard:
        lines.append("团队黑板(相关工作记忆):")
        lines.extend(blackboard)
    return "\n".join(lines)


REVIEW_WORKSPACE_FILES_LIMIT = 20


def review_workspace_files(report: dict) -> list[str]:
    """成员报告里 Harness 工作区产出文件的路径(去重保序),供非 git 模式成员的验收核对。"""
    metadata = report.get("metadata")
    artifacts = metadata.get("harness_artifacts") if isinstance(metadata, dict) else None
    if not isinstance(artifacts, list):
        return []
    paths: list[str] = []
    for item in artifacts:
        if not isinstance(item, dict) or item.get("type") != "workspace_file":
            continue
        path = str(item.get("path") or "").strip()
        if path and path not in paths:
            paths.append(path)
        if len(paths) >= REVIEW_WORKSPACE_FILES_LIMIT:
            break
    return paths


def build_tl_review_message(db: Session, team: Team, task: TeamTask) -> str:
    """TL 验收上下文注入:任务描述 + 成员报告 + 黑板 + 验收输出格式(+ 黑板裁决)。"""
    report = task.report_json if isinstance(task.report_json, dict) else {}
    report_text = str(report.get("full_reply") or report.get("summary") or "(成员未提交报告内容)")
    lines = [f"你是团队「{team.name}」的 TL,请验收成员提交的任务报告。"]
    lines.append(f"任务标题:{task.title}")
    if task.description:
        lines.append(f"任务描述:{task.description}")
    query_text = f"{task.title}\n{task.description or ''}"
    blackboard = blackboard_context_lines(db, team, query_text)
    if blackboard:
        lines.append("团队黑板(相关工作记忆):")
        lines.extend(blackboard)
    lines.append(f"成员报告:{report_text}")
    # 以结构化 git 结果为准核对代码交付,不依赖成员回复是否转述了改动
    git = report.get("git")
    lines.extend(git_changes_lines(git))
    if not git and not agent_has_a2a_tool(db, team.tenant_id, task.assignee_agent_id):
        # 没接 Codex 等 A2A 工具的成员无法建分支和提交,写明以免 TL 按 git 交付标准误判返工
        lines.append(
            "(该成员未接入 Codex 等 A2A 工具,不在 git 模式下工作,无法创建分支或提交。"
            "请以报告内容和工作区文件为准验收,不要以缺少分支或提交为由要求返工。)"
        )
        workspace_files = review_workspace_files(report)
        if workspace_files:
            lines.append("成员工作区产出文件:" + "、".join(workspace_files))
    lines.append(TL_REVIEW_INSTRUCTION)
    suggestions = report.get("blackboard_suggestions")
    if isinstance(suggestions, list) and suggestions:
        lines.append("成员随报告提交了以下黑板建议(认为值得全团队记住的信息):")
        for index, item in enumerate(suggestions, 1):
            if not isinstance(item, dict):
                continue
            tags = item.get("tags")
            tags_text = ",".join(str(tag) for tag in tags) if isinstance(tags, list) else ""
            line = f"{index}. {item.get('content') or ''}"
            if tags_text:
                line += f"(标签: {tags_text})"
            lines.append(line)
        lines.append(
            "请逐条裁决:认可的条目(可修改措辞后)放进同一个 ```json 块的 team_review 里,"
            '增加可选字段 "blackboard_writes": [{"content": "...", "tags": ["..."]}];'
            "未写入 blackboard_writes 的建议即视为拒绝。"
        )
    return "\n".join(lines)


def build_bid_request_message(
    db: Session, team: Team, task: TeamTask, agent: StaffProfile, *, round_: int
) -> str:
    """竞标上下文注入:任务描述 + 黑板 + 竞标指令;反驳轮附各候选血条与上一轮其他存活候选的发言。"""
    lines = [f"你是团队「{team.name}」的成员,以下团队任务正在任务池中开放竞标。"]
    lines.append(f"任务标题:{task.title}")
    if task.description:
        lines.append(f"任务描述:{task.description}")
    query_text = f"{task.title}\n{task.description or ''}"
    blackboard = blackboard_context_lines(db, team, query_text)
    if blackboard:
        lines.append("团队黑板(相关工作记忆):")
        lines.extend(blackboard)
    if round_ >= 2:
        bids = list(db.exec(select(TeamTaskBid).where(TeamTaskBid.task_id == task.id)).all())
        hp = candidate_hp(bids)
        candidate_ids = [bid.agent_id for bid in bids if bid.round == 1]
        if candidate_ids:
            lines.append("各候选当前血条(HP,初始 100,归零淘汰):")
            for candidate_id in dict.fromkeys(candidate_ids):
                other = optional_staff_profile(db, team.tenant_id, candidate_id)
                name = other.name if other else candidate_id
                lines.append(f"- {name}(agent_id={candidate_id}):HP={hp.get(candidate_id, BID_HP_INITIAL)}")
        others = [
            bid
            for bid in bids
            if bid.round == round_ - 1 and bid.agent_id != agent.id
        ]
        if others:
            lines.append(f"第 {round_ - 1} 轮其他候选的发言:")
            for bid in others:
                other = optional_staff_profile(db, team.tenant_id, bid.agent_id)
                name = other.name if other else bid.agent_id
                lines.append(f"- {name}:{bid.content}")
            lines.append(BID_REBUTTAL_NOTE)
    lines.append(BID_INSTRUCTION)
    return "\n".join(lines)


def build_bid_score_message(
    db: Session, team: Team, task: TeamTask, bids: list[TeamTaskBid], *, round_: int
) -> str:
    """TL 每轮打分上下文注入:任务描述 + 本轮各候选发言(标注名称与 agent_id)+ 打分指令。"""
    lines = [f"你是团队「{team.name}」的 TL,以下任务竞标的第 {round_} 轮已结束,请为本轮候选打分。"]
    lines.append(f"任务标题:{task.title}")
    if task.description:
        lines.append(f"任务描述:{task.description}")
    lines.append(f"第 {round_} 轮候选发言:")
    for bid in bids:
        agent = optional_staff_profile(db, team.tenant_id, bid.agent_id)
        name = agent.name if agent else bid.agent_id
        lines.append(f"- {name}(agent_id={bid.agent_id}):{bid.content}")
    lines.append(TL_BID_SCORE_INSTRUCTION)
    return "\n".join(lines)


def build_bid_judge_message(
    db: Session,
    team: Team,
    task: TeamTask,
    bids: list[TeamTaskBid],
    alive_candidate_ids: list[str],
) -> str:
    """TL 竞标裁决上下文注入:任务描述 + 各候选发言(标注名称与 agent_id)+ 血条 + 裁决指令。"""
    lines = [f"你是团队「{team.name}」的 TL,以下任务的竞标已结束,请裁决中标者。"]
    lines.append(f"任务标题:{task.title}")
    if task.description:
        lines.append(f"任务描述:{task.description}")
    hp = candidate_hp(bids)
    if alive_candidate_ids:
        lines.append("各候选当前血条(HP,初始 100,归零淘汰):")
        for candidate_id in alive_candidate_ids:
            agent = optional_staff_profile(db, team.tenant_id, candidate_id)
            name = agent.name if agent else candidate_id
            lines.append(f"- {name}(agent_id={candidate_id}):HP={hp.get(candidate_id, BID_HP_INITIAL)}")
    lines.append("候选竞标记录:")
    for bid in bids:
        agent = optional_staff_profile(db, team.tenant_id, bid.agent_id)
        name = agent.name if agent else bid.agent_id
        round_text = "陈述" if bid.kind == "statement" else "反驳"
        score_text = f"(第 {bid.round} 轮得分 {bid.score})" if bid.score is not None else ""
        lines.append(f"- {name}(agent_id={bid.agent_id})的{round_text}{score_text}:{bid.content}")
    lines.append(TL_BID_JUDGE_INSTRUCTION)
    return "\n".join(lines)


def _team_actor_id(db, team):
    from staffdeck_harness.runtime.actors import capture_actor
    return capture_actor(db, legacy_owner=team.owner_user_id)["actor_id"]


def _wake_runtime_context(db, team, payload):
    from staffdeck_harness.runtime.actors import capture_actor
    task_id = str(payload.get("task_id") or "")
    run_id = str(payload.get("team_run_id") or "")
    task = db.get(TeamTask, task_id) if task_id else None
    if task is not None and task.team_id != team.id:
        raise RuntimeError("Wake task belongs to another team")
    run = db.get(TeamRun, run_id or task.team_run_id) if run_id or task and task.team_run_id else None
    if run is not None and run.team_id != team.id:
        raise RuntimeError("Wake run belongs to another team")
    session_id = run.tl_session_id if run else task.session_id if task else None
    session = db.get(ChatSession, session_id) if session_id else None
    if session is not None:
        if session.tenant_id != team.tenant_id or session.team_id != team.id:
            raise RuntimeError("Wake session belongs to another team")
        state = session.context_state_json or {}
        return {"actor_id": session.user_id, "binding": state.get("runtime_binding"),
                **({"channel_scope": state["channel_execution_scope"]} if state.get("channel_execution_scope") else {})}
    return capture_actor(db, legacy_owner=team.owner_user_id)


def _stamp_team_session(db, session):
    from staffdeck_harness.runtime.session_binding import bind_session
    from dataclasses import replace, asdict
    subject = db.info.get("staffdeck_control_subject")
    scope = subject.channel_scope if subject else None
    if scope is not None:
        from app.db.models import ChannelInboundEvent
        event = db.get(ChannelInboundEvent, scope.inbound_event_id)
        receipt = (event.payload_json or {}).get("_staffdeck_actor") if event else None
        if not receipt or session.user_id != scope.actor_id:
            raise RuntimeError("团队子任务缺少原渠道身份回执")
        child_scope = replace(scope, session_id=session.id, agent_id=session.agent_id)
        session.context_state_json = {**(session.context_state_json or {}),
            "channel_origin_session_id": receipt["session_id"], "channel_execution_scope": asdict(child_scope)}
        db.info["staffdeck_control_subject"] = replace(subject, channel_scope=child_scope)
    bind_session(db, session, created=True)


def enqueue_wake_event(
    db: Session,
    *,
    team: Team,
    target_agent_id: str,
    trigger_type: str,
    payload: dict | None = None,
) -> TeamWakeEvent:
    values = dict(payload or {})
    values.pop("_runtime_context", None)
    values["_runtime_context"] = _wake_runtime_context(db, team, values)
    event = TeamWakeEvent(
        team_id=team.id,
        tenant_id=team.tenant_id,
        target_agent_id=target_agent_id,
        trigger_type=trigger_type,
        payload_json=values,
        status="pending",
    )
    db.add(event)
    db.flush()
    return event


def claim_wake_event(db: Session, wake_event_id: str) -> bool:
    """原子认领 pending 唤醒事件;并发/重复触发下只生效一次。"""
    result = db.exec(
        update(TeamWakeEvent)
        .where(TeamWakeEvent.id == wake_event_id, TeamWakeEvent.status == "pending")
        .values(status="claimed", updated_at=utc_now())
    )
    db.commit()
    return result.rowcount == 1


def start_wakeup_async(wake_event_id: str, *, db: Session) -> bool:
    if not team_module_enabled(db):
        return False
    from staffdeck_harness.runtime.services import runtime_services
    from staffdeck_harness.runtime.jobs import enqueue_runtime_job
    services = runtime_services(db)
    try:
        enqueue_runtime_job(f"team-wake-{wake_event_id}", _execute_wakeup_in_background,
            wake_event_id, data_services=services, registry=getattr(services, "registry", None))
    except RuntimeError:
        logger.exception("团队唤醒线程启动失败: wake_event_id=%s", wake_event_id)
        return False
    return True


def _wake_task_id(event: TeamWakeEvent) -> str:
    payload = event.payload_json if isinstance(event.payload_json, dict) else {}
    return str(payload.get("task_id") or "")


def _record_wake_lifecycle(
    db: Session,
    event: TeamWakeEvent,
    event_type: str,
    payload: dict | None = None,
) -> None:
    task_id = _wake_task_id(event)
    if not task_id or db.get(TeamTask, task_id) is None:
        return
    record_task_event(
        db,
        team_id=event.team_id,
        task_id=task_id,
        actor_type="system",
        actor_id=None,
        event_type=event_type,
        payload={"wake_event_id": event.id, **dict(payload or {})},
    )


def _wake_heartbeat(wake_event_id: str, stop_event: threading.Event, data_services) -> None:
    while not stop_event.wait(WAKE_HEARTBEAT_SECONDS):
        try:
            with data_services.session(None, purpose="team-heartbeat") as heartbeat_db:
                heartbeat_db.exec(
                    update(TeamWakeEvent)
                    .where(
                        TeamWakeEvent.id == wake_event_id,
                        TeamWakeEvent.status == "claimed",
                    )
                    .values(updated_at=utc_now())
                )
                heartbeat_db.commit()
        except Exception:
            logger.exception("团队唤醒租约续期失败: wake_event_id=%s", wake_event_id)


def _execute_wakeup_in_background(wake_event_id: str, *, data_services) -> None:
    with data_services.session(None, purpose="team-wake") as db:
        if not team_module_enabled(db):
            return
        if not claim_wake_event(db, wake_event_id):
            return
        event = db.get(TeamWakeEvent, wake_event_id)
        if event is None:
            return
        from staffdeck_harness.runtime.actors import restore_actor
        try:
            restore_actor(db, event.tenant_id, (event.payload_json or {}).get("_runtime_context"))
        except Exception as exc:
            event.status, event.error = "failed", str(exc)[:500]
            db.add(event)
            db.commit()
            return
        _record_wake_lifecycle(
            db,
            event,
            "wake_claimed",
            {"trigger_type": event.trigger_type, "agent_id": event.target_agent_id},
        )
        db.commit()
        heartbeat_stop = threading.Event()
        heartbeat = threading.Thread(
            target=_wake_heartbeat,
            args=(wake_event_id, heartbeat_stop, data_services),
            name=f"team-wake-heartbeat-{wake_event_id}",
            daemon=True,
        )
        heartbeat.start()
        try:
            execute_wake_event(db, event)
        finally:
            heartbeat_stop.set()
            heartbeat.join(timeout=1.0)


def recover_orphaned_wake_events(
    db: Session,
    *,
    now: datetime | None = None,
    lease_timeout_seconds: float = WAKE_LEASE_TIMEOUT_SECONDS,
) -> list[str]:
    """回收超过租约且无心跳的 claimed 事件，供重启和协程丢失后恢复。"""
    if not team_module_enabled(db):
        return []
    now = now or utc_now()
    cutoff = now - timedelta(seconds=max(1.0, lease_timeout_seconds))
    rows = db.exec(
        select(TeamWakeEvent).where(
            TeamWakeEvent.status == "claimed",
            TeamWakeEvent.updated_at < cutoff,
        )
    ).all()
    recovered: list[str] = []
    for row in rows:
        previous_updated_at = row.updated_at
        result = db.exec(
            update(TeamWakeEvent)
            .where(
                TeamWakeEvent.id == row.id,
                TeamWakeEvent.status == "claimed",
                TeamWakeEvent.updated_at < cutoff,
            )
            .values(status="pending", error=None, updated_at=now)
        )
        if result.rowcount != 1:
            continue
        _record_wake_lifecycle(
            db,
            row,
            "wake_recovered",
            {"reason": "lease_expired", "previous_updated_at": previous_updated_at.isoformat()},
        )
        recovered.append(row.id)
    db.commit()
    return recovered


def dispatch_pending_wake_events(
    db: Session,
    *,
    now: datetime | None = None,
    grace_seconds: float = PENDING_DISPATCH_GRACE_SECONDS,
    limit: int = 50,
) -> list[str]:
    """补派未启动的持久化事件；claim 的原子更新保证多进程下只执行一次。"""
    if not team_module_enabled(db):
        return []
    now = now or utc_now()
    cutoff = now - timedelta(seconds=max(0.0, grace_seconds))
    rows = db.exec(
        select(TeamWakeEvent)
        .where(TeamWakeEvent.status == "pending", TeamWakeEvent.updated_at <= cutoff)
        .order_by(TeamWakeEvent.created_at)
        .limit(max(1, limit))
    ).all()
    dispatched: list[str] = []
    for row in rows:
        if start_wakeup_async(row.id, db=db):
            dispatched.append(row.id)
    return dispatched


def _ensure_wake_target_agent(db: Session, event: TeamWakeEvent) -> StaffProfile:
    agent = optional_staff_profile(db, event.tenant_id, event.target_agent_id)
    if agent is None or agent.tenant_id != event.tenant_id or agent.status != "active":
        raise RuntimeError("唤醒目标员工已不可用;请检查团队配置。")
    return agent


# ---------- 成员执行串行排队 ----------

# 执行类唤醒:占用成员执行额度;竞标/裁决属轻量 turn,直接放行不占额度
EXECUTION_WAKE_TYPES = {"task_assigned", "task_rework"}

# 进程内成员执行额度计数:与 DB in_progress 计数互补,覆盖落库前的并发窗口
_member_slot_counts: dict[tuple[str, str], int] = {}
_member_slot_guard = threading.Lock()


def _try_acquire_member_slot(team_id: str, agent_id: str, limit: int) -> bool:
    with _member_slot_guard:
        running = _member_slot_counts.get((team_id, agent_id), 0)
        if running >= limit:
            return False
        _member_slot_counts[(team_id, agent_id)] = running + 1
        return True


def _release_member_slot(team_id: str, agent_id: str) -> None:
    with _member_slot_guard:
        running = _member_slot_counts.get((team_id, agent_id), 0)
        if running <= 1:
            _member_slot_counts.pop((team_id, agent_id), None)
        else:
            _member_slot_counts[(team_id, agent_id)] = running - 1


def _member_in_progress_count(
    db: Session,
    team: Team,
    agent_id: str,
    *,
    exclude_task_id: str | None = None,
) -> int:
    statement = select(TeamTask).where(
        TeamTask.team_id == team.id,
        TeamTask.assignee_agent_id == agent_id,
        TeamTask.status == "in_progress",
    )
    if exclude_task_id:
        statement = statement.where(TeamTask.id != exclude_task_id)
    return len(db.exec(statement).all())


def _record_wake_queued(
    db: Session, event: TeamWakeEvent, team: Team, agent: StaffProfile
) -> None:
    """执行类唤醒排队审计:关联任务存在才记任务事件。"""
    task_id = str(event.payload_json.get("task_id") or "")
    if not task_id or db.get(TeamTask, task_id) is None:
        return
    record_task_event(
        db,
        team_id=team.id,
        task_id=task_id,
        actor_type="system",
        actor_id=None,
        event_type="wake_queued",
        payload={"wake_event_id": event.id, "agent_id": agent.id},
    )


def _drain_member_queue(db: Session, team: Team, agent_id: str) -> None:
    """成员任务终态后出队:有空闲额度时拉起该成员本团队最老的 pending 执行类唤醒。"""
    if _member_in_progress_count(db, team, agent_id) >= member_concurrency(team):
        return
    wake = db.exec(
        select(TeamWakeEvent)
        .where(
            TeamWakeEvent.team_id == team.id,
            TeamWakeEvent.target_agent_id == agent_id,
            TeamWakeEvent.status == "pending",
            TeamWakeEvent.trigger_type.in_(sorted(EXECUTION_WAKE_TYPES)),
        )
        .order_by(TeamWakeEvent.created_at)
    ).first()
    if wake is not None:
        start_wakeup_async(wake.id, db=db)


def _team_harness_outcome(
    db: Session,
    *,
    tenant_id: str,
    session_id: str,
    client_turn_id: str,
) -> str:
    """按 Harness v2 持久记录判定唤醒 turn 结果(仿定时任务)。

    返回 "completed" / "needs_input"(成员在等补充信息,合法状态);
    其余未完成形态(失败/取消等)抛异常。
    """
    receipt = db.exec(
        select(HarnessTurnRecord).where(
            HarnessTurnRecord.tenant_id == tenant_id,
            HarnessTurnRecord.session_id == session_id,
            HarnessTurnRecord.client_turn_id == client_turn_id,
        )
    ).first()
    if receipt is None or not receipt.user_message_id:
        raise RuntimeError("团队任务未进入 Harness v2,已拒绝按旧链路判定成功。")
    frames = db.exec(
        select(HarnessTaskFrameRecord).where(
            HarnessTaskFrameRecord.tenant_id == tenant_id,
            HarnessTaskFrameRecord.session_id == session_id,
            HarnessTaskFrameRecord.source_turn_id == receipt.user_message_id,
        )
    ).all()
    if not frames:
        raise RuntimeError("Harness v2 未生成 TaskFrame,团队任务不能判定为成功。")
    statuses: list[str] = []
    for frame in frames:
        result = frame.result_json if isinstance(frame.result_json, dict) else {}
        statuses.append(str(result.get("status") or "").strip() or frame.status)
    if all(status == "completed" for status in statuses):
        return "completed"
    if any(status in {"awaiting_user", "needs_input"} for status in statuses):
        return "needs_input"
    raise RuntimeError("一个或多个 TaskFrame 未完成,团队任务执行失败。")


def collect_turn_reply_fragments(
    db: Session,
    *,
    tenant_id: str,
    session_id: str,
    client_turn_id: str,
) -> list[str]:
    """取一次 harness turn 内各 TaskFrame 的 reply_fragment。

    最终回复由 ResponseGenerator 面向用户改写,可能丢失围栏 JSON 块;
    frame 级 reply_fragment 保留原始输出,TL 的 JSON 块协议以两者并集为准。
    """
    receipt = db.exec(
        select(HarnessTurnRecord).where(
            HarnessTurnRecord.tenant_id == tenant_id,
            HarnessTurnRecord.session_id == session_id,
            HarnessTurnRecord.client_turn_id == client_turn_id,
        )
    ).first()
    if receipt is None or not receipt.user_message_id:
        return []
    frames = db.exec(
        select(HarnessTaskFrameRecord).where(
            HarnessTaskFrameRecord.tenant_id == tenant_id,
            HarnessTaskFrameRecord.session_id == session_id,
            HarnessTaskFrameRecord.source_turn_id == receipt.user_message_id,
        )
    ).all()
    fragments: list[str] = []
    for frame in frames:
        result = frame.result_json if isinstance(frame.result_json, dict) else {}
        fragment = str(result.get("reply_fragment") or "").strip()
        if fragment:
            fragments.append(fragment)
    return fragments


@dataclass(frozen=True)
class TeamAgentTurnResult:
    reply: str
    message_id: str | None
    metadata: dict
    citations: list
    artifacts: list


def _stream_failure_text(data: dict) -> str:
    """Readable failure from a turn-stream `error` event: `[CODE] message`."""
    code = str(data.get("code") or "").strip()
    message = str(data.get("message") or "").strip()
    detail = f"[{code}] {message}" if code and message else code or message
    return f"团队唤醒执行失败: {detail}" if detail else "团队唤醒执行失败"


def _coerce_team_turn_result(value: TeamAgentTurnResult | str) -> TeamAgentTurnResult:
    """Keep test/custom executors compatible while the canonical result is structured."""
    if isinstance(value, TeamAgentTurnResult):
        return value
    return TeamAgentTurnResult(
        reply=str(value or ""),
        message_id=None,
        metadata={},
        citations=[],
        artifacts=[],
    )


def run_agent_turn(
    db: Session,
    *,
    team: Team,
    agent: StaffProfile,
    session_id: str,
    wake_event_id: str,
    message: str,
    interaction_mode: Literal["team_task", "team_tl"],
    client_turn_id: str | None = None,
    allow_needs_input: bool = False,
    message_visibility: Literal["visible", "internal"] = "visible",
) -> TeamAgentTurnResult:
    """在独立会话里执行一轮 agent turn，并复用单聊落库消息作为结果源。

    allow_needs_input=True 时,turn 落在 awaiting_user/needs_input 不抛异常,
    由调用方决定如何安置(如成员任务转人工补充信息)。
    """
    turn_id = client_turn_id or wake_event_id
    request = ChatTurnRequest(
        tenant_id=team.tenant_id,
        session_id=session_id,
        agent_id=agent.id,
        client_turn_id=turn_id,
        user_id=_team_actor_id(db, team),
        message=message,
        channel="team",
        interaction_mode=interaction_mode,
        message_visibility=message_visibility,
    )
    result: ChatTurnResponse | None = None
    failure: str | None = None
    for item in AgentLoop(db).handle_turn_stream(request):
        event_type = item.get("event")
        data = item.get("data")
        if not isinstance(data, dict):
            continue
        if event_type in {"complete", "done"}:
            result = ChatTurnResponse.model_validate(data)
        elif event_type == "error":
            failure = _stream_failure_text(data)
        elif event_type == "stream_cancelled":
            failure = "团队唤醒执行已被取消"
    if result is None:
        # The turn stream ends with an `error` / `stream_cancelled` event instead of
        # `complete` on failure; surface its code and message rather than a generic text.
        raise RuntimeError(failure or "团队唤醒执行未返回完整结果")
    outcome = _team_harness_outcome(
        db,
        tenant_id=team.tenant_id,
        session_id=session_id,
        client_turn_id=turn_id,
    )
    if outcome == "needs_input" and not allow_needs_input:
        raise RuntimeError("agent 需要补充信息才能继续,当前场景不支持挂起等待。")
    assistant_message = db.exec(
        select(Message)
        .where(Message.session_id == session_id, Message.role == "assistant")
        .order_by(Message.created_at.desc())
    ).first()
    metadata = dict(assistant_message.metadata_json or {}) if assistant_message is not None else {}
    citations = metadata.get("knowledge_citations")
    artifacts = metadata.get("harness_artifacts") or metadata.get("artifacts")
    return TeamAgentTurnResult(
        reply=result.reply,
        message_id=assistant_message.id if assistant_message is not None else None,
        metadata=metadata,
        citations=list(citations) if isinstance(citations, list) else [],
        artifacts=list(artifacts) if isinstance(artifacts, list) else [],
    )


def execute_wake_event(db: Session, event: TeamWakeEvent) -> TeamWakeEvent:
    """唤醒执行体;任务执行/验收失败会把关联任务置为 escalated,不静默丢任务。

    竞标(bid_request)失败例外:只记 bid_failed 审计并尝试推进竞标,不升级任务。
    执行类唤醒(task_assigned/task_rework)受成员串行约束:占不到执行额度时
    事件保持 pending 直接返回(记 wake_queued 审计),由终态出队重新拉起。
    """
    if not team_module_enabled(db):
        # Direct/custom executors may already have claimed the event. Return it
        # to the durable queue rather than escalating the business task.
        if event.status == "claimed":
            event.status = "pending"
            event.updated_at = utc_now()
            db.add(event)
            db.commit()
        return event
    team: Team | None = None
    agent: StaffProfile | None = None
    slot_acquired = False
    try:
        team = db.get(Team, event.team_id)
        if team is None:
            raise RuntimeError("唤醒事件所属团队不存在")
        agent = _ensure_wake_target_agent(db, event)
        if event.trigger_type in EXECUTION_WAKE_TYPES:
            # 成员串行排队:进程内额度 + DB in_progress 计数双重判定,
            # 覆盖落库前的并发窗口与进程重启后的存量执行中任务
            limit = member_concurrency(team)
            slot_acquired = _try_acquire_member_slot(team.id, agent.id, limit)
            if not slot_acquired or _member_in_progress_count(
                db,
                team,
                agent.id,
                exclude_task_id=_wake_task_id(event),
            ) >= limit:
                if slot_acquired:
                    _release_member_slot(team.id, agent.id)
                    slot_acquired = False
                event.status = "pending"
                _record_wake_queued(db, event, team, agent)
                return event
            _execute_member_task(db, event, team, agent)
        elif event.trigger_type == "task_report":
            _execute_tl_review(db, event, team, agent)
        elif event.trigger_type == "bid_request":
            _execute_bid_request(db, event, team, agent)
        elif event.trigger_type == "bid_judge":
            _execute_bid_judge(db, event, team, agent)
        elif event.trigger_type == "team_synthesis":
            _execute_team_synthesis(db, event, team, agent)
        else:
            raise RuntimeError(f"未知唤醒触发类型: {event.trigger_type}")
        event.status = "done"
        _record_wake_lifecycle(
            db,
            event,
            "wake_completed",
            {"trigger_type": event.trigger_type, "agent_id": event.target_agent_id},
        )
    except Exception as exc:
        if event.trigger_type == "bid_request":
            _handle_bid_failure(db, event, exc)
        elif event.trigger_type == "team_synthesis":
            run_id = str(event.payload_json.get("team_run_id") or "")
            run = db.get(TeamRun, run_id) if run_id else None
            if run is not None:
                run.status = "failed"
                run.error = str(exc)
                run.updated_at = utc_now()
                db.add(run)
                tasks = list(
                    db.exec(
                        select(TeamTask)
                        .where(TeamTask.team_run_id == run.id)
                        .order_by(TeamTask.created_at)
                    ).all()
                )
                _update_team_run_progress_message(db, run, tasks, phase="failed")
        else:
            _escalate_task_on_failure(db, event, exc)
        event.status = "failed"
        event.error = str(exc)
        _record_wake_lifecycle(
            db,
            event,
            "wake_failed",
            {
                "trigger_type": event.trigger_type,
                "agent_id": event.target_agent_id,
                "error": str(exc),
            },
        )
    finally:
        event.updated_at = utc_now()
        db.add(event)
        db.commit()
        db.refresh(event)
        if slot_acquired and team is not None and agent is not None:
            _release_member_slot(team.id, agent.id)
            # 执行额度随终态释放,出队拉起该成员最老的排队唤醒
            _drain_member_queue(db, team, agent.id)
        if team is not None:
            # 任一唤醒都可能让前置任务进入成功、失败或恢复等待状态；统一重算依赖图。
            activate_ready_tasks(db, team)
            run_id = str(event.payload_json.get("team_run_id") or "")
            if not run_id:
                task_id = _wake_task_id(event)
                task = db.get(TeamTask, task_id) if task_id else None
                run_id = str(task.team_run_id or "") if task is not None else ""
            if run_id and event.trigger_type != "team_synthesis":
                maybe_enqueue_team_synthesis(db, team, run_id)
    return event


def _escalate_task_on_failure(db: Session, event: TeamWakeEvent, exc: Exception) -> None:
    task_id = str(event.payload_json.get("task_id") or "")
    if not task_id:
        return
    task = db.get(TeamTask, task_id)
    if task is None or task.status in TASK_TERMINAL_STATUSES:
        return
    try:
        apply_task_transition(
            db,
            task,
            "escalated",
            actor_type="system",
            actor_id=None,
            event_type="task_escalated",
            payload={"reason": str(exc), "wake_event_id": event.id},
        )
        db.commit()
    except Exception:
        db.rollback()


def _execute_member_task(db: Session, event: TeamWakeEvent, team: Team, agent: StaffProfile) -> None:
    task_id = str(event.payload_json.get("task_id") or "")
    task = db.get(TeamTask, task_id)
    if task is None or task.team_id != team.id:
        raise RuntimeError("唤醒事件关联的团队任务不存在")
    if task.assignee_agent_id and task.assignee_agent_id != agent.id:
        raise RuntimeError("唤醒目标与任务指派成员不一致")
    # awaiting_confirmation 等人工确认、draft 尚未审批，都不能被成员唤醒重新执行。
    if task.status in {"draft", "review", "awaiting_confirmation", *TASK_TERMINAL_STATUSES}:
        _record_wake_lifecycle(
            db,
            event,
            "member_execution_skipped",
            {"reason": "task_already_terminal", "task_status": task.status},
        )
        return
    rework = event.trigger_type == "task_rework"
    # 恢复 claimed 孤儿事件时任务通常已经是 in_progress；复用原会话和
    # client_turn_id，避免重复创建会话、重复状态迁移或丢失 Harness 幂等语义。
    resumed = task.status == "in_progress"
    if not resumed:
        # 带状态条件地开始执行：读到状态之后，升级、取消或同一任务的另一条唤醒可能已先提交。
        # 没改上就跳过，不覆盖别人的结论，也不重复执行；会话放在这之后建，避免改写别人的会话。
        read_status = task.status
        if not apply_task_transition_if_current(
            db,
            task,
            "in_progress",
            actor_type="agent",
            actor_id=agent.id,
            event_type="task_rework_started" if rework else "task_started",
            payload={"wake_event_id": event.id},
        ):
            _record_wake_lifecycle(
                db,
                event,
                "member_execution_skipped",
                {
                    "reason": "task_status_changed",
                    "read_status": read_status,
                    "task_status": task.status,
                },
            )
            db.commit()
            return
    session = db.get(ChatSession, task.session_id) if task.session_id else None
    if session is None or session.team_id != team.id or session.agent_id != agent.id:
        session = ChatSession(
            id=new_id("session"),
            tenant_id=team.tenant_id,
            user_id=_team_actor_id(db, team),
            agent_id=agent.id,
            title=f"团队任务:{task.title}",
            status="active",
            team_id=team.id,
        )
        _stamp_team_session(db, session)
        db.add(session)
        db.flush()
        task.session_id = session.id
    db.add(task)
    if resumed:
        _record_wake_lifecycle(
            db,
            event,
            "member_execution_resumed",
            {"session_id": session.id},
        )
    db.commit()
    message = build_member_task_message(db, team, task, rework=rework)
    turn_result = _coerce_team_turn_result(run_agent_turn(
        db,
        team=team,
        agent=agent,
        session_id=session.id,
        wake_event_id=event.id,
        message=message,
        interaction_mode="team_task",
        allow_needs_input=True,
    ))
    reply = turn_result.reply
    outcome = _team_harness_outcome(
        db,
        tenant_id=team.tenant_id,
        session_id=session.id,
        client_turn_id=event.id,
    )
    # 先查 git 结果再整体赋值:查询会触发 autoflush,之后对 JSON 字段的原地修改不会被持久化
    git_changes = latest_session_git_changes(db, session.id)
    task.report_json = {
        "summary": reply[:500],
        "full_reply": reply,
        "message_id": turn_result.message_id,
        "metadata": turn_result.metadata,
        "citations": turn_result.citations,
        "artifacts": turn_result.artifacts,
        "finished_at": utc_now().isoformat(),
        # 成员回复是 Agent 自己的总结,未必转述代码改动;结构化挂上分支与 diff,供 TL 验收核对
        **({"git": git_changes} if git_changes else {}),
    }
    if outcome == "needs_input":
        # 成员需要补充信息(如索要合同文本):保留提问,升级给人;
        # 人可通过改判/退回重做把补充信息带回给成员(rework 通道即答复通道)
        task.report_json["needs_input"] = True
        db.add(task)
        apply_task_transition(
            db,
            task,
            "escalated",
            actor_type="agent",
            actor_id=agent.id,
            event_type="task_needs_input",
            payload={"wake_event_id": event.id, "question": reply[:500]},
        )
        db.commit()
        return
    # 成员黑板建议:最终回复 + frame 级 reply_fragment 并集解析;裁决权在 TL,此处只暂存
    suggestions = parse_blackboard_suggestions(reply)
    if not suggestions:
        for fragment in collect_turn_reply_fragments(
            db,
            tenant_id=team.tenant_id,
            session_id=session.id,
            client_turn_id=event.id,
        ):
            suggestions = parse_blackboard_suggestions(fragment)
            if suggestions:
                break
    if suggestions:
        task.report_json["blackboard_suggestions"] = suggestions
    if task.team_run_id and not team_run_review_enabled(team):
        # 未开启 team_run 逐任务验收:成员完成即 done,由 TL 汇总统一出最终回答;
        # 开启阶段确认时先停在 awaiting_confirmation,等人明确确认后才算 done
        gated = stage_confirmation_enabled(team)
        apply_task_transition(
            db,
            task,
            "awaiting_confirmation" if gated else "done",
            actor_type="agent",
            actor_id=agent.id,
            event_type="task_awaiting_confirmation" if gated else "task_completed",
            payload={"wake_event_id": event.id, "team_run_id": task.team_run_id},
        )
        db.add(task)
        db.commit()
        return
    apply_task_transition(
        db,
        task,
        "review",
        actor_type="agent",
        actor_id=agent.id,
        event_type="task_reported",
        payload={"wake_event_id": event.id},
    )
    db.add(task)
    leader = get_team_leader(db, team.id)
    if leader is None:
        apply_task_transition(
            db,
            task,
            "escalated",
            actor_type="system",
            actor_id=None,
            event_type="task_escalated",
            payload={"reason": "团队缺少 TL,无法验收"},
        )
        db.commit()
        return
    db.commit()
    wake = enqueue_wake_event(
        db,
        team=team,
        target_agent_id=leader.agent_id,
        trigger_type="task_report",
        payload={"task_id": task.id},
    )
    db.commit()
    start_wakeup_async(wake.id, db=db)


def _team_synthesis_evidence(
    tasks: list[TeamTask],
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Globalize member citation labels and relabel each report before TL synthesis."""

    citations: list[dict[str, object]] = []
    labels_by_identity: dict[str, str] = {}
    relabeled_results: dict[str, str] = {}
    for task in tasks:
        report = task.report_json if isinstance(task.report_json, dict) else {}
        result = str(report.get("full_reply") or report.get("summary") or "").strip()
        labels_for_task: dict[str, str] = {}
        raw_citations = report.get("citations")
        if isinstance(raw_citations, list):
            for index, raw_citation in enumerate(raw_citations, 1):
                if not isinstance(raw_citation, dict):
                    continue
                citation = dict(raw_citation)
                old_label = str(citation.get("label") or f"[{index}]").strip()
                identity = next(
                    (
                        f"{field}:{value}"
                        for field in ("concept_id", "chunk_id")
                        if (value := str(citation.get(field) or "").strip())
                    ),
                    "",
                )
                if not identity:
                    identity = "|".join(
                        str(citation.get(field) or "").strip()
                        for field in ("source_path", "section_path", "title", "excerpt")
                        if str(citation.get(field) or "").strip()
                    )
                if not identity:
                    continue
                new_label = labels_by_identity.get(identity)
                if new_label is None:
                    new_label = f"[{len(citations) + 1}]"
                    labels_by_identity[identity] = new_label
                    citations.append({**citation, "label": new_label})
                labels_for_task[old_label] = new_label

        if labels_for_task:
            result = re.sub(
                r"\[(\d+)\]",
                lambda match: labels_for_task.get(match.group(0), match.group(0)),
                result,
            )
        relabeled_results[task.id] = result
    return citations, relabeled_results


def _compact_citation_for_synthesis(citation: dict[str, object]) -> dict[str, object]:
    compact = {
        field: citation[field]
        for field in ("label", "title", "source_path", "section_path", "summary")
        if citation.get(field)
    }
    excerpt = str(citation.get("excerpt") or "").strip()
    if excerpt:
        compact["excerpt"] = excerpt[:600]
    return compact


def build_team_synthesis_message(
    db: Session,
    team: Team,
    run: TeamRun,
    tasks: list[TeamTask],
) -> str:
    source = db.get(Message, run.source_turn_id)
    citations, relabeled_results = _team_synthesis_evidence(tasks)
    lines = [
        f"你是团队「{team.name}」的 TL。所有可执行的团队任务已经结束，请汇总成对人的最终回答。",
        f"人的原始需求:{source.content if source is not None else '(原始需求不可用)'}",
        "团队任务结果:",
    ]
    for index, task in enumerate(tasks, 1):
        report = task.report_json if isinstance(task.report_json, dict) else {}
        result = relabeled_results.get(task.id, "")
        lines.append(
            f"{index}. {task.title} | assignee={task.assignee_agent_id or '未指派'} "
            f"| status={task.status}"
        )
        lines.append(f"   结果:{result or '(无结果)'}")
        artifacts = report.get("artifacts")
        if isinstance(artifacts, list) and artifacts:
            lines.append(f"   交付物:{artifacts}")
        if task.status == "escalated":
            lines.append(f"   未完成原因:{task.review_json or report.get('error') or '任务已升级'}")
        elif task.status == "cancelled":
            reason = str((task.review_json or {}).get("cancel_reason") or "").strip()
            lines.append(
                "   该任务已被用户取消,没有产出,不要把它描述为已完成。"
                + (f"取消原因:{reason}" if reason else "")
            )
    if citations:
        lines.append("团队任务引用（编号已经全局统一，最终回答须保留相应编号）:")
        lines.extend(
            f"- {citation.get('label')}: {_compact_citation_for_synthesis(citation)}"
            for citation in citations
        )
    lines.append(
        "请直接回答人的原始需求：合并重复结论，保留关键依据和交付物；"
        "对失败或缺失部分明确说明，不要声称未完成的工作已经完成。"
        "引用编号必须沿用上面的全局编号，不要从每个任务重新从 [1] 开始。"
    )
    lines.extend(
        [
            "最终回答必须严格使用以下 Markdown 版式：",
            "- 首行用一到两句直接给出整体答案或建议，不添加报告类标题。",
            "- 每个团队任务方向使用 `## <方向名称>` 单独成节，节与节之间保留空行；"
            "方向名称优先沿用上面的任务标题。",
            "- 每节先给该方向的结论，再用项目符号或有序列表展开规则、条件、步骤和关键依据；"
            "每一项独立成行，不得把多级编号和多个方向压进同一个长段落。",
            "- 引用 `[n]` 只紧跟其支撑的事实；不要输出单独的“参考来源”“参考资料”"
            "“引用来源”或“资料来源”标题、列表或页脚，界面会统一展示知识来源。",
            "- 仅在确有失败、缺失或风险时使用 `> 注意：...` 单独说明。不要输出 assignee、"
            "status、工具名、内部执行过程或思考链路。",
            "- 禁止出现“结构化完成报告”“完成报告”“总结报告”等标题，也不要套用固定的"
            "“结论 / 过程要点 / 交付物”三段式。",
        ]
    )
    return "\n".join(lines)


def _team_progress_message(db: Session, run: TeamRun) -> Message | None:
    messages = list(
        db.exec(
            select(Message)
            .where(
                Message.tenant_id == run.tenant_id,
                Message.session_id == run.tl_session_id,
                Message.role == "assistant",
            )
            .order_by(Message.created_at.desc())
        ).all()
    )
    for message in messages:
        metadata = message.metadata_json if isinstance(message.metadata_json, dict) else {}
        if (
            str(metadata.get("team_run_id") or "") == run.id
            and metadata.get("team_synthesis") is not True
        ):
            return message
    return None


def _update_team_run_progress_message(
    db: Session,
    run: TeamRun,
    tasks: list[TeamTask],
    *,
    phase: Literal["collecting", "synthesizing", "completed", "failed"] | None = None,
) -> Message | None:
    """Rewrite the original TL dispatch reply as the asynchronous team run advances."""

    message = _team_progress_message(db, run)
    if message is None:
        return None
    total = len(tasks)
    completed = sum(task.status in TASK_TERMINAL_STATUSES for task in tasks)
    resolved_phase = phase
    if resolved_phase is None:
        if run.status == "completed":
            resolved_phase = "completed"
        elif run.status == "failed":
            resolved_phase = "failed"
        elif run.status == "synthesizing" or (total > 0 and completed == total):
            resolved_phase = "synthesizing"
        else:
            resolved_phase = "collecting"

    if resolved_phase == "collecting":
        if completed:
            content = f"已收到 {completed}/{total} 项成员回复。"
            status_text = "正在等待其他成员完成"
        else:
            content = f"已完成 {total} 个团队任务的拆分与派发。"
            status_text = "正在等待成员回复"
        awaiting = sum(task.status == "awaiting_confirmation" for task in tasks)
        if awaiting:
            # 阶段确认关:产出已就绪但需要人明确确认,提示用户而非「等待成员」
            status_text = f"{awaiting} 项阶段产出待你确认"
    elif resolved_phase == "synthesizing":
        content = f"已收到全部 {total} 项成员回复。"
        status_text = "正在整理答案"
    elif resolved_phase == "completed":
        content = f"已收到全部 {total} 项成员回复，汇总已完成。"
        status_text = ""
    else:
        content = "成员回复已经收齐，但整理答案时遇到问题。"
        status_text = ""

    metadata = dict(message.metadata_json or {})
    current_progress = metadata.get("team_progress")
    current_phase = (
        str(current_progress.get("phase") or "")
        if isinstance(current_progress, dict)
        else ""
    )
    if current_phase == "completed" and resolved_phase != "completed":
        return message
    metadata["team_progress"] = {
        "phase": resolved_phase,
        "completed_tasks": completed,
        "total_tasks": total,
        "status_text": status_text,
    }
    message.content = content
    message.metadata_json = metadata
    db.add(message)
    session = db.get(ChatSession, run.tl_session_id)
    if session is not None:
        session.summary = f"最近回复：{content[:120]}"
        session.updated_at = utc_now()
        db.add(session)
    return message


def maybe_enqueue_team_synthesis(db: Session, team: Team, run_id: str) -> str | None:
    """Start one final TL synthesis after the complete team DAG reaches a terminal state."""

    run = db.get(TeamRun, run_id)
    # awaiting_approval 的草案尚未确认派发，superseded 已被新版本取代，都不参与汇总。
    if run is None or run.team_id != team.id or run.status in TEAM_RUN_NON_SYNTHESIZABLE_STATUSES:
        return None
    tasks = list(
        db.exec(
            select(TeamTask)
            .where(TeamTask.team_run_id == run.id)
            .order_by(TeamTask.created_at)
        ).all()
    )
    if not tasks:
        return None
    waiting_for_input = any(
        task.status == "escalated"
        and bool((task.report_json or {}).get("needs_input"))
        for task in tasks
    )
    if waiting_for_input:
        run.status = "awaiting_input"
        run.updated_at = utc_now()
        db.add(run)
        _update_team_run_progress_message(db, run, tasks, phase="collecting")
        db.commit()
        return None
    # awaiting_confirmation 不是终态:等人确认阶段产出后才算 done,汇总自然等待。
    if any(task.status not in TASK_TERMINAL_STATUSES for task in tasks):
        if run.status == "awaiting_input":
            run.status = "running"
            run.updated_at = utc_now()
            db.add(run)
        _update_team_run_progress_message(db, run, tasks, phase="collecting")
        db.commit()
        return None
    claim = db.exec(
        update(TeamRun)
        .where(
            TeamRun.id == run.id,
            TeamRun.status.in_(list(TEAM_RUN_SYNTHESIZABLE_STATUSES)),
        )
        .values(status="synthesizing", updated_at=utc_now())
    )
    db.commit()
    if claim.rowcount != 1:
        return None
    run = db.get(TeamRun, run.id)
    if run is None:
        return None
    _update_team_run_progress_message(db, run, tasks, phase="synthesizing")
    db.commit()
    leader = get_team_leader(db, team.id)
    if leader is None:
        run.status = "failed"
        run.error = "团队缺少 TL，无法汇总团队结果。"
        run.updated_at = utc_now()
        db.add(run)
        _update_team_run_progress_message(db, run, tasks, phase="failed")
        db.commit()
        return None
    wake = enqueue_wake_event(
        db,
        team=team,
        target_agent_id=leader.agent_id,
        trigger_type="team_synthesis",
        payload={"team_run_id": run.id},
    )
    db.commit()
    start_wakeup_async(wake.id, db=db)
    return wake.id


def _execute_team_synthesis(
    db: Session,
    event: TeamWakeEvent,
    team: Team,
    agent: StaffProfile,
) -> None:
    run_id = str(event.payload_json.get("team_run_id") or "")
    run = db.get(TeamRun, run_id)
    if run is None or run.team_id != team.id:
        raise RuntimeError("团队汇总运行不存在")
    if run.status == "completed":
        return
    tasks = list(
        db.exec(
            select(TeamTask)
            .where(TeamTask.team_run_id == run.id)
            .order_by(TeamTask.created_at)
        ).all()
    )
    if not tasks or any(task.status not in TASK_TERMINAL_STATUSES for task in tasks):
        raise RuntimeError("团队任务尚未全部结束，不能开始最终汇总")
    _update_team_run_progress_message(db, run, tasks, phase="synthesizing")
    db.commit()
    synthesis_session = (
        db.get(ChatSession, run.synthesis_session_id) if run.synthesis_session_id else None
    )
    if synthesis_session is None:
        synthesis_session = ChatSession(
            id=new_id("session"),
            tenant_id=team.tenant_id,
            user_id=_team_actor_id(db, team),
            agent_id=agent.id,
            title=f"团队结果汇总:{team.name}",
            status="active",
            team_id=team.id,
        )
        _stamp_team_session(db, synthesis_session)
        db.add(synthesis_session)
        db.flush()
        run.synthesis_session_id = synthesis_session.id
        run.updated_at = utc_now()
        db.add(run)
        db.commit()
    result = _coerce_team_turn_result(
        run_agent_turn(
            db,
            team=team,
            agent=agent,
            session_id=synthesis_session.id,
            wake_event_id=event.id,
            message=build_team_synthesis_message(db, team, run, tasks),
            interaction_mode="team_task",
            message_visibility="internal",
        )
    )
    member_citations, _ = _team_synthesis_evidence(tasks)
    reply = result.reply.rstrip()
    tl_session = db.get(ChatSession, run.tl_session_id)
    if tl_session is None or tl_session.team_id != team.id:
        raise RuntimeError("团队 TL 原始会话不存在，无法发布最终汇总")
    loop = AgentLoop(db)
    loop._finalize_turn(
        tl_session,
        team.tenant_id,
        reply,
        user_message_id=run.source_turn_id,
        assistant_metadata_override={
            "execution_engine": "harness_v3",
            "team_run_id": run.id,
            "team_synthesis": True,
            "knowledge_citations": member_citations or list(result.citations),
            "harness_artifacts": list(result.artifacts),
        },
    )
    db.commit()
    final_message = db.exec(
        select(Message)
        .where(Message.session_id == tl_session.id, Message.role == "assistant")
        .order_by(Message.created_at.desc())
    ).first()
    run.status = "completed"
    run.final_message_id = final_message.id if final_message is not None else None
    run.completed_at = utc_now()
    run.updated_at = utc_now()
    run.error = None
    db.add(run)
    _update_team_run_progress_message(db, run, tasks, phase="completed")
    db.commit()


def _task_rework_count(db: Session, task_id: str) -> int:
    """该任务已被 TL 判返工的次数(按 tl_review_rework 审计事件计)。"""
    return len(
        db.exec(
            select(TeamTaskEvent.id).where(
                TeamTaskEvent.task_id == task_id,
                TeamTaskEvent.event_type == "tl_review_rework",
            )
        ).all()
    )


def _execute_tl_review(db: Session, event: TeamWakeEvent, team: Team, agent: StaffProfile) -> None:
    task_id = str(event.payload_json.get("task_id") or "")
    task = db.get(TeamTask, task_id)
    if task is None or task.team_id != team.id:
        raise RuntimeError("唤醒事件关联的团队任务不存在")
    if task.status != "review":
        # 任务可能已被人改判或退回,迟到/重复的验收唤醒直接跳过
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="system",
            actor_id=None,
            event_type="tl_review_skipped",
            payload={"wake_event_id": event.id, "task_status": task.status},
        )
        db.commit()
        return
    session = ChatSession(
        id=new_id("session"),
        tenant_id=team.tenant_id,
        user_id=_team_actor_id(db, team),
        agent_id=agent.id,
        title=f"团队任务验收:{task.title}",
        status="active",
        team_id=team.id,
    )
    _stamp_team_session(db, session)
    db.add(session)
    db.commit()
    message = build_tl_review_message(db, team, task)
    reply = _coerce_team_turn_result(run_agent_turn(
        db,
        team=team,
        agent=agent,
        session_id=session.id,
        wake_event_id=event.id,
        message=message,
        interaction_mode="team_tl",
    )).reply
    verdict = parse_tl_review(reply)
    if verdict is None:
        # 最终回复被 ResponseGenerator 改写时,JSON 块可能只存在于 frame 级输出
        for fragment in collect_turn_reply_fragments(
            db,
            tenant_id=team.tenant_id,
            session_id=session.id,
            client_turn_id=event.id,
        ):
            verdict = parse_tl_review(fragment)
            if verdict is not None:
                reply = fragment
                break
    if verdict is None:
        # TL 未输出验收代码块:在原会话内补跑一次格式纠错 turn,再解析一次
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=agent.id,
            event_type="tl_review_unparsed",
            payload={"wake_event_id": event.id},
        )
        db.commit()
        repair_reply = _coerce_team_turn_result(run_agent_turn(
            db,
            team=team,
            agent=agent,
            session_id=session.id,
            wake_event_id=event.id,
            client_turn_id=f"{event.id}-repair",
            message=f"{message}\n\n{TL_REVIEW_REPAIR_MESSAGE}",
            interaction_mode="team_tl",
        )).reply
        verdict = parse_tl_review(repair_reply)
        if verdict is None:
            for fragment in collect_turn_reply_fragments(
                db,
                tenant_id=team.tenant_id,
                session_id=session.id,
                client_turn_id=f"{event.id}-repair",
            ):
                verdict = parse_tl_review(fragment)
                if verdict is not None:
                    repair_reply = fragment
                    break
        if verdict is not None:
            reply = repair_reply
    if verdict is None:
        # 纠错后仍无结论:不改状态,等待人介入
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=agent.id,
            event_type="tl_review_repair_failed",
            payload={"wake_event_id": event.id},
        )
        db.commit()
        return
    transition_payload: dict[str, object] = {"comment": verdict["comment"], "wake_event_id": event.id}
    rework_limit = max_rework_rounds(team)
    if verdict["verdict"] == "rework" and _task_rework_count(db, task.id) >= rework_limit:
        # 返工次数已达上限:不再退回成员,升级给人裁决,避免 TL 与成员无限循环
        verdict = {**verdict, "verdict": "escalate"}
        transition_payload.update({"reason": "返工次数超限", "max_rework_rounds": rework_limit})
    target = VERDICT_TARGET_STATUS[verdict["verdict"]]
    if target == "done" and stage_confirmation_enabled(team):
        # 阶段确认:TL 验收通过后停在 awaiting_confirmation,等人明确确认才算 done
        target = "awaiting_confirmation"
        transition_payload["awaiting_confirmation"] = True
    task.review_json = {
        "verdict": verdict["verdict"],
        "comment": verdict["comment"],
        "raw_reply": reply,
        "reviewed_at": utc_now().isoformat(),
    }
    if "reason" in transition_payload:
        task.review_json["rework_limit_reached"] = True
    apply_task_transition(
        db,
        task,
        target,
        actor_type="agent",
        actor_id=agent.id,
        event_type=f"tl_review_{verdict['verdict']}",
        payload=transition_payload,
    )
    # TL 裁决认可的黑板条目并入本次验收落库,零额外唤醒;未认可的建议即视为拒绝
    blackboard_writes = verdict.get("blackboard_writes") or []
    if blackboard_writes:
        written, skipped = write_blackboard_entries(
            db,
            team=team,
            entries=blackboard_writes,
            source_type="member",
            source_agent_id=task.assignee_agent_id,
            source_task_id=task.id,
        )
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=agent.id,
            event_type="blackboard_written",
            payload={
                "wake_event_id": event.id,
                "written": len(written),
                "entry_ids": [entry.id for entry in written],
                "skipped": skipped,
            },
        )
    db.add(task)
    db.commit()
    if verdict["verdict"] == "rework" and task.assignee_agent_id:
        wake = enqueue_wake_event(
            db,
            team=team,
            target_agent_id=task.assignee_agent_id,
            trigger_type="task_rework",
            payload={"task_id": task.id},
        )
        db.commit()
        start_wakeup_async(wake.id, db=db)


# ---------- 任务池竞标 ----------


def start_bidding(db: Session, team: Team, task: TeamTask) -> None:
    """开启任务池竞标:选候选 -> 置 bidding -> 为每个候选入队 round=1 竞标唤醒。

    无候选时任务直接升级给人,不入队任何唤醒。
    """
    candidates = select_bid_candidates(db, team, task)
    if not candidates:
        apply_task_transition(
            db,
            task,
            "escalated",
            actor_type="system",
            actor_id=None,
            event_type="task_escalated",
            payload={"reason": "任务池竞标无候选成员"},
        )
        db.commit()
        return
    apply_task_transition(
        db,
        task,
        "bidding",
        actor_type="system",
        actor_id=None,
        event_type="task_bidding_started",
        payload={"candidate_agent_ids": candidates},
    )
    db.commit()
    wakes = [
        enqueue_wake_event(
            db,
            team=team,
            target_agent_id=agent_id,
            trigger_type="bid_request",
            payload={"task_id": task.id, "round": 1},
        )
        for agent_id in candidates
    ]
    db.commit()
    for wake in wakes:
        start_wakeup_async(wake.id, db=db)


def _bidding_candidates(db: Session, task: TeamTask) -> list[str]:
    """从 task_bidding_started 审计 payload 取候选列表(推进/裁决的候选集依据)。"""
    rows = db.exec(
        select(TeamTaskEvent)
        .where(
            TeamTaskEvent.task_id == task.id,
            TeamTaskEvent.event_type == "task_bidding_started",
        )
        .order_by(TeamTaskEvent.created_at)
    ).all()
    if not rows:
        return []
    payload = rows[-1].payload_json if isinstance(rows[-1].payload_json, dict) else {}
    return [str(item) for item in payload.get("candidate_agent_ids") or []]


def _bid_failed_agents(db: Session, task: TeamTask, round_: int) -> set[str]:
    """指定轮次竞标执行失败的候选集合(以 bid_failed 审计为准)。"""
    rows = db.exec(
        select(TeamTaskEvent).where(
            TeamTaskEvent.task_id == task.id, TeamTaskEvent.event_type == "bid_failed"
        )
    ).all()
    failed: set[str] = set()
    for row in rows:
        payload = row.payload_json if isinstance(row.payload_json, dict) else {}
        if int(payload.get("round") or 1) == round_ and row.actor_id:
            failed.add(str(row.actor_id))
    return failed


def _wake_pending_for_task(
    db: Session,
    team: Team,
    task_id: str,
    trigger_type: str,
    round_: int | None = None,
    mode: str | None = None,
) -> bool:
    """同类唤醒是否已入队(pending/claimed);竞标推进的幂等护栏,防并发重复入队。"""
    rows = db.exec(
        select(TeamWakeEvent).where(
            TeamWakeEvent.team_id == team.id, TeamWakeEvent.trigger_type == trigger_type
        )
    ).all()
    for row in rows:
        payload = row.payload_json if isinstance(row.payload_json, dict) else {}
        if str(payload.get("task_id") or "") != task_id:
            continue
        if round_ is not None and int(payload.get("round") or 1) != round_:
            continue
        if mode is not None and str(payload.get("mode") or "award") != mode:
            continue
        if row.status in {"pending", "claimed"}:
            return True
    return False


def _enqueue_bid_judge(
    db: Session, team: Team, task: TeamTask, *, mode: str, round_: int | None = None
) -> None:
    """入队 TL 裁决唤醒:mode=score(第 round_ 轮打分)/ award(最终裁决);幂等护栏防重复。"""
    if _wake_pending_for_task(db, team, task.id, "bid_judge", round_=round_, mode=mode):
        return
    leader = get_team_leader(db, team.id)
    if leader is None:
        apply_task_transition(
            db,
            task,
            "escalated",
            actor_type="system",
            actor_id=None,
            event_type="task_escalated",
            payload={"reason": "团队缺少 TL,无法裁决竞标"},
        )
        db.commit()
        return
    payload: dict = {"task_id": task.id, "mode": mode}
    if round_ is not None:
        payload["round"] = round_
    wake = enqueue_wake_event(
        db,
        team=team,
        target_agent_id=leader.agent_id,
        trigger_type="bid_judge",
        payload=payload,
    )
    db.commit()
    start_wakeup_async(wake.id, db=db)


def _alive_bid_candidates(candidates: list[str], bids: list[TeamTaskBid]) -> list[str]:
    """存活候选:陈述轮已应标且血条未归零(HP>0)。"""
    stated = {bid.agent_id for bid in bids if bid.round == 1}
    hp = candidate_hp(bids)
    return [
        agent_id
        for agent_id in candidates
        if agent_id in stated and hp.get(agent_id, BID_HP_INITIAL) > 0
    ]


def _maybe_advance_bidding(db: Session, team: Team, task: TeamTask) -> None:
    """竞标推进检查:每轮存活候选全部应答(或失败)后,TL 打分(非末轮)/裁决(末轮)。

    轮次语义:round 1 = 陈述,round 2..N = 反驳(N=bid_rebuttal_rounds);
    每轮打分扣减血条,存活 ≤1 人时直接进裁决;无人应标则升级给人。
    """
    if task.status != "bidding":
        return
    candidates = _bidding_candidates(db, task)
    if not candidates:
        return
    bids = list(db.exec(select(TeamTaskBid).where(TeamTaskBid.task_id == task.id)).all())

    stated = {bid.agent_id for bid in bids if bid.round == 1}
    failed_r1 = _bid_failed_agents(db, task, 1)
    if not all(agent_id in stated or agent_id in failed_r1 for agent_id in candidates):
        return  # 陈述轮未齐,继续等待其余候选
    valid = [agent_id for agent_id in candidates if agent_id in stated]
    if not valid:
        apply_task_transition(
            db,
            task,
            "escalated",
            actor_type="system",
            actor_id=None,
            event_type="task_escalated",
            payload={"reason": "任务池竞标无人应标"},
        )
        db.commit()
        return
    total_rounds = bid_rebuttal_rounds(team)
    alive = _alive_bid_candidates(candidates, bids)
    # 辩论关闭(0/1 轮)或有效应标不足两人:陈述后直接裁决(兼容旧行为)
    if total_rounds <= 1 or len(valid) < 2:
        _enqueue_bid_judge(db, team, task, mode="award")
        return
    for round_ in range(1, total_rounds + 1):
        if round_ > 1:
            answered = {bid.agent_id for bid in bids if bid.round == round_}
            failed = _bid_failed_agents(db, task, round_)
            if not all(agent_id in answered or agent_id in failed for agent_id in alive):
                # 本轮未齐:首次集齐上轮打分后为存活候选入队本轮竞标
                if not _wake_pending_for_task(db, team, task.id, "bid_request", round_=round_):
                    wakes = [
                        enqueue_wake_event(
                            db,
                            team=team,
                            target_agent_id=agent_id,
                            trigger_type="bid_request",
                            payload={"task_id": task.id, "round": round_},
                        )
                        for agent_id in alive
                        if agent_id not in answered and agent_id not in failed
                    ]
                    db.commit()
                    for wake in wakes:
                        start_wakeup_async(wake.id, db=db)
                return
        if round_ == total_rounds:
            # 末轮已齐:直接裁决
            _enqueue_bid_judge(db, team, task, mode="award")
            return
        round_bids = [
            bid for bid in bids if bid.round == round_ and bid.agent_id in set(alive)
        ]
        if round_bids and not all(bid.score is not None for bid in round_bids):
            # 非末轮已齐未打分:先入队 TL 打分,打分落库后由打分执行体再次推进
            _enqueue_bid_judge(db, team, task, mode="score", round_=round_)
            return
        # 本轮打分完成:重算血条,存活 ≤1 人提前进裁决
        alive = _alive_bid_candidates(candidates, bids)
        if len(alive) <= 1:
            _enqueue_bid_judge(db, team, task, mode="award")
            return


def _handle_bid_failure(db: Session, event: TeamWakeEvent, exc: Exception) -> None:
    """竞标候选执行失败:记 bid_failed 审计并尝试推进竞标,不升级任务。"""
    task_id = str(event.payload_json.get("task_id") or "")
    if not task_id:
        return
    task = db.get(TeamTask, task_id)
    team = db.get(Team, event.team_id)
    if task is None or team is None:
        return
    if task.status != "bidding":
        # 竞标期间已被人改判/裁决,迟到的失败只留跳过审计
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="system",
            actor_id=None,
            event_type="bid_skipped",
            payload={"wake_event_id": event.id, "task_status": task.status},
        )
        db.commit()
        return
    try:
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=event.target_agent_id,
            event_type="bid_failed",
            payload={
                "wake_event_id": event.id,
                "round": int(event.payload_json.get("round") or 1),
                "reason": str(exc),
            },
        )
        db.commit()
        _maybe_advance_bidding(db, team, task)
    except Exception:
        db.rollback()


def _execute_bid_request(
    db: Session, event: TeamWakeEvent, team: Team, agent: StaffProfile
) -> None:
    """候选竞标执行体:独立会话输出竞标块,落 team_task_bids 并推进竞标。"""
    task_id = str(event.payload_json.get("task_id") or "")
    round_ = int(event.payload_json.get("round") or 1)
    kind = "statement" if round_ <= 1 else "rebuttal"
    task = db.get(TeamTask, task_id)
    if task is None or task.team_id != team.id:
        raise RuntimeError("唤醒事件关联的团队任务不存在")
    if task.status != "bidding":
        # 任务已被人改判或已完成裁决,迟到的竞标唤醒直接跳过
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="system",
            actor_id=None,
            event_type="bid_skipped",
            payload={"wake_event_id": event.id, "task_status": task.status, "round": round_},
        )
        db.commit()
        return
    duplicate = db.exec(
        select(TeamTaskBid).where(
            TeamTaskBid.task_id == task.id,
            TeamTaskBid.agent_id == agent.id,
            TeamTaskBid.round == round_,
            TeamTaskBid.kind == kind,
        )
    ).first()
    if duplicate is not None:
        # 重复触发:同轮同类型竞标已落库,直接跳过
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="system",
            actor_id=None,
            event_type="bid_skipped",
            payload={"wake_event_id": event.id, "reason": "duplicate", "round": round_},
        )
        db.commit()
        return
    session = ChatSession(
        id=new_id("session"),
        tenant_id=team.tenant_id,
        user_id=_team_actor_id(db, team),
        agent_id=agent.id,
        title=f"团队竞标:{task.title}",
        status="active",
        team_id=team.id,
    )
    _stamp_team_session(db, session)
    db.add(session)
    db.commit()
    message = build_bid_request_message(db, team, task, agent, round_=round_)
    reply = _coerce_team_turn_result(run_agent_turn(
        db,
        team=team,
        agent=agent,
        session_id=session.id,
        wake_event_id=event.id,
        message=message,
        interaction_mode="team_task",
    )).reply
    bid = parse_bid(reply)
    if bid is None:
        # 最终回复被 ResponseGenerator 改写时,竞标块可能只存在于 frame 级输出
        for fragment in collect_turn_reply_fragments(
            db,
            tenant_id=team.tenant_id,
            session_id=session.id,
            client_turn_id=event.id,
        ):
            bid = parse_bid(fragment)
            if bid is not None:
                break
    content = bid["plan"] if bid else reply.strip()
    if not content:
        raise RuntimeError("候选未给出任何竞标内容")
    db.add(
        TeamTaskBid(
            task_id=task.id,
            team_id=team.id,
            tenant_id=team.tenant_id,
            agent_id=agent.id,
            round=round_,
            kind=kind,
            content=content,
        )
    )
    record_task_event(
        db,
        team_id=team.id,
        task_id=task.id,
        actor_type="agent",
        actor_id=agent.id,
        event_type="bid_submitted",
        payload={"wake_event_id": event.id, "round": round_, "kind": kind},
    )
    db.commit()
    _maybe_advance_bidding(db, team, task)


def _parse_bid_award_with_fragments(
    db: Session,
    *,
    team: Team,
    session_id: str,
    client_turn_id: str,
    reply: str,
    candidate_ids: set[str],
) -> dict | None:
    """裁决块解析:最终回复优先,缺失时回退 frame 级 reply_fragment 并集。"""
    award = parse_bid_award(reply, candidate_ids)
    if award is not None:
        return award
    for fragment in collect_turn_reply_fragments(
        db,
        tenant_id=team.tenant_id,
        session_id=session_id,
        client_turn_id=client_turn_id,
    ):
        award = parse_bid_award(fragment, candidate_ids)
        if award is not None:
            return award
    return None


def _parse_bid_scores_with_fragments(
    db: Session,
    *,
    team: Team,
    session_id: str,
    client_turn_id: str,
    reply: str,
    candidate_ids: set[str],
) -> dict | None:
    """打分块解析:最终回复优先,缺失时回退 frame 级 reply_fragment 并集。"""
    scores = parse_bid_scores(reply, candidate_ids)
    if scores is not None:
        return scores
    for fragment in collect_turn_reply_fragments(
        db,
        tenant_id=team.tenant_id,
        session_id=session_id,
        client_turn_id=client_turn_id,
    ):
        scores = parse_bid_scores(fragment, candidate_ids)
        if scores is not None:
            return scores
    return None


def _execute_bid_judge(
    db: Session, event: TeamWakeEvent, team: Team, agent: StaffProfile
) -> None:
    """TL 竞标裁决入口:按 payload.mode 分发——score(每轮打分)/ award(最终裁决)。"""
    task_id = str(event.payload_json.get("task_id") or "")
    task = db.get(TeamTask, task_id)
    if task is None or task.team_id != team.id:
        raise RuntimeError("唤醒事件关联的团队任务不存在")
    if task.status != "bidding":
        # 任务已被人改判,迟到的裁决唤醒直接跳过
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="system",
            actor_id=None,
            event_type="bid_skipped",
            payload={"wake_event_id": event.id, "task_status": task.status},
        )
        db.commit()
        return
    mode = str(event.payload_json.get("mode") or "award")
    if mode == "score":
        _execute_bid_score(db, event, team, agent, task)
        return
    _execute_bid_award(db, event, team, agent, task)


def _execute_bid_score(
    db: Session, event: TeamWakeEvent, team: Team, agent: StaffProfile, task: TeamTask
) -> None:
    """TL 每轮打分执行体:分数写回该轮 bid,血条归零审计淘汰,再推进竞标。

    打分解析失败补一次格式纠错 turn;再失败全员记兜底分(5 分)并审计
    bid_score_fallback,不阻塞流程。
    """
    round_ = int(event.payload_json.get("round") or 1)
    round_bids = list(
        db.exec(
            select(TeamTaskBid)
            .where(TeamTaskBid.task_id == task.id, TeamTaskBid.round == round_)
            .order_by(TeamTaskBid.created_at)
        ).all()
    )
    if not round_bids:
        # 本轮无人应标(全部失败):无分可打,直接推进
        _maybe_advance_bidding(db, team, task)
        return
    if all(bid.score is not None for bid in round_bids):
        # 重复触发:本轮已打分,直接跳过
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="system",
            actor_id=None,
            event_type="bid_skipped",
            payload={"wake_event_id": event.id, "reason": "duplicate_score", "round": round_},
        )
        db.commit()
        return
    candidate_ids = {bid.agent_id for bid in round_bids}
    session = ChatSession(
        id=new_id("session"),
        tenant_id=team.tenant_id,
        user_id=_team_actor_id(db, team),
        agent_id=agent.id,
        title=f"团队竞标打分:{task.title}",
        status="active",
        team_id=team.id,
    )
    _stamp_team_session(db, session)
    db.add(session)
    db.commit()
    message = build_bid_score_message(db, team, task, round_bids, round_=round_)
    reply = _coerce_team_turn_result(run_agent_turn(
        db,
        team=team,
        agent=agent,
        session_id=session.id,
        wake_event_id=event.id,
        message=message,
        interaction_mode="team_tl",
    )).reply
    scores = _parse_bid_scores_with_fragments(
        db,
        team=team,
        session_id=session.id,
        client_turn_id=event.id,
        reply=reply,
        candidate_ids=candidate_ids,
    )
    if scores is None:
        # 未输出有效打分块:带完整上下文补一次格式纠错 turn
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=agent.id,
            event_type="bid_score_unparsed",
            payload={"wake_event_id": event.id, "round": round_},
        )
        db.commit()
        repair_reply = _coerce_team_turn_result(run_agent_turn(
            db,
            team=team,
            agent=agent,
            session_id=session.id,
            wake_event_id=event.id,
            client_turn_id=f"{event.id}-repair",
            message=f"{message}\n\n{TL_BID_SCORE_REPAIR_MESSAGE}",
            interaction_mode="team_tl",
        )).reply
        scores = _parse_bid_scores_with_fragments(
            db,
            team=team,
            session_id=session.id,
            client_turn_id=f"{event.id}-repair",
            reply=repair_reply,
            candidate_ids=candidate_ids,
        )
    if scores is None:
        # 纠错后仍无有效打分:全员记兜底分,审计兜底,不阻塞竞标流程
        scores = {}
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="system",
            actor_id=None,
            event_type="bid_score_fallback",
            payload={"wake_event_id": event.id, "round": round_, "score": BID_SCORE_FALLBACK},
        )
    for bid in round_bids:
        scored = scores.get(bid.agent_id) or {"score": BID_SCORE_FALLBACK, "rationale": ""}
        bid.score = scored["score"]
        bid.score_rationale = scored["rationale"] or None
        db.add(bid)
    record_task_event(
        db,
        team_id=team.id,
        task_id=task.id,
        actor_type="agent",
        actor_id=agent.id,
        event_type="bid_scored",
        payload={
            "wake_event_id": event.id,
            "round": round_,
            "scores": {bid.agent_id: bid.score for bid in round_bids},
        },
    )
    # 血条归零淘汰审计(同一候选只记一次)
    all_bids = list(db.exec(select(TeamTaskBid).where(TeamTaskBid.task_id == task.id)).all())
    hp = candidate_hp(all_bids)
    eliminated_rows = db.exec(
        select(TeamTaskEvent).where(
            TeamTaskEvent.task_id == task.id, TeamTaskEvent.event_type == "bid_eliminated"
        )
    ).all()
    already_eliminated = {str(row.actor_id) for row in eliminated_rows if row.actor_id}
    for agent_id, value in hp.items():
        if value > 0 or agent_id in already_eliminated:
            continue
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=agent_id,
            event_type="bid_eliminated",
            payload={"round": round_, "hp": value, "wake_event_id": event.id},
        )
    db.commit()
    _maybe_advance_bidding(db, team, task)


def _execute_bid_award(
    db: Session, event: TeamWakeEvent, team: Team, agent: StaffProfile, task: TeamTask
) -> None:
    """TL 最终裁决执行体:末轮打分写回,中标者(须在存活候选中)走 task_assigned 链路。"""
    candidates = _bidding_candidates(db, task)
    bids = list(
        db.exec(
            select(TeamTaskBid)
            .where(TeamTaskBid.task_id == task.id)
            .order_by(TeamTaskBid.round, TeamTaskBid.created_at)
        ).all()
    )
    alive = _alive_bid_candidates(candidates, bids)
    if not alive:
        # 存活候选为空(全部淘汰/无人应标):升级给人,不静默丢任务
        apply_task_transition(
            db,
            task,
            "escalated",
            actor_type="system",
            actor_id=None,
            event_type="task_escalated",
            payload={"reason": "竞标无存活候选,无法裁决", "wake_event_id": event.id},
        )
        db.commit()
        return
    session = ChatSession(
        id=new_id("session"),
        tenant_id=team.tenant_id,
        user_id=_team_actor_id(db, team),
        agent_id=agent.id,
        title=f"团队竞标裁决:{task.title}",
        status="active",
        team_id=team.id,
    )
    _stamp_team_session(db, session)
    db.add(session)
    db.commit()
    message = build_bid_judge_message(db, team, task, bids, alive)
    reply = _coerce_team_turn_result(run_agent_turn(
        db,
        team=team,
        agent=agent,
        session_id=session.id,
        wake_event_id=event.id,
        message=message,
        interaction_mode="team_tl",
    )).reply
    award = _parse_bid_award_with_fragments(
        db,
        team=team,
        session_id=session.id,
        client_turn_id=event.id,
        reply=reply,
        candidate_ids=set(alive),
    )
    if award is None:
        # 未输出有效裁决块(含 winner 不在存活候选):带完整上下文补一次格式纠错 turn
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=agent.id,
            event_type="bid_award_unparsed",
            payload={"wake_event_id": event.id},
        )
        db.commit()
        repair_reply = _coerce_team_turn_result(run_agent_turn(
            db,
            team=team,
            agent=agent,
            session_id=session.id,
            wake_event_id=event.id,
            client_turn_id=f"{event.id}-repair",
            message=f"{message}\n\n{TL_BID_JUDGE_REPAIR_MESSAGE}",
            interaction_mode="team_tl",
        )).reply
        award = _parse_bid_award_with_fragments(
            db,
            team=team,
            session_id=session.id,
            client_turn_id=f"{event.id}-repair",
            reply=repair_reply,
            candidate_ids=set(alive),
        )
    if award is None:
        # 纠错后仍无有效裁决:升级给人,不静默丢任务
        apply_task_transition(
            db,
            task,
            "escalated",
            actor_type="system",
            actor_id=None,
            event_type="task_escalated",
            payload={"reason": "TL 竞标裁决失败", "wake_event_id": event.id},
        )
        db.commit()
        return
    winner = award["winner_agent_id"]
    for bid in bids:
        # 各轮打分已在 score 模式写回,裁决分数只补未打分的 bid(通常是末轮)
        if bid.score is not None:
            continue
        scored = award["scores"].get(bid.agent_id)
        if scored is None:
            continue
        bid.score = scored["score"]
        bid.score_rationale = scored["rationale"] or None
        db.add(bid)
    task.assignee_agent_id = winner
    apply_task_transition(
        db,
        task,
        "pending",
        actor_type="agent",
        actor_id=agent.id,
        event_type="task_awarded",
        payload={
            "winner_agent_id": winner,
            "comment": award["comment"],
            "wake_event_id": event.id,
        },
    )
    db.add(task)
    db.commit()
    wake = enqueue_wake_event(
        db,
        team=team,
        target_agent_id=winner,
        trigger_type="task_assigned",
        payload={"task_id": task.id},
    )
    db.commit()
    start_wakeup_async(wake.id, db=db)


# ---------- TL 对话轮次后处理(tl_chat 端点与主聊天端共用) ----------


@dataclass(frozen=True)
class TeamPlanPublishResult:
    run_id: str
    task_ids: list[str]
    # plan_approval 开启时为 True:任务以 draft 落库,等人确认后才派发
    draft: bool = False
    # 被本次草案取代的旧草案 run id(便于前端对比版本)
    superseded_run_ids: tuple[str, ...] = ()


def _normalized_team_activation_condition(frame: PlannedTaskFrame) -> dict:
    if not frame.depends_on_task_ids:
        return {}
    condition = dict(frame.activation_condition or {})
    condition_type = str(condition.get("type") or "all_succeeded")
    if condition_type not in {
        "all_succeeded",
        "any_succeeded",
        "all_terminal",
        "minimum_succeeded",
    }:
        condition_type = "all_succeeded"
    condition["type"] = condition_type
    if condition_type == "minimum_succeeded":
        try:
            condition["minimum"] = max(
                1,
                min(len(frame.depends_on_task_ids), int(condition.get("minimum") or 1)),
            )
        except (TypeError, ValueError):
            condition["minimum"] = 1
    return condition


def _supersede_draft_runs(
    db: Session, *, team: Team, tl_session_id: str, actor_id: str | None
) -> tuple[str, ...]:
    """把同一 TL 会话里仍待确认的旧草案标为 superseded,其 draft 任务取消(保留以便对比)。"""
    runs = db.exec(
        select(TeamRun).where(
            TeamRun.team_id == team.id,
            TeamRun.tl_session_id == tl_session_id,
            TeamRun.status.in_(list(TEAM_RUN_DRAFT_STATUSES)),
        )
    ).all()
    superseded: list[str] = []
    for old_run in runs:
        tasks = db.exec(
            select(TeamTask).where(
                TeamTask.team_run_id == old_run.id, TeamTask.status == "draft"
            )
        ).all()
        for task in tasks:
            apply_task_transition(
                db,
                task,
                "cancelled",
                actor_type="agent",
                actor_id=actor_id,
                event_type="task_draft_superseded",
                payload={"team_run_id": old_run.id},
            )
        old_run.status = "superseded"
        old_run.updated_at = utc_now()
        db.add(old_run)
        _mark_plan_draft_message(db, old_run, "superseded")
        superseded.append(old_run.id)
    if superseded:
        db.flush()
    return tuple(superseded)


def publish_team_planner_frames(
    db: Session,
    *,
    team: Team,
    session: ChatSession,
    source_turn_id: str,
    created_by_user_id: str | None,
    frames: list[PlannedTaskFrame],
) -> TeamPlanPublishResult | None:
    """Persist remote planner frames as a durable TeamTask DAG and dispatch ready nodes."""

    remote_frames = [
        frame
        for frame in frames
        if frame.execution_target == "team_member" and frame.assignee_agent_id
    ]
    if not remote_frames:
        return None
    existing_run = db.exec(
        select(TeamRun).where(
            TeamRun.tl_session_id == session.id,
            TeamRun.source_turn_id == source_turn_id,
        )
    ).first()
    if existing_run is not None:
        task_ids = [
            row.id
            for row in db.exec(
                select(TeamTask)
                .where(TeamTask.team_run_id == existing_run.id)
                .order_by(TeamTask.created_at)
            ).all()
        ]
        return TeamPlanPublishResult(
            run_id=existing_run.id,
            task_ids=task_ids,
            draft=existing_run.status in TEAM_RUN_DRAFT_STATUSES,
        )

    member_ids = {item.agent_id for item in list_team_members(db, team.id)}
    leader = get_team_leader(db, team.id)
    leader_id = leader.agent_id if leader is not None else ""
    valid_frames = [
        frame
        for frame in remote_frames
        if frame.assignee_agent_id in member_ids and frame.assignee_agent_id != leader_id
    ]
    if not valid_frames:
        return None

    draft = plan_approval_enabled(team)
    superseded_run_ids: tuple[str, ...] = ()
    if draft:
        superseded_run_ids = _supersede_draft_runs(
            db, team=team, tl_session_id=session.id, actor_id=leader_id or None
        )

    run = TeamRun(
        team_id=team.id,
        tenant_id=team.tenant_id,
        tl_session_id=session.id,
        source_turn_id=source_turn_id,
        created_by_user_id=created_by_user_id,
        status="awaiting_approval" if draft else "planning",
    )
    db.add(run)
    db.flush()

    frame_id_map: dict[str, str] = {}
    for frame in valid_frames:
        frame_id = str(frame.task_id or "").strip()
        task_id = frame_id or new_id("team_task")
        if db.get(TeamTask, task_id) is not None:
            task_id = new_id("team_task")
        if frame_id:
            frame_id_map[frame_id] = task_id

    created: list[TeamTask] = []
    wake_ids: list[str] = []
    for frame in valid_frames:
        frame_id = str(frame.task_id or "").strip()
        task_id = frame_id_map.get(frame_id) or new_id("team_task")
        dependencies = [
            frame_id_map[dependency_id]
            for dependency_id in frame.depends_on_task_ids
            if dependency_id in frame_id_map and frame_id_map[dependency_id] != task_id
        ]
        title = str(frame.user_intent or "").strip()
        if not title and frame.requirements:
            title = str(frame.requirements[0]).strip()
        title = title or "团队任务"
        description = "\n".join(
            item for item in (str(value).strip() for value in frame.requirements) if item
        )
        task = TeamTask(
            id=task_id,
            team_id=team.id,
            tenant_id=team.tenant_id,
            team_run_id=run.id,
            source_turn_id=source_turn_id,
            title=title[:200],
            description=description or None,
            status="draft" if draft else ("blocked" if dependencies else "pending"),
            created_by_user_id=created_by_user_id,
            created_by_tl=True,
            assignee_agent_id=frame.assignee_agent_id,
            depends_on_task_ids_json=dependencies,
            activation_condition_json=_normalized_team_activation_condition(frame),
        )
        db.add(task)
        db.flush()
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=leader_id or None,
            event_type="task_created",
            payload={
                "source": "turn_planner",
                "team_run_id": run.id,
                "planner_task_frame_id": frame_id or None,
                "assignee_agent_id": frame.assignee_agent_id,
                "depends_on_task_ids": dependencies,
                "activation_condition": dict(task.activation_condition_json or {}),
                "draft": draft,
            },
        )
        if draft:
            # 草案:依赖关系照常落库,确认计划时再决定 pending/blocked 并派发
            pass
        elif dependencies:
            record_task_event(
                db,
                team_id=team.id,
                task_id=task.id,
                actor_type="system",
                actor_id=None,
                event_type="task_blocked",
                payload={
                    "team_run_id": run.id,
                    "depends_on_task_ids": dependencies,
                    "activation_condition": dict(task.activation_condition_json or {}),
                },
            )
        else:
            wake = enqueue_wake_event(
                db,
                team=team,
                target_agent_id=str(frame.assignee_agent_id),
                trigger_type="task_assigned",
                payload={"task_id": task.id, "team_run_id": run.id},
            )
            wake_ids.append(wake.id)
        created.append(task)

    if draft:
        db.commit()
        return TeamPlanPublishResult(
            run_id=run.id,
            task_ids=[task.id for task in created],
            draft=True,
            superseded_run_ids=superseded_run_ids,
        )

    run.status = "running"
    run.updated_at = utc_now()
    db.add(run)
    db.commit()
    for wake_id in wake_ids:
        start_wakeup_async(wake_id, db=db)
    return TeamPlanPublishResult(run_id=run.id, task_ids=[task.id for task in created])


def _process_tl_stage_rework_actions(
    db: Session,
    *,
    team: Team,
    session: ChatSession,
    user: User,
    reply: str,
    client_turn_id: str | None,
) -> list[TeamTask]:
    """执行 TL 在讨论后输出的阶段返工指令;非待确认任务或非法任务直接忽略。"""
    actions = parse_tl_stage_rework(reply)
    if not actions and client_turn_id:
        for fragment in collect_turn_reply_fragments(
            db,
            tenant_id=team.tenant_id,
            session_id=session.id,
            client_turn_id=client_turn_id,
        ):
            actions = parse_tl_stage_rework(fragment)
            if actions:
                break
    reworked: list[TeamTask] = []
    for action in actions:
        task = db.get(TeamTask, action["task_id"])
        if task is None or task.team_id != team.id:
            continue
        review = task.review_json if isinstance(task.review_json, dict) else {}
        if client_turn_id and review.get("rework_requested_turn_id") == client_turn_id:
            continue
        try:
            reworked.append(
                request_stage_rework(
                    db,
                    team,
                    task,
                    actor_id=user.id,
                    comment=action["comment"],
                    source_turn_id=client_turn_id,
                )
            )
        except (TeamGateError, ValueError):
            db.rollback()
            logger.info(
                "Ignored TL stage rework for task %s in status %s",
                task.id,
                task.status,
            )
    return reworked


def process_tl_reply(
    db: Session,
    *,
    team: Team,
    session: ChatSession,
    user: User,
    user_message: str,
    reply: str,
    client_turn_id: str | None,
) -> list[TeamTask]:
    """TL 对话轮次后处理:解析派任务块并创建任务(直派唤醒/投池竞标)。

    最终回复被 ResponseGenerator 改写时回退 frame 级 reply_fragment。
    只有模型显式输出任务 JSON 才创建任务;自然语言不会触发隐藏补写或成员唤醒。
    返回本次创建的任务列表(纯对话时为空)。
    """
    leader = get_team_leader(db, team.id)
    if leader is None:
        return []
    tl_agent = optional_staff_profile(db, team.tenant_id, leader.agent_id)
    if tl_agent is None:
        return []
    reworked = _process_tl_stage_rework_actions(
        db,
        team=team,
        session=session,
        user=user,
        reply=reply,
        client_turn_id=client_turn_id,
    )
    if client_turn_id:
        receipt = db.exec(
            select(HarnessTurnRecord).where(
                HarnessTurnRecord.tenant_id == team.tenant_id,
                HarnessTurnRecord.session_id == session.id,
                HarnessTurnRecord.client_turn_id == client_turn_id,
            )
        ).first()
        if receipt is not None and receipt.user_message_id:
            run = db.exec(
                select(TeamRun).where(
                    TeamRun.tl_session_id == session.id,
                    TeamRun.source_turn_id == receipt.user_message_id,
                )
            ).first()
            if run is not None:
                run_tasks = list(
                    db.exec(
                        select(TeamTask)
                        .where(TeamTask.team_run_id == run.id)
                        .order_by(TeamTask.created_at)
                    ).all()
                )
                known = {task.id for task in run_tasks}
                return [*run_tasks, *(task for task in reworked if task.id not in known)]
    if plan_approval_enabled(team):
        # 计划需确认时,旧的 team_tasks JSON 直派链路会绕过草案关口,一律不执行;
        # 任务只能经 TurnPlanner TaskFrame 进入草案,确认后再派发。
        return reworked
    assignments = parse_tl_task_assignments(reply)
    if not assignments:
        # 最终回复被 ResponseGenerator 改写时,JSON 块可能只存在于 frame 级输出
        for fragment in collect_turn_reply_fragments(
            db,
            tenant_id=team.tenant_id,
            session_id=session.id,
            client_turn_id=client_turn_id or "",
        ):
            assignments = parse_tl_task_assignments(fragment)
            if assignments:
                break
    member_ids = {item.agent_id for item in list_team_members(db, team.id)}
    prepared: list[tuple[dict, str, str]] = []
    reference_ids: dict[str, str] = {}
    duplicate_reference = False
    for index, item in enumerate(assignments, 1):
        assignee = str(item.get("assignee_agent_id") or "")
        if assignee and assignee not in member_ids:
            continue
        client_ref = str(item.get("client_ref") or f"task_{index}").strip()
        if not client_ref:
            continue
        if client_ref in reference_ids:
            duplicate_reference = True
            break
        task_id = new_id("team_task")
        reference_ids[client_ref] = task_id
        prepared.append((item, client_ref, task_id))

    known_tasks = {
        row.id: row
        for row in db.exec(select(TeamTask).where(TeamTask.team_id == team.id)).all()
    }
    dependency_map: dict[str, list[str]] = {
        task_id: list(row.depends_on_task_ids_json or []) for task_id, row in known_tasks.items()
    }
    normalized: list[tuple[dict, str, str, list[str], dict]] = []
    graph_invalid = duplicate_reference
    for item, client_ref, task_id in prepared:
        dependencies: list[str] = []
        invalid = False
        for reference in item.get("depends_on") or []:
            dependency_id = reference_ids.get(str(reference))
            if not dependency_id:
                invalid = True
                break
            if dependency_id not in dependencies:
                dependencies.append(dependency_id)
        for dependency_id in item.get("depends_on_task_ids") or []:
            dependency = known_tasks.get(str(dependency_id))
            if dependency is None:
                invalid = True
                break
            if dependency.id not in dependencies:
                dependencies.append(dependency.id)
        if invalid or task_id in dependencies:
            graph_invalid = True
            break
        condition = dict(item.get("activation_condition") or {})
        condition_type = str(condition.get("type") or "all_succeeded")
        if condition_type not in {
            "all_succeeded",
            "any_succeeded",
            "all_terminal",
            "minimum_succeeded",
        }:
            condition_type = "all_succeeded"
        condition["type"] = condition_type
        if condition_type == "minimum_succeeded":
            try:
                condition["minimum"] = max(
                    1,
                    min(len(dependencies), int(condition.get("minimum") or 1)),
                )
            except (TypeError, ValueError):
                condition["minimum"] = 1
        dependency_map[task_id] = dependencies
        normalized.append((item, client_ref, task_id, dependencies, condition))

    def has_cycle() -> bool:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(task_id: str) -> bool:
            if task_id in visiting:
                return True
            if task_id in visited:
                return False
            visiting.add(task_id)
            for dependency_id in dependency_map.get(task_id, []):
                if visit(dependency_id):
                    return True
            visiting.remove(task_id)
            visited.add(task_id)
            return False

        return any(visit(task_id) for task_id in dependency_map)

    if graph_invalid or len(normalized) != len(prepared) or has_cycle():
        return []

    created: list[TeamTask] = []
    wake_ids: list[str] = []
    bidding_tasks: list[TeamTask] = []
    for item, client_ref, task_id, dependencies, condition in normalized:
        assignee = item.get("assignee_agent_id") or ""
        task = TeamTask(
            id=task_id,
            team_id=team.id,
            tenant_id=team.tenant_id,
            title=item["title"],
            description=item.get("description"),
            status="blocked" if dependencies else "pending",
            created_by_user_id=user.id,
            created_by_tl=True,
            assignee_agent_id=assignee or None,
            depends_on_task_ids_json=dependencies,
            activation_condition_json=condition if dependencies else {},
        )
        db.add(task)
        db.flush()
        record_task_event(
            db,
            team_id=team.id,
            task_id=task.id,
            actor_type="agent",
            actor_id=tl_agent.id,
            event_type="task_created",
            payload={
                "title": task.title,
                "client_ref": client_ref,
                "assignee_agent_id": assignee or None,
                "depends_on_task_ids": dependencies,
                "activation_condition": condition if dependencies else {},
            },
        )
        if dependencies:
            record_task_event(
                db,
                team_id=team.id,
                task_id=task.id,
                actor_type="system",
                actor_id=None,
                event_type="task_blocked",
                payload={"depends_on_task_ids": dependencies, "activation_condition": condition},
            )
        elif assignee:
            wake = enqueue_wake_event(
                db,
                team=team,
                target_agent_id=assignee,
                trigger_type="task_assigned",
                payload={"task_id": task.id},
            )
            wake_ids.append(wake.id)
        else:
            # 未指定负责人:投入任务池,走竞标流程
            bidding_tasks.append(task)
        created.append(task)
    db.commit()
    for task in created:
        db.refresh(task)
    # 依赖也可以引用此前已经完成的任务；建图后立即求一次 ready 集合，
    # 不能要求等到下一次无关唤醒才解除阻塞。
    activate_ready_tasks(db, team)
    for wake_id in wake_ids:
        start_wakeup_async(wake_id, db=db)
    for task in bidding_tasks:
        start_bidding(db, team, task)
    known = {task.id for task in created}
    return [*created, *(task for task in reworked if task.id not in known)]


def _recover_dependency_failed_tasks(db: Session, team: Team) -> bool:
    """把只因依赖失败被系统升级的任务退回 blocked，交给后续求值重新判断。

    前置任务被人改判为 done 或退回 rework 后，下游“不可满足”的结论就失效了。
    只恢复最后一条审计仍是 task_dependency_failed 的任务；人在之后亲自处理过的
    （改判、补充信息等）保持原状。
    """
    recovered = False
    escalated = db.exec(
        select(TeamTask).where(TeamTask.team_id == team.id, TeamTask.status == "escalated")
    ).all()
    for task in escalated:
        if not task.depends_on_task_ids_json:
            continue
        latest = db.exec(
            select(TeamTaskEvent)
            .where(TeamTaskEvent.task_id == task.id)
            .order_by(TeamTaskEvent.created_at.desc())  # type: ignore[attr-defined]
        ).first()
        if latest is None or latest.event_type != "task_dependency_failed":
            continue
        if task_activation_state(db, task) == "impossible":
            continue
        # 状态机里 escalated 没有出边（人工改判在 API 层审计直写）；这里同样直写并留审计。
        previous = task.status
        task.status = "blocked"
        task.version += 1
        task.updated_at = utc_now()
        db.add(task)
        record_task_event(
            db,
            team_id=task.team_id,
            task_id=task.id,
            actor_type="system",
            actor_id=None,
            event_type="task_dependency_recovered",
            payload={
                "from_status": previous,
                "to_status": "blocked",
                "depends_on_task_ids": list(task.depends_on_task_ids_json or []),
            },
        )
        recovered = True
    if recovered:
        db.flush()
    return recovered


def activate_ready_tasks(db: Session, team: Team) -> list[TeamTask]:
    """按固定点求值激活依赖图中的 ready 集合，并传播不可满足状态。

    每一轮先恢复依赖已不再失败的下游，再求 blocked 任务的 ready 集合。
    """
    activated: list[TeamTask] = []
    wake_ids: list[str] = []
    bidding_tasks: list[TeamTask] = []
    while True:
        changed = _recover_dependency_failed_tasks(db, team)
        blocked = db.exec(
            select(TeamTask).where(TeamTask.team_id == team.id, TeamTask.status == "blocked")
        ).all()
        for task in blocked:
            state = task_activation_state(db, task)
            if state == "blocked":
                continue
            changed = True
            if state == "impossible":
                apply_task_transition(
                    db,
                    task,
                    "escalated",
                    actor_type="system",
                    actor_id=None,
                    event_type="task_dependency_failed",
                    payload={"depends_on_task_ids": list(task.depends_on_task_ids_json or [])},
                )
                continue
            apply_task_transition(
                db,
                task,
                "pending",
                actor_type="system",
                actor_id=None,
                event_type="task_dependencies_satisfied",
                payload={"depends_on_task_ids": list(task.depends_on_task_ids_json or [])},
            )
            activated.append(task)
            if task.assignee_agent_id:
                wake = enqueue_wake_event(
                    db,
                    team=team,
                    target_agent_id=task.assignee_agent_id,
                    trigger_type="task_assigned",
                    payload={"task_id": task.id},
                )
                wake_ids.append(wake.id)
            else:
                bidding_tasks.append(task)
        if not changed:
            break
        db.flush()
    db.commit()
    for wake_id in wake_ids:
        start_wakeup_async(wake_id, db=db)
    for task in bidding_tasks:
        start_bidding(db, team, task)
    return activated


# ---------- 人工关口:确认计划 / 确认阶段 / 阶段返工 / 取消 ----------


class TeamGateError(Exception):
    """人工关口操作与当前状态不符(API 层转 409)。"""


def _fail_pending_task_wakes(db: Session, team: Team, task_id: str, reason: str) -> int:
    """作废某任务尚未认领的唤醒(含排队中的),避免已取消任务再被执行。"""
    count = 0
    for wake in db.exec(
        select(TeamWakeEvent).where(
            TeamWakeEvent.team_id == team.id, TeamWakeEvent.status == "pending"
        )
    ).all():
        payload = wake.payload_json if isinstance(wake.payload_json, dict) else {}
        if str(payload.get("task_id") or "") != task_id:
            continue
        wake.status = "failed"
        wake.error = reason
        wake.updated_at = utc_now()
        db.add(wake)
        count += 1
    return count


def _mark_plan_draft_message(db: Session, run: TeamRun, state: str) -> None:
    """同步 TL 草案回复的卡片状态(confirmed / superseded),前端据此隐藏「确认计划」。"""
    message = _team_progress_message(db, run)
    if message is None:
        return
    metadata = dict(message.metadata_json or {})
    draft_meta = metadata.get("team_plan_draft")
    if not isinstance(draft_meta, dict):
        return
    metadata["team_plan_draft"] = {
        **draft_meta,
        "state": state,
        "updated_at": utc_now().isoformat(),
    }
    if state in {"superseded", "cancelled"}:
        progress = metadata.get("team_progress")
        metadata["team_progress"] = {
            **(progress if isinstance(progress, dict) else {}),
            "phase": state,
            "status_text": "计划已取消" if state == "cancelled" else "已被新版草案取代",
        }
    message.metadata_json = metadata
    db.add(message)


def confirm_team_plan(
    db: Session, team: Team, run_id: str, *, actor_id: str | None
) -> TeamRun:
    """确认任务拆分草案:draft 任务按依赖进入 pending/blocked 并派发,run -> running。"""
    run = db.get(TeamRun, run_id)
    if run is None or run.team_id != team.id:
        raise LookupError("Team run not found")
    if run.status not in TEAM_RUN_DRAFT_STATUSES:
        raise TeamGateError(f"Team run in status {run.status} cannot be confirmed")
    drafts = list(
        db.exec(
            select(TeamTask)
            .where(TeamTask.team_run_id == run.id, TeamTask.status == "draft")
            .order_by(TeamTask.created_at)
        ).all()
    )
    if not drafts:
        raise TeamGateError("Draft plan has no tasks left to dispatch")
    # 原子认领,防止重复点击/并发确认重复派发
    claim = db.exec(
        update(TeamRun)
        .where(TeamRun.id == run.id, TeamRun.status.in_(list(TEAM_RUN_DRAFT_STATUSES)))
        .values(status="running", updated_at=utc_now())
    )
    if claim.rowcount != 1:
        db.rollback()
        raise TeamGateError("Team run was already confirmed or superseded")
    db.refresh(run)
    wake_ids: list[str] = []
    bidding_tasks: list[TeamTask] = []
    for task in drafts:
        dependencies = list(task.depends_on_task_ids_json or [])
        apply_task_transition(
            db,
            task,
            "blocked" if dependencies else "pending",
            actor_type="user",
            actor_id=actor_id,
            event_type="task_plan_confirmed",
            payload={"team_run_id": run.id, "depends_on_task_ids": dependencies},
        )
        if dependencies:
            continue
        if task.assignee_agent_id:
            wake = enqueue_wake_event(
                db,
                team=team,
                target_agent_id=task.assignee_agent_id,
                trigger_type="task_assigned",
                payload={"task_id": task.id, "team_run_id": run.id},
            )
            wake_ids.append(wake.id)
        else:
            bidding_tasks.append(task)
    all_tasks = list(
        db.exec(
            select(TeamTask).where(TeamTask.team_run_id == run.id).order_by(TeamTask.created_at)
        ).all()
    )
    _mark_plan_draft_message(db, run, "confirmed")
    _update_team_run_progress_message(db, run, all_tasks, phase="collecting")
    db.commit()
    for wake_id in wake_ids:
        start_wakeup_async(wake_id, db=db)
    for task in bidding_tasks:
        start_bidding(db, team, task)
    # 草案阶段被取消的前置任务会让下游变为 impossible,在这里统一传播
    activate_ready_tasks(db, team)
    maybe_enqueue_team_synthesis(db, team, run.id)
    db.refresh(run)
    return run


def confirm_task_stage(
    db: Session,
    team: Team,
    task: TeamTask,
    *,
    actor_id: str | None,
    comment: str | None = None,
) -> TeamTask:
    """人明确确认阶段产出:awaiting_confirmation -> done,继而激活下游并尝试汇总。"""
    if task.status != "awaiting_confirmation":
        raise TeamGateError(f"Task in status {task.status} is not awaiting confirmation")
    note = (comment or "").strip()
    apply_task_transition(
        db,
        task,
        "done",
        actor_type="user",
        actor_id=actor_id,
        event_type="stage_confirmed",
        payload={"comment": note, "team_run_id": task.team_run_id},
    )
    review = dict(task.review_json or {})
    review.update(
        {
            "stage_confirmed_by_user_id": actor_id,
            "stage_confirmed_at": utc_now().isoformat(),
        }
    )
    if note:
        review["stage_comment"] = note
    task.review_json = review
    db.add(task)
    db.commit()
    db.refresh(task)
    activate_ready_tasks(db, team)
    if task.team_run_id:
        maybe_enqueue_team_synthesis(db, team, task.team_run_id)
    return task


def request_stage_rework(
    db: Session,
    team: Team,
    task: TeamTask,
    *,
    actor_id: str | None,
    comment: str,
    source_turn_id: str | None = None,
) -> TeamTask:
    """阶段关上的返工:把讨论结论作为退回意见交回原成员,沿用同一任务重做。"""
    feedback = (comment or "").strip()
    if not feedback:
        raise ValueError("Rework feedback is required")
    if task.status != "awaiting_confirmation":
        raise TeamGateError(f"Task in status {task.status} is not awaiting confirmation")
    if not task.assignee_agent_id:
        raise TeamGateError("Task has no assigned member")
    apply_task_transition(
        db,
        task,
        "rework",
        actor_type="user",
        actor_id=actor_id,
        event_type="stage_rework_requested",
        payload={"comment": feedback, "team_run_id": task.team_run_id},
    )
    review = dict(task.review_json or {})
    # 清掉补充信息标记,否则成员上下文会把退回意见误当成「用户补充回答」
    review.pop("input_provided_at", None)
    review.pop("input_provided_by_user_id", None)
    review.update(
        {
            "verdict": "rework",
            "comment": feedback,
            "rework_requested_by_user_id": actor_id,
            "reviewed_at": utc_now().isoformat(),
        }
    )
    if source_turn_id:
        # 同一 TL turn 的后处理可能因流式/重试执行多次,据此幂等跳过
        review["rework_requested_turn_id"] = source_turn_id
    task.review_json = review
    db.add(task)
    wake = enqueue_wake_event(
        db,
        team=team,
        target_agent_id=task.assignee_agent_id,
        trigger_type="task_rework",
        payload={"task_id": task.id, "team_run_id": task.team_run_id},
    )
    db.commit()
    db.refresh(task)
    start_wakeup_async(wake.id, db=db)
    return task


def cancel_team_task(
    db: Session,
    team: Team,
    task: TeamTask,
    *,
    actor_id: str | None,
    reason: str | None = None,
) -> TeamTask:
    """人取消任务:作废待执行唤醒;依赖它的下游变为 impossible(升级),run 照常收敛。"""
    if task.status not in CANCELLABLE_TASK_STATUSES:
        raise TeamGateError(f"Task in status {task.status} cannot be cancelled")
    was_draft = task.status == "draft"
    apply_task_transition(
        db,
        task,
        "cancelled",
        actor_type="user",
        actor_id=actor_id,
        event_type="task_cancelled",
        payload={"reason": (reason or "").strip(), "team_run_id": task.team_run_id},
    )
    _fail_pending_task_wakes(db, team, task.id, "cancelled")
    note = (reason or "").strip()
    if note:
        # 取消原因随任务保留,供 TL 最终汇总向人说明哪些工作没有做
        task.review_json = {**dict(task.review_json or {}), "cancel_reason": note}
        db.add(task)
    run = db.get(TeamRun, task.team_run_id) if task.team_run_id else None
    if was_draft and run is not None and run.status in TEAM_RUN_DRAFT_STATUSES:
        remaining = db.exec(
            select(TeamTask.id).where(
                TeamTask.team_run_id == run.id, TeamTask.status == "draft"
            )
        ).first()
        if remaining is None:
            # 草案任务全部被取消:这份计划作废,不再等待确认
            run.status = "cancelled"
            run.updated_at = utc_now()
            db.add(run)
            _mark_plan_draft_message(db, run, "cancelled")
    db.commit()
    db.refresh(task)
    activate_ready_tasks(db, team)
    if task.team_run_id:
        maybe_enqueue_team_synthesis(db, team, task.team_run_id)
    return task
