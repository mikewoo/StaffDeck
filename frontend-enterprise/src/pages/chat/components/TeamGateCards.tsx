import { useCallback, useEffect, useMemo, useState } from 'react';

import { api, TENANT_ID } from '@/api/client';
import { Button, Textarea } from '@/components/ui';
import { notify } from '@/components/ui/app-toast';
import type { TeamPlanConfirmResponse, TeamTaskRead } from '@/types';

/**
 * Lead 聊天顶部的人工关口卡片:
 * - draft: 计划草案,明确「确认计划」后才派发;
 * - awaiting_confirmation: 阶段产出已就绪,用户确认完成或填写意见退回重做。
 * 讨论本身仍在聊天里进行,这里只承载明确的确认操作。
 */
export default function TeamGateCards({ teamId }: { teamId: string }) {
  const [tasks, setTasks] = useState<TeamTaskRead[]>([]);
  const [comments, setComments] = useState<Record<string, string>>({});
  const [busyKey, setBusyKey] = useState('');

  const loadTasks = useCallback(async (silent = false) => {
    try {
      const rows = await api.get<TeamTaskRead[]>(
        `/api/enterprise/teams/${teamId}/tasks?tenant_id=${TENANT_ID}`,
      );
      setTasks(rows);
    } catch (error) {
      if (!silent) {
        notify.error(error instanceof Error ? error.message : '加载待确认任务失败');
      }
    }
  }, [teamId]);

  useEffect(() => {
    let cancelled = false;
    const refresh = async () => {
      if (cancelled) return;
      await loadTasks(true);
    };
    void refresh();
    const timer = window.setInterval(() => void refresh(), 3_000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [loadTasks]);

  const draftRuns = useMemo(() => {
    const groups = new Map<string, TeamTaskRead[]>();
    tasks
      .filter((task) => task.status === 'draft' && task.team_run_id)
      .forEach((task) => {
        const runId = task.team_run_id as string;
        const bucket = groups.get(runId) || [];
        bucket.push(task);
        groups.set(runId, bucket);
      });
    return [...groups.entries()];
  }, [tasks]);

  const awaitingTasks = useMemo(
    () => tasks.filter((task) => task.status === 'awaiting_confirmation'),
    [tasks],
  );

  if (draftRuns.length === 0 && awaitingTasks.length === 0) return null;

  async function confirmPlan(runId: string) {
    if (busyKey) return;
    setBusyKey(`plan:${runId}`);
    try {
      await api.post<TeamPlanConfirmResponse>(
        `/api/enterprise/teams/${teamId}/runs/${runId}/confirm-plan`,
        { tenant_id: TENANT_ID },
      );
      notify.success('计划已确认，任务开始派发');
      await loadTasks(true);
    } catch (error) {
      notify.error(error instanceof Error ? error.message : '确认计划失败');
    } finally {
      setBusyKey('');
    }
  }

  async function confirmStage(task: TeamTaskRead) {
    if (busyKey) return;
    const key = `stage:${task.id}`;
    const comment = (comments[task.id] || '').trim();
    setBusyKey(key);
    try {
      await api.post<TeamTaskRead>(
        `/api/enterprise/teams/${teamId}/tasks/${task.id}/confirm-stage`,
        { tenant_id: TENANT_ID, comment: comment || undefined },
      );
      notify.success(`「${task.title}」已确认完成`);
      setComments((current) => ({ ...current, [task.id]: '' }));
      await loadTasks(true);
    } catch (error) {
      notify.error(error instanceof Error ? error.message : '确认阶段失败');
    } finally {
      setBusyKey('');
    }
  }

  async function requestRework(task: TeamTaskRead) {
    if (busyKey) return;
    const comment = (comments[task.id] || '').trim();
    if (!comment) {
      notify.error('请填写具体的修改意见后再退回重做');
      return;
    }
    const key = `rework:${task.id}`;
    setBusyKey(key);
    try {
      await api.post<TeamTaskRead>(
        `/api/enterprise/teams/${teamId}/tasks/${task.id}/stage-rework`,
        { tenant_id: TENANT_ID, comment },
      );
      notify.success(`已把修改意见退回「${task.title}」`);
      setComments((current) => ({ ...current, [task.id]: '' }));
      await loadTasks(true);
    } catch (error) {
      notify.error(error instanceof Error ? error.message : '退回重做失败');
    } finally {
      setBusyKey('');
    }
  }

  return (
    <section
      aria-label="人工确认"
      className="mb-[12px] rounded-[14px] border border-[#dbe7ff] bg-[#f5f8ff] p-[14px]"
    >
      <h2 className="mb-[10px] text-[14px] font-medium text-[#18181a]">待你确认</h2>
      <div className="flex flex-col gap-[10px]">
        {draftRuns.map(([runId, runTasks]) => (
          <div
            key={runId}
            className="rounded-[10px] border border-[#e3e9f5] bg-white p-[12px]"
            data-testid={`plan-draft-${runId}`}
          >
            <p className="text-[13px] font-medium text-[#18181a]">
              {`任务拆分草案 · ${runTasks.length} 项任务`}
            </p>
            <p className="mt-[4px] text-[12px] leading-[19px] text-[#646b7c]">
              {runTasks.map((task) => task.title).join('；')}
            </p>
            <p className="mt-[4px] text-[12px] text-[#858b9c]">
              可先在对话中让组长调整；确认后才会派发给成员。
            </p>
            <div className="mt-[10px] flex justify-end">
              <Button
                type="button"
                disabled={Boolean(busyKey)}
                onClick={() => void confirmPlan(runId)}
                className="h-[32px] rounded-[10px] bg-[#1a71ff] px-[16px] text-[13px] font-normal text-white hover:bg-[#155fda]"
              >
                {busyKey === `plan:${runId}` ? '确认中…' : '确认计划并派发'}
              </Button>
            </div>
          </div>
        ))}

        {awaitingTasks.map((task) => (
          <div
            key={task.id}
            className="rounded-[10px] border border-[#e3e9f5] bg-white p-[12px]"
            data-testid={`stage-confirm-${task.id}`}
          >
            <p className="text-[13px] font-medium text-[#18181a]">{task.title}</p>
            <p className="mt-[2px] text-[12px] text-[#858b9c]">
              {"产出已完成并通过组长验收（如已开启）。请查看任务详情或在对话中讨论，再明确确认。"}
            </p>
            <Textarea
              value={comments[task.id] || ''}
              onChange={(event) => setComments((current) => ({
                ...current,
                [task.id]: event.target.value,
              }))}
              placeholder="确认备注或具体修改意见（退回时必填）"
              aria-label={`${task.title} 确认意见`}
              rows={2}
              className="mt-[8px] text-[13px]"
            />
            <div className="mt-[8px] flex items-center justify-end gap-[8px]">
              <Button
                type="button"
                variant="outline"
                disabled={Boolean(busyKey)}
                onClick={() => void requestRework(task)}
                className="h-[32px] rounded-[10px] border-[#e3e7f1] px-[14px] text-[13px] font-normal text-[#464c5e]"
              >
                {busyKey === `rework:${task.id}` ? '提交中…' : '退回重做'}
              </Button>
              <Button
                type="button"
                disabled={Boolean(busyKey)}
                onClick={() => void confirmStage(task)}
                className="h-[32px] rounded-[10px] bg-[#18181a] px-[16px] text-[13px] font-normal text-white hover:bg-[#303030]"
              >
                {busyKey === `stage:${task.id}` ? '确认中…' : '确认完成'}
              </Button>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
