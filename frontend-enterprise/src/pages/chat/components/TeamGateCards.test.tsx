// @vitest-environment jsdom

import { cleanup, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { I18nProvider } from '@/i18n';
import type { TeamTaskRead } from '@/types';

import TeamGateCards from './TeamGateCards';

function renderCards() {
  return render(
    <I18nProvider>
      <TeamGateCards teamId="team-1" />
    </I18nProvider>,
  );
}

function makeTask(overrides: Partial<TeamTaskRead>): TeamTaskRead {
  return {
    id: 'task-1',
    team_id: 'team-1',
    tenant_id: 'tenant_demo',
    title: '任务一',
    priority: 'medium',
    status: 'draft',
    created_by_tl: true,
    report: {},
    review: {},
    created_at: '2026-12-16T00:00:00Z',
    updated_at: '2026-12-16T00:00:00Z',
    ...overrides,
  };
}

function jsonResponse(body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status: 200,
    headers: { 'Content-Type': 'application/json' },
  });
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('TeamGateCards', () => {
  it('confirms a draft plan only after an explicit click', async () => {
    const user = userEvent.setup();
    const draft = makeTask({ id: 'task-draft', team_run_id: 'run-1', title: '收集资料' });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/tasks') && (!init?.method || init.method === 'GET')) {
        return jsonResponse([draft]);
      }
      if (url.includes('/confirm-plan')) {
        return jsonResponse({ run_id: 'run-1', status: 'running', tasks: [] });
      }
      return jsonResponse({});
    });
    vi.stubGlobal('fetch', fetchMock);

    renderCards();

    expect(await screen.findByText(/任务拆分草案 · 1 项任务/)).toBeTruthy();
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);

    await user.click(screen.getByRole('button', { name: '确认计划并派发' }));

    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([input]) =>
        String(input).includes('/runs/run-1/confirm-plan'),
      );
      expect(call).toBeTruthy();
      expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({ tenant_id: 'tenant_demo' });
    });
  });

  it('requires rework feedback and confirms a stage with a note', async () => {
    const user = userEvent.setup();
    const stage = makeTask({
      id: 'task-stage',
      title: '登录功能',
      status: 'awaiting_confirmation',
      team_run_id: 'run-2',
    });
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/tasks') && (!init?.method || init.method === 'GET')) {
        return jsonResponse([stage]);
      }
      if (url.includes('/stage-rework') || url.includes('/confirm-stage')) {
        return jsonResponse(stage);
      }
      return jsonResponse({});
    });
    vi.stubGlobal('fetch', fetchMock);

    renderCards();

    const card = await screen.findByTestId('stage-confirm-task-stage');
    await user.click(within(card).getByRole('button', { name: '退回重做' }));
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === 'POST')).toBe(false);

    await user.type(within(card).getByLabelText('登录功能 确认意见'), '补充失败场景');
    await user.click(within(card).getByRole('button', { name: '退回重做' }));
    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([input]) =>
        String(input).includes('/tasks/task-stage/stage-rework'),
      );
      expect(call).toBeTruthy();
      expect(JSON.parse(String(call?.[1]?.body))).toMatchObject({
        comment: '补充失败场景',
      });
    });

    await user.click(within(card).getByRole('button', { name: '确认完成' }));
    await waitFor(() => {
      const call = fetchMock.mock.calls.find(([input]) =>
        String(input).includes('/tasks/task-stage/confirm-stage'),
      );
      expect(call).toBeTruthy();
    });
  });

  it('renders nothing when there are no pending gates', async () => {
    const fetchMock = vi.fn(async () => jsonResponse([
      makeTask({ id: 'task-done', status: 'done' }),
    ]));
    vi.stubGlobal('fetch', fetchMock);

    const { container } = renderCards();
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });
    expect(container.querySelector('[aria-label="人工确认"]')).toBeNull();
  });
});
