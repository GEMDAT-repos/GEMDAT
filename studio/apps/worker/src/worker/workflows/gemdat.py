from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import mistralai.workflows as workflows
import temporalio.workflow

from worker.models import Preparation, PreparedTask, RunResult, WebhookEvent

with temporalio.workflow.unsafe.imports_passed_through():
    from worker.service import execute_task_from_env, prepare_event_sync


@workflows.activity(
    name='prepare-gemdat-event',
    start_to_close_timeout=timedelta(minutes=5),
    retry_policy_max_attempts=3,
)
async def prepare_gemdat_event(event: WebhookEvent) -> Preparation:
    """Read-only authorization and context collection."""

    return await asyncio.to_thread(prepare_event_sync, event)


@workflows.activity(
    name='execute-gemdat-task',
    start_to_close_timeout=timedelta(hours=2),
    retry_policy_max_attempts=1,
)
async def execute_gemdat_task(task: PreparedTask) -> RunResult:
    """Side effects are deliberately not automatically retried after a possible push."""

    return await asyncio.to_thread(execute_task_from_env, task)


@workflows.workflow.define(
    name='gemdat-mistral',
    execution_timeout=timedelta(hours=2),
)
class GemdatMistralWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, event: WebhookEvent) -> dict[str, Any]:
        preparation = await prepare_gemdat_event(event)
        if preparation.status != 'run' or preparation.task is None:
            return {
                'status': preparation.status,
                'reason': preparation.reason,
            }
        result = await execute_gemdat_task(preparation.task)
        return result.model_dump(mode='json')
