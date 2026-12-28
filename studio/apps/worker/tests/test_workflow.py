from __future__ import annotations

import asyncio
from unittest.mock import patch

import mistralai.workflows as workflows
from mistralai.workflows.core.temporal.payload_converter import MistralWorkflowsPayloadConverter
from mistralai.workflows.testing import create_test_worker
from temporalio.converter import DataConverter
from temporalio.testing import WorkflowEnvironment
from worker.models import Preparation, PreparedTask, RunResult, WebhookEvent
from worker.workflows.gemdat import GemdatMistralWorkflow

from tests.helpers import issue_opened


def test_workflow_is_discoverable() -> None:
    discovered = workflows.discover_all_workflows_in_package('worker.workflows')
    assert GemdatMistralWorkflow in discovered
    assert len(discovered) == 1


def test_workflow_executes_activities_in_the_sdk() -> None:
    async def scenario() -> None:
        calls: list[str] = []

        @workflows.activity(name='prepare-gemdat-event')
        async def fake_prepare(event: WebhookEvent) -> Preparation:
            calls.append('prepare')
            return Preparation(
                status='run',
                reason='authorized',
                task=PreparedTask(
                    repository='GEMDAT-repos/GEMDAT',
                    owner='GEMDAT-repos',
                    repo='GEMDAT',
                    issue_number=7,
                    issue_title='Test issue',
                    pr_number=None,
                    branch='mistral/issue-7',
                    base_branch='main',
                    actor='maintainer',
                    event_kind='issue_opened',
                    trigger_url='https://example.test/issue/7',
                    prompt='test prompt',
                ),
            )

        @workflows.activity(name='execute-gemdat-task')
        async def fake_execute(task: PreparedTask) -> RunResult:
            calls.append('execute')
            return RunResult(
                status='updated',
                message='fake update',
                issue_number=task.issue_number,
                pr_number=11,
                branch=task.branch,
            )

        converter = DataConverter(
            payload_converter_class=MistralWorkflowsPayloadConverter,
        )
        async with await WorkflowEnvironment.start_time_skipping(
            data_converter=converter,
        ) as env:
            async with create_test_worker(
                env,
                [GemdatMistralWorkflow],
                activities=[fake_prepare, fake_execute],
            ):
                result = await env.client.execute_workflow(
                    GemdatMistralWorkflow.run,
                    issue_opened(),
                    id='gemdat-workflow-test',
                    task_queue='test-task-queue',
                )
        payload = result['result']
        assert payload['status'] == 'updated'
        assert payload['pr_number'] == 11
        assert calls == ['prepare', 'execute']

    with patch(
        'mistralai.workflows.core.tracing.utils.temporalio.workflow.upsert_search_attributes'
    ):
        asyncio.run(scenario())
