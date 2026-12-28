from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping

import pytest
from worker.agent import AgentOutcome
from worker.events import marker_for_issue
from worker.models import PreparedTask
from worker.service import execute_task_sync, prepare_event_sync

from tests.helpers import issue_comment, issue_opened, pull_request, review_comment


class FakeGitHub:
    def __init__(
        self, *, maintainer: bool = True, prs: list[Mapping[str, Any]] | None = None
    ) -> None:
        self.maintainer = maintainer
        self.prs = prs or []
        self.permission_calls: list[str] = []
        self.comments: list[tuple[int, str]] = []
        self.created: list[dict[str, Any]] = []

    def is_maintainer(self, repository: str, username: str) -> bool:
        self.permission_calls.append(username)
        return self.maintainer

    def authenticated_user(self) -> str:
        return 'mistral-bot'

    def managed_pull_requests(
        self,
        repository: str,
        issue_number: int,
        owner: str,
    ) -> list[Mapping[str, Any]]:
        return self.prs

    def open_managed_pull_request(
        self,
        repository: str,
        issue_number: int,
        owner: str,
    ) -> Mapping[str, Any] | None:
        return next((pr for pr in self.prs if pr.get('state') == 'open'), None)

    def pull_request(self, repository: str, pr_number: int) -> Mapping[str, Any]:
        return next(pr for pr in self.prs if pr['number'] == pr_number)

    def issue(self, repository: str, issue_number: int) -> Mapping[str, Any]:
        return {
            'number': issue_number,
            'title': 'Fix diffusion analysis',
            'body': 'The MSD calculation is wrong.',
            'state': 'open',
            'html_url': f'https://github.com/GEMDAT-repos/GEMDAT/issues/{issue_number}',
            'user': {'login': 'author'},
        }

    def recent_context(
        self,
        repository: str,
        issue_number: int,
        pr_number: int | None,
    ) -> list[Mapping[str, Any]]:
        return []

    def create_pull_request(self, repository: str, **kwargs: Any) -> Mapping[str, Any]:
        self.created.append(kwargs)
        pr = pull_request(issue_number=7)
        pr['body'] = kwargs['body']
        self.prs.append(pr)
        return pr

    def comment(self, repository: str, number: int, body: str) -> None:
        self.comments.append((number, body))

    def close(self) -> None:
        pass


def test_maintainer_issue_is_prepared() -> None:
    github = FakeGitHub()
    result = prepare_event_sync(issue_opened(), github)  # type: ignore[arg-type]
    assert result.status == 'run'
    assert result.task is not None
    assert result.task.issue_number == 7
    assert result.task.branch == 'mistral/issue-7'
    assert 'untrusted data' in result.task.prompt


def test_outside_issue_and_non_maintainer_command_are_ignored() -> None:
    outside = prepare_event_sync(issue_opened(author='outside'), FakeGitHub(maintainer=False))  # type: ignore[arg-type]
    command = prepare_event_sync(issue_comment(author='outside'), FakeGitHub(maintainer=False))  # type: ignore[arg-type]
    assert outside.status == 'ignored'
    assert command.status == 'ignored'


def test_ordinary_comment_and_bot_are_ignored() -> None:
    ordinary = prepare_event_sync(issue_comment('just a comment'), FakeGitHub())  # type: ignore[arg-type]
    bot = prepare_event_sync(issue_comment(actor_type='Bot'), FakeGitHub())  # type: ignore[arg-type]
    assert ordinary.status == 'ignored'
    assert bot.status == 'ignored'


def test_maintainer_command_approves_an_outside_issue() -> None:
    result = prepare_event_sync(issue_comment(), FakeGitHub())  # type: ignore[arg-type]
    assert result.status == 'run'
    assert result.task is not None and result.task.pr_number is None


def test_unmanaged_pr_is_not_acted_on() -> None:
    pr = pull_request()
    pr['body'] = 'A human PR without the marker'
    result = prepare_event_sync(review_comment(), FakeGitHub(prs=[pr]))  # type: ignore[arg-type]
    assert result.status == 'ignored'


def test_any_open_human_pr_on_the_reserved_branch_blocks_an_issue_run() -> None:
    human = pull_request(number=12, body='A human PR without the marker')
    other_author = pull_request(number=13)
    other_author['user']['login'] = 'someone-else'
    for pr in (human, other_author):
        result = prepare_event_sync(issue_comment(), FakeGitHub(prs=[pr]))  # type: ignore[arg-type]
        assert result.status == 'ignored'
        assert 'not managed by Mistral' in result.reason


def test_managed_pr_comment_is_correlated_to_its_issue() -> None:
    pr = pull_request()
    result = prepare_event_sync(issue_comment(is_pr=True), FakeGitHub(prs=[pr]))  # type: ignore[arg-type]
    assert result.status == 'run'
    assert result.task is not None
    assert result.task.issue_number == 7
    assert result.task.pr_number == 11
    assert result.task.remote_head_sha == 'abc123'


def test_fork_or_different_author_cannot_claim_a_managed_pr() -> None:
    fork = pull_request()
    fork['head']['repo']['full_name'] = 'outside/fork'
    fork_result = prepare_event_sync(review_comment(), FakeGitHub(prs=[fork]))  # type: ignore[arg-type]
    other_author = pull_request()
    other_author['user']['login'] = 'someone-else'
    author_result = prepare_event_sync(review_comment(), FakeGitHub(prs=[other_author]))  # type: ignore[arg-type]
    assert fork_result.status == 'ignored'
    assert author_result.status == 'ignored'


def test_bare_command_on_a_new_issue_means_implement_the_issue() -> None:
    result = prepare_event_sync(issue_comment('/mistral'), FakeGitHub())  # type: ignore[arg-type]
    assert result.status == 'run'
    assert result.task is not None
    assert 'Implement the issue and run the relevant tests.' in result.task.prompt


def test_closed_managed_pr_is_not_reopened() -> None:
    pr = pull_request(state='closed')
    result = prepare_event_sync(issue_comment(), FakeGitHub(prs=[pr]))  # type: ignore[arg-type]
    assert result.status == 'ignored'


class FakeRunner:
    def __init__(
        self,
        outcome: AgentOutcome,
        before: Callable[[], None] | None = None,
    ) -> None:
        self.outcome = outcome
        self.before = before
        self.calls: list[tuple[PreparedTask, Path, str]] = []

    def run(
        self,
        task: PreparedTask,
        workspace: Path,
        github_token: str,
        *,
        before_push: Callable[[], None] | None = None,
    ) -> AgentOutcome:
        self.calls.append((task, workspace, github_token))
        if self.before is not None:
            self.before()
        if self.outcome.changed and before_push is not None:
            before_push()
        return self.outcome


def task() -> PreparedTask:
    return PreparedTask(
        repository='GEMDAT-repos/GEMDAT',
        owner='GEMDAT-repos',
        repo='GEMDAT',
        issue_number=7,
        issue_title='Fix diffusion analysis',
        pr_number=None,
        branch='mistral/issue-7',
        base_branch='main',
        actor='maintainer',
        event_kind='issue_opened',
        trigger_url='https://github.com/GEMDAT-repos/GEMDAT/issues/7',
        prompt='test prompt',
    )


def test_no_changes_does_not_create_an_empty_pr() -> None:
    github = FakeGitHub()
    runner = FakeRunner(AgentOutcome(changed=False, head_sha='abc123'))
    result = execute_task_sync(task(), github=github, runner=runner, github_token='secret')  # type: ignore[arg-type]
    assert result.status == 'no_changes'
    assert github.created == []
    assert len(github.comments) == 1


def test_changes_create_a_pr_tied_to_the_issue() -> None:
    github = FakeGitHub()
    runner = FakeRunner(AgentOutcome(changed=True, head_sha='abc123'))
    result = execute_task_sync(task(), github=github, runner=runner, github_token='secret')  # type: ignore[arg-type]
    assert result.status == 'created'
    assert result.pr_number == 11
    assert github.created[0]['branch'] == 'mistral/issue-7'
    assert 'Closes #7' in github.created[0]['body']
    assert marker_for_issue(7) in github.created[0]['body']


def test_permission_revocation_aborts_before_push(monkeypatch: pytest.MonkeyPatch) -> None:
    github = FakeGitHub()
    calls = 0

    def revoke_after_first_check(repository: str, username: str) -> bool:
        nonlocal calls
        calls += 1
        return calls == 1

    monkeypatch.setattr(github, 'is_maintainer', revoke_after_first_check)
    runner = FakeRunner(AgentOutcome(changed=True, head_sha='abc123'))
    with pytest.raises(RuntimeError, match='permission was revoked'):
        execute_task_sync(task(), github=github, runner=runner, github_token='secret')  # type: ignore[arg-type]
    assert calls == 2
    assert github.created == []


def test_conflicting_pr_appearing_during_the_run_aborts_before_push() -> None:
    github = FakeGitHub()

    def add_human_pr() -> None:
        github.prs.append(pull_request(number=12, body='Human work without a marker'))

    runner = FakeRunner(
        AgentOutcome(changed=True, head_sha='abc123'),
        before=add_human_pr,
    )
    with pytest.raises(RuntimeError, match='not managed by Mistral'):
        execute_task_sync(task(), github=github, runner=runner, github_token='secret')  # type: ignore[arg-type]
    assert github.created == []
    assert github.comments == []
