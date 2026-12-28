from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from worker.agent import AgentOutcome, VibeRunner
from worker.events import (
    BASE_BRANCH,
    REPOSITORY,
    branch_for_issue,
    build_prompt,
    event_ignore_reason,
    issue_number_from_pr,
    marker_for_issue,
    normalize_event,
)
from worker.github import GitHubClient, GitHubError
from worker.models import Preparation, PreparedTask, RunResult, WebhookEvent


class Runner(Protocol):
    def run(
        self,
        task: PreparedTask,
        workspace: Path,
        github_token: str,
        *,
        before_push: Callable[[], None] | None = None,
    ) -> AgentOutcome: ...


def required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f'Missing required worker secret: {name}')
    return value


def _ignored(reason: str) -> Preparation:
    return Preparation(status='ignored', reason=reason)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ''


def _pr_author(pr: Mapping[str, Any]) -> str:
    return _text(_mapping(pr.get('user')).get('login'))


def _valid_pr_identity(
    pr: Mapping[str, Any],
    issue_number: int,
    *,
    author: str,
) -> bool:
    base = _mapping(pr.get('base'))
    return (
        issue_number_from_pr(pr) == issue_number
        and base.get('ref') == BASE_BRANCH
        and _pr_author(pr) == author
    )


def _valid_open_pr(
    pr: Mapping[str, Any],
    issue_number: int,
    *,
    author: str,
) -> bool:
    return pr.get('state') == 'open' and _valid_pr_identity(
        pr,
        issue_number,
        author=author,
    )


def _select_open_pr(
    pull_requests: list[Mapping[str, Any]],
    issue_number: int,
    *,
    author: str,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """Fail closed if any open PR on the reserved branch is not ours."""

    open_prs = [pr for pr in pull_requests if pr.get('state') == 'open']
    if any(not _valid_open_pr(pr, issue_number, author=author) for pr in open_prs):
        return None, 'the reserved branch has an open pull request not managed by Mistral'
    if len(open_prs) > 1:
        return None, 'the reserved branch has multiple open pull requests'
    return (open_prs[0] if open_prs else None), None


def prepare_event_sync(
    event: WebhookEvent,
    github: GitHubClient | None = None,
) -> Preparation:
    """Authorize an event and collect context; this function never runs Vibe."""

    normalized, reason = normalize_event(event)
    if normalized is None:
        return _ignored(reason)
    reason = event_ignore_reason(normalized)
    if reason is not None:
        return _ignored(reason)

    owns_client = github is None
    client = github or GitHubClient(required_env('GITHUB_TOKEN'))
    try:
        # This API check, rather than author_association, is the authorization boundary.
        if not client.is_maintainer(REPOSITORY, normalized.actor):
            return _ignored('actor does not have write, maintain, or admin permission')
        workflow_author = client.authenticated_user()

        owner, repo = REPOSITORY.split('/', 1)
        pr: Mapping[str, Any] | None = None
        if normalized.pr_number is not None:
            candidate = client.pull_request(REPOSITORY, normalized.pr_number)
            issue_number = issue_number_from_pr(candidate)
            if issue_number is None or not _valid_open_pr(
                candidate,
                issue_number,
                author=workflow_author,
            ):
                return _ignored('pull request is not managed by this Mistral workflow')
        else:
            issue_number = normalized.issue_number
            if issue_number is None:
                return _ignored('event has no issue number')

        branch_prs = client.managed_pull_requests(REPOSITORY, issue_number, owner)
        pr, selection_error = _select_open_pr(
            branch_prs,
            issue_number,
            author=workflow_author,
        )
        if selection_error is not None:
            return _ignored(selection_error)
        if normalized.pr_number is not None and (
            pr is None or pr.get('number') != normalized.pr_number
        ):
            return _ignored('pull request is not the open managed PR for its branch')
        if pr is None and branch_prs:
            return _ignored('the managed branch has no open managed pull request')
        remote_head_sha = _text(_mapping(pr.get('head')).get('sha')) if pr else ''
        if pr is not None and not remote_head_sha:
            return _ignored('the managed pull request has no head SHA')

        issue = client.issue(REPOSITORY, issue_number)
        if issue.get('pull_request') or issue.get('number') != issue_number:
            return _ignored('linked issue is invalid')
        pr_number = int(pr['number']) if pr is not None else None
        recent = client.recent_context(REPOSITORY, issue_number, pr_number)
        prompt = build_prompt(normalized, issue, pr, recent)
        task = PreparedTask(
            repository=REPOSITORY,
            owner=owner,
            repo=repo,
            issue_number=issue_number,
            issue_title=_text(issue.get('title')) or f'Issue #{issue_number}',
            pr_number=pr_number,
            branch=branch_for_issue(issue_number),
            base_branch=BASE_BRANCH,
            remote_head_sha=remote_head_sha or None,
            actor=normalized.actor,
            event_kind=normalized.event_kind,
            trigger_url=normalized.trigger_url,
            prompt=prompt,
        )
        return Preparation(status='run', reason='authorized', task=task)
    finally:
        if owns_client:
            client.close()


def _pr_number(pr: Mapping[str, Any]) -> int:
    value = pr.get('number')
    if not isinstance(value, int):
        raise RuntimeError('GitHub pull request response has no numeric number')
    return value


def execute_task_sync(
    task: PreparedTask,
    *,
    github: GitHubClient,
    runner: Runner,
    github_token: str,
) -> RunResult:
    """Run the agent once, revalidate immediately before push, then update the PR."""

    def refresh_pr() -> Mapping[str, Any] | None:
        workflow_author = github.authenticated_user()
        if task.pr_number is not None:
            candidate = github.pull_request(task.repository, task.pr_number)
            if not _valid_open_pr(candidate, task.issue_number, author=workflow_author):
                raise RuntimeError('The managed pull request changed state before the update')
        branch_prs = github.managed_pull_requests(
            task.repository,
            task.issue_number,
            task.owner,
        )
        pr, selection_error = _select_open_pr(
            branch_prs,
            task.issue_number,
            author=workflow_author,
        )
        if selection_error is not None:
            raise RuntimeError(selection_error)
        if task.pr_number is not None and (pr is None or pr.get('number') != task.pr_number):
            raise RuntimeError('The managed pull request changed before the update')
        if pr is None and branch_prs:
            raise RuntimeError('The managed branch has no open managed pull request')
        return pr

    def ensure_maintainer() -> None:
        # Permission can be revoked while a long coding run is in progress.
        if not github.is_maintainer(task.repository, task.actor):
            raise RuntimeError('The maintainer permission was revoked before the side effect')

    def before_push() -> None:
        ensure_maintainer()
        refresh_pr()

    ensure_maintainer()
    pr = refresh_pr()
    with tempfile.TemporaryDirectory(prefix='gemdat-mistral-') as directory:
        outcome = runner.run(
            task,
            Path(directory),
            github_token,
            before_push=before_push,
        )
    ensure_maintainer()
    pr = refresh_pr()

    if not outcome.changed:
        target = _pr_number(pr) if pr is not None else task.issue_number
        github.comment(
            task.repository,
            target,
            'Mistral Studio reviewed the authorized request but produced no changes. '
            'No new commit was pushed.',
        )
        return RunResult(
            status='no_changes',
            message='The agent produced no changes.',
            issue_number=task.issue_number,
            pr_number=_pr_number(pr) if pr is not None else None,
            pr_url=_text(pr.get('html_url')) if pr is not None else None,
            branch=task.branch,
        )

    created = False
    if pr is None:
        body = f'Closes #{task.issue_number}\n\n{marker_for_issue(task.issue_number)}\n'
        try:
            pr = github.create_pull_request(
                task.repository,
                title=f'Mistral: {task.issue_title}',
                body=body,
                branch=task.branch,
                base_branch=task.base_branch,
            )
            created = True
        except GitHubError as error:
            # Another delivery may have created the PR after our first lookup.
            if error.status != 422:
                raise
            pr = refresh_pr()
            if pr is None:
                raise

    number = _pr_number(pr)
    url = _text(pr.get('html_url'))
    if created:
        github.comment(
            task.repository,
            task.issue_number,
            f'Mistral Studio opened pull request #{number}: {url}',
        )
    else:
        source = task.trigger_url or 'an authorized event'
        github.comment(
            task.repository,
            number,
            f'Mistral Studio updated this PR from {source}.\n\nCommit: `{outcome.head_sha}`',
        )
    return RunResult(
        status='created' if created else 'updated',
        message='Pull request created.' if created else 'Pull request updated.',
        issue_number=task.issue_number,
        pr_number=number,
        pr_url=url or None,
        branch=task.branch,
    )


def execute_task_from_env(task: PreparedTask) -> RunResult:
    token = required_env('GITHUB_TOKEN')
    api_key = required_env('MISTRAL_API_KEY')
    with GitHubClient(token) as github:
        return execute_task_sync(
            task,
            github=github,
            runner=VibeRunner(api_key),
            github_token=token,
        )
