from __future__ import annotations

from worker.events import (
    branch_for_issue,
    is_maintainer,
    issue_number_from_pr,
    marker_for_issue,
    normalize_event,
    parse_command,
    protected_paths,
)
from worker.models import WebhookEvent

from tests.helpers import issue_comment, issue_opened, pull_request, review_comment


def test_maintainer_issue_opened_does_not_need_a_command() -> None:
    event, reason = normalize_event(issue_opened())
    assert reason == ''
    assert event is not None
    assert event.event_kind == 'issue_opened'
    assert event.issue_number == 7
    assert event.requires_command is False


def test_webhook_headers_are_case_insensitive() -> None:
    original = issue_opened()
    event = WebhookEvent(headers={'X-GitHub-Event': 'issues'}, body=original.body)
    normalized, reason = normalize_event(event)
    assert reason == ''
    assert normalized is not None and normalized.event_kind == 'issue_opened'


def test_command_must_be_at_the_start_and_have_a_boundary() -> None:
    assert parse_command('  /mistral fix the bug') == 'fix the bug'
    assert parse_command('/mistral') == ''
    assert parse_command('/mistral\nfix the bug') == 'fix the bug'
    assert parse_command('please /mistral fix the bug') is None
    assert parse_command('/mistralish fix the bug') is None


def test_permission_check_excludes_triage_and_read() -> None:
    assert is_maintainer({'permission': 'admin'})
    assert is_maintainer({'permission': 'write', 'role_name': 'maintain'})
    assert not is_maintainer({'permission': 'read', 'role_name': 'maintain'})
    assert not is_maintainer({'permission': 'read', 'role_name': 'triage'})
    assert not is_maintainer({'permission': 'none'})


def test_pr_comment_and_inline_review_are_normalized() -> None:
    comment, _ = normalize_event(issue_comment(is_pr=True))
    review, _ = normalize_event(review_comment())
    assert comment is not None and comment.pr_number == 11 and comment.issue_number is None
    assert (
        review is not None
        and review.pr_number == 11
        and review.event_kind == 'pr_review_comment'
    )


def test_pr_marker_must_match_the_deterministic_branch() -> None:
    pr = pull_request()
    assert issue_number_from_pr(pr) == 7
    assert marker_for_issue(7) in pr['body']
    pr['head']['ref'] = 'some-other-branch'
    assert issue_number_from_pr(pr) is None
    assert branch_for_issue(7) == 'mistral/issue-7'


def test_protected_paths_include_automation_and_instruction_files() -> None:
    assert protected_paths(['src/gemdat/trajectory.py', '.github/workflows/tests.yaml']) == [
        '.github/workflows/tests.yaml'
    ]
    assert protected_paths(['studio/README.md', 'docs/AGENTS.md', '.gitmodules']) == [
        '.gitmodules',
        'docs/AGENTS.md',
        'studio/README.md',
    ]
    assert protected_paths(['../outside', '/absolute']) == ['../outside', '/absolute']
    assert protected_paths(['config/.env', 'nested/.gh_token']) == [
        'config/.env',
        'nested/.gh_token',
    ]
