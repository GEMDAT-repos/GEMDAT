from __future__ import annotations

import json
from typing import Any, Mapping

import pytest
from worker import dispatch as dispatcher

from tests.helpers import issue_comment, issue_opened


def raw(event: Any) -> str:
    return json.dumps(event.body)


def test_dispatcher_does_not_call_studio_for_an_ordinary_comment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def fake_request(url: str, token: str, *, payload: Mapping[str, Any] | None = None) -> Any:
        calls.append(url)
        return {}

    monkeypatch.setattr(dispatcher, '_request_json', fake_request)
    result = dispatcher.dispatch(
        'issue_comment',
        raw(issue_comment('ordinary comment')),
        github_token='github',
        mistral_token='mistral',
    )
    assert result.startswith('ignored:')
    assert calls == []


def test_dispatcher_checks_permission_before_calling_studio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Mapping[str, Any] | None]] = []

    def fake_request(url: str, token: str, *, payload: Mapping[str, Any] | None = None) -> Any:
        calls.append((url, payload))
        if 'api.github.com' in url:
            return {'permission': 'read', 'role_name': 'triage'}
        return {'execution_id': 'execution-1'}

    monkeypatch.setattr(dispatcher, '_request_json', fake_request)
    result = dispatcher.dispatch(
        'issues',
        raw(issue_opened(author='outside')),
        github_token='github',
        mistral_token='mistral',
    )
    assert result.startswith('ignored:')
    assert len(calls) == 1
    assert 'api.github.com' in calls[0][0]


def test_dispatcher_submits_the_complete_event_for_a_maintainer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Mapping[str, Any] | None]] = []

    def fake_request(url: str, token: str, *, payload: Mapping[str, Any] | None = None) -> Any:
        calls.append((url, payload))
        if 'api.github.com' in url:
            return {'permission': 'write', 'role_name': 'maintain'}
        return {'execution_id': 'execution-1'}

    monkeypatch.setattr(dispatcher, '_request_json', fake_request)
    result = dispatcher.dispatch(
        'issues',
        raw(issue_opened()),
        github_token='github',
        mistral_token='mistral',
    )
    assert result == 'dispatched: execution-1'
    assert len(calls) == 2
    payload = calls[1][1]
    assert payload is not None
    event_input = payload['input']
    assert event_input['headers']['x-github-event'] == 'issues'
    assert event_input['body']['issue']['number'] == 7
