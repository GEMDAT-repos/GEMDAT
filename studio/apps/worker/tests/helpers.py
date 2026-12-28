from __future__ import annotations

from copy import deepcopy
from typing import Any

from worker.events import branch_for_issue, marker_for_issue
from worker.models import WebhookEvent


def user(login: str = 'maintainer', user_type: str = 'User') -> dict[str, Any]:
    return {'login': login, 'type': user_type}


def repository() -> dict[str, Any]:
    return {
        'full_name': 'GEMDAT-repos/GEMDAT',
        'default_branch': 'main',
        'owner': {'login': 'GEMDAT-repos'},
    }


def issue(number: int = 7, **overrides: Any) -> dict[str, Any]:
    value = {
        'number': number,
        'title': 'Fix diffusion analysis',
        'body': 'The MSD calculation is wrong.',
        'state': 'open',
        'html_url': f'https://github.com/GEMDAT-repos/GEMDAT/issues/{number}',
        'user': user('author'),
    }
    value.update(overrides)
    return value


def pull_request(number: int = 11, issue_number: int = 7, **overrides: Any) -> dict[str, Any]:
    value = {
        'number': number,
        'title': 'Mistral: Fix diffusion analysis',
        'body': f'Closes #{issue_number}\n\n{marker_for_issue(issue_number)}',
        'state': 'open',
        'html_url': f'https://github.com/GEMDAT-repos/GEMDAT/pull/{number}',
        'user': user('mistral-bot', 'Bot'),
        'head': {
            'ref': branch_for_issue(issue_number),
            'sha': 'abc123',
            'repo': {'full_name': 'GEMDAT-repos/GEMDAT'},
        },
        'base': {'ref': 'main'},
    }
    value.update(overrides)
    return value


def webhook(event_type: str, body: dict[str, Any]) -> WebhookEvent:
    return WebhookEvent(
        headers={'x-github-event': event_type, 'content-type': 'application/json'},
        body=deepcopy(body),
        raw_body='{}',
    )


def issue_opened(*, author: str = 'maintainer', actor_type: str = 'User') -> WebhookEvent:
    return webhook(
        'issues',
        {
            'action': 'opened',
            'repository': repository(),
            'sender': user(author, actor_type),
            'issue': issue(user=user(author, actor_type)),
        },
    )


def issue_comment(
    body: str = '/mistral fix it',
    *,
    author: str = 'maintainer',
    actor_type: str = 'User',
    is_pr: bool = False,
    action: str = 'created',
) -> WebhookEvent:
    issue_value = issue(number=11 if is_pr else 7)
    if is_pr:
        issue_value['pull_request'] = {'url': 'https://api.github.com/pulls/11'}
    return webhook(
        'issue_comment',
        {
            'action': action,
            'repository': repository(),
            'sender': user(author, actor_type),
            'issue': issue_value,
            'comment': {
                'body': body,
                'html_url': 'https://github.com/GEMDAT-repos/GEMDAT/issues/7#issuecomment-1',
                'user': user(author, actor_type),
            },
        },
    )


def review_comment(
    body: str = '/mistral address this',
    *,
    author: str = 'maintainer',
    event_type: str = 'pull_request_review_comment',
) -> WebhookEvent:
    comment = {
        'body': body,
        'html_url': 'https://github.com/GEMDAT-repos/GEMDAT/pull/11#discussion-1',
        'user': user(author),
    }
    body_value = {
        'action': 'created' if event_type.endswith('comment') else 'submitted',
        'repository': repository(),
        'sender': user(author),
        'pull_request': pull_request(),
    }
    if event_type == 'pull_request_review':
        body_value['review'] = comment
    else:
        body_value['comment'] = comment
    return webhook(event_type, body_value)
