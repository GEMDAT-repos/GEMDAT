from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from worker.events import REPOSITORY, event_ignore_reason, is_maintainer, normalize_event
from worker.models import WebhookEvent

MISTRAL_API_URL = 'https://api.mistral.ai'
GITHUB_API_URL = 'https://api.github.com'


def _request_json(
    url: str,
    token: str,
    *,
    payload: Mapping[str, Any] | None = None,
) -> Any:
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(
        url,
        data=body,
        headers={
            'Accept': 'application/vnd.github+json',
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json',
            'User-Agent': 'gemdat-mistral-dispatcher',
            'X-GitHub-Api-Version': '2022-11-28',
        },
        method='POST' if body is not None else 'GET',
    )
    try:
        with urlopen(request, timeout=30) as response:
            content = response.read()
    except HTTPError as error:
        if error.code == 404 and 'api.github.com' in url:
            return None
        detail = error.read(500).decode(errors='replace')
        raise RuntimeError(f'HTTP {error.code} from {url}: {detail}') from error
    return json.loads(content) if content else None


def webhook_input(event_name: str, raw_body: str) -> dict[str, Any]:
    """Convert an Actions event file to Studio's complete-webhook input shape."""

    body = json.loads(raw_body)
    if not isinstance(body, dict):
        raise ValueError('GitHub event payload is not an object')
    return {
        'method': 'POST',
        'headers': {
            'content-type': 'application/json',
            'x-github-event': event_name,
        },
        'query_params': {},
        'body': body,
        'raw_body': raw_body,
    }


def dispatch(
    event_name: str,
    raw_body: str,
    *,
    github_token: str,
    mistral_token: str,
    workflow_name: str = 'gemdat-mistral',
) -> str:
    """Return an ignored reason or submit an authorized event to Studio."""

    event = WebhookEvent(
        headers={'x-github-event': event_name},
        body=json.loads(raw_body),
        raw_body=raw_body,
    )
    normalized, reason = normalize_event(event)
    if normalized is None:
        return f'ignored: {reason}'
    reason = event_ignore_reason(normalized)
    if reason is not None:
        return f'ignored: {reason}'
    if not github_token:
        raise RuntimeError('GITHUB_TOKEN is required for an authorized event')

    permission_url = (
        f'{GITHUB_API_URL}/repos/{REPOSITORY}/collaborators/'
        f'{quote(normalized.actor, safe="")}/permission'
    )
    permission = _request_json(permission_url, github_token)
    if not isinstance(permission, Mapping) or not is_maintainer(permission):
        return 'ignored: actor does not have write, maintain, or admin permission'
    if not mistral_token:
        raise RuntimeError('MISTRAL_API_KEY is required for an authorized event')

    response = _request_json(
        f'{MISTRAL_API_URL}/v1/workflows/{quote(workflow_name, safe="")}/execute',
        mistral_token,
        payload={'input': webhook_input(event_name, raw_body)},
    )
    execution_id = response.get('execution_id') if isinstance(response, Mapping) else None
    return f'dispatched: {execution_id or "Studio accepted the execution"}'


def main() -> int:
    raw_body = Path(os.environ['GITHUB_EVENT_PATH']).read_text(encoding='utf-8')
    result = dispatch(
        os.environ['GITHUB_EVENT_NAME'],
        raw_body,
        github_token=os.environ.get('GITHUB_TOKEN', ''),
        mistral_token=os.environ.get('MISTRAL_API_KEY', ''),
        workflow_name=os.environ.get('MISTRAL_WORKFLOW_NAME', 'gemdat-mistral'),
    )
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
