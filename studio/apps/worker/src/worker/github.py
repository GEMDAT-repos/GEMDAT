from __future__ import annotations

from typing import Any, Mapping
from urllib.parse import quote

import httpx

from worker.events import BASE_BRANCH, branch_for_issue, is_maintainer


class GitHubError(RuntimeError):
    def __init__(self, method: str, path: str, status: int, detail: str) -> None:
        self.method = method
        self.path = path
        self.status = status
        self.detail = detail
        super().__init__(f'GitHub {method} {path} returned {status}: {detail[:500]}')


class GitHubClient:
    """Small synchronous GitHub REST client; credentials never enter prompt data."""

    def __init__(self, token: str, api_url: str = 'https://api.github.com') -> None:
        self._authenticated_login: str | None = None
        self._client = httpx.Client(
            base_url=api_url,
            headers={
                'Accept': 'application/vnd.github+json',
                'Authorization': f'Bearer {token}',
                'X-GitHub-Api-Version': '2022-11-28',
            },
            timeout=30,
        )

    def __enter__(self) -> GitHubClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        payload: Mapping[str, Any] | None = None,
        allow_404: bool = False,
    ) -> Any:
        response = self._client.request(method, path, params=params, json=payload)
        if allow_404 and response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise GitHubError(method, path, response.status_code, response.text)
        return response.json() if response.content else None

    @staticmethod
    def _repo_path(repository: str, suffix: str = '') -> str:
        owner, repo = repository.split('/', 1)
        return f'/repos/{quote(owner, safe="")}/{quote(repo, safe="")}{suffix}'

    def permission(self, repository: str, username: str) -> Mapping[str, Any]:
        path = self._repo_path(
            repository,
            f'/collaborators/{quote(username, safe="")}/permission',
        )
        result = self._request('GET', path, allow_404=True)
        return result if isinstance(result, Mapping) else {}

    def is_maintainer(self, repository: str, username: str) -> bool:
        return is_maintainer(self.permission(repository, username))

    def authenticated_user(self) -> str:
        """Return the token identity used to recognize this workflow's own PRs."""

        if self._authenticated_login is None:
            result = self._request('GET', '/user')
            login = result.get('login') if isinstance(result, Mapping) else None
            if not isinstance(login, str) or not login:
                raise GitHubError('GET', '/user', 500, 'expected a user login')
            self._authenticated_login = login
        return self._authenticated_login

    def issue(self, repository: str, issue_number: int) -> Mapping[str, Any]:
        result = self._request(
            'GET',
            self._repo_path(repository, f'/issues/{issue_number}'),
        )
        if not isinstance(result, Mapping):
            raise GitHubError('GET', 'issue', 500, 'expected an object')
        return result

    def pull_request(self, repository: str, pr_number: int) -> Mapping[str, Any]:
        result = self._request(
            'GET',
            self._repo_path(repository, f'/pulls/{pr_number}'),
        )
        if not isinstance(result, Mapping):
            raise GitHubError('GET', 'pull request', 500, 'expected an object')
        return result

    def managed_pull_requests(
        self,
        repository: str,
        issue_number: int,
        owner: str,
    ) -> list[Mapping[str, Any]]:
        """Return every PR on the reserved branch so the caller can reject conflicts."""

        branch = branch_for_issue(issue_number)
        result = self._request(
            'GET',
            self._repo_path(repository, '/pulls'),
            params={
                'state': 'all',
                'head': f'{owner}:{branch}',
                'per_page': 100,
            },
        )
        if not isinstance(result, list):
            return []
        return [pr for pr in result if isinstance(pr, Mapping)]

    def recent_context(
        self,
        repository: str,
        issue_number: int,
        pr_number: int | None,
    ) -> list[Mapping[str, Any]]:
        requests: list[tuple[str, str]] = [
            ('issue_comment', f'/issues/{issue_number}/comments'),
        ]
        if pr_number is not None:
            requests.extend(
                [
                    ('pr_comment', f'/issues/{pr_number}/comments'),
                    ('pr_review', f'/pulls/{pr_number}/reviews'),
                    ('pr_review_comment', f'/pulls/{pr_number}/comments'),
                ]
            )
        context: list[Mapping[str, Any]] = []
        for kind, suffix in requests:
            result = self._request(
                'GET',
                self._repo_path(repository, suffix),
                params={'per_page': 30},
            )
            if not isinstance(result, list):
                continue
            for item in result[-10:]:
                if not isinstance(item, Mapping):
                    continue
                user = item.get('user', {})
                context.append(
                    {
                        'kind': kind,
                        'author': user.get('login') if isinstance(user, Mapping) else None,
                        'url': item.get('html_url'),
                        'body': item.get('body'),
                    }
                )
        return context[-30:]

    def create_pull_request(
        self,
        repository: str,
        *,
        title: str,
        body: str,
        branch: str,
        base_branch: str = BASE_BRANCH,
    ) -> Mapping[str, Any]:
        result = self._request(
            'POST',
            self._repo_path(repository, '/pulls'),
            payload={
                'title': title[:250],
                'body': body,
                'head': branch,
                'base': base_branch,
            },
        )
        if not isinstance(result, Mapping):
            raise GitHubError('POST', 'pull request', 500, 'expected an object')
        return result

    def comment(self, repository: str, number: int, body: str) -> None:
        self._request(
            'POST',
            self._repo_path(repository, f'/issues/{number}/comments'),
            payload={'body': body},
        )
