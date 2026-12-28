from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class WebhookEvent(BaseModel):
    """The complete HTTP request delivered by a Mistral Studio GitHub webhook."""

    method: str = 'POST'
    headers: dict[str, str] = Field(default_factory=dict)
    query_params: dict[str, str] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    raw_body: str | None = None

    @field_validator('headers', mode='before')
    @classmethod
    def lowercase_headers(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key).lower(): item for key, item in value.items()}
        return value

    def header(self, name: str) -> str:
        return self.headers.get(name.lower(), '')


class PreparedTask(BaseModel):
    """An authorized event with all context needed by the coding activity."""

    repository: str
    owner: str
    repo: str
    issue_number: int
    issue_title: str
    pr_number: int | None
    branch: str
    base_branch: str
    remote_head_sha: str | None = None
    actor: str
    event_kind: str
    trigger_url: str
    prompt: str


class Preparation(BaseModel):
    status: str
    reason: str
    task: PreparedTask | None = None


class RunResult(BaseModel):
    status: str
    message: str
    issue_number: int
    pr_number: int | None = None
    pr_url: str | None = None
    branch: str
