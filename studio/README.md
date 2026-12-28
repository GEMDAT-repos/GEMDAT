# GEMDAT Mistral Studio automation

This directory contains a standalone Mistral Studio Workflows worker. The thin dispatcher in
`.github/workflows/mistral-studio.yaml` authorizes GitHub events before calling Studio. It is
intentionally separate from the `gemdat` package and its existing CI jobs. No deployment, secret,
webhook, or other shared GitHub setting has been changed by adding these files.

## Behavior

The dispatcher and worker accept only these events for `GEMDAT-repos/GEMDAT`:

- `issues` with action `opened`;
- `issue_comment` with action `created` or `edited` (issue and PR conversation comments);
- `pull_request_review` with action `submitted` or `edited`;
- `pull_request_review_comment` with action `created` or `edited` (inline review comments).

The authorization rules are:

1. A maintainer opening a normal issue starts a run immediately.
2. Every comment/review event must start with `/mistral` (a bare `/mistral` is allowed), and its
   author must currently have **write**, **maintain**, or **admin** permission. The dispatcher
   queries GitHub's collaborator permission API before calling Studio; the worker repeats the
   check. The payload's `author_association` is not used as a substitute.
3. Bots, unsupported actions, other repositories, ordinary comments, and non-maintainer commands
   are ignored. Deleted comments are not acted on. Unauthorized events exit in Actions without a
   Studio execution.
4. Only this workflow's own PRs are updated. Correlation requires all of:
   - branch `mistral/issue-<issue-number>`;
   - hidden PR-body marker `<!-- gemdat-mistral:issue=<issue-number> -->`;
   - the canonical `GEMDAT-repos/GEMDAT` head repository, not a fork;
   - the PR author matching the dedicated GitHub token identity (`GET /user`).
   New PRs also contain `Closes #<issue-number>`. Any open PR on the reserved branch that fails
   these checks blocks the run. An existing branch without a verified managed PR head is never
   adopted, even if its name happens to match.

Examples:

```text
/mistral implement the fix and add a regression test
```

```text
/mistral address the review comment above and rerun the focused tests
```

A maintainer can approve an outside contributor's issue with the first command on that issue.
Later commands can be posted on the linked issue, PR conversation, PR review, or inline review
comment. A command on an unrelated or fork PR is ignored.

## Security and execution model

The Actions dispatcher applies the shared repository/bot/command gate and checks live GitHub
permission before calling `POST /v1/workflows/gemdat-mistral/execute`. The Studio worker repeats
authorization and fetches the issue/PR context itself. Issue and comment text is passed to Vibe as
delimited, untrusted task data.

The preparation activity is read-only and retryable. The execution activity has
`retry_policy_max_attempts=1` and is not sticky: an automatic retry must not blindly repeat an
agent run after a push may have succeeded. Immediately before pushing, the worker rechecks the
maintainer's permission, PR state/author/repository, and remote branch SHA. Pushes are never
forced. A maintainer can retry a failed run with `/mistral retry`.

Vibe runs in a temporary clone with turn, time, and price limits. The parent worker creates the PR
and posts status comments. It rejects diffs touching `.github/`, `studio/`, any `AGENTS.md`,
`.gitmodules`, or any `.env`/`.gh_token` path component. The GitHub token is not included in Vibe's
environment.

In the supplied image, a root parent allocates a locked, unique UID from `VIBE_AGENT_UID_MIN` through
`VIBE_AGENT_UID_MAX` for each complete run. The image defaults to `2000000000-2000040000`. Because
`RLIMIT_NPROC` is host-UID-wide, the worker must run on a dedicated single-tenant host/VM that
reserves this entire range. After doing that, set `VIBE_SINGLE_TENANT_UID_RANGE` to the exact configured
range; without this explicit acknowledgement, isolated runs fail closed. Every replica must also mount
the same root-owned `0700` directory from the host's local filesystem at `VIBE_HOST_COORDINATOR_DIR`.
The run slot, UID locks, and quarantines live there and are therefore shared across replicas; without
this host-shared coordinator, isolated runs fail closed. `setpriv --no-new-privs`
drops all capabilities for Vibe and every agent-side Git operation. The root parent kills every
process with that UID on exit or timeout, including `setsid` and double-forked daemons; output goes to
files rather than pipes that a daemon could hold open. The workspace is traverse-only (`0711`), and
the checkout, prompt, Vibe home, and audit directory are accessible only to that run's UID. The UID
stays locked until its workspace and artifacts have been removed. The image's PID-1 init reaps
orphaned grandchildren; any UID with processes or zombies that cannot be cleaned is quarantined and
never reused. Every cleanup, artifact-deletion, or coordinator error also writes a shared
`EMERGENCY_STOP` marker when possible and terminates the worker container so the kernel destroys its
remaining processes and locks. Replicas check this marker before allocation and during every command.
After an emergency stop, keep all replicas stopped until an operator has inspected the host, removed
any surviving processes/artifacts, and cleared the marker deliberately. Local runs without this
setting have no UID isolation and must not be used for hostile issues.

After Vibe exits, only the sandbox UID may run Git against its writable checkout. It commits and
creates a data-only Git bundle. The root parent copies the bundle, removes the tainted checkout, and
unpacks the bundle in a fresh resource-limited verification clone as the sandbox UID. A complete
`cat-file --batch-all-objects` inventory checks every historical object before root Git receives the
same signature-checked bundle. During verification only, that bundle is `0440 root:<run-uid>`; it
returns to `0600` before root cloning. The root push directory is created as `0700` before cloning
starts. Root then clones into a `--no-checkout` object store; bundle handoff does not carry tainted
Git config or hooks, root never materializes agent working-tree blobs, and local clones use
`--no-hardlinks`. The parent fetches trusted `main`, verifies branch and fast-forward ancestry, and
checks protected paths from `merge-base(main, HEAD)` so advances on `main` do not break
existing PRs. It re-verifies the head and remote SHA immediately before pushing. Root Git never
operates on the agent-writable checkout or the verification clone.

Live monitors kill a run that exceeds 8 MiB of combined stdout/stderr or 256 MiB of disk blocks owned
by its UID across `/tmp`, `/var/tmp`, and `/dev/shm`, including writes outside the workspace. Machine-
readable Git output is parsed in full and aborts on overflow; it is never tail-truncated. Artifacts
outside the workspace are removed after each sandboxed command and before the UID is released; a
cleanup failure stops the handoff. Kernel limits cap each process at 128 MiB of address space and
each run UID at 8 processes, with a validated 1 GiB aggregate cap; the parent also monitors aggregate
RSS and process count. A kernel file-size limit and complete object inventory cap individual
files/objects at 64 MiB and all historical bundle objects at 256 MiB in total. One coordinator-wide
disk/memory slot serializes coding runs across every replica sharing that coordinator, so the 1 GiB
per-run cap is also the host-wide coding-run budget; additional runs fail with a retry instruction.
The supplied runtime has a read-only cgroup filesystem,
so these are per-UID limits rather than a cgroup. Use the dedicated single-tenant host/VM and reserved
UID range described above, and a separately resource-limited container/VM for hostile public issues.

These are defense-in-depth measures, not a complete hostile-code sandbox. The parent is privileged
so it can drop UID, and Vibe still needs a Mistral API key and network access. A prompt-injected
process may attempt network exfiltration or exploit a parent/kernel vulnerability. For
public/untrusted issues, additionally run the worker in a separately isolated container/VM with a
restricted egress policy and dedicated, least-privilege credentials. Use cost alerts, branch
protection, required reviews, and human PR review as well.

## Prerequisites

- A dedicated single-tenant Linux host/VM for the worker, with no unrelated containers or processes
  using `2000000000-2000040000` (or your configured replacement range), plus a root-owned `0700`
  coordinator directory on its local filesystem mounted at the same path in every worker replica.
- A Mistral workspace with a managed Workflows deployment available on that host.
- The Mistral CLI and `uv` for local validation/deployment.
- Python 3.12+ and Git for local tests; the supplied image uses Python 3.14 and Vibe 3.2.9.
- A dedicated fine-grained GitHub token restricted to **only** `GEMDAT-repos/GEMDAT`, with:
  - Metadata: read (required for the collaborator permission check);
  - Contents: read and write (clone and push);
  - Issues: read and write (read issues and post issue/PR conversation comments);
  - Pull requests: read and write (read/create PRs).

Do not use the repository's `.gh_token` as the Studio credential. The token identity becomes the
PR author, so use a dedicated automation account/token rather than a maintainer's personal token.

## Validate locally

From `studio/apps/worker`:

```console
uv sync --extra test
uv run pytest
uv run python -c 'import mistralai.workflows as w; print(w.discover_all_workflows_in_package("worker.workflows"))'
```

The tests use fake GitHub/runner objects and do not need credentials or make network calls. The
runner tests additionally exercise real subprocess process-group cleanup.

## Deploy and connect GitHub

1. Create two workspace secrets in **Studio › Secrets**, for example `gemdat_github_token` and
   `gemdat_mistral_api_key`. Bind them to the worker deployment as `GITHUB_TOKEN` and
   `MISTRAL_API_KEY`, respectively. The latter is used by the Vibe subprocess; the Workflows
   worker's service-account authentication is separate. Restart after rotating either secret.
2. Deploy this `studio/` directory as the build context, with Dockerfile path
   `deploy/docker/Dockerfile.worker`. The included `mistral.json` declares module path `apps/worker`;
   the image command starts `worker.entrypoints.container_init`, which launches
   `worker.entrypoints.worker` and reaps orphaned grandchildren. The workflow name is `gemdat-mistral`.
   From the GEMDAT repository root, set `build_directory` to `studio`; from this
   directory, use `.`. On the dedicated host, mount one root-owned `0700` local directory (for
   example `/var/lib/gemdat-mistral/coordinator`) at the same path in every replica and set
   `VIBE_HOST_COORDINATOR_DIR` to that path. Also set
   `VIBE_SINGLE_TENANT_UID_RANGE=2000000000-2000040000` (or the exact replacement range) before
   starting it. Both settings are deliberately not built into the image.
3. Add a GitHub Actions secret named `MISTRAL_API_KEY` containing a Mistral API key allowed to
   execute the Studio workflow. Merge `.github/workflows/mistral-studio.yaml` to `main`; GitHub
   only runs workflow definitions from the default branch for these events. The Actions
   `GITHUB_TOKEN` is read-only and is used solely for the permission check.
4. Do **not** also configure a GitHub webhook for these events, or the same change could be
   delivered twice. Test an issue opened by a maintainer, an outside issue approved by a
   maintainer's `/mistral` comment, and an outside command that must be ignored. Inspect the
   Actions log and Studio execution before testing a follow-up PR review comment.

Studio execution is asynchronous. If it fails, inspect the activity logs before retrying. A maintainer
can use `/mistral retry` when the managed PR still exists. If a failure happened after a push but
before PR creation, the worker deliberately refuses to adopt that unverified branch on retry.
Inspect it first; then either remove the confirmed workflow-created branch or create the PR as the
dedicated automation identity with the required branch, marker, and `Closes #<issue-number>` body.
