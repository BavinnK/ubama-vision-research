"""Zero-dependency CLI to check, claim, and release GitHub issues for UBAMA."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Any

REPO = "BavinnK/ubama-vision-research"
BASE_BRANCH = "main"
PROJECT_OWNER = "BavinnK"
PROJECT_NUMBER: int | None = 1
WIP_LIMIT = 1
BRANCH_REGEX = r"^(feat|fix|math|exp|test|docs|chore)/[a-z0-9]+(-[a-z0-9]+)*$"
BOARD_STATUSES = ("Backlog", "Ready", "In Progress", "In Review (PR)", "Done")
BLOCKED_STATUSES = {"In Progress", "In Review (PR)"}

PROJECT_QUERY = """
query($owner: String!, $number: Int!, $cursor: String) {
  user(login: $owner) {
    projectV2(number: $number) {
      id
      title
      fields(first: 30) {
        nodes {
          ... on ProjectV2SingleSelectField {
            id
            name
            options {
              id
              name
            }
          }
        }
      }
      items(first: 100, after: $cursor) {
        pageInfo {
          hasNextPage
          endCursor
        }
        nodes {
          id
          fieldValueByName(name: "Status") {
            ... on ProjectV2ItemFieldSingleSelectValue {
              name
              optionId
            }
          }
          content {
            ... on Issue {
              number
              url
              state
              title
              assignees(first: 10) {
                nodes {
                  login
                }
              }
            }
          }
        }
      }
    }
  }
}
"""


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with UTF-8 decoding and return the completed process."""
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {stderr}")
    return result


def get_current_user() -> str:
    """Return the authenticated GitHub login."""
    res = run_cmd(["gh", "api", "user", "--jq", ".login"])
    login = res.stdout.strip()
    if not login:
        raise RuntimeError("Could not determine authenticated GitHub user via `gh api user`.")
    return login


def get_project_number() -> int | None:
    """Resolve PROJECT_NUMBER from the module constant or UBAMA_PROJECT_NUMBER."""
    if PROJECT_NUMBER is not None:
        return PROJECT_NUMBER
    raw = os.environ.get("UBAMA_PROJECT_NUMBER", "").strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise RuntimeError(f"Invalid UBAMA_PROJECT_NUMBER={raw!r}; expected an integer.") from exc


def fetch_issue(issue_num: int) -> dict[str, Any]:
    """Fetch issue metadata from GitHub."""
    res = run_cmd(
        [
            "gh",
            "issue",
            "view",
            str(issue_num),
            "--repo",
            REPO,
            "--json",
            "number,title,state,assignees,body,url",
        ]
    )
    return json.loads(res.stdout)


def fetch_project_state(project_number: int) -> dict[str, Any]:
    """Fetch ProjectV2 ID, Status field options, and all project items."""
    items: list[dict[str, Any]] = []
    project_id: str | None = None
    status_field_id: str | None = None
    status_options: dict[str, str] = {}
    cursor: str | None = None

    while True:
        cmd = [
            "gh",
            "api",
            "graphql",
            "-f",
            f"query={PROJECT_QUERY}",
            "-f",
            f"owner={PROJECT_OWNER}",
            "-F",
            f"number={project_number}",
        ]
        if cursor is not None:
            cmd.extend(["-f", f"cursor={cursor}"])

        payload = json.loads(run_cmd(cmd).stdout)
        project = ((payload.get("data") or {}).get("user") or {}).get("projectV2")
        if not project:
            raise RuntimeError(
                f"GitHub Project #{project_number} not found under owner '{PROJECT_OWNER}'."
            )

        if project_id is None:
            project_id = project["id"]
            for field in (project.get("fields") or {}).get("nodes") or []:
                if field and field.get("name") == "Status":
                    status_field_id = field["id"]
                    status_options = {opt["name"]: opt["id"] for opt in field.get("options") or []}
                    break

        conn = project.get("items") or {}
        items.extend(conn.get("nodes") or [])
        page_info = conn.get("pageInfo") or {}
        if not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")

    if not status_field_id:
        raise RuntimeError(f"Project #{project_number} is missing a 'Status' single-select field.")

    return {
        "project_id": project_id,
        "status_field_id": status_field_id,
        "status_options": status_options,
        "items": items,
    }


def find_issue_item(project_state: dict[str, Any], issue_num: int) -> dict[str, Any] | None:
    """Find the ProjectV2 item matching issue_num."""
    for item in project_state["items"]:
        content = item.get("content") or {}
        if content.get("number") == issue_num:
            return item
    return None


def get_item_status(item: dict[str, Any] | None) -> str | None:
    """Extract the Status option name from a ProjectV2 item."""
    if not item:
        return None
    field_val = item.get("fieldValueByName") or {}
    return field_val.get("name")


def parse_branch_from_body(body: str) -> str | None:
    """Extract the branch name under `### Branch Name` from an issue body."""
    match = re.search(
        r"^###\s+Branch Name\s*\r?\n+([^\r\n#]+)",
        body or "",
        flags=re.MULTILINE | re.IGNORECASE,
    )
    if not match:
        return None
    candidate = match.group(1).strip().strip("`").strip()
    return candidate or None


def validate_branch_name(branch: str) -> None:
    """Ensure branch matches BRANCH_REGEX."""
    if not re.fullmatch(BRANCH_REGEX, branch):
        raise RuntimeError(
            f"Invalid branch name {branch!r}. Must match /{BRANCH_REGEX}/."
        )


def set_board_status(
    project_number: int,
    project_state: dict[str, Any],
    issue_url: str,
    issue_num: int,
    target_status: str,
) -> None:
    """Add issue to the Project board if needed and set its Status field."""
    if target_status not in BOARD_STATUSES:
        raise RuntimeError(f"Unknown board status {target_status!r}.")
    option_id = project_state["status_options"].get(target_status)
    if not option_id:
        raise RuntimeError(
            f"Status option {target_status!r} not found on Project #{project_number}."
        )

    item = find_issue_item(project_state, issue_num)
    if item is None:
        add_res = run_cmd(
            [
                "gh",
                "project",
                "item-add",
                str(project_number),
                "--owner",
                PROJECT_OWNER,
                "--url",
                issue_url,
                "--format",
                "json",
            ]
        )
        item_id = json.loads(add_res.stdout)["id"]
    else:
        item_id = item["id"]

    run_cmd(
        [
            "gh",
            "project",
            "item-edit",
            "--project-id",
            project_state["project_id"],
            "--id",
            item_id,
            "--field-id",
            project_state["status_field_id"],
            "--single-select-option-id",
            option_id,
        ]
    )


def check_issue(
    issue_num: int,
    current_user: str,
    project_state: dict[str, Any] | None,
) -> tuple[dict[str, Any], str | None]:
    """Validate that an issue is open, unblocked on the board, and not claimed by someone else."""
    issue = fetch_issue(issue_num)
    state = (issue.get("state") or "").upper()
    if state != "OPEN":
        raise RuntimeError(f"Issue #{issue_num} is {state} (expected OPEN).")

    assignees = [a["login"] for a in issue.get("assignees") or []]
    other_assignees = [login for login in assignees if login.lower() != current_user.lower()]
    if other_assignees:
        raise RuntimeError(
            f"Issue #{issue_num} is already assigned to {', '.join(other_assignees)}."
        )

    board_status: str | None = None
    if project_state is not None:
        item = find_issue_item(project_state, issue_num)
        board_status = get_item_status(item)
        if board_status in BLOCKED_STATUSES:
            raise RuntimeError(
                f"Issue #{issue_num} is currently '{board_status}' on the Project board."
            )

    return issue, board_status


def count_user_wip(
    project_state: dict[str, Any],
    current_user: str,
    exclude_issue_num: int,
) -> list[int]:
    """Return issue numbers currently 'In Progress' assigned to current_user."""
    active: list[int] = []
    for item in project_state["items"]:
        status = get_item_status(item)
        content = item.get("content") or {}
        number = content.get("number")
        if status != "In Progress" or not number or number == exclude_issue_num:
            continue
        if (content.get("state") or "").upper() != "OPEN":
            continue
        assignees = [
            node["login"].lower()
            for node in ((content.get("assignees") or {}).get("nodes") or [])
        ]
        if current_user.lower() in assignees:
            active.append(int(number))
    return active


def cmd_check(args: argparse.Namespace) -> int:
    """Handle `issue.py check <n>`."""
    current_user = get_current_user()
    project_num = get_project_number()
    project_state = fetch_project_state(project_num) if project_num is not None else None
    issue, board_status = check_issue(args.issue, current_user, project_state)
    status_label = board_status or "Not on board / No project configured"
    print(f"OK: Issue #{issue['number']} ({issue['title']}) is claimable [Status: {status_label}].")
    return 0


def cmd_start(args: argparse.Namespace) -> int:
    """Handle `issue.py start <n> [--branch <name>]`."""
    current_user = get_current_user()
    project_num = get_project_number()
    if project_num is None:
        raise RuntimeError(
            "PROJECT_NUMBER is not set in .github/scripts/issue.py "
            "(and UBAMA_PROJECT_NUMBER env var is unset)."
        )

    project_state = fetch_project_state(project_num)
    issue, board_status = check_issue(args.issue, current_user, project_state)

    active_wip = count_user_wip(project_state, current_user, args.issue)
    if len(active_wip) >= WIP_LIMIT:
        joined = ", ".join(f"#{n}" for n in active_wip)
        raise RuntimeError(
            f"WIP limit reached ({WIP_LIMIT}): @{current_user} already has {joined} "
            f"In Progress. Finish or run `release` before starting #{args.issue}."
        )

    if board_status == "Backlog":
        print(
            f"[WARN] Issue #{args.issue} is currently in 'Backlog' "
            "(check dependencies before work).",
            file=sys.stderr,
        )
    elif board_status is None:
        print(
            f"[WARN] Issue #{args.issue} is not on Project #{project_num} yet; adding it now.",
            file=sys.stderr,
        )

    branch = args.branch or parse_branch_from_body(issue.get("body") or "")
    if not branch:
        raise RuntimeError(
            f"Issue #{args.issue} does not specify a `### Branch Name` section; pass `--branch`."
        )
    validate_branch_name(branch)

    assignees = {a["login"].lower() for a in issue.get("assignees") or []}
    if current_user.lower() not in assignees:
        run_cmd(
            ["gh", "issue", "edit", str(args.issue), "--repo", REPO, "--add-assignee", "@me"]
        )

    set_board_status(project_num, project_state, issue["url"], args.issue, "In Progress")

    run_cmd(["git", "fetch", "origin", BASE_BRANCH])
    local_exists = (
        run_cmd(["git", "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"], check=False)
        .returncode
        == 0
    )
    if local_exists:
        run_cmd(["git", "checkout", branch])
    else:
        run_cmd(["git", "checkout", "-b", branch, f"origin/{BASE_BRANCH}"])

    print(
        f"Started issue #{args.issue} on branch '{branch}' "
        f"(assigned to @{current_user}, Project #{project_num} Status -> 'In Progress')."
    )
    return 0


def cmd_release(args: argparse.Namespace) -> int:
    """Handle `issue.py release <n>`."""
    current_user = get_current_user()
    project_num = get_project_number()
    if project_num is None:
        raise RuntimeError(
            "PROJECT_NUMBER is not set in .github/scripts/issue.py "
            "(and UBAMA_PROJECT_NUMBER env var is unset)."
        )

    issue = fetch_issue(args.issue)
    assignees = {a["login"].lower() for a in issue.get("assignees") or []}
    if current_user.lower() in assignees:
        run_cmd(
            ["gh", "issue", "edit", str(args.issue), "--repo", REPO, "--remove-assignee", "@me"]
        )
    elif assignees:
        print(
            f"[WARN] Issue #{args.issue} is not assigned to @{current_user}; skipping unassign.",
            file=sys.stderr,
        )

    project_state = fetch_project_state(project_num)
    set_board_status(project_num, project_state, issue["url"], args.issue, "Ready")
    print(f"Released issue #{args.issue} (Project #{project_num} Status -> 'Ready').")
    print(
        f"Reminder: leave a handoff comment with current branch/progress:\n"
        f'  gh issue comment {args.issue} --repo {REPO} --body "Handoff: ..."'
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="UBAMA GitHub issue-claiming and Project board workflow helper."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Check whether an issue is available to claim.")
    p_check.add_argument("issue", type=int, help="GitHub issue number.")

    p_start = sub.add_parser("start", help="Claim an issue, set In Progress, and branch from main.")
    p_start.add_argument("issue", type=int, help="GitHub issue number.")
    p_start.add_argument("--branch", default=None, help="Override branch name from issue body.")

    p_release = sub.add_parser("release", help="Unassign yourself and return issue to Ready.")
    p_release.add_argument("issue", type=int, help="GitHub issue number.")

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            return cmd_check(args)
        if args.command == "start":
            return cmd_start(args)
        if args.command == "release":
            return cmd_release(args)
        parser.error(f"Unsupported command: {args.command}")
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
