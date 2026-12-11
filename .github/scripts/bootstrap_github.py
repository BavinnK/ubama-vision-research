"""Idempotent one-shot bootstrapper for GitHub labels, Project board, and Phase 1 issues."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

REPO = "BavinnK/ubama-vision-research"
PROJECT_OWNER = "BavinnK"
PROJECT_TITLE = "UBAMA Phase 1 Research Board"

LABELS: tuple[tuple[str, str, str], ...] = (
    ("milestone-1", "1D76DB", "Milestone 1: Datasets and shared evaluation harness"),
    ("milestone-2", "0E8A16", "Milestone 2: Baseline methods (M1-M3)"),
    ("milestone-3", "5319E7", "Milestone 3: UBAMA mathematical bounds and core pipeline"),
    ("milestone-4", "D93F0B", "Milestone 4: Cross-method benchmarks and ablation study"),
    ("phase-2", "006B75", "Phase 2: Bare-metal STM32H723ZGT6 & PLC integration"),
    ("math", "FBCA04", "Mathematical derivations and interval bound proofs"),
    ("baselines", "BFD4F2", "M1 Hu, M2 Zernike, and M3 MCUNet baselines"),
    ("ubama", "C2E0C6", "UBAMA proposed algorithm modules"),
    ("benchmarks", "F9D0C4", "Evaluation metrics, timing, and ablation experiments"),
    ("testing", "BFDADC", "Unit and numerical fuzz verification tests"),
    ("priority: P0", "B60205", "Critical path / blocking task"),
    ("priority: P1", "E99695", "Core Phase 1 task"),
    ("task", "0075CA", "Scoped research or engineering task"),
)

BOARD_OPTIONS: tuple[tuple[str, str, str], ...] = (
    ("Backlog", "GRAY", "Blocked by upstream dependencies or not yet scheduled"),
    ("Ready", "BLUE", "Unblocked and ready to be claimed"),
    ("In Progress", "YELLOW", "Actively claimed on a feature branch"),
    ("In Review (PR)", "PURPLE", "Pull Request opened against main"),
    ("Done", "GREEN", "Merged into main and verified"),
)

PROJECT_FIELDS_QUERY = """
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
            }
          }
          content {
            ... on Issue {
              number
              title
            }
          }
        }
      }
    }
  }
}
"""

UPDATE_STATUS_MUTATION = """
mutation(
  $fieldId: ID!,
  $options: [ProjectV2SingleSelectFieldOptionInput!]!
) {
  updateProjectV2Field(
    input: {
      fieldId: $fieldId,
      singleSelectOptions: $options
    }
  ) {
    projectV2Field {
      ... on ProjectV2SingleSelectField {
        id
        options {
          id
          name
        }
      }
    }
  }
}
"""


@dataclass(frozen=True)
class IssueSpec:
    """Declarative specification for one Phase 1 backlog issue."""

    task_id: str
    milestone: str
    title: str
    owner: str
    labels: tuple[str, ...]
    depends_on: str
    branch_name: str
    owned_paths: tuple[str, ...]
    initial_status: str
    goal: str
    references: tuple[str, ...]
    acceptance: tuple[str, ...]


ISSUES: tuple[IssueSpec, ...] = (
    IssueSpec(
        task_id="P1-01",
        milestone="Milestone 1: Datasets",
        title="[P1-01] Implement dataset loaders and synthetic perturbation generator",
        owner="BavinnK",
        labels=("task", "milestone-1", "priority: P0"),
        depends_on="None",
        branch_name="feat/01-dataset-preparation",
        owned_paths=(
            "phase1_python/src/01_dataset_preparation.py",
            "phase1_python/tests/test_01_datasets.py",
        ),
        initial_status="Ready",
        goal=(
            "Implement deterministic dataset loaders for Mendeley 2D Geometric Shapes and "
            "MPEG-7 CE-Shape-1, plus the controlled synthetic perturbation generator covering "
            "shape, color, size, rotation, illumination, noise, partial occlusion, motion blur, "
            "and image resolution."
        ),
        references=("docs/PROJECT_SPEC.md (Sections 3, 5, 6)", "docs/DECISIONS.md"),
        acceptance=(
            "Deterministic seeded train/val/test split generation with zero leakage",
            "Unit tests verify synthetic perturbations, resolution scaling, and schema contracts",
            "No raw datasets or image folders committed to git",
        ),
    ),
    IssueSpec(
        task_id="P1-02",
        milestone="Milestone 1: Datasets",
        title="[P1-02] Build shared 13-metric evaluation and confidence-interval harness",
        owner="Natheerjaff",
        labels=("task", "milestone-1", "benchmarks", "priority: P0"),
        depends_on="None",
        branch_name="feat/eval-metrics-harness",
        owned_paths=(
            "phase1_python/src/metrics.py",
            "phase1_python/tests/test_metrics.py",
        ),
        initial_status="Ready",
        goal=(
            "Implement a shared evaluation harness computing Accuracy, Precision, Recall, "
            "F1-score, ms/image latency, op-count/Big-O hooks, memory footprint (KB/MB), "
            "rejection rate, resolution scalability, and robustness curves with confidence "
            "intervals across M1-M4."
        ),
        references=("docs/PROJECT_SPEC.md (Section 6)", "docs/DECISIONS.md"),
        acceptance=(
            "Unit tests verify metric calculations, bootstrap/normal CIs, and rejection handling",
            "Desktop Python timing metadata is explicitly labeled as non-embedded",
        ),
    ),
    IssueSpec(
        task_id="P1-03",
        milestone="Milestone 2: Baselines (M1-M3)",
        title="[P1-03] Implement M1 baseline: Hu Moment Invariants",
        owner="Natheerjaff",
        labels=("task", "milestone-2", "baselines", "priority: P1"),
        depends_on="P1-01, P1-02",
        branch_name="feat/02-hu-moments",
        owned_paths=(
            "phase1_python/src/02_hu_moments.py",
            "phase1_python/tests/test_02_hu_moments.py",
        ),
        initial_status="Backlog",
        goal="Implement and evaluate the classical Hu Moment Invariants baseline (M1).",
        references=("docs/PROJECT_SPEC.md (Sections 2, 5, 6)",),
        acceptance=(
            "Integrates with dataset loader and shared evaluation harness",
            "Unit tests verify scale/rotation/translation invariance on synthetic shapes",
        ),
    ),
    IssueSpec(
        task_id="P1-04",
        milestone="Milestone 2: Baselines (M1-M3)",
        title="[P1-04] Implement M2 baseline: Zernike Moments (LUT-ready)",
        owner="Natheerjaff",
        labels=("task", "milestone-2", "baselines", "priority: P1"),
        depends_on="P1-01, P1-02",
        branch_name="feat/03-zernike-moments",
        owned_paths=(
            "phase1_python/src/03_zernike_moments.py",
            "phase1_python/tests/test_03_zernike_moments.py",
        ),
        initial_status="Backlog",
        goal=(
            "Implement and evaluate the orthogonal Zernike Moments baseline (M2) with LUT support."
        ),
        references=("docs/PROJECT_SPEC.md (Sections 2, 5, 6)",),
        acceptance=(
            "Precomputed radial polynomial / LUT support benchmarked under identical splits",
            "Unit tests verify rotation invariance and LUT consistency",
        ),
    ),
    IssueSpec(
        task_id="P1-05",
        milestone="Milestone 2: Baselines (M1-M3)",
        title="[P1-05] Implement M3 baseline: MCUNet training and evaluation",
        owner="Natheerjaff",
        labels=("task", "milestone-2", "baselines", "priority: P1"),
        depends_on="P1-01, P1-02",
        branch_name="feat/04-mcunet",
        owned_paths=(
            "phase1_python/src/04_mcunet.py",
            "phase1_python/tests/test_04_mcunet.py",
        ),
        initial_status="Backlog",
        goal="Implement PyTorch MCUNet training and evaluation pipeline for baseline M3.",
        references=("docs/PROJECT_SPEC.md (Sections 2, 4, 5, 6)",),
        acceptance=(
            "Deterministic seeded training/eval wrapper using shared metrics harness",
            "Unit tests validate forward pass, parameter/MAC accounting, and no committed weights",
        ),
    ),
    IssueSpec(
        task_id="P1-06",
        milestone="Milestone 3: UBAMA Math & Core",
        title="[P1-06] Derive analytical UBAMA interval bounds and early-exit proofs",
        owner="BavinnK",
        labels=("task", "milestone-3", "math", "ubama", "priority: P0"),
        depends_on="None",
        branch_name="math/ubama-interval-bounds",
        owned_paths=("docs/UBAMA_MATH.md", "docs/DECISIONS.md"),
        initial_status="Ready",
        goal=(
            "Derive closed-form interval bounds in docs/UBAMA_MATH.md for pixel membership "
            "[B-, B+], raw/central moments, scale/rotation-invariant descriptors, adaptive "
            "refinement cost criterion, and bound-based classification/early-exit rules."
        ),
        references=("docs/UBAMA_MATH.md", "docs/PROJECT_SPEC.md", "AGENTS.md (Section 5)"),
        acceptance=(
            "All 5 sections of docs/UBAMA_MATH.md completed without naive min/max substitution",
            "Design assumptions and deterministic budget choices logged in docs/DECISIONS.md",
        ),
    ),
    IssueSpec(
        task_id="P1-07",
        milestone="Milestone 3: UBAMA Math & Core",
        title="[P1-07] Implement uncertainty-aware bounded segmentation",
        owner="BavinnK",
        labels=("task", "milestone-3", "ubama", "priority: P1"),
        depends_on="P1-01, P1-06",
        branch_name="feat/05-ubama-segmentation",
        owned_paths=(
            "phase1_python/src/05_ubama_segmentation.py",
            "phase1_python/tests/test_05_ubama_segmentation.py",
        ),
        initial_status="Backlog",
        goal=(
            "Implement deterministic uncertainty-aware segmentation producing lower and upper "
            "pixel membership bounds [B-, B+] per docs/UBAMA_MATH.md."
        ),
        references=("docs/UBAMA_MATH.md (Section 1)", "docs/PROJECT_SPEC.md (Section 5)"),
        acceptance=(
            "Output satisfies 0 <= B- <= B+ <= 1 everywhere on clean and perturbed images",
            "Unit tests verify edge cases (uniform, noisy, low-contrast, occluded inputs)",
        ),
    ),
    IssueSpec(
        task_id="P1-08",
        milestone="Milestone 3: UBAMA Math & Core",
        title=(
            "[P1-08] Implement bounded raw/central moments with incremental updates and fuzz tests"
        ),
        owner="BavinnK",
        labels=("task", "milestone-3", "math", "ubama", "testing", "priority: P0"),
        depends_on="P1-06, P1-07",
        branch_name="feat/06-ubama-bounded-moments",
        owned_paths=(
            "phase1_python/src/06_ubama_bounded_moments.py",
            "phase1_python/tests/test_06_ubama_bounded_moments.py",
        ),
        initial_status="Backlog",
        goal=(
            "Implement analytical interval bounds for raw and central moments alongside "
            "incremental region-update formulas derived in docs/UBAMA_MATH.md."
        ),
        references=("docs/UBAMA_MATH.md (Section 2)", "AGENTS.md (Section 5)"),
        acceptance=(
            "Numerical fuzz tests over random pixel masks inside [B-, B+] show 0 bound violations",
            "Incremental updates match full-frame recomputation within floating-point tolerance",
        ),
    ),
    IssueSpec(
        task_id="P1-09",
        milestone="Milestone 3: UBAMA Math & Core",
        title=(
            "[P1-09] Implement bounded scale- and rotation-invariant descriptors with fuzz tests"
        ),
        owner="BavinnK",
        labels=("task", "milestone-3", "math", "ubama", "testing", "priority: P0"),
        depends_on="P1-06, P1-08",
        branch_name="feat/07-ubama-invariant-features",
        owned_paths=(
            "phase1_python/src/07_ubama_invariant_features.py",
            "phase1_python/tests/test_07_ubama_invariant_features.py",
        ),
        initial_status="Backlog",
        goal=(
            "Implement bounded scale-normalized and rotation-invariant descriptors derived in "
            "docs/UBAMA_MATH.md without naive min/max substitution."
        ),
        references=("docs/UBAMA_MATH.md (Section 3)", "AGENTS.md (Section 5)"),
        acceptance=(
            "Numerical fuzz tests over random masks in [B-, B+] verify 0 bound violations",
            "Zero-uncertainty degenerate case (B- == B+) matches exact classical descriptor values",
        ),
    ),
    IssueSpec(
        task_id="P1-10",
        milestone="Milestone 3: UBAMA Math & Core",
        title="[P1-10] Implement cost-aware adaptive region refinement with deterministic budget",
        owner="BavinnK",
        labels=("task", "milestone-3", "ubama", "priority: P1"),
        depends_on="P1-08, P1-09",
        branch_name="feat/08-ubama-adaptive-refinement",
        owned_paths=(
            "phase1_python/src/08_ubama_adaptive_refinement.py",
            "phase1_python/tests/test_08_ubama_adaptive_refinement.py",
        ),
        initial_status="Backlog",
        goal=(
            "Implement adaptive uncertainty-region selection and local refinement with a "
            "strictly capped deterministic iteration budget suitable for C porting."
        ),
        references=("docs/UBAMA_MATH.md (Section 4)", "AGENTS.md (Section 6)"),
        acceptance=(
            "Monotonic contraction of interval widths across refinement steps verified in tests",
            "Iteration budget cap is strictly respected and deterministic across runs",
        ),
    ),
    IssueSpec(
        task_id="P1-11",
        milestone="Milestone 3: UBAMA Math & Core",
        title="[P1-11] Implement bound-based early-exit classifier and safe rejection",
        owner="BavinnK",
        labels=("task", "milestone-3", "ubama", "priority: P1"),
        depends_on="P1-09, P1-10",
        branch_name="feat/09-ubama-classifier",
        owned_paths=(
            "phase1_python/src/09_ubama_classifier.py",
            "phase1_python/tests/test_09_ubama_classifier.py",
        ),
        initial_status="Backlog",
        goal=(
            "Implement interval-separation classifier with certified early-exit termination and "
            "safe rejection under unresolvable ambiguity."
        ),
        references=("docs/UBAMA_MATH.md (Section 5)", "docs/PROJECT_SPEC.md (Sections 5, 6)"),
        acceptance=(
            "Unit tests verify early-exit certificate, overlap tie-breaking, and rejection rate",
            "Deterministic decision rule with zero dynamic/unbounded memory allocations",
        ),
    ),
    IssueSpec(
        task_id="P1-12",
        milestone="Milestone 3: UBAMA Math & Core",
        title="[P1-12] Integrate deterministic end-to-end UBAMA pipeline (C-port ready)",
        owner="BavinnK",
        labels=("task", "milestone-3", "ubama", "testing", "priority: P1"),
        depends_on="P1-07 to P1-11",
        branch_name="feat/10-ubama-complete",
        owned_paths=(
            "phase1_python/src/10_ubama_complete.py",
            "phase1_python/tests/test_10_ubama_complete.py",
        ),
        initial_status="Backlog",
        goal=(
            "Integrate segmentation, bounded moments, invariants, adaptive refinement, and "
            "early-exit classification into a modular, C-port-ready UBAMA pipeline (M4)."
        ),
        references=("docs/PROJECT_SPEC.md (Sections 5, 8)", "AGENTS.md (Section 6)"),
        acceptance=(
            "End-to-end integration tests pass on synthetic and real dataset samples",
            "Pipeline exposes clean modular boundaries and deterministic bounded iteration counts",
        ),
    ),
    IssueSpec(
        task_id="P1-13",
        milestone="Milestone 4: Benchmarks & Ablation",
        title="[P1-13] Run full M1-M4 identical-condition benchmark comparison",
        owner="Natheerjaff",
        labels=("task", "milestone-4", "benchmarks", "priority: P1"),
        depends_on="P1-03 to P1-05, P1-12",
        branch_name="exp/11-performance-comparison",
        owned_paths=(
            "phase1_python/src/11_performance_comparison.py",
            "phase1_python/tests/test_11_performance_comparison.py",
        ),
        initial_status="Backlog",
        goal=(
            "Execute identical-condition benchmark comparison across M1 (Hu), M2 (Zernike), "
            "M3 (MCUNet), and M4 (UBAMA) across all 3 datasets and robustness perturbations."
        ),
        references=("docs/PROJECT_SPEC.md (Sections 2, 3, 6)",),
        acceptance=(
            "Generates all 13 metrics and robustness curves with confidence intervals",
            "Unit/smoke tests verify benchmark pipeline reproducibility and output schemas",
        ),
    ),
    IssueSpec(
        task_id="P1-14",
        milestone="Milestone 4: Benchmarks & Ablation",
        title="[P1-14] Run progressive UBAMA ablation study (Baseline -> V1 -> V2 -> Full)",
        owner="BavinnK",
        labels=("task", "milestone-4", "benchmarks", "ubama", "priority: P1"),
        depends_on="P1-12",
        branch_name="exp/12-ablation-study",
        owned_paths=(
            "phase1_python/src/12_ablation_study.py",
            "phase1_python/tests/test_12_ablation_study.py",
        ),
        initial_status="Backlog",
        goal=(
            "Run progressive ablation study isolating conventional baseline, pixel uncertainty "
            "bounds, bounded invariant descriptors, adaptive local refinement, and full UBAMA."
        ),
        references=("docs/PROJECT_SPEC.md (Section 7)",),
        acceptance=(
            "Produces paired comparison tables and plots across ablation stages",
            "Unit/smoke tests verify configuration isolation and result schema",
        ),
    ),
)


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a subprocess with UTF-8 decoding."""
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and res.returncode != 0:
        err = res.stderr.strip() or res.stdout.strip()
        raise RuntimeError(f"Command failed ({' '.join(cmd)}): {err}")
    return res


def format_issue_body(spec: IssueSpec) -> str:
    """Render an IssueSpec into the Task template markdown format."""
    refs = "\n".join(f"- {r}" for r in spec.references)
    paths = "\n".join(f"- {p}" for p in spec.owned_paths)
    criteria = "\n".join(f"- [ ] {c}" for c in spec.acceptance)
    return (
        f"### Task ID\n\n{spec.task_id}\n\n"
        f"### Milestone\n\n{spec.milestone}\n\n"
        f"### Goal\n\n{spec.goal}\n\n"
        f"### Spec / Math References\n\n{refs}\n\n"
        f"### Owned Paths\n\n{paths}\n\n"
        f"### Depends On\n\n{spec.depends_on}\n\n"
        f"### Branch Name\n\n{spec.branch_name}\n\n"
        f"### Acceptance & Verification Criteria\n\n{criteria}\n"
    )


def ensure_labels(dry_run: bool) -> None:
    """Create or update all required repository labels."""
    print("=== Labels (13) ===")
    for name, color, desc in LABELS:
        if dry_run:
            print(f"[DRY-RUN] label upsert: {name!r} (#{color}) - {desc}")
        else:
            run_cmd(
                [
                    "gh",
                    "label",
                    "create",
                    name,
                    "--repo",
                    REPO,
                    "--color",
                    color,
                    "--description",
                    desc,
                    "--force",
                ]
            )
            print(f"[OK] label: {name}")


def fetch_project_metadata(project_number: int) -> dict[str, Any]:
    """Query ProjectV2 ID, Status field options, and existing items."""
    items: list[dict[str, Any]] = []
    project_id = ""
    status_field_id = ""
    status_options: list[dict[str, str]] = []
    cursor: str | None = None

    while True:
        cmd = [
            "gh",
            "api",
            "graphql",
            "-f",
            f"query={PROJECT_FIELDS_QUERY}",
            "-f",
            f"owner={PROJECT_OWNER}",
            "-F",
            f"number={project_number}",
        ]
        if cursor is not None:
            cmd.extend(["-f", f"cursor={cursor}"])
        data = json.loads(run_cmd(cmd).stdout)
        project = ((data.get("data") or {}).get("user") or {}).get("projectV2")
        if not project:
            raise RuntimeError(f"Failed to load Project #{project_number}.")
        if not project_id:
            project_id = project["id"]
            for field in (project.get("fields") or {}).get("nodes") or []:
                if field and field.get("name") == "Status":
                    status_field_id = field["id"]
                    status_options = field.get("options") or []
                    break
        conn = project.get("items") or {}
        items.extend(conn.get("nodes") or [])
        page_info = conn.get("pageInfo") or {}
        if not page_info.get("hasNextPage"):
            break
        cursor = page_info.get("endCursor")

    return {
        "project_id": project_id,
        "status_field_id": status_field_id,
        "status_options": status_options,
        "items": items,
    }


def ensure_project(dry_run: bool) -> tuple[int | None, dict[str, Any] | None]:
    """Create/reuse the GitHub Project board, link it, and configure the 5 Status options."""
    print("\n=== GitHub Project Board ===")
    existing = json.loads(
        run_cmd(
            [
                "gh",
                "project",
                "list",
                "--owner",
                PROJECT_OWNER,
                "--limit",
                "50",
                "--format",
                "json",
            ]
        ).stdout
    )
    matched = next(
        (p for p in existing.get("projects", []) if p.get("title") == PROJECT_TITLE),
        None,
    )

    if dry_run:
        if matched:
            print(f"[DRY-RUN] reuse existing project #{matched['number']}: {PROJECT_TITLE!r}")
        else:
            print(f"[DRY-RUN] create project {PROJECT_TITLE!r} under owner {PROJECT_OWNER!r}")
        print(f"[DRY-RUN] link project to {REPO}")
        opt_names = ", ".join(name for name, _, _ in BOARD_OPTIONS)
        print(f"[DRY-RUN] ensure Status options: [{opt_names}]")
        return (matched["number"] if matched else None), None

    if matched:
        project_number = int(matched["number"])
        print(f"[OK] reusing project #{project_number}: {PROJECT_TITLE}")
    else:
        created = json.loads(
            run_cmd(
                [
                    "gh",
                    "project",
                    "create",
                    "--owner",
                    PROJECT_OWNER,
                    "--title",
                    PROJECT_TITLE,
                    "--format",
                    "json",
                ]
            ).stdout
        )
        project_number = int(created["number"])
        print(f"[OK] created project #{project_number}: {PROJECT_TITLE}")

    link_res = run_cmd(
        [
            "gh",
            "project",
            "link",
            str(project_number),
            "--owner",
            PROJECT_OWNER,
            "--repo",
            REPO,
        ],
        check=False,
    )
    if link_res.returncode == 0:
        print(f"[OK] linked project #{project_number} to {REPO}")
    else:
        msg = (link_res.stderr or link_res.stdout).strip()
        if "already" in msg.lower():
            print(f"[OK] project #{project_number} already linked to {REPO}")
        else:
            raise RuntimeError(f"Failed to link project #{project_number}: {msg}")

    meta = fetch_project_metadata(project_number)
    if not meta["status_field_id"]:
        raise RuntimeError(f"Project #{project_number} does not have a Status field.")

    current_names = [opt["name"] for opt in meta["status_options"]]
    desired_names = [name for name, _, _ in BOARD_OPTIONS]
    if current_names != desired_names:
        options_payload = [
            {"name": name, "color": color, "description": desc}
            for name, color, desc in BOARD_OPTIONS
        ]
        gql_input = {
            "fieldId": meta["status_field_id"],
            "options": options_payload,
        }
        proc = subprocess.run(
            ["gh", "api", "graphql", "--input", "-"],
            input=json.dumps({"query": UPDATE_STATUS_MUTATION, "variables": gql_input}),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed updating Status options: {proc.stderr or proc.stdout}")
        updated = json.loads(proc.stdout)
        if updated.get("errors"):
            raise RuntimeError(f"GraphQL errors updating Status options: {updated['errors']}")
        meta = fetch_project_metadata(project_number)
        print(f"[OK] updated Status options to {desired_names}")
    else:
        print(f"[OK] Status options already match {desired_names}")

    print(f"PROJECT_NUMBER={project_number}")
    return project_number, meta


def ensure_issues(
    dry_run: bool,
    project_number: int | None,
    meta: dict[str, Any] | None,
) -> None:
    """Create missing Phase 1 issues, assign owners, and set initial board statuses."""
    print("\n=== Phase 1 Issues (14) ===")
    existing_issues = json.loads(
        run_cmd(
            [
                "gh",
                "issue",
                "list",
                "--repo",
                REPO,
                "--state",
                "all",
                "--limit",
                "200",
                "--json",
                "number,title,url",
            ]
        ).stdout
    )
    by_title = {item["title"]: item for item in existing_issues}

    option_by_name: dict[str, str] = {}
    board_item_by_num: dict[int, dict[str, Any]] = {}
    if meta is not None:
        option_by_name = {opt["name"]: opt["id"] for opt in meta["status_options"]}
        for item in meta["items"]:
            content = item.get("content") or {}
            if content.get("number"):
                board_item_by_num[int(content["number"])] = item

    for spec in ISSUES:
        if dry_run:
            exists_tag = "SKIP-CREATE (exists)" if spec.title in by_title else "CREATE"
            print(
                f"[DRY-RUN] {exists_tag} {spec.task_id}: {spec.title}\n"
                f"          owner={spec.owner} | status={spec.initial_status} | "
                f"branch={spec.branch_name} | depends={spec.depends_on}\n"
                f"          labels={list(spec.labels)}\n"
                f"          owned_paths={list(spec.owned_paths)}"
            )
            continue

        if spec.title in by_title:
            issue_info = by_title[spec.title]
            issue_num = int(issue_info["number"])
            issue_url = issue_info["url"]
            print(f"[SKIP] #{issue_num} already exists: {spec.title}")
        else:
            body = format_issue_body(spec)
            cmd = [
                "gh",
                "issue",
                "create",
                "--repo",
                REPO,
                "--title",
                spec.title,
                "--body",
                body,
                "--assignee",
                spec.owner,
            ]
            for label in spec.labels:
                cmd.extend(["--label", label])
            created_url = run_cmd(cmd).stdout.strip().splitlines()[-1]
            issue_num = int(created_url.rstrip("/").split("/")[-1])
            issue_url = created_url
            print(f"[OK] created #{issue_num} ({spec.owner}): {spec.title}")

        assert project_number is not None and meta is not None
        board_item = board_item_by_num.get(issue_num)
        if board_item is None:
            added = json.loads(
                run_cmd(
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
                ).stdout
            )
            item_id = added["id"]
            current_status = None
        else:
            item_id = board_item["id"]
            current_status = (board_item.get("fieldValueByName") or {}).get("name")

        if current_status != spec.initial_status:
            opt_id = option_by_name[spec.initial_status]
            run_cmd(
                [
                    "gh",
                    "project",
                    "item-edit",
                    "--project-id",
                    meta["project_id"],
                    "--id",
                    item_id,
                    "--field-id",
                    meta["status_field_id"],
                    "--single-select-option-id",
                    opt_id,
                ]
            )
            print(f"     -> board status set to {spec.initial_status!r}")
        else:
            print(f"     -> board status already {spec.initial_status!r}")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Idempotent GitHub bootstrapper for BavinnK/ubama-vision-research."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned labels, Project board setup, and issues without modifying GitHub.",
    )
    args = parser.parse_args(argv)

    try:
        ensure_labels(args.dry_run)
        project_number, meta = ensure_project(args.dry_run)
        ensure_issues(args.dry_run, project_number, meta)
        if not args.dry_run and project_number is not None:
            print(f"\nBootstrap complete. Record PROJECT_NUMBER = {project_number} in issue.py.")
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
