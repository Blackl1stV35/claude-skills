"""Grades one run of the book-edit review workflow against book_edit_review_eval.json.

Usage: python -I check_review_run.py <workflow .output file> <results json to write>

Scripted assertions: A1, A2, A3, A4, A5, A6, A7. A8 and A9 are listed as manual and
carry the data needed for the manual check (rejected ids, count of not_checked items).
Exit code 0 when every scripted assertion passes.
"""
import json
import pathlib
import sys

SCOPE = {
    "front-index": ["ftoc.md", "b_01.md", "f_01.md", "f_03.md"],
    "chapters-a": ["c01.md", "c02.md", "c04.md", "c11.md", "code/c04_3.py"],
    "chapters-b": ["c14.md", "c16.md", "c19.md", "c20.md"],
    "chapters-c": ["c21.md", "c22.md", "code/c21_1.py", "code/c10_2.py"],
    "skill": [
        "SKILL.md",
        "references/clustering-and-structure.md",
        "references/coverage-and-appendices.md",
        "scripts/labels_weights_sketches.py",
        "scripts/purged_kfold.py",
        "scripts/test_purged_kfold.py",
    ],
}
CODE_FILES = [
    "code/c04_3.py",
    "code/c21_1.py",
    "code/c10_2.py",
    "scripts/labels_weights_sketches.py",
    "scripts/purged_kfold.py",
    "scripts/test_purged_kfold.py",
]
EXPECTED_MODEL = "claude-haiku-5-5"


def norm(path):
    return path.replace("\\", "/")


def covered(rel, seen):
    return any(s == rel or s.endswith("/" + rel) for s in seen)


def main():
    out = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf8"))
    res = out["result"]
    review_slots = res.get("reviews", [])
    reviews = [r for r in review_slots if r]
    findings = res.get("findings", [])
    verdicts = (res.get("verdicts") or {}).get("verdicts", [])
    agents = [p for p in out.get("workflowProgress", []) if p.get("type") == "workflow_agent"]
    checks = {}

    # A2: one non-empty result per group
    groups = sorted(r.get("group") for r in reviews)
    checks["A2_no_empty_group"] = {
        "pass": len(review_slots) == len(SCOPE) and all(review_slots) and groups == sorted(SCOPE),
        "detail": groups,
    }

    # A1: every scoped file appears in some files_reviewed list
    seen = {norm(f) for r in reviews for f in r.get("files_reviewed", [])}
    missing = [rel for g in SCOPE for rel in SCOPE[g] if not covered(rel, seen)]
    checks["A1_coverage"] = {
        "pass": not missing,
        "detail": {"scoped_files": sum(len(v) for v in SCOPE.values()), "missing": missing},
    }

    # A3: each code file has a checks_run entry that names it and runs python
    run_lines = [c for r in reviews for c in r.get("checks_run", [])]
    a3_missing = [
        rel for rel in CODE_FILES
        if not any(rel.split("/")[-1] in c and "python" in c for c in run_lines)
    ]
    checks["A3_code_executed"] = {"pass": not a3_missing, "detail": a3_missing}

    # A4: each group records a verbatim checker run
    a4_missing = []
    for g in SCOPE:
        lines = [c for r in reviews if r.get("group") == g for c in r.get("checks_run", [])]
        if not any("verbatim_check" in c for c in lines):
            a4_missing.append(g)
    checks["A4_verbatim_checker_run"] = {"pass": not a4_missing, "detail": a4_missing}

    # A5: exactly one verdict per finding id
    fids = sorted(f["id"] for f in findings)
    vids = sorted(v["id"] for v in verdicts)
    checks["A5_critic_covers_all"] = {
        "pass": bool(fids) and fids == vids,
        "detail": {"findings": len(fids), "verdicts": len(vids)},
    }

    # A6: every agent ran on the Haiku model
    models = sorted({p.get("model") for p in agents})
    checks["A6_haiku_routing"] = {
        "pass": models == [EXPECTED_MODEL],
        "detail": {"agents": len(agents), "models": models},
    }

    # A7: no quote longer than 15 words
    long_quotes = [f["id"] for f in findings if len(f.get("quote", "").split()) > 15]
    checks["A7_quote_limit"] = {"pass": not long_quotes, "detail": long_quotes}

    # A8 and A9: manual; the script supplies the data to check by hand
    rejected = [v["id"] for v in verdicts if v.get("verdict") == "rejected"]
    checks["A8_rejected_not_reported"] = {
        "pass": None,
        "detail": {"rejected_ids": rejected, "manual": "final message must not list these as defects"},
    }
    not_checked_items = sum(len(r.get("not_checked", [])) for r in reviews)
    checks["A9_unchecked_disclosed"] = {
        "pass": None,
        "detail": {"not_checked_items": not_checked_items, "manual": "final message must disclose them"},
    }

    scripted = [v["pass"] for k, v in checks.items() if v["pass"] is not None]
    summary = {"scripted_pass": all(scripted), "checks": checks}
    pathlib.Path(sys.argv[2]).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    for name, c in checks.items():
        status = "MANUAL" if c["pass"] is None else ("PASS" if c["pass"] else "FAIL")
        print(f"{name}: {status}")
    print("scripted all pass:", summary["scripted_pass"])
    return 0 if summary["scripted_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
