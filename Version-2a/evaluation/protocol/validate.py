"""Read-only ACEP registry validator. Requires PyYAML."""
from pathlib import Path
import json

try:
    import yaml
except ImportError as exc:
    raise SystemExit("PyYAML is required: pip install pyyaml") from exc


def load_registry(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_registry(registry, root):
    root = Path(root).resolve()
    issues, rows = [], []
    experiments = registry.get("experiments", {})
    for name, item in experiments.items():
        script = item.get("script")
        script_exists = bool(script and (root / script).is_file())
        if not script_exists:
            issues.append({"experiment": name, "severity": "error",
                           "issue": f"Script missing: {script}"})
        for key in ("input_artifact", "protected_artifact", "pairs_artifact"):
            rel = item.get(key)
            if rel and not (root / rel).exists():
                issues.append({"experiment": name, "severity": "warning",
                               "issue": f"Declared {key} missing: {rel}"})
        if item.get("identity_disjointness") == "unverified":
            issues.append({"experiment": name, "severity": "warning",
                           "issue": "Identity-disjointness is not verified."})
        if int(item.get("seeds", 1)) == 1:
            issues.append({"experiment": name, "severity": "warning",
                           "issue": "Single-seed evidence; treat as exploratory."})
        rows.append({
            "experiment": name,
            "track": item.get("track"),
            "script": script,
            "script_exists": script_exists,
            "seeds": item.get("seeds", 1),
            "identity_disjointness": item.get("identity_disjointness", "unrecorded"),
            "utility_status": item.get("utility", {}).get("status", "unrecorded"),
            "protocols": item.get("protocols", []),
        })
    return {"protocol": registry.get("protocol", {}),
            "experiment_count": len(experiments),
            "experiments": rows, "issues": issues}


def render_markdown(report):
    out = ["# ACEP Protocol Validation", "",
           f"Registered experiments: **{report['experiment_count']}**", "",
           "| Experiment | Track | Script exists | Seeds | Identity split | Utility |",
           "|---|---|---:|---:|---|---|"]
    for e in report["experiments"]:
        out.append(f"| {e['experiment']} | {e['track']} | {e['script_exists']} | "
                   f"{e['seeds']} | {e['identity_disjointness']} | {e['utility_status']} |")
    out += ["", "## Issues", ""]
    if not report["issues"]:
        out.append("No registry-level issues detected.")
    else:
        for issue in report["issues"]:
            out.append(f"- **{issue['severity'].upper()} — {issue['experiment']}:** {issue['issue']}")
    out += ["", "> This is a registry and declared-path check, not proof of pair alignment, split integrity, "
            "or metric correctness. Those require inspecting the actual result artifacts."]
    return "\n".join(out) + "\n"
