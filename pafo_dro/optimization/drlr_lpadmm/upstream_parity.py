from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


def upstream_audit(reference_dir: Path) -> dict[str, Any]:
    reference_dir = Path(reference_dir)
    commit = ""
    if (reference_dir / ".git").exists():
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=reference_dir, text=True).strip()
    license_files = [p.name for p in reference_dir.iterdir() if p.name.lower().startswith("license")]
    return {
        "paper": "Li, Huang, So, NeurIPS 2019",
        "upstream_repository": "gerrili1996/DRLR_NIPS2019_exp",
        "upstream_commit_sha": commit,
        "upstream_language": "MATLAB",
        "implementation_language": "Python",
        "clean_room_reimplementation": True,
        "upstream_license_status": "no explicit license file found" if not license_files else ", ".join(license_files),
        "upstream_role_empirical": "primary behavioural reference",
        "upstream_native_theorem_valid": False,
        "objective_parity_requirements": {
            "feature_transport_norm": "l2",
            "parameter_dual_norm": "l2",
            "label_transport_cost": 0.5,
            "intercept_convention": "no intercept",
        },
    }


def write_upstream_audit(reference_dir: Path, output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = upstream_audit(Path(reference_dir))
    path = output_dir / "drlr_upstream_audit.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    report = output_dir / "drlr_upstream_parity_report.md"
    report.write_text(
        "\n".join([
            "# DRLR-LPADMM upstream audit",
            "",
            f"- paper: {payload['paper']}",
            f"- upstream_repository: {payload['upstream_repository']}",
            f"- upstream_commit_sha: {payload['upstream_commit_sha']}",
            f"- upstream_language: {payload['upstream_language']}",
            f"- clean_room_reimplementation: {payload['clean_room_reimplementation']}",
            f"- upstream_license_status: {payload['upstream_license_status']}",
            f"- upstream_native_theorem_valid: {payload['upstream_native_theorem_valid']}",
            "",
            "The Python implementation follows the PAFO logistic L2 objective, not the upstream MATLAB L1/L-infinity specialization.",
        ]),
        encoding="utf-8",
    )
    return path

