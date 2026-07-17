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
        "paper": "Li, Chen, So, NeurIPS 2020",
        "upstream_repository": "gerrili1996/Incremental_DRSVM",
        "upstream_commit_sha": commit,
        "upstream_language": "MATLAB/C++ MEX",
        "implementation_language": "Python",
        "clean_room_reimplementation": True,
        "upstream_license_status": "no standard license identified; re-check at implementation time" if not license_files else ", ".join(license_files),
        "upstream_role_empirical": "primary behavioural reference",
        "upstream_linear_rate_instantiated": False,
        "upstream_native_theorem_valid": False,
        "objective_parity_with_pafo": True,
        "feature_transport_norm": "l2",
        "parameter_dual_norm": "l2",
        "ridge_c": 0.0,
    }


def write_upstream_audit(reference_dir: Path, output_dir: Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = upstream_audit(reference_dir)
    path = output_dir / "epi_drsvm_upstream_audit.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    report = output_dir / "epi_drsvm_upstream_parity_report.md"
    report.write_text(
        "\n".join([
            "# EPI-DRSVM upstream audit",
            "",
            f"- paper: {payload['paper']}",
            f"- upstream_repository: {payload['upstream_repository']}",
            f"- upstream_commit_sha: {payload['upstream_commit_sha']}",
            f"- clean_room_reimplementation: {payload['clean_room_reimplementation']}",
            f"- upstream_license_status: {payload['upstream_license_status']}",
            "",
            "The Python implementation targets PAFO's Euclidean MNIST DRSVM objective. The official repository is used as an empirical behavioural reference, not copied as source.",
        ]),
        encoding="utf-8",
    )
    return path

