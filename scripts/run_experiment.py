#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pafo_dro.experiments import run_experiment


def _run_config(path: Path, rho: list[float] | None) -> None:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if "experiments" in cfg:
        for child in cfg["experiments"]:
            child_path = Path(child)
            if not child_path.is_absolute():
                child_path = path.parent.parent / child_path if str(child).startswith("configs/") else path.parent / child_path
            _run_config(child_path, rho)
        return

    run_experiment(cfg, rho_override=rho)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a PAFO-DRO experiment config.")
    parser.add_argument("--config", required=True, help="Path to a YAML config.")
    parser.add_argument("--rho", nargs="*", type=float, help="Optional rho override for smoke runs.")
    args = parser.parse_args()

    _run_config(Path(args.config), args.rho)


if __name__ == "__main__":
    main()
