#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pafo_dro.certificate import run_certificate_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the clean certificate-compatible benchmark track.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--rho", nargs="*", type=float)
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_certificate_experiment(cfg, rho_override=args.rho)


if __name__ == "__main__":
    main()
