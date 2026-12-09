#!/usr/bin/env python3
"""Coverage of the ledger flows by episode (revision R1, plan 3.7) -> results/coverage_v2.json.

Offline: reads the snapshot (results/data_snapshot/: retail-split rows and flow rows) and
results/coverage.json (full-extract totals). No BigQuery or network access is needed when the
window ETH price is cached (data_cache/); see vein/coverage.py for the definitions.
"""
import json
import sys
from pathlib import Path

from vein import coverage as cov

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "coverage_v2.json"


def main() -> int:
    res = cov.compute(ROOT / "results" / "coverage.json")
    OUT.write_text(json.dumps(res, indent=2, default=float) + "\n")
    for ep, v in res["episodes"].items():
        f = v["full"]["ratios"]
        print(f"{ep}: D0 {v['full']['D0_usd'] / 1e9:.1f} bn (adj), D1/D0 {f['D1_over_D0']:.4f}, "
              f"N/D1 {f['N_over_D1']:.4f}, I/(D1+I) {f['I_over_D1_plus_I']:.4f}, P/D1 {f['P_over_D1']:.4f}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
