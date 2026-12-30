"""Shared part of library_check.py. This file is identical in all collections that have a library check."""
import csv
import importlib.metadata as md
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "algorithms")]


def run(checks):
    """checks: [(algorithm, package, quantity, function -> (largest difference, tolerance))]. Writes library_check.csv."""
    rows, bad = [], 0
    for name, package, what, f in checks:
        try:
            version = md.version(package)
        except md.PackageNotFoundError:
            print(f"SKIP  {name:26} {package} is not installed")
            continue
        d, tol = f()
        ok = bool(d <= tol)
        bad += not ok
        print(f"{'agree' if ok else 'DIFFER'} {name:26} {package} {version}: {what} = {d:.2e} (tolerance {tol:.0e})")
        rows.append([name, package, version, what, f"{d:.2e}", f"{tol:.0e}", "agree" if ok else "differ"])
    if "--write" in sys.argv:
        with open(ROOT / "library_check.csv", "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow(["algorithm", "package", "version", "quantity", "largest_difference", "tolerance", "result"])
            w.writerows(rows)
    return 1 if bad else 0
