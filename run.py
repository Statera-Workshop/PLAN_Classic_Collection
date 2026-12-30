"""Run the checks of this collection. This file is identical in all eight repositories.

    python run.py --list                 algorithms with their function and software nodes
    python run.py --algo NAME            one algorithm, seed 777
    python run.py --all                  all algorithms, seed 777
    python run.py --all --repeats 4      also seeds 778-781 (each seed is a new problem set)
    python run.py --all --write          also write results/NAME.json, catalog.csv and the README table
"""
import argparse
import csv
import importlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "algorithms")]
sys.dont_write_bytecode = True
SEED = 777
FIELDS = ["algorithm", "name", "type", "family", "function", "sw_nodes", "origin", "metric", "better", "value", "reference",
          "verdict", "seeds_passed", "runtime_s", "source"]


def names():
    return sorted(p.stem for p in (ROOT / "algorithms").glob("*.py") if p.stem != "bench")


def check(name, seed):
    m = importlib.import_module(name)
    t = time.time()
    r = m.check(seed)
    r["runtime_s"] = round(time.time() - t, 2)
    return m.INFO, r


def num(x):
    return f"{x:.4g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--algo")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--repeats", type=int, default=0)
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    if a.algo and a.algo not in names():
        ap.error(f"unknown algorithm {a.algo}; choose from {', '.join(names())}")
    if a.list:
        for n in names():
            i = importlib.import_module(n).INFO
            print(f"{n:28} {i['function']:44} {' '.join(i['nodes']):14} {i['name']}")
        return 0
    if not (a.all or a.algo):
        ap.print_help()
        return 0
    rows, failed = [], 0
    for n in ([a.algo] if a.algo else names()):
        info, r = check(n, SEED)
        seeds = [r["passed"]] + [check(n, SEED + k)[1]["passed"] for k in range(1, a.repeats + 1)]
        failed += not all(seeds)
        print(f"{'pass' if r['passed'] else 'FAIL'} {sum(seeds)}/{len(seeds)}  {n:24} {r['metric']} = {num(r['value'])}"
              f" (reference {num(r['reference'])}, {r['better']} is better)  {r['runtime_s']} s", flush=True)
        rows.append(dict(algorithm=n, name=info["name"], type=info["type"], family=info["family"], function=info["function"], sw_nodes=" ".join(info["nodes"]),
                         origin=info["origin"], metric=r["metric"], better=r["better"], value=num(r["value"]),
                         reference=num(r["reference"]), verdict="pass" if r["passed"] else "fail",
                         seeds_passed=f"{sum(seeds)}/{len(seeds)}", runtime_s=r["runtime_s"],
                         source=f"algorithms/{n}.py"))
        if a.write:
            (ROOT / "results").mkdir(exist_ok=True)
            out = dict(algorithm=n, seed=SEED, seeds_passed=f"{sum(seeds)}/{len(seeds)}", **r)
            (ROOT / "results" / f"{n}.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    if a.write and a.all:
        with open(ROOT / "catalog.csv", "w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        t = ["| Algorithm | Type | Function | SW nodes | Metric | Value | Reference | Verdict | Seeds |",
             "|---|---|---|---|---|---:|---:|---|---|"]
        t += [f"| [{r['name']}]({r['source']}) | {r['type'].replace('_', ' ')} | `{r['function']}` | {r['sw_nodes']} | {r['metric']} ({r['better']} is "
              f"better) | {r['value']} | {r['reference']} | {r['verdict']} | {r['seeds_passed']} |" for r in rows]
        p = ROOT / "README.md"
        s = p.read_text(encoding="utf-8")
        s = re.sub(r"(<!-- results:begin -->\n).*?(<!-- results:end -->)", lambda m: m[1] + "\n".join(t) + "\n" + m[2], s,
                   flags=re.S)
        p.write_text(s, encoding="utf-8", newline="\n")
    print(f"{len(rows) - failed} of {len(rows)} algorithms passed on every seed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
