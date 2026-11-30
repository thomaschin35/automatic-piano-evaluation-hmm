"""
round4_report.py
The final-result tables for the blind false-positive test (eval/SHOT_LIST_4.md), from one saved run.
Written before round 4 was recorded, so the analysis is fixed in advance.

    .venv/bin/python -m eval.round4_report                 # newest run in eval/runs
    .venv/bin/python -m eval.round4_report <run name>
    .venv/bin/python -m eval.round4_report [run] --prefix 7   # the development drills (eval/DRILLS.md)

Groups come from the take id (6<piece>-<1h|2h>-<clean|mistake>[-slow|-fast][-soft|-loud|-bassloud][-staccato|-legato|-release][-p2][-pedal]).
Headline = every round-4 take except -pedal (out of scope, shown on its own line).
"""
from __future__ import annotations
import csv
import json
import math
import sys
from collections import defaultdict

from eval.runs import RUNS_DIR, resolve_run

TYPES = ("wrong_pitch", "missed", "extra", "late")
REGISTER = {"clow": "low", "chigh": "high", "furelise": "wide (E2-E5)"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a rate k/n (Wilson; sane at k = 0 and small n)."""
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


assert wilson(0, 0) == (0.0, 0.0) and wilson(0, 100)[0] == 0.0 and 0.0 < wilson(0, 100)[1] < 0.05


def tags(take_id: str) -> dict[str, str]:
    t = take_id[1:].split("-")
    words = set(t[2:])
    return {"piece": t[0], "hands": "two hands" if "2h" in t else "one hand",
            "kind": "played correctly" if "clean" in words else "one planned mistake",
            "tempo": next((w for w in ("slow", "fast") if w in words), "normal"),
            "dynamics": next((w for w in ("soft", "loud", "bassloud") if w in words), "normal"),
            "touch": next((w for w in ("staccato", "legato", "release") if w in words), "normal"),
            "register": REGISTER.get(t[0], "middle (C4-C5)"),
            "player/phone": "second" if "p2" in words else "usual",
            "pedal": "pedal" if "pedal" in words else "no pedal"}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    prefix = "6"
    if "--prefix" in argv:
        i = argv.index("--prefix")
        prefix = argv[i + 1]
        del argv[i:i + 2]
    run = resolve_run(argv[0]) if argv else max(p for p in RUNS_DIR.iterdir() if p.is_dir())
    by_take = json.load(open(run / "metrics.json"))["by_take"]
    correct = defaultdict(int)
    for r in csv.DictReader(open(run / "per_note.csv")):
        correct[r["take"]] += r["gold"] == "correct"
    takes = sorted(t for t in by_take if t.startswith(prefix))
    if not takes:
        print(f"No takes with id {prefix}... in {run.name}.")
        return 1

    def row(name: str, ts: list[str]) -> str:
        n = sum(correct[t] for t in ts)
        fp = sum(by_take[t]["goal"]["fp"] for t in ts)
        tp, fn = (sum(by_take[t]["goal"][k] for t in ts) for k in ("tp", "fn"))
        clean = [t for t in ts if tags(t)["kind"] == "played correctly"]
        passed = sum(by_take[t]["goal"]["fp"] == 0 for t in clean)
        lo, hi = wilson(fp, n)
        rec = f"{tp}/{tp + fn}" if tp + fn else "-"
        return (f"  {name:<26}{len(ts):>6}{n:>8}{fp:>6}{100 * fp / max(n, 1):>8.1f}  [{100 * lo:4.1f}-{100 * hi:4.1f}]"
                f"{f'{passed}/{len(clean)}':>9}{rec:>9}")

    head = [t for t in takes if tags(t)["pedal"] == "no pedal"]
    print(("ROUND 4 (blind false-positive test)" if prefix == "6" else f"Takes {prefix}... (development, not blind)")
          + f"  run {run.name}")
    print(f"  {'group':<26}{'takes':>6}{'notes':>8}{'FP':>6}{'FP/100':>8}  {'95% CI':<11}{'clean ok':>9}{'found':>9}")
    print(row("ALL (headline, no pedal)", head))
    for dim in ("piece", "hands", "kind", "tempo", "dynamics", "touch", "register", "player/phone"):
        print(f"  -- by {dim}")
        groups = defaultdict(list)
        for t in head:
            groups[tags(t)[dim]].append(t)
        for g in sorted(groups):
            print(row(g, groups[g]))
    pedal = [t for t in takes if tags(t)["pedal"] == "pedal"]
    if pedal:
        print("  -- out of scope")
        print(row("pedal", pedal))
    print("\nFalse alarms by type (headline):",
          ", ".join(f"{k} {sum(by_take[t][k]['fp'] for t in head)}" for k in TYPES))
    print("FP = flags where the label says the note was fine, including a real mistake given the wrong type;"
          "\nFP/100 = per 100 correctly played notes (extras counted against the same notes);"
          "\nclean ok = takes played correctly with no flag at all; found = labelled mistakes found, with the right type.")
    print("\nTakes with a false alarm:")
    for t in head + pedal:
        b = by_take[t]
        if b["goal"]["fp"]:
            print(f"  {t:<36}" + "  ".join(f"{k} {b[k]['fp']}" for k in TYPES if b[k]["fp"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
