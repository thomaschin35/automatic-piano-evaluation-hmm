"""
check.py  --  one scoreboard for "is the model closer to the goal?"

  real takes   strict per-class scores on every labelled recording (all / monophonic / two-hand /
               monophonic by player), clean takes passed
  synthetic    eval/synth.py cases built from the clean monophonic takes
  onset-only   clean monophonic takes decoded without the pitch term (is the alignment timing-led?)

`python -m eval.cli check --model v3` prints it and the change against the accepted scoreboard
(eval/scoreboards/<model>.json, or --against another model's); `--accept` stores it.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import json
import time

from eval import EVAL_DIR
from eval.cache import load_bundle
from eval.labels import load_manifest
from eval.metrics import aggregate, evaluate_take
from eval.pieces import all_pieces
from eval import synth

BOARD_DIR = EVAL_DIR / "scoreboards"
CLASSES = ("error", "strict", "played", "timing", "goal", "wrong_pitch", "missed", "extra", "held_long", "late", "restart", "earlier")
# metrics that must not drop for a change to be accepted
GUARDED = ("real.mono.goal.f1", "real.mono.strict.f1", "real.mono.clean", "real.all.strict.f1", "real.all.clean")


def _block(evals) -> dict:
    if not evals:
        return {"n_takes": 0}
    a = aggregate(evals)
    out = {"n_takes": a["n_takes"], "n_notes": a["n_notes"],
           "clean": a["perfect_takes"]["clean"], "n_perfect": a["perfect_takes"]["n"],
           "played_pitch_accuracy": a["played_pitch_accuracy"], "failed": a["failed_takes"]}
    for k in CLASSES:
        out[k] = {x: a[k][x] for x in ("tp", "fp", "fn", "precision", "recall", "f1")}
    return out


def _ready_takes(pieces):
    """Every labelled, non-excluded take in the manifest."""
    from eval.cli import check_take, model_audio
    for t in load_manifest():
        status, spec, labels = check_take(t, pieces)
        if status == "ok":
            yield t, spec, labels, model_audio(t.audio)


CRASHES: list[str] = []          # a crashed prediction scores as "all correct": never let that pass silently


def _predict(adapter, bundle, spec, overrides=None):
    try:
        pred = adapter.predict_bundle(bundle, spec, overrides)
        pred.validate([n.id for n in spec.notes()])
        return pred
    except Exception as e:
        CRASHES.append(f"{type(e).__name__}: {e}")
        return None


def build(adapter, kinds=synth.KINDS, with_synth: bool = True, overrides: dict | None = None) -> dict:
    pieces = all_pieces()
    t0 = time.time()
    CRASHES.clear()
    real, clean_mono, drills = [], [], []
    for t, spec, labels, audio in _ready_takes(pieces):
        bundle = load_bundle(audio, t.piece)
        ev = evaluate_take(t.id, spec, labels, _predict(adapter, bundle, spec, overrides))
        if t.id.startswith("7"):        # drills (eval/DRILLS.md): tuned on, kept out of every other score
            drills.append(ev)
            continue
        real.append(ev)
        if labels.perfect and not labels.restarts and t.piece in synth.MONO_PIECES:   # played straight through
            clean_mono.append((t, spec, bundle))
    mono = [e for e in real if e.piece in synth.MONO_PIECES]
    board = {"model": adapter.name, "real": {
        "all": _block(real),
        "mono": _block(mono),
        "two_hand": _block([e for e in real if e.piece not in synth.MONO_PIECES]),
        "mono_p1": _block([e for e in mono if e.take_id.startswith("1")]),
        "mono_p2": _block([e for e in mono if e.take_id.startswith("2")]),
        "mono_p3": _block([e for e in mono if e.take_id.startswith("3")]),
        "mono_round2": _block([e for e in mono if e.take_id.startswith("4")]),
        "two_hand_p3": _block([e for e in real if e.piece not in synth.MONO_PIECES and e.take_id.startswith("3")]),
        "mono_round3": _block([e for e in mono if e.take_id.startswith("5")]),
        "two_hand_round3": _block([e for e in real if e.piece not in synth.MONO_PIECES and e.take_id.startswith("5")]),
        "mono_round4": _block([e for e in mono if e.take_id.startswith("6")]),
        "two_hand_round4": _block([e for e in real if e.piece not in synth.MONO_PIECES and e.take_id.startswith("6")]),
        "drills": _block(drills),
    }, "real_errors": [
        f"{r['take']} {r['note_id']} {r['pitch']} gold={r['gold']}{'+' + r['gold_flags'] if r['gold_flags'] else ''}"
        f" pred={r['pred']}{'+' + r['pred_flags'] if r['pred_flags'] else ''}"
        for e in real for r in e.rows if not r["label_ok"] or r["gold_flags"] != r["pred_flags"]]
        + [f"{e.take_id} FAILED" for e in real if e.failed]
        + [f"{e.take_id} extras tp/fp/fn={e.counts['extra.tp']}/{e.counts['extra.fp']}/{e.counts['extra.fn']}"
           for e in real if e.counts["extra.fp"] or e.counts["extra.fn"]]}

    # onset-only: clean monophonic takes, pitch term switched off
    ok = 0
    for t, spec, bundle in clean_mono:
        ev = evaluate_take(t.id, spec, type("L", (), {
            "perfect": True, "note_labels": lambda self, s: {n.id: "correct" for n in s.notes()},
            "played": lambda self: {}, "flags": lambda self: {}, "extras": lambda self: []})(),
            _predict(adapter, bundle, spec, {**(overrides or {}), **adapter.onset_only}))
        ok += int(not ev.failed and ev.pred_errors == 0)
    board["onset_only"] = {"clean": ok, "n": len(clean_mono)}

    board["synth"] = {}
    if with_synth:
        per_kind: dict[str, list] = {k: [] for k in kinds}
        exact: Counter = Counter()
        located: Counter = Counter()
        for t, spec, bundle in clean_mono:
            if any(not ps for ev in spec.hands.values() for ps, _ in ev):
                continue                                   # the generators do not handle written rests
            for case in synth.generate(t.id, bundle, spec, kinds):
                pred = _predict(adapter, case.bundle, case.spec, overrides)
                ev = evaluate_take(f"{t.id}:{case.kind}", case.spec, case.gold, pred)
                per_kind[case.kind].append(ev)
                c = ev.counts
                exact[case.kind] += int(not ev.failed and sum(
                    c[f"{k}.{x}"] for k in ("strict", "extra", "held_long", "late") for x in ("fp", "fn")) == 0)
                if case.kind in ("restart", "restart_wrong") and pred is not None:
                    located[case.kind] += int(case.meta["restart"] in [tuple(r) for r in pred.restarts])
        for k, evs in per_kind.items():
            if not evs:
                continue
            b = _block(evs)
            b.update(n_cases=len(evs), exact=exact[k] / len(evs),
                     false_flags=sum(b[k]["fp"] for k in ("strict", "extra", "held_long", "late")) / len(evs))
            if k in ("restart", "restart_wrong"):
                b["located"] = located[k] / len(evs)
            board["synth"][k] = b
    board["seconds"] = round(time.time() - t0, 1)
    board["crashes"] = len(CRASHES)
    board["crash_examples"] = sorted(set(CRASHES))[:5]
    return board


# ---------------------------------------------------------------- flatten / print / diff
def flatten(board: dict) -> dict[str, float]:
    out = {}
    for g, b in board["real"].items():
        if not b.get("n_takes"):
            continue
        out[f"real.{g}.clean"] = b["clean"]
        for k in CLASSES:
            if k in b and b[k]["f1"] is not None:
                out[f"real.{g}.{k}.f1"] = b[k]["f1"]
    out["onset_only.clean"] = board["onset_only"]["clean"]
    for k, b in board["synth"].items():
        out[f"synth.{k}.exact"] = b["exact"]
        for c in ("strict", "extra", "held_long", "late"):
            if b[c]["recall"] is not None:
                out[f"synth.{k}.{c}.recall"] = b[c]["recall"]
        out[f"synth.{k}.false_flags"] = b["false_flags"]
        if "located" in b:
            out[f"synth.{k}.located"] = b["located"]
    return out


def _f(x) -> str:
    return "  -  " if x is None else f"{x:5.2f}"


def render(board: dict) -> str:
    L = [f"SCOREBOARD  model={board['model']}  ({board['seconds']}s)"]
    if board.get("crashes"):
        L += [f"!!! {board['crashes']} PREDICTIONS CRASHED - the numbers below are not valid: {board['crash_examples']}"]
    L += ["",
         "goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)",
         "REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean"]
    for g, b in board["real"].items():
        if not b.get("n_takes"):
            continue
        s = b["strict"]
        L.append(f"  {g:<15} {b['n_takes']:>5} {b['n_notes']:>5} |  {_f(b['goal']['f1'])}  {_f(b['played']['f1'])}  {_f(b['timing']['f1'])} |      {_f(s['precision'])} {_f(s['recall'])} {_f(s['f1'])} |"
                 f" {_f(b['wrong_pitch']['f1'])} {_f(b['missed']['f1'])} {_f(b['extra']['f1'])} {_f(b['late']['f1'])} {_f(b['held_long']['f1'])} |"
                 f" {b['clean']}/{b['n_perfect']}")
    m = board["real"]["mono"]
    if m.get("n_takes"):
        L.append("  mono counts, found/false/not found: " + "  ".join(
            f"{n}={m[k]['tp']}/{m[k]['fp']}/{m[k]['fn']}" for n, k in (
                ("wrong", "wrong_pitch"), ("missed", "missed"), ("extra", "extra"), ("late", "late"), ("held", "held_long"), ("restart", "restart"),
                ("before-restart mistakes", "earlier"))))
    o = board["onset_only"]
    L += ["", f"ONSET-ONLY (pitch term off): {o['clean']}/{o['n']} clean monophonic takes still flag nothing"]
    if board["synth"]:
        L += ["", "SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case"]
        for k, b in board["synth"].items():
            s = b["strict"]
            loc = f" | restart located {_f(b['located'])}" if "located" in b else ""
            if b.get("earlier", {}).get("recall") is not None:
                loc += f" | before-restart mistake P {_f(b['earlier']['precision'])} R {_f(b['earlier']['recall'])}"
            L.append(f"  {k:<26} {b['n_cases']:>6} | {_f(b['exact'])} |      {_f(s['precision'])} {_f(s['recall'])} {_f(s['f1'])} |"
                     f"  {_f(b['extra']['recall'])}   {_f(b['late']['recall'])} | {b['false_flags']:.2f}{loc}")
    if board["real_errors"]:
        L += ["", f"REAL-TAKE DISAGREEMENTS ({len(board['real_errors'])})"] + [f"  {e}" for e in board["real_errors"]]
    return "\n".join(L)


def diff(new: dict, old: dict, tol: float = 1e-9) -> tuple[list[str], list[str]]:
    """(all changes, regressions on guarded metrics)."""
    a, b = flatten(old), flatten(new)
    changes, regressions = [], []
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k), b.get(k)
        if x is None or y is None or abs(x - y) <= tol:
            continue
        lower_is_better = k.endswith("false_flags")
        worse = (y > x) if lower_is_better else (y < x)
        changes.append(f"  {'WORSE ' if worse else 'better'} {k:<40} {x:.3f} -> {y:.3f}")
        if worse and k in GUARDED:
            regressions.append(k)
    if new.get("crashes"):
        regressions.append(f"{new['crashes']} crashed predictions")
    return changes, regressions


def board_path(model: str) -> Path:
    return BOARD_DIR / f"{model}.json"


def load(model: str) -> dict | None:
    p = board_path(model)
    return json.loads(p.read_text()) if p.exists() else None


def save(board: dict) -> Path:
    BOARD_DIR.mkdir(exist_ok=True)
    p = board_path(board["model"])
    p.write_text(json.dumps(board, indent=1, default=str))
    return p
