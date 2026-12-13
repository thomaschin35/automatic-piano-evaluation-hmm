"""Round 5 plan: the same 10 round 4 pieces, with many more planned mistakes.

Mistake positions and types are drawn by a fixed seed, not picked by hand, so nobody can steer them
away from (or onto) the model's known weak spots. Re-running prints the same plan.

    .venv/bin/python -m eval.make_round5_plan      # writes eval/round5_plan.tsv, prints the take tables
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

from eval.pieces import load_piece
from score_models import midi_to_note_name

SEED = 5
EVAL_DIR = Path(__file__).resolve().parent
OUT = EVAL_DIR / "round5_plan.tsv"

ONE_HAND = [("mary", "mary"), ("auclair", "au_clair"), ("green", "greensleeves"),
            ("minuet", "minuet_g_rh"), ("furelise", "fur_elise_rh")]
TWO_HANDS = [("jingle", "jingle_both"), ("brahms", "brahms_both"), ("grace", "grace_both"),
             ("minuet", "minuet_g"), ("furelise", "fur_elise")]
TAKES_PER_PIECE = 3        # mistake takes; plus one clean take per piece
PER_TAKE = 3               # mistakes in each mistake take, one in each third of the piece
TYPES = ["wrong", "missed", "extra", "late"]
WHITE = {0, 2, 4, 5, 7, 9, 11}


def white_neighbour(p: int, up: bool) -> int:
    q = p + (1 if up else -1)
    while q % 12 not in WHITE:
        q += 1 if up else -1
    return q


def where(n, spec) -> str:
    bar = "pickup" if n.measure < 1 else f"bar {n.measure}"
    return f"{bar}, {n.id} ({midi_to_note_name(n.pitch)})"      # the sheet music prints the note ids


def options(kind, n, notes, spec, rng):
    """None if mistake `kind` can't be played cleanly on note n, else (played, flag, instruction)."""
    same = [m for m in notes if m.hand == n.hand]
    i = same.index(n)
    prev_p = same[i - 1].pitch if i > 0 else None
    next_n = same[i + 1] if i + 1 < len(same) else None
    other = {m.pitch for m in notes if m.hand != n.hand and m.start_beat <= n.start_beat < m.end_beat}
    name, hand = midi_to_note_name(n.pitch), ("left hand" if n.hand == "LH" else "right hand")
    if kind == "wrong":
        for up in rng.sample([True, False], 2):
            q = white_neighbour(n.pitch, up)
            if q not in (prev_p, next_n.pitch if next_n else None) and q not in other:
                return q, "", f"{hand}: play {midi_to_note_name(q)} instead of {name}"
        return None
    if kind == "missed":
        return None, "", f"{hand}: leave out the {name}, keep the beat"
    if kind == "extra":
        if next_n is None or next_n.start_beat - n.start_beat < 1.0:
            return None                         # no room to slip a note in before the next one
        for up in rng.sample([True, False], 2):
            q = white_neighbour(n.pitch, up)
            if q != next_n.pitch and q not in other:
                return q, "", (f"{hand}: after the {name}, quickly tap {midi_to_note_name(q)} once, "
                               f"then carry on in time")
        return None
    if kind == "late":
        if n.start_beat != int(n.start_beat) or i == 0:
            return None
        if any(m.hand != n.hand and m.start_beat == n.start_beat for m in notes):
            return None, "late", f"{hand}: play the {name} about one beat after the other hand's note"
        return None, "late", f"{hand}: pause about one beat before the {name}, then carry on"
    raise ValueError(kind)


def plan_group(group, rng, tag):
    takes = []
    kinds = (TYPES * 20)[:len(group) * TAKES_PER_PIECE * PER_TAKE]
    rng.shuffle(kinds)
    k = 0
    for key, piece in group:
        spec = load_piece(piece)
        notes = spec.notes()
        takes.append((f"7{key}-{tag}-clean", piece, []))
        first, last = notes[0].start_beat, notes[-1].start_beat
        inner = [n for n in notes if first < n.start_beat < last]
        thirds = [inner[j * len(inner) // PER_TAKE:(j + 1) * len(inner) // PER_TAKE] for j in range(PER_TAKE)]
        used: set[str] = set()                  # a note carries at most one planned mistake per piece
        for t in range(TAKES_PER_PIECE):
            mistakes = []
            for j, seg in enumerate(thirds):
                kind = kinds[k]
                k += 1
                cands = seg[:]
                rng.shuffle(cands)
                if tag == "2h" and j == t % PER_TAKE:     # every two-hand take has a left-hand mistake
                    cands = [n for n in cands if n.hand == "LH"] + [n for n in cands if n.hand == "RH"]
                gap = spec.beats_per_measure            # mistakes at least a bar apart
                cands = [n for n in cands if n.id not in used
                         and all(abs(n.start_beat - m[1].start_beat) >= gap for m in mistakes)]
                for n in cands:
                    got = options(kind, n, notes, spec, rng)
                    if got is not None:
                        mistakes.append((kind, n, *got))
                        used.add(n.id)
                        break
                else:
                    raise RuntimeError(f"no place for {kind} in {piece} third {j}")
            takes.append((f"7{key}-{tag}-mix{t + 1}", piece, mistakes))
    return takes


def main():
    rng = random.Random(SEED)
    takes = plan_group(ONE_HAND, rng, "1h") + plan_group(TWO_HANDS, rng, "2h")
    rows = []
    num = 0
    for take, piece, mistakes in takes:
        num += 1
        spec = load_piece(piece)
        if not mistakes:
            print(f"| {num} | `{take}` | {spec.title} | play it correctly, normal tempo | clean |")
        for j, (kind, n, played, flag, how) in enumerate(mistakes):
            label = {"wrong": "wrong_pitch", "missed": "missed", "extra": "extra", "late": "correct"}[kind]
            lab = (f"{n.id} {label}" if kind not in ("extra", "late") else
                   f"extra after {n.id}" if kind == "extra" else f"{n.id} late")
            if played is not None:
                lab += f", played {midi_to_note_name(played)}"
            first = f"| {num} | `{take}` | {spec.title} |" if j == 0 else "| | | |"
            print(f"{first} {j + 1}. {where(n, spec)}: {how} | {lab} |")
            rows.append([take, piece, n.id, midi_to_note_name(n.pitch), kind, label,
                         midi_to_note_name(played) if played is not None else "", flag])
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["take", "piece", "note_id", "written", "kind", "label", "played", "flag"])
        w.writerows(rows)
    counts = {t: sum(r[4] == t for r in rows) for t in TYPES}
    print(f"\n{len(takes)} takes, {len(rows)} mistakes: {counts}; plan written to {OUT.name}")


if __name__ == "__main__":
    main()
