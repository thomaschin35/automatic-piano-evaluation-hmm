"""
make_sheet_music.py
Engraves the round-4 pieces (eval/pieces/*.toml) as sheet music, one PDF, so the player reads the
exact notes the scorer expects. The small number under each note is its note id (RH12, LH5) as
used in eval/SHOT_LIST_4.md.

Needs verovio (not in the project venv) and Google Chrome (to print the PDF):
    python3 -m venv /tmp/sheetvenv && /tmp/sheetvenv/bin/pip install verovio
    /tmp/sheetvenv/bin/python eval/make_sheet_music.py            # -> eval/round4_sheet_music.pdf
"""
from __future__ import annotations
import html
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import verovio

EVAL = Path(__file__).resolve().parent
OUT = EVAL / "round4_sheet_music.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# piece, heading, level, takes, key (fifths), displayed time signature, scale (toml beat -> quarters), tempo text
PIECES = [
    ("mary", "Mary Had a Little Lamb", "beginner", "one hand, takes 1-5", 0, (4, 4), 1, ("quarter", 100)),
    ("au_clair", "Au Clair de la Lune", "beginner", "one hand, takes 6-10", 0, (4, 4), 1, ("quarter", 100)),
    ("greensleeves", "Greensleeves", "late beginner", "one hand, takes 11-15", 0, (3, 4), 1, ("quarter", 90)),
    ("minuet_g_rh", "Minuet in G (Petzold), bars 1-8", "early intermediate", "one hand, takes 16-20", 1, (3, 4), 1, ("quarter", 100)),
    ("fur_elise_rh", "Für Elise (Beethoven), opening", "early intermediate", "one hand, takes 21-25", 0, (3, 8), 0.5, ("eighth", 120)),
    ("jingle_both", "Jingle Bells, chorus", "beginner", "two hands, takes 26-30", 0, (4, 4), 1, ("quarter", 100)),
    ("brahms_both", "Brahms' Lullaby", "beginner", "two hands, takes 31-35", 0, (3, 4), 1, ("quarter", 90)),
    ("grace_both", "Amazing Grace (shortened)", "late beginner", "two hands, takes 36-40", 1, (3, 4), 1, ("quarter", 90)),
    ("minuet_g", "Minuet in G (Petzold), bars 1-8, simple bass", "early intermediate", "two hands, takes 41-45", 1, (3, 4), 1, ("quarter", 100)),
    ("fur_elise", "Für Elise (Beethoven), opening", "early intermediate", "two hands, takes 46-50", 0, (3, 8), 0.5, ("eighth", 120)),
]

DIV = 4                                       # divisions per quarter (a sixteenth = 1)
TYPES = [(4, "whole", 0), (3, "half", 1), (2, "half", 0), (1.5, "quarter", 1), (1, "quarter", 0),
         (0.75, "eighth", 1), (0.5, "eighth", 0), (0.25, "16th", 0)]
PITCH_RE = re.compile(r"^([A-G])([#b]?)(\d)$")
ACC = {1: "sharp", -1: "flat", 0: "natural"}


def split(dur: float) -> list[float]:
    out = []
    while dur > 1e-9:
        d = next(v for v, _, _ in TYPES if v <= dur + 1e-9)
        out.append(d)
        dur -= d
    return out


def events_by_measure(evs, scale, pickup, bar):
    """[(name, quarters)] -> list of measures, each [(name or None, dur, tie_start, tie_stop, first)]."""
    bounds = lambda m: (0.0, pickup) if (pickup and m == 0) else (
        pickup + (m - (1 if pickup else 0)) * bar, pickup + (m - (1 if pickup else 0) + 1) * bar)
    measures, t, m = [[]], 0.0, 0
    for name, d in evs:
        d *= scale
        pieces = []
        while d > 1e-9:
            while t >= bounds(m)[1] - 1e-9:
                m += 1
                measures.append([])
            seg = min(d, bounds(m)[1] - t)
            for s in split(seg):
                pieces.append((m, s))
            t += seg
            d -= seg
        for i, (mm, s) in enumerate(pieces):
            is_note = name.lower() != "rest"
            measures[mm].append((name if is_note else None, s,
                                 is_note and i < len(pieces) - 1, is_note and i > 0, i == 0))
    return measures


def beams(meas, group):
    """Beam eighths/sixteenths that share a beat group (a quarter, or the whole 3/8 bar)."""
    res, t, runs, cur = [None] * len(meas), 0.0, [], []
    for i, (name, d, *_rest) in enumerate(meas):
        g = int((t + 1e-9) // group)
        if name and d < 1 and (not cur or cur[-1][1] == g):
            cur.append((i, g))
        else:
            if len(cur) > 1:
                runs.append([j for j, _ in cur])
            cur = [(i, g)] if name and d < 1 else []
        t += d
    if len(cur) > 1:
        runs.append([j for j, _ in cur])
    for run in runs:
        for k, j in enumerate(run):
            b1 = "begin" if k == 0 else "end" if k == len(run) - 1 else "continue"
            b2 = None
            if meas[j][1] == 0.25:
                prev16 = k > 0 and meas[run[k - 1]][1] == 0.25
                next16 = k < len(run) - 1 and meas[run[k + 1]][1] == 0.25
                b2 = ("continue" if prev16 and next16 else "end" if prev16 else
                      "begin" if next16 else ("forward hook" if k == 0 else "backward hook"))
            res[j] = (b1, b2)
    return res


def musicxml(name, title, fifths, ts, scale, tempo):
    spec = tomllib.load(open(EVAL / "pieces" / f"{name}.toml", "rb"))
    hands = [h for h in ("RH", "LH") if h in spec["hands"]]
    bar = ts[0] * 4 / ts[1]
    pickup = spec.get("pickup_beats", 0) * scale
    per_hand = {h: events_by_measure(spec["hands"][h], scale, pickup, bar) for h in hands}
    n_meas = max(len(v) for v in per_hand.values())
    keyalter = {"F": 1} if fifths == 1 else {}
    ids = {h: 0 for h in hands}
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<score-partwise version="3.1">',
           f'<work><work-title>{html.escape(title)}</work-title></work>',
           '<part-list><score-part id="P1"><part-name></part-name></score-part></part-list>',
           '<part id="P1">']
    for m in range(n_meas):
        num = m if pickup else m + 1
        implicit = ' implicit="yes"' if (pickup and m == 0) else ""
        out.append(f'<measure number="{num}"{implicit}>')
        if m == 0:
            clefs = "".join(f'<clef number="{i + 1}"><sign>{"G" if h == "RH" else "F"}</sign>'
                            f'<line>{2 if h == "RH" else 4}</line></clef>' for i, h in enumerate(hands))
            out.append(f'<attributes><divisions>{DIV}</divisions><key><fifths>{fifths}</fifths></key>'
                       f'<time><beats>{ts[0]}</beats><beat-type>{ts[1]}</beat-type></time>'
                       f'<staves>{len(hands)}</staves>{clefs}</attributes>')
            out.append(f'<direction placement="above"><direction-type><metronome><beat-unit>{tempo[0]}</beat-unit>'
                       f'<per-minute>{tempo[1]}</per-minute></metronome></direction-type><staff>1</staff></direction>')
        for si, h in enumerate(hands):
            meas = per_hand[h][m] if m < len(per_hand[h]) else [(None, (pickup if pickup and m == 0 else bar), 0, 0, 1)]
            if si:
                back = sum(d for _, d, *_r in (per_hand[hands[0]][m] if m < len(per_hand[hands[0]]) else []))
                out.append(f'<backup><duration>{round(back * DIV)}</duration></backup>')
            state = dict()
            bm = beams(meas, 1.5 if ts == (3, 8) else 1)
            for (nm, d, tie_start, tie_stop, first), b in zip(meas, bm):
                typ, dots = next((t, k) for v, t, k in TYPES if abs(v - d) < 1e-9)
                body = ""
                if nm is None:
                    whole = abs(d - bar) < 1e-9 and not (pickup and m == 0)
                    body = '<rest measure="yes"/>' if whole else "<rest/>"
                else:
                    step, acc, octv = PITCH_RE.match(nm).groups()
                    alter = {"#": 1, "b": -1, "": 0}[acc]
                    body = (f"<pitch><step>{step}</step>" + (f"<alter>{alter}</alter>" if alter else "")
                            + f"<octave>{octv}</octave></pitch>")
                body += f"<duration>{round(d * DIV)}</duration>"
                if nm and tie_stop:
                    body += '<tie type="stop"/>'
                if nm and tie_start:
                    body += '<tie type="start"/>'
                body += f"<voice>{si + 1}</voice><type>{typ}</type>" + "<dot/>" * dots
                if nm and not tie_stop:
                    cur = state.get((step, octv), keyalter.get(step, 0))
                    if alter != cur:
                        body += f"<accidental>{ACC[alter]}</accidental>"
                        state[(step, octv)] = alter
                if nm and h == "RH":
                    body += "<stem>up</stem>" if len(hands) == 1 else ""
                body += f"<staff>{si + 1}</staff>"
                if b:
                    body += f'<beam number="1">{b[0]}</beam>'
                    if b[1]:
                        body += f'<beam number="2">{b[1]}</beam>'
                notations = ""
                if nm and (tie_start or tie_stop):
                    notations = ("<notations>" + ('<tied type="stop"/>' if tie_stop else "")
                                 + ('<tied type="start"/>' if tie_start else "") + "</notations>")
                body += notations
                if nm and first:
                    ids[h] += 1
                    body += f'<lyric number="1"><text>{ids[h]}</text></lyric>'
                out.append(f"<note>{body}</note>")
        if m == n_meas - 1:
            out.append('<barline location="right"><bar-style>light-heavy</bar-style></barline>')
        out.append("</measure>")
    out += ["</part>", "</score-partwise>"]
    return "\n".join(out), ids


def main() -> int:
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 1300, "pageHeight": 1840, "scale": 100, "adjustPageHeight": True,
                   "footer": "none", "header": "none", "lyricSize": 3.0, "pageMarginTop": 50,
                   "pageMarginBottom": 50, "spacingStaff": 12, "spacingSystem": 14})
    parts, report = [], []
    for name, heading, level, takes, fifths, ts, scale, tempo in PIECES:
        xml, ids = musicxml(name, heading, fifths, ts, scale, tempo)
        if not tk.loadData(xml):
            print(f"verovio could not load {name}", file=sys.stderr)
            return 1
        svgs = "".join(tk.renderToSVG(p + 1) for p in range(tk.getPageCount()))
        report.append(f"{name}: " + ", ".join(f"{h} {n} notes" for h, n in ids.items()))
        hands_note = ("Small numbers = note ids (top staff RH, bottom staff LH), as in the shot list."
                      if "two" in takes else "Small numbers = note ids (RH1, RH2, ...), as in the shot list.")
        parts.append(f'<section><h2>{html.escape(heading)}</h2>'
                     f'<p class="meta">{html.escape(level)} · {html.escape(takes)} · piece file '
                     f'<code>{name}</code> · {hands_note}</p>{svgs}</section>')
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'><title>Round 4 sheet music</title><style>"
            "@page{size:A4;margin:12mm}body{font-family:Georgia,serif;color:#111}"
            "section{page-break-after:always}section:last-child{page-break-after:auto}"
            "h2{margin:0 0 2mm;font-size:18pt}.meta{margin:0 0 4mm;font-size:9.5pt;color:#444}"
            "svg{width:100%;height:auto;display:block}h1{font-size:22pt}"
            "</style></head><body>" + "".join(parts) + "</body></html>")
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "sheets.html"
        src.write_text(page)
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={OUT}", src.as_uri()], check=True, capture_output=True)
    print("\n".join(report))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
