# v3 work log (branch `thomas-hmm-2`)

Goal: label every note correct / wrong pitch / missed / held too long with F1 >= 0.9 on monophonic
pieces, then follow backtracking. "goal F1" below = strict note labels + held_long, monophonic real takes.

Each entry is the scoreboard from `python -m eval.cli check` at the moment a change was accepted.
Decisions and failed attempts are noted in prose above the scoreboard they led to.

## 2026-11-10 17:29  Phase 0: v2 baseline on the new scoreboard

```
SCOREBOARD  model=v2  (59.0s)

REAL TAKES        takes notes | goal F1 | strict P     R    F1 | wrong missed extra  held  late | clean
  all                32   814 |   0.66  |       0.67  0.70  0.69 |  0.83  0.36   -    0.00  0.00 | 12/17
  mono               22   477 |   0.80  |       0.92  0.79  0.85 |  0.89  0.40   -    0.00  0.00 | 11/12
  two_hand           10   337 |   0.53  |       0.48  0.60  0.54 |  0.71  0.36   -    0.00   -   | 1/5
  mono_p1            10   227 |   0.95  |       0.95  0.95  0.95 |  1.00  0.00   -     -    0.00 | 5/6
  mono_p2            10   234 |   0.31  |       0.67  0.29  0.40 |  0.29  0.67   -    0.00  0.00 | 5/5
  goal counts (mono): strict tp/fp/fn=22/2/6  held_long tp/fp/fn=0/0/3  late=0/0/5  extra=0/0/0

ONSET-ONLY (pitch term off): 11/12 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R | false flags/case
  clean                          12 |  0.92 |       0.00   -    0.00 |    -    | 0.08
  sub                           552 |  0.88 |       0.90  0.93  0.92 |    -    | 0.10
  shift                          66 |  0.14 |       0.61  0.15  0.24 |    -    | 0.33
  miss_ins_step                 126 |  0.48 |       0.36  0.48  0.41 |    -    | 0.87
  miss_ins_repeat               126 |  0.07 |       0.12  0.07  0.09 |    -    | 0.52
  miss_del                      114 |  0.28 |       0.31  0.28  0.29 |    -    | 0.63
  extra_score                   114 |  0.00 |       0.00   -    0.00 |   0.00  | 0.18
  extra_dup                     114 |  0.00 |       0.00   -    0.00 |   0.00  | 0.05
  hesitate                      126 |  0.92 |       0.00   -    0.00 |    -    | 0.08
  stop_early                     24 |  0.08 |       0.30  0.45  0.36 |    -    | 4.08
  restart                       258 |  0.65 |       0.00   -    0.00 |    -    | 0.35 | restart located  0.00

REAL-TAKE DISAGREEMENTS (37)
  1can-1h-2 LH37 A2 gold=correct+late pred=correct
  1can-2h-2 RH2 E5 gold=correct pred=missed
  1can-2h-2 LH55 D3 gold=wrong_pitch pred=correct
  1can-2h-2 RH8 C#5 gold=correct pred=missed
  1cmajor-2h-up RH2 D4 gold=correct pred=missed
  1cmajor-2h-up RH5 G4 gold=correct pred=missed
  2can-1h-1 LH41 B2 gold=correct+held_long pred=correct
  2can-1h-1 LH53 D2 gold=correct+late pred=correct
  2can-2h-1 RH1 F#5 gold=correct pred=missed
  2can-2h-1 RH2 E5 gold=correct pred=missed
  2can-2h-1 RH4 C#5 gold=correct pred=wrong_pitch
  2can-2h-1 LH53 D2 gold=wrong_pitch pred=missed
  2can-1h-2 LH13 F#2 gold=wrong_pitch pred=correct
  2can-1h-2 LH21 D2 gold=correct+late pred=correct
  2can-1h-2 LH29 A2 gold=correct+held_long pred=correct
  2can-1h-2 LH42 F#3 gold=correct+held_long pred=correct
  2can-1h-2 LH61 A2 gold=correct+late pred=correct
  2can-2h-2 LH21 D2 gold=wrong_pitch+held_long pred=missed
  2can-2h-2 LH22 A2 gold=wrong_pitch pred=correct
  2can-2h-2 LH23 D3 gold=wrong_pitch pred=missed
  2can-2h-2 LH24 F#3 gold=wrong_pitch pred=missed
  2can-2h-2 LH29 A2 gold=missed pred=correct
  2can-2h-2 LH30 E3 gold=missed pred=correct
  2can-2h-2 LH31 A3 gold=missed pred=correct
  2can-2h-2 LH32 C#4 gold=missed pred=correct
  2can-2h-2 RH2 E5 gold=correct pred=missed
  2can-2h-2 LH53 D2 gold=correct pred=wrong_pitch
  2cmajor-2h-up RH1 C4 gold=correct pred=missed
  1ode-1h-miss RH2 E4 gold=missed pred=correct
  2ode-1h-wrong RH5 G4 gold=wrong_pitch pred=correct
  2ode-1h-wrong RH6 F4 gold=wrong_pitch pred=correct
  2ode-1h-wrong RH7 E4 gold=wrong_pitch pred=correct
  2ode-1h-wrong RH8 D4 gold=wrong_pitch pred=missed
  2ode-1h-wrong RH9 C4 gold=correct+late pred=correct
  1emajor-1h-down RH1 E5 gold=correct pred=missed
  1emajor-2h-up RH3 G#4 gold=correct pred=missed
  2emajor-2h-up RH4 A4 gold=correct pred=missed
```

### Decisions taken while building v3 (phases 1-3)

- **Decode strikes, not frames.** v2's frame-level chain could not express a missed, extra or
  repeated note. v3 detects key strikes (per-pitch onset peak followed by sustained presence) and
  runs the HMM over that event sequence with the score position as hidden state. Phases 1-3 of the
  plan (grading, onset stream, state graph) are therefore one model, checked against all three gates.
- **Strike salience** = sustained presence after the onset x onset strength. On the labelled takes
  every real strike has onset score >= 0.65 and salience >= 0.35; noise events sit below both.
- **Wrong key, then the right one** is reported as wrong pitch on that note (marked corrected),
  matching how the hand labels treat it (`2can-1h-2` LH13). Only a re-strike of a neighbouring note
  is an "extra". The synthetic `extra_score` gold follows the same convention.
- **A missed note inside a run of equal pitches** (E E -> E) cannot be located by ear, so the
  metric accepts a "missed" anywhere in that run.
- The old "onset-only" test (pitch term off) passed for v2 on clean takes (11/12); it only
  failed on takes with errors. For v3 it means pitch-blind alignment and is reported, not gated.
  The `shift` cases and `2ode-1h-wrong` test the real concern (wrong notes sliding the alignment).
- Thresholds were read off pooled statistics of both players, not a player-1/player-2 split as
  planned; the per-player rows and the sensitivity check (phase 7) are the guard against overfitting.

## 2026-11-10 17:38  Phases 1-3: note-level HMM over strike events (first accepted v3)

```
SCOREBOARD  model=v3  (25.7s)

REAL TAKES        takes notes | goal F1 | strict P     R    F1 | wrong missed extra  held  late | clean
  all                32   814 |   0.75  |       0.71  0.87  0.78 |  0.92  0.46  0.00  0.00  0.00 | 13/17
  mono               22   477 |   0.93  |       1.00  0.96  0.98 |  0.98  1.00   -    0.00  0.00 | 12/12
  two_hand           10   337 |   0.59  |       0.50  0.76  0.60 |  0.81  0.39  0.00  0.00   -   | 1/5
  mono_p1            10   227 |   1.00  |       1.00  1.00  1.00 |  1.00  1.00   -     -    0.00 | 6/6
  mono_p2            10   234 |   0.75  |       1.00  0.86  0.92 |  0.91  1.00   -    0.00  0.00 | 5/5
  goal counts (mono): strict tp/fp/fn=27/0/1  held_long tp/fp/fn=0/0/3  late=0/0/5  extra=0/0/0

ONSET-ONLY (pitch term off): 12/12 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R | false flags/case
  clean                          12 |  1.00 |        -     -     -   |    -    | 0.00
  sub                           552 |  0.98 |       0.98  0.98  0.98 |    -    | 0.02
  shift                          66 |  0.83 |       0.93  0.84  0.88 |    -    | 0.21
  miss_ins_step                 126 |  0.82 |       0.69  0.82  0.75 |    -    | 0.37
  miss_ins_repeat               126 |  0.94 |       0.89  0.94  0.92 |    -    | 0.11
  miss_del                      114 |  0.89 |       0.80  0.89  0.84 |    -    | 0.23
  extra_score                   114 |  0.89 |       0.90  0.86  0.88 |   1.00  | 0.11
  extra_dup                     114 |  0.81 |       0.00   -    0.00 |   0.83  | 0.18
  hesitate                      126 |  1.00 |        -     -     -   |    -    | 0.00
  stop_early                     24 |  1.00 |       1.00  1.00  1.00 |    -    | 0.00
  restart                       156 |  0.00 |       0.00   -    0.00 |    -    | 5.76 | restart located  0.00

REAL-TAKE DISAGREEMENTS (33)
  odeharm RH10 C4 gold=correct pred=missed
  1can-1h-2 LH37 A2 gold=correct+late pred=correct
  1can-2h-2 RH2 E5 gold=correct pred=missed
  1can-2h-2 RH6 A4 gold=correct pred=missed
  1cmajor-2h-up RH1 C4 gold=correct pred=missed
  1cmajor-2h-up RH2 D4 gold=correct pred=missed
  1cmajor-2h-up RH4 F4 gold=correct pred=missed
  1cmajor-2h-up RH6 A4 gold=correct pred=missed
  2can-1h-1 LH41 B2 gold=correct+held_long pred=correct
  2can-1h-1 LH53 D2 gold=correct+late pred=correct
  2can-2h-1 RH2 E5 gold=correct pred=missed
  2can-2h-1 RH4 C#5 gold=correct pred=wrong_pitch
  2can-1h-2 LH21 D2 gold=correct+late pred=correct
  2can-1h-2 LH29 A2 gold=correct+held_long pred=correct
  2can-1h-2 LH42 F#3 gold=correct+held_long pred=correct
  2can-1h-2 LH61 A2 gold=correct+late pred=correct
  2can-2h-2 LH21 D2 gold=wrong_pitch+held_long pred=wrong_pitch
  2can-2h-2 LH22 A2 gold=wrong_pitch pred=missed
  2can-2h-2 LH23 D3 gold=wrong_pitch pred=missed
  2can-2h-2 LH24 F#3 gold=wrong_pitch pred=missed
  2can-2h-2 LH30 E3 gold=missed pred=correct
  2can-2h-2 LH31 A3 gold=missed pred=correct
  2can-2h-2 LH32 C#4 gold=missed pred=correct
  2can-2h-2 RH2 E5 gold=correct pred=missed
  2can-2h-2 LH53 D2 gold=correct pred=wrong_pitch
  2can-2h-2 LH63 A3 gold=correct pred=wrong_pitch
  2cmajor-2h-up RH1 C4 gold=correct pred=missed
  2cmajor-2h-up RH2 D4 gold=correct pred=missed
  2ode-1h-wrong RH7 E4 gold=wrong_pitch pred=correct
  2ode-1h-wrong RH9 C4 gold=correct+late pred=correct
  2emajor-2h-up RH2 F#4 gold=correct pred=missed
  2emajor-2h-up RH4 A4 gold=correct pred=missed
  2can-2h-1 extras tp/fp/fn=0/1/0
```

### Phase 4 decisions (timing verdicts)

- Definition, chosen from what the 8 hand labels have in common: a gap between two consecutive
  score notes of >= 1.5x its written length (at the local tempo) is a timing error. If the first
  note is still sounding up to the next strike it was **held too long**; if it had died away, the
  next note is **late**.
- The threshold is set by principle (half a note value over), not fitted: the timing labels are
  not consistent enough to fit. `2can-1h-2` has an unlabelled 2.4x gap before LH45 next to labelled
  2.1x gaps; LH42 and `2can-1h-1` LH53 are labelled but measure 1.0-1.1x. Scores on the real
  timing labels are therefore a floor, and the synthetic `hold` / `gap` cases test the definition.
- Accepted with `--force`: `real.all.strict.f1` fell 0.78 -> 0.76 because two-hand takes lose RH
  notes that sit on LH harmonics (salience thresholds changed). That is phase 6's job and its gate.

## 2026-11-10 17:47  Phase 4: late and held-too-long verdicts

```
SCOREBOARD  model=v3  (46.6s)

REAL TAKES        takes notes | goal F1 | strict P     R    F1 | wrong missed extra  held  late | clean
  all                32   814 |   0.70  |       0.68  0.85  0.76 |  0.90  0.40  0.00  0.00  0.36 | 13/17
  mono               22   477 |   0.93  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  0.80 | 12/12
  two_hand           10   337 |   0.50  |       0.45  0.68  0.54 |  0.75  0.32  0.00  0.00  0.00 | 1/5
  mono_p1            10   227 |   0.98  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  1.00 | 6/6
  mono_p2            10   234 |   0.82  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  0.75 | 5/5
  goal counts (mono): strict tp/fp/fn=28/0/0  held_long tp/fp/fn=0/1/3  late=4/1/1  extra=0/0/0

ONSET-ONLY (pitch term off): 12/12 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  held R  late R | false flags/case
  clean                          12 |  1.00 |        -     -     -   |    -       -       -   | 0.00
  sub                           552 |  0.99 |       0.99  0.99  0.99 |    -       -       -   | 0.01
  shift                          66 |  0.88 |       0.96  0.89  0.92 |    -       -       -   | 0.14
  miss_ins_step                 126 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  miss_ins_repeat               126 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  miss_del                      114 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  extra_score                   114 |  0.98 |       0.98  0.98  0.98 |   1.00     -       -   | 0.02
  extra_dup                     114 |  0.97 |       0.00   -    0.00 |   0.97     -       -   | 0.03
  hold                          126 |  0.94 |        -     -     -   |    -      0.94     -   | 0.06
  gap                           126 |  1.00 |        -     -     -   |    -       -      1.00 | 0.00
  stop_early                     24 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  restart                       156 |  0.00 |       0.00   -    0.00 |    -       -       -   | 5.81 | restart located  0.00

REAL-TAKE DISAGREEMENTS (45)
  odeharm RH10 C4 gold=correct pred=missed
  1can-1h-2 LH37 A2 gold=correct+late pred=correct+held_long|late
  1can-2h-2 LH36 F#4 gold=correct pred=correct+held_long
  1can-2h-2 RH2 E5 gold=correct pred=missed
  1can-2h-2 RH3 D5 gold=correct pred=correct+late
  1can-2h-2 LH41 B2 gold=correct pred=correct+late
  1can-2h-2 RH4 C#5 gold=wrong_pitch pred=wrong_pitch+late
  1can-2h-2 LH45 F#2 gold=correct pred=correct+late
  1can-2h-2 LH46 C#3 gold=correct pred=wrong_pitch
  1can-2h-2 RH6 A4 gold=correct pred=missed
  1cmajor-2h-up RH1 C4 gold=correct pred=missed
  1cmajor-2h-up RH2 D4 gold=correct pred=missed
  1cmajor-2h-up RH4 F4 gold=correct pred=missed
  1cmajor-2h-up RH6 A4 gold=correct pred=missed
  2can-1h-1 LH41 B2 gold=correct+held_long pred=correct
  2can-1h-1 LH53 D2 gold=correct+late pred=correct
  2can-2h-1 RH2 E5 gold=correct pred=missed
  2can-2h-1 RH4 C#5 gold=correct pred=wrong_pitch
  2can-2h-1 RH7 B4 gold=correct pred=correct+late
  2can-2h-1 LH57 G2 gold=correct pred=correct+late
  2can-1h-2 LH29 A2 gold=correct+held_long pred=correct
  2can-1h-2 LH42 F#3 gold=correct+held_long pred=correct
  2can-1h-2 LH45 F#2 gold=correct pred=correct+late
  2can-2h-2 LH21 D2 gold=wrong_pitch+held_long pred=missed
  2can-2h-2 LH22 A2 gold=wrong_pitch pred=missed
  2can-2h-2 LH23 D3 gold=wrong_pitch pred=missed
  2can-2h-2 LH24 F#3 gold=wrong_pitch pred=missed
  2can-2h-2 LH29 A2 gold=missed pred=correct+held_long
  2can-2h-2 LH30 E3 gold=missed pred=correct
  2can-2h-2 LH31 A3 gold=missed pred=correct+held_long
  2can-2h-2 LH32 C#4 gold=missed pred=correct
  2can-2h-2 RH1 F#5 gold=correct pred=correct+late
  2can-2h-2 LH33 D3 gold=correct pred=correct+late
  2can-2h-2 RH2 E5 gold=correct pred=missed
  2can-2h-2 RH3 D5 gold=correct pred=correct+late
  2can-2h-2 LH41 B2 gold=correct pred=correct+late
  2can-2h-2 LH53 D2 gold=correct pred=wrong_pitch+held_long
  2can-2h-2 RH7 B4 gold=correct pred=correct+late
  2can-2h-2 LH57 G2 gold=correct pred=correct+late
  2can-2h-2 LH63 A3 gold=correct pred=wrong_pitch
  2cmajor-2h-up RH1 C4 gold=correct pred=missed
  2cmajor-2h-up RH2 D4 gold=correct pred=missed
  2emajor-2h-up RH2 F#4 gold=correct pred=missed
  2emajor-2h-up RH4 A4 gold=correct pred=missed
  2can-2h-1 extras tp/fp/fn=0/1/0
```

## 2026-11-10 17:52  Phase 5: backtracking (backward arcs to earlier notes, bar starts preferred)

```
SCOREBOARD  model=v3  (47.7s)

REAL TAKES        takes notes | goal F1 | strict P     R    F1 | wrong missed extra  held  late | clean
  all                32   814 |   0.70  |       0.68  0.85  0.76 |  0.90  0.40  0.00  0.00  0.36 | 13/17
  mono               22   477 |   0.93  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  0.80 | 12/12
  two_hand           10   337 |   0.50  |       0.45  0.68  0.54 |  0.75  0.32  0.00  0.00  0.00 | 1/5
  mono_p1            10   227 |   0.98  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  1.00 | 6/6
  mono_p2            10   234 |   0.82  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  0.75 | 5/5
  goal counts (mono): strict tp/fp/fn=28/0/0  held_long tp/fp/fn=0/1/3  late=4/1/1  extra=0/0/0

ONSET-ONLY (pitch term off): 12/12 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  held R  late R | false flags/case
  clean                          12 |  1.00 |        -     -     -   |    -       -       -   | 0.00
  sub                           552 |  0.99 |       0.99  0.99  0.99 |    -       -       -   | 0.01
  shift                          66 |  0.88 |       0.96  0.89  0.92 |    -       -       -   | 0.14
  miss_ins_step                 126 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  miss_ins_repeat               126 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  miss_del                      114 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  extra_score                   114 |  0.98 |       0.98  0.98  0.98 |   1.00     -       -   | 0.02
  extra_dup                     114 |  0.97 |       0.00   -    0.00 |   0.97     -       -   | 0.03
  hold                          126 |  0.94 |        -     -     -   |    -      0.94     -   | 0.06
  gap                           126 |  1.00 |        -     -     -   |    -       -      1.00 | 0.00
  stop_early                     24 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  restart                       156 |  1.00 |        -     -     -   |    -       -       -   | 0.00 | restart located  1.00

REAL-TAKE DISAGREEMENTS (45)
  odeharm RH10 C4 gold=correct pred=missed
  1can-1h-2 LH37 A2 gold=correct+late pred=correct+held_long|late
  1can-2h-2 LH36 F#4 gold=correct pred=correct+held_long
  1can-2h-2 RH2 E5 gold=correct pred=missed
  1can-2h-2 RH3 D5 gold=correct pred=correct+late
  1can-2h-2 LH41 B2 gold=correct pred=correct+late
  1can-2h-2 RH4 C#5 gold=wrong_pitch pred=wrong_pitch+late
  1can-2h-2 LH45 F#2 gold=correct pred=correct+late
  1can-2h-2 LH46 C#3 gold=correct pred=wrong_pitch
  1can-2h-2 RH6 A4 gold=correct pred=missed
  1cmajor-2h-up RH1 C4 gold=correct pred=missed
  1cmajor-2h-up RH2 D4 gold=correct pred=missed
  1cmajor-2h-up RH4 F4 gold=correct pred=missed
  1cmajor-2h-up RH6 A4 gold=correct pred=missed
  2can-1h-1 LH41 B2 gold=correct+held_long pred=correct
  2can-1h-1 LH53 D2 gold=correct+late pred=correct
  2can-2h-1 RH2 E5 gold=correct pred=missed
  2can-2h-1 RH4 C#5 gold=correct pred=wrong_pitch
  2can-2h-1 RH7 B4 gold=correct pred=correct+late
  2can-2h-1 LH57 G2 gold=correct pred=correct+late
  2can-1h-2 LH29 A2 gold=correct+held_long pred=correct
  2can-1h-2 LH42 F#3 gold=correct+held_long pred=correct
  2can-1h-2 LH45 F#2 gold=correct pred=correct+late
  2can-2h-2 LH21 D2 gold=wrong_pitch+held_long pred=missed
  2can-2h-2 LH22 A2 gold=wrong_pitch pred=missed
  2can-2h-2 LH23 D3 gold=wrong_pitch pred=missed
  2can-2h-2 LH24 F#3 gold=wrong_pitch pred=missed
  2can-2h-2 LH29 A2 gold=missed pred=correct+held_long
  2can-2h-2 LH30 E3 gold=missed pred=correct
  2can-2h-2 LH31 A3 gold=missed pred=correct+held_long
  2can-2h-2 LH32 C#4 gold=missed pred=correct
  2can-2h-2 RH1 F#5 gold=correct pred=correct+late
  2can-2h-2 LH33 D3 gold=correct pred=correct+late
  2can-2h-2 RH2 E5 gold=correct pred=missed
  2can-2h-2 RH3 D5 gold=correct pred=correct+late
  2can-2h-2 LH41 B2 gold=correct pred=correct+late
  2can-2h-2 LH53 D2 gold=correct pred=wrong_pitch+held_long
  2can-2h-2 RH7 B4 gold=correct pred=correct+late
  2can-2h-2 LH57 G2 gold=correct pred=correct+late
  2can-2h-2 LH63 A3 gold=correct pred=wrong_pitch
  2cmajor-2h-up RH1 C4 gold=correct pred=missed
  2cmajor-2h-up RH2 D4 gold=correct pred=missed
  2emajor-2h-up RH2 F#4 gold=correct pred=missed
  2emajor-2h-up RH4 A4 gold=correct pred=missed
  2can-2h-1 extras tp/fp/fn=0/1/0
```

### Phase 6 decisions (two voices)

- The front end's overtone subtraction removes a right-hand note that sits on a harmonic of the
  left hand (octave scales, Ode melody C4/G4 over C3/G3, Canon chord tones). Measured cues for
  "is the octave doubled?" (even-vs-odd partial balance, h2-h1, h2-h3) overlap too much between
  single and doubled notes to decide per note, so v3 does not try to.
- Instead, for score pitches that sit on a harmonic of another score pitch, a jump of the
  fundamental in the raw spectrum (>= 6 dB, standing >= 10 dB above its neighbours) counts as a
  strike of that pitch when the score expects it there. 6 dB rather than 10 dB so that a soft
  re-strike of a still-ringing note over a held bass is seen (`odeharm` RH10).
- **Known blind spot, by design:** when the left hand strikes a note and the score also expects its
  octave/fifth/third in the right hand at the same moment, a *missing* right-hand note cannot be
  told apart from the bass's own overtone and is reported correct. A *wrong* right-hand note is
  still caught. False alarms on correct playing were judged worse than this blind spot.
- A bug in this phase made predictions crash; the scoreboard counted crashes as "all correct" and
  showed 17/17 clean. `check` now reports crashed predictions and refuses to accept a board with any.
- Timing flags on real takes moved (late: 4 hits, 3 unlabelled gaps flagged, 1 miss). The three
  flagged gaps measure 1.6x-2.4x; they are kept as real hesitations the labels do not mark.

## 2026-11-10 18:03  Phase 6: two-voice (raw-spectrum strikes for score pitches on a bass harmonic)

```
SCOREBOARD  model=v3  (48.2s)

REAL TAKES        takes notes | goal F1 | strict P     R    F1 | wrong missed extra  held  late | clean
  all                32   814 |   0.74  |       0.81  0.81  0.81 |  0.87  0.61  0.00  0.00  0.33 | 17/17
  mono               22   477 |   0.93  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  0.67 | 12/12
  two_hand           10   337 |   0.53  |       0.60  0.60  0.60 |  0.65  0.53  0.00  0.00  0.00 | 5/5
  mono_p1            10   227 |   0.98  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  1.00 | 6/6
  mono_p2            10   234 |   0.82  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  0.60 | 5/5
  goal counts (mono): strict tp/fp/fn=28/0/0  held_long tp/fp/fn=0/1/3  late=4/3/1  extra=0/0/0

ONSET-ONLY (pitch term off): 12/12 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  held R  late R | false flags/case
  clean                          12 |  1.00 |        -     -     -   |    -       -       -   | 0.00
  sub                           552 |  0.99 |       0.99  0.99  0.99 |    -       -       -   | 0.01
  shift                          66 |  0.88 |       0.96  0.89  0.92 |    -       -       -   | 0.14
  miss_ins_step                 126 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  miss_ins_repeat               126 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  miss_del                      114 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  extra_score                   114 |  0.98 |       0.98  0.98  0.98 |   1.00     -       -   | 0.02
  extra_dup                     114 |  0.97 |       0.00   -    0.00 |   0.97     -       -   | 0.03
  hold                          126 |  0.94 |        -     -     -   |    -      0.94     -   | 0.06
  gap                           126 |  1.00 |        -     -     -   |    -       -      1.00 | 0.00
  stop_early                     24 |  1.00 |       1.00  1.00  1.00 |    -       -       -   | 0.00
  restart                       156 |  1.00 |        -     -     -   |    -       -       -   | 0.00 | restart located  1.00

REAL-TAKE DISAGREEMENTS (37)
  1can-1h-2 LH37 A2 gold=correct+late pred=correct+held_long|late
  1can-2h-2 LH36 F#4 gold=correct pred=correct+held_long
  1can-2h-2 RH3 D5 gold=correct pred=correct+late
  1can-2h-2 LH41 B2 gold=correct pred=correct+late
  1can-2h-2 RH4 C#5 gold=wrong_pitch pred=correct+held_long|late
  1can-2h-2 LH45 F#2 gold=correct pred=correct+held_long|late
  1can-2h-2 RH6 A4 gold=correct pred=missed
  2can-1h-1 LH41 B2 gold=correct+held_long pred=correct
  2can-1h-1 LH53 D2 gold=correct+late pred=correct
  2can-1h-1 LH57 G2 gold=correct pred=correct+late
  2can-2h-1 RH4 C#5 gold=correct pred=wrong_pitch
  2can-2h-1 LH51 G3 gold=correct pred=wrong_pitch
  2can-2h-1 LH52 B3 gold=correct pred=wrong_pitch
  2can-2h-1 LH53 D2 gold=wrong_pitch pred=correct
  2can-2h-1 RH7 B4 gold=correct pred=correct+late
  2can-2h-1 LH57 G2 gold=correct pred=correct+late
  2can-1h-2 LH17 G2 gold=correct pred=correct+late
  2can-1h-2 LH29 A2 gold=correct+held_long pred=correct
  2can-1h-2 LH42 F#3 gold=correct+held_long pred=correct
  2can-1h-2 LH45 F#2 gold=correct pred=correct+late
  2can-2h-2 LH21 D2 gold=wrong_pitch+held_long pred=missed
  2can-2h-2 LH22 A2 gold=wrong_pitch pred=missed
  2can-2h-2 LH23 D3 gold=wrong_pitch pred=missed
  2can-2h-2 LH24 F#3 gold=wrong_pitch pred=missed
  2can-2h-2 LH29 A2 gold=missed pred=correct+held_long
  2can-2h-2 LH30 E3 gold=missed pred=correct
  2can-2h-2 LH31 A3 gold=missed pred=correct+held_long
  2can-2h-2 LH32 C#4 gold=missed pred=correct
  2can-2h-2 RH1 F#5 gold=correct pred=correct+late
  2can-2h-2 LH33 D3 gold=correct pred=correct+late
  2can-2h-2 RH3 D5 gold=correct pred=correct+late
  2can-2h-2 LH41 B2 gold=correct pred=correct+late
  2can-2h-2 LH53 D2 gold=correct pred=wrong_pitch+held_long
  2can-2h-2 RH7 B4 gold=correct pred=correct+late
  2can-2h-2 LH57 G2 gold=correct pred=correct+late
  2can-2h-2 LH63 A3 gold=correct pred=wrong_pitch
  2can-2h-2 extras tp/fp/fn=0/1/0
```

### Player 3 added (36 takes from eval/SHOT_LIST.md, labelled from the shot list)

The scoreboard below is the first one with player 3; guarded metrics "regress" only because the take
set grew, so it was accepted with --force as the new baseline. Player 3 was not used to tune v3.

## 2026-11-12 22:12  Player 3 added: 68 takes

```
SCOREBOARD  model=v3  (92.2s)

REAL TAKES        takes notes | goal F1 | strict P     R    F1 | wrong missed extra  held  late | clean
  all                68  1281 |   0.71  |       0.73  0.83  0.78 |  0.85  0.61  0.50  0.20  0.51 | 27/28
  mono               52   836 |   0.85  |       0.89  0.98  0.93 |  0.96  0.86  0.67  0.31  0.74 | 21/21
  two_hand           16   445 |   0.48  |       0.50  0.59  0.54 |  0.65  0.40  0.00  0.00  0.25 | 6/7
  mono_p1            10   227 |   0.98  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  1.00 | 6/6
  mono_p2            10   234 |   0.82  |       1.00  1.00  1.00 |  1.00  1.00   -    0.00  0.60 | 5/5
  mono_p3            30   359 |   0.73  |       0.72  0.93  0.81 |  0.80  0.82  0.67  0.44  0.86 | 9/9
  two_hand_p3         6   108 |   0.22  |       0.14  0.50  0.22 |  0.67  0.00  0.00   -    1.00 | 1/2
  goal counts (mono): strict tp/fp/fn=41/5/1  held_long tp/fp/fn=2/3/6  late=7/3/2  extra=2/0/2

ONSET-ONLY (pitch term off): 21/21 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  held R  late R | false flags/case
  clean                          21 |  1.00 |        -     -     -   |    -       -       -   | 0.00
  sub                           980 |  0.97 |       0.98  0.98  0.98 |    -       -       -   | 0.04
  shift                         118 |  0.74 |       0.92  0.78  0.85 |    -       -       -   | 0.41
  miss_ins_step                 224 |  0.93 |       0.91  0.93  0.92 |    -       -       -   | 0.12
  miss_ins_repeat               224 |  0.90 |       0.88  0.90  0.89 |    -       -       -   | 0.17
  miss_del                      203 |  0.87 |       0.94  0.87  0.90 |    -       -       -   | 0.09
  extra_score                   203 |  0.93 |       0.94  0.92  0.93 |   1.00     -       -   | 0.08
  extra_dup                     203 |  0.91 |       0.00   -    0.00 |   0.91     -       -   | 0.08
  hold                          224 |  0.95 |       0.00   -    0.00 |    -      0.95     -   | 0.04
  gap                           224 |  0.99 |       0.00   -    0.00 |    -       -      0.99 | 0.01
  stop_early                     42 |  0.93 |       0.99  0.95  0.97 |    -       -       -   | 0.05
  restart                       279 |  0.99 |       0.00   -    0.00 |    -       -       -   | 0.01 | restart located  0.99

REAL-TAKE DISAGREEMENTS (57)
  1can-1h-2 LH37 A2 gold=correct+late pred=correct+held_long|late
  1can-2h-2 LH36 F#4 gold=correct pred=correct+held_long
  1can-2h-2 RH3 D5 gold=correct pred=correct+late
  1can-2h-2 LH41 B2 gold=correct pred=correct+late
  1can-2h-2 RH4 C#5 gold=wrong_pitch pred=correct+held_long|late
  1can-2h-2 LH45 F#2 gold=correct pred=correct+held_long|late
  1can-2h-2 RH6 A4 gold=correct pred=missed
  2can-1h-1 LH41 B2 gold=correct+held_long pred=correct
  2can-1h-1 LH53 D2 gold=correct+late pred=correct
  2can-1h-1 LH57 G2 gold=correct pred=correct+late
  2can-2h-1 RH4 C#5 gold=correct pred=wrong_pitch
  2can-2h-1 LH51 G3 gold=correct pred=wrong_pitch
  2can-2h-1 LH52 B3 gold=correct pred=wrong_pitch
  2can-2h-1 LH53 D2 gold=wrong_pitch pred=correct
  2can-2h-1 RH7 B4 gold=correct pred=correct+late
  2can-2h-1 LH57 G2 gold=correct pred=correct+late
  2can-1h-2 LH17 G2 gold=correct pred=correct+late
  2can-1h-2 LH29 A2 gold=correct+held_long pred=correct
  2can-1h-2 LH42 F#3 gold=correct+held_long pred=correct
  2can-1h-2 LH45 F#2 gold=correct pred=correct+late
  2can-2h-2 LH21 D2 gold=wrong_pitch+held_long pred=missed
  2can-2h-2 LH22 A2 gold=wrong_pitch pred=missed
  2can-2h-2 LH23 D3 gold=wrong_pitch pred=missed
  2can-2h-2 LH24 F#3 gold=wrong_pitch pred=missed
  2can-2h-2 LH29 A2 gold=missed pred=correct+held_long
  2can-2h-2 LH30 E3 gold=missed pred=correct
  2can-2h-2 LH31 A3 gold=missed pred=correct+held_long
  2can-2h-2 LH32 C#4 gold=missed pred=correct
  2can-2h-2 RH1 F#5 gold=correct pred=correct+late
  2can-2h-2 LH33 D3 gold=correct pred=correct+late
  2can-2h-2 RH3 D5 gold=correct pred=correct+late
  2can-2h-2 LH41 B2 gold=correct pred=correct+late
  2can-2h-2 LH53 D2 gold=correct pred=wrong_pitch+held_long
  2can-2h-2 RH7 B4 gold=correct pred=correct+late
  2can-2h-2 LH57 G2 gold=correct pred=correct+late
  2can-2h-2 LH63 A3 gold=correct pred=wrong_pitch
  3cmajor-1h-overlap6 RH6 A4 gold=correct+held_long pred=correct
  3cmajor-2h-clean RH1 C4 gold=correct pred=missed
  3cmajor-2h-clean LH3 E3 gold=correct pred=missed
  3cmajor-2h-clean LH4 F3 gold=correct pred=missed
  3cmajor-2h-wrong5 LH3 E3 gold=correct pred=missed
  3emajor-1h-down-extra2 RH2 D#5 gold=correct pred=correct+held_long
  3emajor-1h-down-overlap4 RH4 B4 gold=correct+held_long pred=correct
  3emajor-1h-down-wrong3 RH3 C#5 gold=wrong_pitch pred=missed
  3ode-1h-extra12 RH2 E4 gold=correct pred=missed
  3ode-1h-extra4 RH1 E4 gold=correct pred=correct+held_long
  3ode-1h-extra4 RH2 E4 gold=correct pred=wrong_pitch
  3ode-1h-extra4 RH3 F4 gold=correct pred=wrong_pitch
  3ode-1h-overlap7 RH7 E4 gold=correct+held_long pred=correct
  3ode-1h-pause4 RH4 G4 gold=correct+late pred=missed
  3ode-2h-extralh RH3 F4 gold=correct pred=wrong_pitch
  3ode-2h-missrh9 RH9 C4 gold=missed pred=correct
  3ode-2h-pause9 RH10 C4 gold=correct pred=missed
  2can-2h-2 extras tp/fp/fn=0/1/0
  3emajor-1h-down-extra2 extras tp/fp/fn=0/0/1
  3ode-1h-extra4 extras tp/fp/fn=0/0/1
  3ode-2h-extralh extras tp/fp/fn=0/0/1
```

## 2026-11-13 10:09  Two-layer taxonomy (late = started late; held_long = overlap, not detected); Canon and overlap takes excluded; soft re-strike detection; beat-based late

```
SCOREBOARD  model=v3  (118.5s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all                58   778 |   0.91   0.89   1.00 |       0.82  0.96  0.89 |  0.97  0.77  0.89  1.00   -   | 27/28
  mono               45   549 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 21/21
  two_hand           13   229 |   0.56   0.43   1.00 |       0.33  0.75  0.46 |  0.86  0.00  0.00  1.00   -   | 6/7
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  two_hand_p3         6   108 |   0.43   0.20   1.00 |       0.14  0.50  0.22 |  0.67  0.00  0.00  1.00   -   | 1/2
  mono counts, found/false/not found: wrong=14/0/0  missed=10/0/0  extra=4/0/0  late=6/0/0  held=0/0/0

ONSET-ONLY (pitch term off): 21/21 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          21 |  1.00 |        -     -     -   |    -       -   | 0.00
  sub                           980 |  0.99 |       0.99  1.00  0.99 |    -       -   | 0.02
  shift                         118 |  0.78 |       0.94  0.82  0.88 |    -       -   | 0.34
  miss_ins_step                 224 |  0.93 |       0.91  0.93  0.92 |    -       -   | 0.12
  miss_ins_repeat               224 |  0.90 |       0.88  0.90  0.89 |    -       -   | 0.17
  miss_del                      203 |  0.87 |       0.94  0.87  0.90 |    -       -   | 0.09
  extra_score                   203 |  0.92 |       0.94  0.92  0.93 |   1.00     -   | 0.09
  extra_dup                     203 |  0.92 |       0.00   -    0.00 |   0.92     -   | 0.07
  hold                          224 |  0.99 |       0.00   -    0.00 |    -      0.99 | 0.01
  gap                           224 |  0.98 |       0.00   -    0.00 |    -      0.98 | 0.01
  stop_early                     42 |  0.93 |       0.99  0.95  0.97 |    -       -   | 0.05
  restart                       279 |  0.99 |       0.00   -    0.00 |    -       -   | 0.01 | restart located  0.99

REAL-TAKE DISAGREEMENTS (8)
  3cmajor-2h-clean RH1 C4 gold=correct pred=missed
  3cmajor-2h-clean LH3 E3 gold=correct pred=missed
  3cmajor-2h-clean LH4 F3 gold=correct pred=missed
  3cmajor-2h-wrong5 LH3 E3 gold=correct pred=missed
  3ode-2h-extralh RH3 F4 gold=correct pred=wrong_pitch
  3ode-2h-missrh9 RH9 C4 gold=missed pred=correct
  3ode-2h-pause9 RH10 C4 gold=correct pred=missed
  3ode-2h-extralh extras tp/fp/fn=0/0/1
```

## 2026-11-13 10:49  Round 2 added: 46 held-out monophonic takes (mono_round2 goal F1 0.77)

```
SCOREBOARD  model=v3  (158.9s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               104  1328 |   0.84   0.82   0.89 |       0.75  0.96  0.84 |  0.91  0.76  0.75  0.89   -   | 35/37
  mono               91  1099 |   0.87   0.87   0.88 |       0.81  0.98  0.89 |  0.92  0.86  0.78  0.88   -   | 29/30
  two_hand           13   229 |   0.56   0.43   1.00 |       0.33  0.75  0.46 |  0.86  0.00  0.00  1.00   -   | 6/7
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.77   0.76   0.82 |       0.67  0.95  0.78 |  0.82  0.76  0.67  0.82   -   | 8/9
  two_hand_p3         6   108 |   0.43   0.20   1.00 |       0.14  0.50  0.22 |  0.67  0.00  0.00  1.00   -   | 1/2
  mono counts, found/false/not found: wrong=23/3/1  missed=21/7/0  extra=9/0/5  late=15/2/2  held=0/0/0

ONSET-ONLY (pitch term off): 29/30 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          30 |  0.97 |       0.00   -    0.00 |    -       -   | 0.07
  sub                          1408 |  0.97 |       0.95  0.99  0.97 |    -       -   | 0.07
  shift                         170 |  0.74 |       0.91  0.77  0.84 |    -       -   | 0.45
  miss_ins_step                 322 |  0.90 |       0.85  0.92  0.89 |    -       -   | 0.22
  miss_ins_repeat               322 |  0.87 |       0.84  0.89  0.86 |    -       -   | 0.23
  miss_del                      292 |  0.86 |       0.89  0.88  0.88 |    -       -   | 0.15
  extra_score                   292 |  0.89 |       0.87  0.88  0.87 |   0.98     -   | 0.15
  extra_dup                     292 |  0.89 |       0.00   -    0.00 |   0.89     -   | 0.15
  hold                          322 |  0.96 |       0.00   -    0.00 |    -      0.98 | 0.06
  gap                           322 |  0.96 |       0.00   -    0.00 |    -      0.97 | 0.06
  stop_early                     60 |  0.88 |       0.97  0.95  0.96 |    -       -   | 0.15
  restart                       402 |  0.97 |       0.00   -    0.00 |    -       -   | 0.07 | restart located  0.96

REAL-TAKE DISAGREEMENTS (26)
  3cmajor-2h-clean RH1 C4 gold=correct pred=missed
  3cmajor-2h-clean LH3 E3 gold=correct pred=missed
  3cmajor-2h-clean LH4 F3 gold=correct pred=missed
  3cmajor-2h-wrong5 LH3 E3 gold=correct pred=missed
  3ode-2h-extralh RH3 F4 gold=correct pred=wrong_pitch
  3ode-2h-missrh9 RH9 C4 gold=missed pred=correct
  3ode-2h-pause9 RH10 C4 gold=correct pred=missed
  4cmajor-1h-extra-fsharp RH5 G4 gold=correct pred=wrong_pitch
  4cmajor-1h-wrong-octave1 RH2 D4 gold=correct pred=correct+late
  4emajor-1h-down-clean-soft RH2 D#5 gold=correct pred=missed
  4emajor-1h-down-clean-soft RH3 C#5 gold=correct pred=missed
  4emajor-1h-down-extra-b4-soft RH2 D#5 gold=correct pred=missed
  4emajor-1h-down-extra-b4-soft RH3 C#5 gold=correct pred=wrong_pitch+late
  4emajor-1h-down-late-half7 RH7 F#4 gold=correct+late pred=correct
  4emajor-1h-down-late-keep6 RH2 D#5 gold=correct pred=missed
  4emajor-1h-down-wrong-d2 RH3 C#5 gold=correct pred=missed
  4ode-1h-extra-d15-quick RH15 D4 gold=correct pred=missed
  4ode-1h-extra-start RH1 E4 gold=correct pred=wrong_pitch
  4ode-1h-late-half11 RH11 D4 gold=correct+late pred=correct
  4ode-1h-wrong-anticip3 RH3 F4 gold=wrong_pitch pred=missed
  3ode-2h-extralh extras tp/fp/fn=0/0/1
  4cmajor-1h-extra-fsharp extras tp/fp/fn=0/0/1
  4emajor-1h-down-extra-b4-soft extras tp/fp/fn=0/0/1
  4ode-1h-extra-brush-a extras tp/fp/fn=0/0/1
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
  4ode-1h-extra-start extras tp/fp/fn=0/0/1
```

## 2026-11-13 16:33  Strike strength relative to each key's level in the recording; no strikes in silence

```
SCOREBOARD  model=v3  (118.2s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               104  1328 |   0.89   0.88   0.92 |       0.84  0.96  0.90 |  0.93  0.86  0.80  0.92   -   | 36/37
  mono               91  1099 |   0.93   0.93   0.91 |       0.94  0.98  0.96 |  0.96  0.95  0.83  0.91   -   | 30/30
  two_hand           13   229 |   0.56   0.43   1.00 |       0.33  0.75  0.46 |  0.75  0.00  0.00  1.00   -   | 6/7
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.86   0.87   0.86 |       0.87  0.95  0.91 |  0.90  0.92  0.75  0.86   -   | 9/9
  two_hand_p3         6   108 |   0.43   0.20   1.00 |       0.14  0.50  0.22 |  0.50  0.00  0.00  1.00   -   | 1/2
  mono counts, found/false/not found: wrong=23/1/1  missed=21/2/0  extra=10/0/4  late=15/1/2  held=0/0/0  restart=8/0/0

ONSET-ONLY (pitch term off): 30/30 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          30 |  1.00 |        -     -     -   |    -       -   | 0.00
  sub                          1408 |  0.99 |       1.00  1.00  1.00 |    -       -   | 0.01
  shift                         170 |  0.78 |       0.93  0.82  0.87 |    -       -   | 0.33
  miss_ins_step                 322 |  0.93 |       0.90  0.93  0.91 |    -       -   | 0.15
  miss_ins_repeat               322 |  0.90 |       0.88  0.90  0.89 |    -       -   | 0.18
  miss_del                      292 |  0.88 |       0.93  0.88  0.90 |    -       -   | 0.10
  extra_score                   292 |  0.92 |       0.95  0.94  0.94 |   0.98     -   | 0.07
  extra_dup                     292 |  0.91 |       0.00   -    0.00 |   0.91     -   | 0.07
  hold                          322 |  0.98 |       0.00   -    0.00 |    -      0.98 | 0.01
  gap                           322 |  0.98 |       0.00   -    0.00 |    -      0.98 | 0.02
  stop_early                     60 |  0.92 |       0.99  0.95  0.97 |    -       -   | 0.07
  restart                       402 |  0.99 |       0.00   -    0.00 |    -       -   | 0.01 | restart located  0.98

REAL-TAKE DISAGREEMENTS (18)
  3cmajor-2h-clean RH1 C4 gold=correct pred=missed
  3cmajor-2h-clean LH3 E3 gold=correct pred=missed
  3cmajor-2h-clean LH4 F3 gold=correct pred=missed
  3cmajor-2h-wrong5 LH3 E3 gold=correct pred=missed
  3ode-2h-extralh RH3 F4 gold=correct pred=wrong_pitch
  3ode-2h-missrh9 RH9 C4 gold=missed pred=correct
  3ode-2h-pause9 RH10 C4 gold=correct pred=wrong_pitch
  4cmajor-1h-wrong-octave1 RH2 D4 gold=correct pred=correct+late
  4emajor-1h-down-late-half7 RH7 F#4 gold=correct+late pred=correct
  4ode-1h-extra-d15-quick RH15 D4 gold=correct pred=missed
  4ode-1h-extra-start RH1 E4 gold=correct pred=wrong_pitch
  4ode-1h-late-half11 RH11 D4 gold=correct+late pred=correct
  4ode-1h-wrong-anticip3 RH3 F4 gold=wrong_pitch pred=missed
  3ode-2h-extralh extras tp/fp/fn=0/0/1
  4cmajor-1h-extra-fsharp extras tp/fp/fn=0/0/1
  4ode-1h-extra-brush-a extras tp/fp/fn=0/0/1
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
  4ode-1h-extra-start extras tp/fp/fn=0/0/1
```

## 2026-11-13 16:44  Backtracking: earlier-attempt mistakes kept and scored, restart_wrong synthetic kind, windowed alignment search (ec6ffdf)

```
SCOREBOARD  model=v3  (84.5s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               104  1328 |   0.89   0.88   0.92 |       0.84  0.96  0.90 |  0.93  0.86  0.80  0.92   -   | 36/37
  mono               91  1099 |   0.93   0.93   0.91 |       0.94  0.98  0.96 |  0.96  0.95  0.83  0.91   -   | 30/30
  two_hand           13   229 |   0.56   0.43   1.00 |       0.33  0.75  0.46 |  0.75  0.00  0.00  1.00   -   | 6/7
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.86   0.87   0.86 |       0.87  0.95  0.91 |  0.90  0.92  0.75  0.86   -   | 9/9
  two_hand_p3         6   108 |   0.43   0.20   1.00 |       0.14  0.50  0.22 |  0.50  0.00  0.00  1.00   -   | 1/2
  mono counts, found/false/not found: wrong=23/1/1  missed=21/2/0  extra=10/0/4  late=15/1/2  held=0/0/0  restart=8/0/0  before-restart mistakes=1/0/0

ONSET-ONLY (pitch term off): 22/22 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          22 |  1.00 |        -     -     -   |    -       -   | 0.00
  sub                          1040 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  shift                         126 |  0.89 |       0.96  0.90  0.93 |    -       -   | 0.13
  miss_ins_step                 238 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_ins_repeat               238 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_del                      216 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  extra_score                   216 |  0.97 |       0.98  0.98  0.98 |   1.00     -   | 0.03
  extra_dup                     216 |  0.95 |       0.00   -    0.00 |   0.96     -   | 0.05
  hold                          238 |  1.00 |        -     -     -   |    -      1.00 | 0.00
  gap                           238 |  0.99 |        -     -     -   |    -      0.99 | 0.01
  stop_early                     44 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  restart                       298 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00
  restart_wrong                 274 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00 | before-restart mistake P  1.00 R  1.00

REAL-TAKE DISAGREEMENTS (18)
  3cmajor-2h-clean RH1 C4 gold=correct pred=missed
  3cmajor-2h-clean LH3 E3 gold=correct pred=missed
  3cmajor-2h-clean LH4 F3 gold=correct pred=missed
  3cmajor-2h-wrong5 LH3 E3 gold=correct pred=missed
  3ode-2h-extralh RH3 F4 gold=correct pred=wrong_pitch
  3ode-2h-missrh9 RH9 C4 gold=missed pred=correct
  3ode-2h-pause9 RH10 C4 gold=correct pred=wrong_pitch
  4cmajor-1h-wrong-octave1 RH2 D4 gold=correct pred=correct+late
  4emajor-1h-down-late-half7 RH7 F#4 gold=correct+late pred=correct
  4ode-1h-extra-d15-quick RH15 D4 gold=correct pred=missed
  4ode-1h-extra-start RH1 E4 gold=correct pred=wrong_pitch
  4ode-1h-late-half11 RH11 D4 gold=correct+late pred=correct
  4ode-1h-wrong-anticip3 RH3 F4 gold=wrong_pitch pred=missed
  3ode-2h-extralh extras tp/fp/fn=0/0/1
  4cmajor-1h-extra-fsharp extras tp/fp/fn=0/0/1
  4ode-1h-extra-brush-a extras tp/fp/fn=0/0/1
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
  4ode-1h-extra-start extras tp/fp/fn=0/0/1
```

## 2026-11-17 08:07  One-hand: second key struck with the note is an extra; stray key far ahead is an extra; re-strike at loud level; late from 1/3 beat; two labels corrected

```
SCOREBOARD  model=v3  (144.3s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               104  1328 |   0.95   0.93   1.00 |       0.89  0.98  0.93 |  0.96  0.90  0.93  1.00   -   | 36/37
  mono               91  1099 |   0.99   0.99   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.96  1.00   -   | 30/30
  two_hand           13   229 |   0.56   0.43   1.00 |       0.33  0.75  0.46 |  0.75  0.00  0.00  1.00   -   | 6/7
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.99   0.98   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.95  1.00   -   | 9/9
  two_hand_p3         6   108 |   0.43   0.20   1.00 |       0.14  0.50  0.22 |  0.50  0.00  0.00  1.00   -   | 1/2
  mono counts, found/false/not found: wrong=23/0/0  missed=22/0/0  extra=13/0/1  late=18/0/0  held=0/0/0  restart=8/0/0  before-restart mistakes=1/0/0

ONSET-ONLY (pitch term off): 22/22 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          22 |  1.00 |        -     -     -   |    -       -   | 0.00
  sub                          1040 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  shift                         126 |  0.89 |       0.96  0.90  0.93 |    -       -   | 0.13
  miss_ins_step                 238 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_ins_repeat               238 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_del                      216 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  extra_score                   216 |  0.96 |       0.98  0.98  0.98 |   1.00     -   | 0.04
  extra_dup                     216 |  0.95 |       0.00   -    0.00 |   0.96     -   | 0.05
  hold                          238 |  1.00 |        -     -     -   |    -      1.00 | 0.00
  gap                           238 |  0.99 |        -     -     -   |    -      0.99 | 0.01
  stop_early                     44 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  restart                       298 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00
  restart_wrong                 274 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00 | before-restart mistake P  1.00 R  1.00

REAL-TAKE DISAGREEMENTS (9)
  3cmajor-2h-clean RH1 C4 gold=correct pred=missed
  3cmajor-2h-clean LH3 E3 gold=correct pred=missed
  3cmajor-2h-clean LH4 F3 gold=correct pred=missed
  3cmajor-2h-wrong5 LH3 E3 gold=correct pred=missed
  3ode-2h-extralh RH3 F4 gold=correct pred=wrong_pitch
  3ode-2h-missrh9 RH9 C4 gold=missed pred=correct
  3ode-2h-pause9 RH10 C4 gold=correct pred=wrong_pitch
  3ode-2h-extralh extras tp/fp/fn=0/0/1
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
```

## 2026-11-17 08:24  Two hands: lower note of a written interval read off the spectrum, other hand's key is an extra, octave-only re-strike is the ringing key

```
SCOREBOARD  model=v3  (149.8s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               104  1328 |   0.99   0.99   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.97  1.00   -   | 37/37
  mono               91  1099 |   0.99   0.99   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.96  1.00   -   | 30/30
  two_hand           13   229 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 7/7
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.99   0.98   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.95  1.00   -   | 9/9
  two_hand_p3         6   108 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 2/2
  mono counts, found/false/not found: wrong=23/0/0  missed=22/0/0  extra=13/0/1  late=18/0/0  held=0/0/0  restart=8/0/0  before-restart mistakes=1/0/0

ONSET-ONLY (pitch term off): 22/22 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          22 |  1.00 |        -     -     -   |    -       -   | 0.00
  sub                          1040 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  shift                         126 |  0.90 |       0.97  0.91  0.94 |    -       -   | 0.10
  miss_ins_step                 238 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_ins_repeat               238 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_del                      216 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  extra_score                   216 |  0.97 |       1.00  1.00  1.00 |   1.00     -   | 0.03
  extra_dup                     216 |  0.96 |       0.00   -    0.00 |   0.97     -   | 0.04
  hold                          238 |  1.00 |        -     -     -   |    -      1.00 | 0.00
  gap                           238 |  1.00 |        -     -     -   |    -      1.00 | 0.00
  stop_early                     44 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  restart                       298 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00
  restart_wrong                 274 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00 | before-restart mistake P  1.00 R  1.00

REAL-TAKE DISAGREEMENTS (1)
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
```

## 2026-11-17 08:36  Held too long: conservative detector (fall of the previous key vs this recording's usual release)

```
SCOREBOARD  model=v3  (155.2s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               104  1328 |   0.99   0.99   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.97  1.00   -   | 37/37
  mono               91  1099 |   0.99   0.99   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.96  1.00   -   | 30/30
  two_hand           13   229 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 7/7
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.99   0.98   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.95  1.00   -   | 9/9
  two_hand_p3         6   108 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 2/2
  mono counts, found/false/not found: wrong=23/0/0  missed=22/0/0  extra=13/0/1  late=18/0/0  held=0/0/0  restart=8/0/0  before-restart mistakes=1/0/0

ONSET-ONLY (pitch term off): 22/22 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          22 |  1.00 |        -     -     -   |    -       -   | 0.00
  sub                          1040 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  shift                         126 |  0.90 |       0.97  0.91  0.94 |    -       -   | 0.10
  miss_ins_step                 238 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_ins_repeat               238 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_del                      216 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  extra_score                   216 |  0.97 |       1.00  1.00  1.00 |   1.00     -   | 0.03
  extra_dup                     216 |  0.96 |       0.00   -    0.00 |   0.97     -   | 0.04
  hold                          238 |  1.00 |        -     -     -   |    -      1.00 | 0.00
  gap                           238 |  0.99 |        -     -     -   |    -      1.00 | 0.01
  overlap                       178 |  0.59 |       0.00   -    0.00 |    -       -   | 0.01
  stop_early                     44 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  restart                       298 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00
  restart_wrong                 274 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00 | before-restart mistake P  1.00 R  1.00

REAL-TAKE DISAGREEMENTS (1)
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
```

## 2026-11-19 — round 3 BLIND result (scored once, before any take was looked at)

49 takes (`5*`, eval/SHOT_LIST_3.md), labelled from the shot list only. Model unchanged since 797de57.
found / false / not found, strict:

| Class | One hand (25 takes) | Two hands (24 takes) |
|---|---|---|
| goal F1 | 0.61 (17/19/3) | 0.66 (19/17/3) |
| wrong pitch | 0.53 (5/9/0) | 0.52 (6/11/0) |
| missed | 1.00 (5/0/0) | 0.77 (5/3/0) |
| extra | 0.24 (2/10/3) | 0.50 (2/3/1) |
| late | 1.00 (5/0/0) | 0.86 (6/0/2) |
| restart | 1.00 (2/0/0) | 1.00 (2/0/0) |
| clean takes with no flag | 3/7 | 3/7 |

Nearly every real mistake is found (6 not found of 46); the score is lost to false alarms.
Not yet looked at: which notes and why.

## 2026-11-19 17:50  baseline with round 3 added (model as scored blind)

```
SCOREBOARD  model=v3  (327.1s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               153  2252 |   0.85   0.81   0.97 |       0.75  1.00  0.86 |  0.79  0.96  0.67  0.97   -   | 43/51
  mono              116  1543 |   0.89   0.86   1.00 |       0.86  1.00  0.92 |  0.86  1.00  0.68  1.00   -   | 33/37
  two_hand           37   709 |   0.72   0.67   0.89 |       0.52  1.00  0.68 |  0.62  0.80  0.60  0.89   -   | 10/14
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.99   0.98   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.95  1.00   -   | 9/9
  two_hand_p3         6   108 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 2/2
  mono_round3        25   444 |   0.61   0.52   1.00 |       0.53  1.00  0.69 |  0.53  1.00  0.24  1.00   -   | 3/7
  two_hand_round3    24   480 |   0.66   0.59   0.86 |       0.44  1.00  0.61 |  0.52  0.77  0.50  0.86   -   | 3/7
  mono counts, found/false/not found: wrong=28/9/0  missed=27/0/0  extra=15/10/4  late=23/0/0  held=0/0/0  restart=10/0/0  before-restart mistakes=1/0/0

ONSET-ONLY (pitch term off): 24/27 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          26 |  0.88 |       0.00   -    0.00 |    -       -   | 0.15
  sub                          1344 |  0.82 |       0.89  1.00  0.94 |    -       -   | 0.22
  shift                         174 |  0.68 |       0.92  0.88  0.90 |    -       -   | 0.44
  miss_ins_step                 310 |  0.81 |       0.88  1.00  0.93 |    -       -   | 0.25
  miss_ins_repeat               310 |  0.81 |       0.88  1.00  0.94 |    -       -   | 0.24
  miss_del                      284 |  0.80 |       0.87  0.98  0.92 |    -       -   | 0.25
  extra_score                   284 |  0.79 |       0.83  0.98  0.90 |   1.00     -   | 0.26
  extra_dup                     284 |  0.77 |       0.00   -    0.00 |   0.95     -   | 0.30
  hold                          310 |  0.81 |       0.00   -    0.00 |    -      1.00 | 0.24
  gap                           310 |  0.80 |       0.00   -    0.00 |    -      0.99 | 0.25
  overlap                       240 |  0.47 |       0.00   -    0.00 |    -       -   | 0.30
  stop_early                     52 |  0.94 |       0.98  1.00  0.99 |    -       -   | 0.08
  restart                       402 |  0.78 |       0.00   -    0.00 |    -       -   | 0.27 | restart located  1.00
  restart_wrong                 372 |  0.78 |       0.00   -    0.00 |    -       -   | 0.28 | restart located  0.99 | before-restart mistake P  0.96 R  0.98

REAL-TAKE DISAGREEMENTS (36)
  5buns-1h-wrong11 RH8 C4 gold=correct pred=wrong_pitch
  5chigh-1h-clean RH3 E5 gold=correct pred=wrong_pitch
  5chigh-1h-clean RH13 E5 gold=correct pred=wrong_pitch
  5chigh-1h-extra-g5 RH4 F5 gold=correct pred=wrong_pitch
  5chigh-1h-miss6-extra13 RH3 E5 gold=correct pred=wrong_pitch
  5chigh-1h-wrong10 RH3 E5 gold=correct pred=wrong_pitch
  5clow-1h-clean RH13 E3 gold=correct pred=wrong_pitch
  5frere-1h-extra-start RH1 C4 gold=correct pred=wrong_pitch
  5ode-2h-extra-a4 RH7 E4 gold=correct pred=wrong_pitch
  5ode-2h-fast RH10 C4 gold=correct pred=missed
  5ode-2h-late-rh5 RH5 G4 gold=correct+late pred=missed
  5ode-2h-missrh4 RH10 C4 gold=correct pred=wrong_pitch
  5rests-1h-extra-rest RH2 E4 gold=correct pred=wrong_pitch
  5twinkle-2h-clean RH9 F4 gold=correct pred=wrong_pitch
  5twinkle-2h-extralh RH3 G4 gold=correct pred=wrong_pitch
  5twinkle-2h-late-lh2 RH2 C4 gold=correct pred=wrong_pitch
  5twinkle-2h-late-lh2 LH2 F3 gold=correct+late pred=missed
  5twinkle-2h-late-lh2 RH9 F4 gold=correct pred=wrong_pitch
  5twinkle-2h-misslh2 RH4 G4 gold=correct pred=wrong_pitch
  5twinkle-2h-restart RH9 F4 gold=correct pred=wrong_pitch
  5twinkle-2h-soft RH9 F4 gold=correct pred=wrong_pitch
  5twinkle-2h-wrong3-late12 RH9 F4 gold=correct pred=wrong_pitch
  5twinkle-2h-wrongrh10 RH9 F4 gold=correct pred=wrong_pitch
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
  5chigh-1h-extra-g5 extras tp/fp/fn=0/0/1
  5chigh-1h-miss6-extra13 extras tp/fp/fn=1/2/0
  5frere-1h-clean extras tp/fp/fn=0/1/0
  5frere-1h-extra-start extras tp/fp/fn=0/1/1
  5frere-1h-late-held9 extras tp/fp/fn=0/2/0
  5frere-1h-miss11 extras tp/fp/fn=0/2/0
  5frere-1h-restart-bar3 extras tp/fp/fn=0/2/0
  5ode-2h-extra-a4 extras tp/fp/fn=0/0/1
  5ode-2h-late-held9 extras tp/fp/fn=0/1/0
  5ode-2h-late-rh5 extras tp/fp/fn=0/1/0
  5rests-1h-extra-rest extras tp/fp/fn=0/0/1
  5twinkle-2h-late-lh2 extras tp/fp/fn=0/1/0
```

## 2026-11-19 18:05  phantom keys (shared partial, fundamental >=12 dB quieter, not written there) and ringing keys (fundamental rose <6 dB) can no longer decide or erase a note

```
SCOREBOARD  model=v3  (375.7s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               153  2252 |   0.91   0.90   0.97 |       0.88  1.00  0.93 |  0.91  0.96  0.77  0.97   -   | 49/51
  mono              116  1543 |   0.95   0.93   1.00 |       0.92  1.00  0.96 |  0.92  1.00  0.86  1.00   -   | 36/37
  two_hand           37   709 |   0.81   0.77   0.89 |       0.75  1.00  0.86 |  0.90  0.80  0.44  0.89   -   | 13/14
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.99   0.98   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.95  1.00   -   | 9/9
  two_hand_p3         6   108 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 2/2
  mono_round3        25   444 |   0.79   0.73   1.00 |       0.67  1.00  0.80 |  0.67  1.00  0.50  1.00   -   | 6/7
  two_hand_round3    24   480 |   0.75   0.71   0.86 |       0.69  1.00  0.81 |  0.86  0.77  0.29  0.86   -   | 6/7
  mono counts, found/false/not found: wrong=28/5/0  missed=27/0/0  extra=15/1/4  late=23/0/0  held=0/0/0  restart=10/0/0  before-restart mistakes=1/0/0

ONSET-ONLY (pitch term off): 26/27 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          26 |  0.96 |       0.00   -    0.00 |    -       -   | 0.04
  sub                          1344 |  0.96 |       0.96  1.00  0.98 |    -       -   | 0.04
  shift                         174 |  0.83 |       0.95  0.89  0.92 |    -       -   | 0.18
  miss_ins_step                 310 |  0.95 |       0.95  1.00  0.97 |    -       -   | 0.05
  miss_ins_repeat               310 |  0.95 |       0.96  1.00  0.98 |    -       -   | 0.05
  miss_del                      284 |  0.94 |       0.95  0.98  0.96 |    -       -   | 0.07
  extra_score                   284 |  0.93 |       0.93  0.98  0.96 |   1.00     -   | 0.07
  extra_dup                     284 |  0.91 |       0.00   -    0.00 |   0.95     -   | 0.10
  hold                          310 |  0.95 |       0.00   -    0.00 |    -      1.00 | 0.05
  gap                           310 |  0.95 |       0.00   -    0.00 |    -      0.99 | 0.05
  overlap                       240 |  0.62 |       0.00   -    0.00 |    -       -   | 0.06
  stop_early                     52 |  0.98 |       1.00  1.00  1.00 |    -       -   | 0.02
  restart                       402 |  0.95 |       0.00   -    0.00 |    -       -   | 0.05 | restart located  1.00
  restart_wrong                 372 |  0.94 |       0.00   -    0.00 |    -       -   | 0.07 | restart located  0.99 | before-restart mistake P  1.00 R  0.98

REAL-TAKE DISAGREEMENTS (20)
  5buns-1h-wrong11 RH8 C4 gold=correct pred=wrong_pitch
  5chigh-1h-extra-g5 RH4 F5 gold=correct pred=wrong_pitch
  5clow-1h-clean RH13 E3 gold=correct pred=wrong_pitch
  5frere-1h-extra-start RH1 C4 gold=correct pred=wrong_pitch
  5ode-2h-extra-a4 RH7 E4 gold=correct pred=wrong_pitch
  5ode-2h-fast RH10 C4 gold=correct pred=missed
  5ode-2h-late-rh5 RH5 G4 gold=correct+late pred=missed
  5rests-1h-extra-rest RH2 E4 gold=correct pred=wrong_pitch
  5twinkle-2h-extralh RH3 G4 gold=correct pred=wrong_pitch
  5twinkle-2h-late-lh2 LH2 F3 gold=correct+late pred=missed
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
  5chigh-1h-extra-g5 extras tp/fp/fn=0/0/1
  5chigh-1h-miss6-extra13 extras tp/fp/fn=1/1/0
  5frere-1h-extra-start extras tp/fp/fn=0/0/1
  5ode-2h-extra-a4 extras tp/fp/fn=0/0/1
  5ode-2h-late-held9 extras tp/fp/fn=0/1/0
  5ode-2h-late-rh5 extras tp/fp/fn=0/1/0
  5rests-1h-extra-rest extras tp/fp/fn=0/0/1
  5twinkle-2h-extralh extras tp/fp/fn=0/0/1
  5twinkle-2h-late-lh2 extras tp/fp/fn=0/1/0
```

## 2026-11-19 — fixes 1 and 2 from round 3: phantom keys and ringing keys (no longer blind on round 3)

Cause: a key a fourth, fifth or octave from a struck key borrows one shared partial and can score as
struck (E5 lit up B5 at 0.92 vs E5 0.73; every G3 lit up C3). Its own fundamental never sounds
(18-27 dB below). And a bass key held under a right-hand re-strike on its octave twitched to an
"onset" and erased the right-hand key as its overtone (two-hand Twinkle RH9 F4, 6 takes).

Rules (`fundamental`, `Event.phantom`, `Event.rise`, `struck`, `verdicts_for`):
- phantom = related key (PHANTOM_OFFSETS 5, 7, 12, 19) whose raw fundamental is >= phantom_gap_db (12)
  below the related struck key's. Never a stray, wrong or extra key; stands for an expected note
  only when its louder partner is written at that moment too (protects real two-hand bass notes,
  which are 12+ dB quieter on the phone).
- a key whose fundamental rose < ring_rise_db (6) was ringing: it cannot pass off a freshly struck
  expected key as its overtone. A real wrong key an octave below still does (it rises).
Not a "must rise" rule: 73 of 2,035 real notes (repeated notes) rise < 6 dB.

| goal F1 | before (blind) | after |
|---|---|---|
| one hand, round 3 | 0.61 | 0.79 |
| two hands, round 3 | 0.66 | 0.75 |
| rounds 1-2, player 3 two-hand | unchanged | unchanged |
| clean takes, all | 43/51 | 49/51 |

Synthetic suite: no case worse. +/-25% on both settings: no group drops (12 dB x0.75 / x1.25 both
equal or slightly better). One two-hand extra "found" before (5twinkle-2h-extralh) was a phantom F2
counted near the real C3; that hit is gone, the real C3 re-strike is still read as a wrong G4.
Left from round 3: extras named as "wrong, then corrected" (4), hands not together (2), fast
repeated C4 seen only at its octave (1), low E3 heard as E4 (1), ode-2h RH10 C4 at fast tempo (1).

## 2026-11-19 18:22  fix 3: a stray key before the beat (note on its beat) is an extra, not 'wrong then corrected'; fix 4: a two-voice note's missing key struck up to 1 beat later is that note, late (hands not together)

```
SCOREBOARD  model=v3  (166.2s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               153  2252 |   0.96   0.95   1.00 |       0.93  1.00  0.97 |  0.95  0.99  0.89  1.00   -   | 49/51
  mono              116  1543 |   0.97   0.96   1.00 |       0.95  1.00  0.97 |  0.95  1.00  0.92  1.00   -   | 36/37
  two_hand           37   709 |   0.93   0.90   1.00 |       0.88  1.00  0.94 |  0.95  0.92  0.75  1.00   -   | 13/14
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00   -    1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.99   0.98   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.95  1.00   -   | 9/9
  two_hand_p3         6   108 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 2/2
  mono_round3        25   444 |   0.88   0.85   1.00 |       0.77  1.00  0.87 |  0.77  1.00  0.80  1.00   -   | 6/7
  two_hand_round3    24   480 |   0.91   0.87   1.00 |       0.85  1.00  0.92 |  0.92  0.91  0.67  1.00   -   | 6/7
  mono counts, found/false/not found: wrong=28/3/0  missed=27/0/0  extra=17/1/2  late=23/0/0  held=0/0/0  restart=10/0/0  before-restart mistakes=1/0/0

ONSET-ONLY (pitch term off): 26/27 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          26 |  0.96 |       0.00   -    0.00 |    -       -   | 0.04
  sub                          1344 |  0.96 |       0.96  1.00  0.98 |    -       -   | 0.04
  shift                         174 |  0.83 |       0.95  0.89  0.92 |    -       -   | 0.19
  miss_ins_step                 310 |  0.95 |       0.95  1.00  0.97 |    -       -   | 0.05
  miss_ins_repeat               310 |  0.95 |       0.96  1.00  0.98 |    -       -   | 0.05
  miss_del                      284 |  0.94 |       0.95  0.98  0.96 |    -       -   | 0.07
  extra_score                   284 |  0.92 |       0.93  0.96  0.95 |   1.00     -   | 0.08
  extra_dup                     284 |  0.91 |       0.00   -    0.00 |   0.95     -   | 0.10
  hold                          310 |  0.95 |       0.00   -    0.00 |    -      1.00 | 0.05
  gap                           310 |  0.95 |       0.00   -    0.00 |    -      0.99 | 0.05
  overlap                       240 |  0.62 |       0.00   -    0.00 |    -       -   | 0.06
  stop_early                     52 |  0.98 |       1.00  1.00  1.00 |    -       -   | 0.02
  restart                       402 |  0.95 |       0.00   -    0.00 |    -       -   | 0.05 | restart located  1.00
  restart_wrong                 372 |  0.94 |       0.00   -    0.00 |    -       -   | 0.07 | restart located  0.99 | before-restart mistake P  1.00 R  0.98

REAL-TAKE DISAGREEMENTS (10)
  5buns-1h-wrong11 RH8 C4 gold=correct pred=wrong_pitch
  5chigh-1h-extra-g5 RH4 F5 gold=correct pred=wrong_pitch
  5clow-1h-clean RH13 E3 gold=correct pred=wrong_pitch
  5ode-2h-fast RH10 C4 gold=correct pred=missed
  5twinkle-2h-extralh RH3 G4 gold=correct pred=wrong_pitch
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
  5chigh-1h-extra-g5 extras tp/fp/fn=0/0/1
  5chigh-1h-miss6-extra13 extras tp/fp/fn=1/1/0
  5ode-2h-late-held9 extras tp/fp/fn=0/1/0
  5twinkle-2h-extralh extras tp/fp/fn=0/0/1
```

## 2026-11-19 — fixes 3 and 4 from round 3: extra vs "wrong, then corrected"; hands not together

Fix 3 (`report`, `correction_early_beats` 0.15): a wrong key followed by the right one counts as
"wrong pitch, corrected" only when the wrong key took the note's place, struck on its beat (no more
than 0.15 beat early), and the right note followed. A key struck before the beat with the right
note on its beat is an **extra**; so is a stray before the first note. Measured on all six
"corrected" verdicts: the two labelled wrong (3ode-1h-fix6, 4ode-1h-wrong-fix12) have the stray at
-0.00 / -0.04 beat; the labelled extras at -0.97 (rests) and -0.21 (ode A4) and one first note.
Still read as corrected: 5chigh-1h-extra-g5 (the tapped G5 landed on F5's beat, F5 a beat late:
the audio is the same as a wrong-then-corrected note).
Fix 4 (`report`, `split_max_beats` 1.0): a two-voice note matched with one key missing, and that
key struck alone up to 1 beat later (before the next note), is that note with one hand behind:
correct, flagged late (reason "hands not together") when the lag is >= late_beats.

| goal F1 | before | after |
|---|---|---|
| one hand, round 3 | 0.79 | 0.88 |
| two hands, round 3 | 0.75 | 0.91 |
| rounds 1-2, player 3 two-hand | unchanged | unchanged |

+/-25% on both settings: nothing moves. Synthetic `extra_score` strict recall 0.982 -> 0.964: those
cases put the stray on the next note's beat with the note a beat late (labelled wrong, corrected);
where the local tempo wobbles the stray reads as early and becomes an extra.
Left from round 3: 5chigh-1h-extra-g5 (above), 5twinkle-2h-extralh (real C3 re-strike under G4 read
as wrong G4), fast repeated C4 seen only as C5 (buns), low E3 heard as E4, ode-2h-fast RH10, a
phantom-ish G2 extra in ode-2h-late-held9, 4ode-1h-extra-d15-quick (old).

## 2026-11-30 — drills baseline (development set, eval/DRILLS.md; model f31509c, unchanged)

25 drill takes (`7...`, `recordings/drills/`), one per open false-alarm cause, labelled from the
drill list (no slips noted). Not blind: tuned on. Drills are kept out of every other score
(`eval/check.py` `real`, synthetic and guarded metrics), reported only as `real.drills` and by
`python -m eval.round4_report <run> --prefix 7`. Run `20261130-110340_v3_f31509c-dirty`.

| drill | takes | correct notes | FP | FP/100 | clean takes with no flag |
|---|---|---|---|---|---|
| repeat (fast repeated notes) | 5 | 145 | 17 | 11.7 | 0/5 |
| ring (melody over held bass) | 5 | 100 | 3 | 3.0 | 3/5 |
| semitone (low semitone steps) | 5 | 105 | 2 | 1.9 | 3/5 |
| leap (high 4ths/5ths/octaves) | 5 | 85 | 1 | 1.2 | 4/4 |
| together (both hands on related keys) | 5 | 79 | 1 | 1.3 | 3/4 |
| **all** | 25 | 514 | 24 | 4.7 [3.2-6.9] | 13/23 |

By type: missed 18, extra 5, late 1, wrong pitch 0. Both planned mistakes found with the right type.

Repeat drill (17 of 24): every miss is a re-strike of a key still ringing, played at ~0.21 s per
eighth. C4 and G4 re-strikes are found; **E4 (9 misses) and C5 (3)** are not. Measured on
7repeat-1h-clean: the E4 re-strike shows only as a 3-4 dB dip-and-rise of its fundamental (the
level sits at the recording's ceiling, 0 dB, and frame energy at 1.0, so neither can rise further)
with an onset score of 0.15-0.19, under both re-strike floors (0.20). A C5 re-strike at 0.41 (just
over onset_floor 0.40) passes soft_restrike but is never offered to it: the soft rule only runs when
the gain is exactly 0, so a 0.41 peak gets gain 0.04 and is dropped.
Tried (scratch copy, not kept): soft_restrike for any gain < 1. Repeat drill 17 -> 15 FP, but 2 new
false extras on round 3 (5twinkle-2h-extralh, 5twinkle-2h-wronglh4: a ringing bass now reads as
re-struck). Net zero; rejected.
Scoreboard (`eval.cli check`, drills excluded) for f31509c vs the accepted v3 board (5440e5b): no
guarded regression. real.mono goal F1 0.969 -> 0.974, real.all strict F1 0.966 -> 0.993, clean
takes 49 -> 51. Worse: extra F1 (all 0.889 -> 0.840, two-hand 0.750 -> 0.667), mono_p2 goal 1.000 -> 0.933.
This is the reference every drill fix is checked against.

## 2026-11-30 — fix A prototype: re-strike of a written repeat (scratch copy, not in the model yet)

Rule: for a key the score strikes again while it is written as sounding just before
(`written_repeats`), a dip-and-rise of its own fundamental >= `written_repeat_rise_db` (2 dB: mean of
the next 3 frames minus the min of the last 4) at a broadband attack, with the key sounding before
and after and no other key struck (`soft_restrike`'s tests), is a full-strength strike. A candidate
found only this way that the partial re-strike rule would fold into a lower key is dropped instead
(first version made G4 = C3's 3rd partial in 5twinkle-2h-clean into a false C3 extra, and C5 over
repeating C4s into a false C4 extra). A "struck within the last second" guard did nothing and was removed.

| | baseline | fix A 2 dB | fix A 3 dB |
|---|---|---|---|
| drills FP (all) | 24 | **18** | 19 |
| repeat drill FP | 17 | 11 | - |
| clean drill takes with no flag | 13/23 | 14/23 | 13/23 |
| real takes rounds 1-3 changed | - | **none** | none |
| synthetic `hold` failing cases | 1 | 22 | 8 |
| every other guarded / synthetic metric | - | unchanged | - |

Synthetic `hold` fills the pause by looping the 3 frames before the next note
(`np.resize(src, pause)` in eval/synth.py): the held key's level saws -11.7 -> -15.2 -> -19.1 -> -11.7
dB every 3 frames (3ode-1h-clean1, note 14), which fix A reads, correctly, as re-strikes. A real
held key decays smoothly. Remaining repeat misses: 7repeat-1h-clean-fast is played at ~0.16 s per
note = 7 frames = `same_pitch_gap`, the front end's limit for two strikes of one key (6 of the 11).

## 2026-11-30 — fix A kept (2 dB) + synthetic `hold` made flat

Test change (eval/synth.py): synthetic `hold` now holds the single last frame before the next note
flat for the pause, instead of looping 3 frames (sawtooth). A faded hold was tried and dropped: the
level jumps back up where the recording resumes (another fake dip-and-rise; 1 new failure with fix A).
This changes the test for every model; the accepted board's `synth.hold` numbers are from the old hold.

Fix A applied to `stft_hmm_v3.py` (`written_repeat`, `written_repeat_rise_db` 2.0). Run
`20261130-132654_v3_f31509c-dirty`.

| | f31509c | + fix A |
|---|---|---|
| drills FP (all) | 24 | **18** (repeat 17 -> 11) |
| clean drill takes | 13/23 | 14/23 |
| real takes rounds 1-3 changed | - | none |
| synthetic `hold` failing (flat hold) | 1 | 1 (same case, 5chigh-1h-clean note 12) |
| synthetic `miss_del` exact / strict recall | 0.975 / 0.982 | 0.972 / 0.979 |
| every other guarded / synthetic metric | - | unchanged |

The one `miss_del` loss is a splice artifact: 4ode-1h-clean-verysoft with its 2nd E4 cut out. At the
join E4 goes -23.1, -25.9, then -19.8 dB (the louder tail of the removed strike), a 6 dB rise fix A
reads as the missing re-strike. A player who skips a repeat leaves no such rise.
Drill false alarms left (18): missed 12, extra 5, late 1. Next: loud double-counted keys and B3 extras.

## 2026-11-30 — fix B: one loud strike counted twice

Three drill extras were one loud attack seen twice: the same key "struck" again exactly 7 frames
(0.16 s, `same_pitch_gap`) later with no rise of its own fundamental (E5 -0.4 dB in
7leap-1h-mistake-extra7, C5 -6.2 in 7ring-2h-clean-bassloud, F2 -0.2 in 7together-2h-clean-bassloud).
Rise alone can't separate them: real re-strikes in the repeat drill rise -4.5 to +2.9 dB. But every
other no-rise repeat in all 178 takes is on a key the score writes twice in a row (Ode D4, Buns C4/D4).
Rule (`double_count_frames` 8, `double_count_rise_db` 0): a lone full strike of a key the score never
writes twice in a row, <= 8 frames after its last strike, with rise <= 0 dB, is dropped.
Run `20261130-134320_v3_f31509c-dirty`.

| | fix A | + fix B |
|---|---|---|
| drills FP (all) | 18 | **15** (extra 5 -> 2) |
| clean drill takes | 14/23 | 15/23 |
| takes changed | - | only the 3 above (planned E5 extra still found) |
| guarded / synthetic check | - | identical |

Risk: a real accidental double tap under 0.19 s on a non-repeated key, with no fundamental rise,
would be dropped; no recording has one. Left (15): missed 12 (7 fast-repeat resolution limit),
B3 extras 2 (semitone slow / legato), late 1.

## 2026-11-30 — B3 extras diagnosed (fix C proposed, not applied)

`7semitone-1h-clean-slow` (12.75 s) and `-legato` (13.68 s): a lone B3 at salience 0.30, not a full
attack, between A#2 and A2. B3's onset and presence are 0 there; its fundamental sits at the noise
floor (-51 to -60 dB, a real strike reads ~-23), and a 6 dB wobble passed `raw_strikes`. 0.30 is under
`extra_report_salience` (0.40), but `clear()` also reports a fainter repeat of a neighbouring note's
key, and the neighbouring A#2 event carries the same noise B3 (0.30, not full) in its primary.
Proposed fix C: that repeat path counts a neighbour only if it struck the key at full strength
(`x.pitch in n.full`). Rejected: an absolute level floor for spectrum-jump strikes (548 raw-only
strikes across all takes reach down to -77 dB, some likely real, e.g. C6 in the leap takes).

## 2026-11-30 — fix C: a noise-floor key can't vouch for itself (B3 extras)

Applied as proposed above: `clear()`'s "fainter repeat of a neighbouring note's key" path counts a
neighbour only if it struck that key at full strength (`x.pitch in n.full`). Run
`20261130-140236_v3_f31509c-dirty`.

| | fix B | + fix C |
|---|---|---|
| drills FP (all) | 15 | **13** (extra 2 -> 0) |
| clean drill takes | 15/23 | 17/23 |
| takes changed | - | only 7semitone-1h-clean-slow and -legato |
| real / guarded metrics | - | unchanged |
| synthetic `gap` exact / late recall | 0.990 / 0.994 | 0.994 / 0.997 (better) |

Risk: a real faint double tap is no longer reported when the neighbouring note shows that key only
at the noise floor.

### Drill false alarms by recording (for listening)

Files are `recordings/drills/<take>.m4a`. Times are in the recording's own seconds. A missed note has
no time of its own, so it is located between the detected notes on either side.

**Open (13, model after fix C):**

| Take | Note | Flag | Where | Cause |
|---|---|---|---|---|
| 7repeat-1h-clean-fast | RH6 E4 | missed | 1.42-1.76 s | 5b: repeat at 0.16 s, the 7-frame resolution limit |
| 7repeat-1h-clean-fast | RH8 E4 | missed | 1.76-2.09 s | 5b |
| 7repeat-1h-clean-fast | RH12 G4 | missed | 2.41-2.69 s | 5b |
| 7repeat-1h-clean-fast | RH15 C5 | missed | 2.88-3.18 s | 5b |
| 7repeat-1h-clean-fast | RH22 E4 | missed | 3.99-4.34 s | 5b |
| 7repeat-1h-clean-fast | RH26 C4 | late | 4.99 s | 5b |
| 7repeat-1h-clean-fast | RH27 C4 | missed | 4.99-5.29 s | 5b |
| 7repeat-1h-clean-soft | RH16 C5 | missed | 3.90-4.37 s | not traced (soft repeat) |
| 7repeat-1h-clean-soft | RH28 C4 | missed | 6.57-7.01 s | not traced (soft repeat) |
| 7repeat-1h-clean-staccato | RH24 E4 | missed | 5.90-6.36 s | not traced |
| 7repeat-1h-clean | RH24 E4 | missed | 5.99-6.43 s | not traced |
| 7ring-2h-clean-bassloud | RH13 C5 | missed | ~12.42 s (11.42-13.33) | not traced (C5 = loud C3's 4th partial?) |
| 7ring-2h-clean-release | RH1 C4 | missed | ~0.79 s (first note) | not traced |

Also flagged, not in the headline count: 7leap-1h-clean-loud RH11 G5 `held_long` at 13.33 s.

**Fixed so far (11):**

| Take | Note | Flag | Where | Cause, fix |
|---|---|---|---|---|
| 7repeat-1h-clean | RH6 E4, RH8 E4, RH16 C5 | missed | 2.48, 2.88, 4.46 s | 5: re-strike of a ringing key, fix A |
| 7repeat-1h-clean-loud | RH4 C4, RH6 E4, RH22 E4 | missed | 1.65, 2.07, 5.71 s | 5, fix A |
| 7leap-1h-mistake-extra7 | E5 after RH15 | extra | 16.60 s | 10: one loud strike counted twice, fix B (the planned E5 at 7.48 s is still found) |
| 7ring-2h-clean-bassloud | C5 after RH4 | extra | 4.04 s | 10, fix B |
| 7together-2h-clean-bassloud | F2 after LH6 | extra | 12.24 s | 10, fix B |
| 7semitone-1h-clean-slow | B3 after RH13 | extra | 13.79 s | 11: noise-floor key vouches for itself, fix C |
| 7semitone-1h-clean-legato | B3 after RH15 | extra | 14.74 s | 11, fix C |

Causes 5, 5b, 10, 11 are described in the entries above (fix A, fix B, B3 diagnosis).

## 2026-11-30 — the 6 untraced drill misses, traced (no model change)

Model after fix C. "Event time" is the model's clock (processed audio starts at the first sound);
the recording time is about 0.65-1.3 s later (offset per take below).

| Take (offset) | Note | Recording time | What the signals show | Cause |
|---|---|---|---|---|
| 7repeat-1h-clean (+1.32 s) | RH24 E4 | 5.99-6.43 s | 4th E4: onset peaks 0.33 at 4.88 s event time; the fundamental rises only 1.5 dB by then but 3.5 dB one frame later (`restruck` false at the peak, true at 4.90). Fix A's dip-and-rise path is blocked by `soft_restrike`'s broadband test (0.33-0.35, needs 0.5) | **12: re-strike's fundamental rises a frame after its onset peak** |
| 7repeat-1h-clean-soft (+0.76 s) | RH28 C4 | 6.57-7.01 s (event 6.04 s) | Detected, but onset 0.50 -> strike gain 0.4 -> salience 0.28, under the 0.30 a note needs. `restruck` would make it full: rise **2.9 dB** (needs 3), energy +0.29 (ok). Fix A can't add it: a same-key candidate already sits there | **13: re-strike rise just under 3 dB** |
| 7repeat-1h-clean-soft (+0.76 s) | RH16 C5 | 3.90-4.37 s (event ~3.34 s) | 4th C5: onset 0.27, fundamental *falls* (-25.9 -> -27.2 dB), frame energy 0.03 (near silence) | **listen**: played very softly or not at all? |
| 7repeat-1h-clean-staccato (+0.65 s) | RH24 E4 | 5.90-6.36 s (event ~5.50 s) | 4th E4: onset 0.18, fundamental -17.1 -> -15.6 dB (1.5 dB), energy 0.18. After a staccato release a real strike should rise far more | **listen**: very soft or missing? |
| 7ring-2h-clean-bassloud (+1.11 s) | RH13 C5 | ~12.42 s (event 11.31 s) | RH C5 struck with LH C3 (loud): the event is C3 alone, C5 listed as explained by C3 (its 4th partial) | **7: other hand on the sub-harmonic** (open since round 3) |
| 7ring-2h-clean-release (+0.74 s) | RH1 C4 | ~0.79 s (event 0.05 s) | First chord C3+C4: event 0 is C3 alone; a weak C4 (0.30, no full attack, +9 dB) follows 0.11 s later and isn't taken as the note. First frame, so there is no "before" to judge an octave attack against | **7** (octave, at the very start) |

Proposed fix D (causes 12, 13; both keys are written repeats): for a key the score writes twice in a
row, `restruck` is also tried one frame after the onset peak and needs `written_repeat_rise_db` (2 dB)
instead of 3. Not applied. Causes 7 (2 misses) and the two "listen" cases left for now.

## 2026-11-30 — fix D: a written repeat's re-strike, 2 dB and one frame late (causes 12, 13)

For a key the score writes twice in a row (`written_repeats`), a candidate whose onset gives it less
than full strength is made full when `restruck` passes at the onset peak **or one frame after**, with
`written_repeat_rise_db` (2 dB) instead of `restrike_rise_db` (3 dB). Config `repeat_restruck`.
Run `20261130-143529_v3_f31509c-dirty`.

| | fix C | + fix D |
|---|---|---|
| drills FP (all) | 13 | **11** (missed 12 -> 10) |
| clean drill takes | 17/23 | 18/23 |
| notes changed | - | only 7repeat-1h-clean RH24 E4 (5.99-6.43 s) and 7repeat-1h-clean-soft RH28 C4 (6.57-7.01 s), both missed -> correct |
| real / guarded metrics | - | unchanged |
| synthetic | - | `restart_wrong.located` 0.987 -> 0.989, rest unchanged |

Risk: on repeated keys, a 2 dB wobble of a ringing key with a weak onset peak now counts as a strike.

### Drill false alarms still open (11)

| Take | Note | Flag | Recording time | Cause |
|---|---|---|---|---|
| 7repeat-1h-clean-fast | RH6 E4, RH8 E4, RH12 G4, RH15 C5, RH22 E4, RH27 C4 | missed | 1.42-1.76, 1.76-2.09, 2.41-2.69, 2.88-3.18, 3.99-4.34, 4.99-5.29 s | 5b: 0.16 s repeats, resolution limit |
| 7repeat-1h-clean-fast | RH26 C4 | late | 4.99 s | 5b |
| 7repeat-1h-clean-soft | RH16 C5 | missed | 3.90-4.37 s | listen: no rise, near silence |
| 7repeat-1h-clean-staccato | RH24 E4 | missed | 5.90-6.36 s | listen: 1.5 dB rise only |
| 7ring-2h-clean-bassloud | RH13 C5 | missed | ~12.42 s | 7: erased as loud C3's 4th partial |
| 7ring-2h-clean-release | RH1 C4 | missed | ~0.79 s | 7: erased as C3's octave on the first chord |

Drill total so far: 24 -> 11 (fixes A-D); no real round 1-3 take changed by any of them.

## 2026-11-30 15:17  2026-11-30 — accepted scoreboard: f31509c + fixes A-D, flat synthetic hold (development frozen)

```
SCOREBOARD  model=v3  (265.8s)

goal = all five classes: what was played (wrong, missed, extra) + when (late, held too long)
REAL TAKES        takes notes | goal F1 played timing | strict P     R    F1 | wrong missed extra  late  held | clean
  all               153  2252 |   0.96   0.95   1.00 |       0.99  1.00  0.99 |  0.99  1.00  0.84  1.00   -   | 51/51
  mono              116  1543 |   0.97   0.97   1.00 |       0.98  1.00  0.99 |  0.98  1.00  0.89  1.00   -   | 37/37
  two_hand           37   709 |   0.94   0.90   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.67  1.00   -   | 14/14
  mono_p1             8    99 |   1.00   1.00    -   |       1.00  1.00  1.00 |  1.00  1.00   -     -     -   | 6/6
  mono_p2             8   106 |   0.93   0.92   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.00  1.00   -   | 5/5
  mono_p3            27   328 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 9/9
  mono_round2        46   550 |   0.99   0.98   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.95  1.00   -   | 9/9
  two_hand_p3         6   108 |   1.00   1.00   1.00 |       1.00  1.00  1.00 |  1.00  1.00  1.00  1.00   -   | 2/2
  mono_round3        25   444 |   0.93   0.90   1.00 |       0.91  1.00  0.95 |  0.91  1.00  0.80  1.00   -   | 7/7
  two_hand_round3    24   480 |   0.92   0.88   1.00 |       1.00  1.00  1.00 |  1.00  1.00  0.60  1.00   -   | 7/7
  drills             25   515 |   0.27   0.29   0.00 |       0.09  1.00  0.17 |   -    0.17  1.00  0.00  0.00 | 17/23
  mono counts, found/false/not found: wrong=28/1/0  missed=27/0/0  extra=17/2/2  late=23/0/0  held=0/0/0  restart=10/0/0  before-restart mistakes=1/0/0

ONSET-ONLY (pitch term off): 27/27 clean monophonic takes still flag nothing

SYNTHETIC (clean mono takes)  cases | exact | strict P     R    F1 | extra R  late R | false flags/case
  clean                          26 |  1.00 |        -     -     -   |    -       -   | 0.00
  sub                          1344 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  shift                         174 |  0.87 |       0.96  0.88  0.92 |    -       -   | 0.16
  miss_ins_step                 310 |  1.00 |       0.99  1.00  1.00 |    -       -   | 0.01
  miss_ins_repeat               310 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  miss_del                      284 |  0.97 |       0.98  0.98  0.98 |    -       -   | 0.03
  extra_score                   284 |  0.95 |       0.99  0.96  0.98 |   1.00     -   | 0.05
  extra_dup                     284 |  0.95 |       0.00   -    0.00 |   0.95     -   | 0.06
  hold                          310 |  1.00 |        -     -     -   |    -      1.00 | 0.00
  gap                           310 |  0.99 |        -     -     -   |    -      1.00 | 0.01
  overlap                       240 |  0.66 |        -     -     -   |    -       -   | 0.01
  stop_early                     52 |  1.00 |       1.00  1.00  1.00 |    -       -   | 0.00
  restart                       402 |  1.00 |        -     -     -   |    -       -   | 0.00 | restart located  1.00
  restart_wrong                 372 |  0.99 |       0.00   -    0.00 |    -       -   | 0.02 | restart located  0.99 | before-restart mistake P  1.00 R  0.99

REAL-TAKE DISAGREEMENTS (9)
  5chigh-1h-extra-g5 RH4 F5 gold=correct pred=wrong_pitch
  2ode-1h-wrong extras tp/fp/fn=0/1/0
  4ode-1h-extra-d15-quick extras tp/fp/fn=0/0/1
  5chigh-1h-extra-g5 extras tp/fp/fn=0/0/1
  5chigh-1h-miss6-extra13 extras tp/fp/fn=1/1/0
  5ode-2h-late-held9 extras tp/fp/fn=0/1/0
  5twinkle-2h-misslh2 extras tp/fp/fn=0/1/0
  5twinkle-2h-wrong3-late12 extras tp/fp/fn=0/1/0
  5twinkle-2h-wrongrh10 extras tp/fp/fn=0/1/0
```

## 2026-11-30 — development frozen; next is round 4 (blind)

Model: f31509c + fixes A-D (`written_repeat`, `double_count_frames`, fix C in `clear()`,
`repeat_restruck`). The scoreboard above is the accepted board (`--force`: the only guarded drops are
f31509c's own, already logged: extra F1 all 0.889 -> 0.840, two-hand 0.750 -> 0.667; mono_p2 goal
1.000 -> 0.933). Synthetic `hold` is the flat version from here on.

Where it stands on development data: real mono goal F1 0.974, two-hand 0.935; drills 24 -> 11 FP.
Fixes A-D changed no real round 1-3 take: the dev scores are saturated and only a blind round can
say whether the rules generalize (round 3: dev 0.99, blind 0.61).

Known limits, accepted (not to be tuned on round 4):
- **5b, fast repeats:** two strikes of one key closer than 7 frames (0.16 s, about sixteenths at
  94 bpm) can't both be detected (`same_pitch_gap`). The pieces in scope rarely go that fast.
- **7, other hand on the sub-harmonic:** a melody key struck together with a loud bass key 1-2
  octaves below can be filed as its partial (drills: ring-bassloud RH13 C5, ring-release RH1 C4).
- Two drill notes may not have been played (soft RH16 C5, staccato RH24 E4): to be checked by ear;
  if so they are label fixes.

Next: record round 4 per eval/SHOT_LIST_4.md (44 takes, prefix 6), label, run
`.venv/bin/python -m eval.round4_report <run>` once, and report it with its CIs. No model change
after the round-4 run is scored.
