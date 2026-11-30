# Drills: cause-targeted takes for development (not blind)

**Purpose:** short takes that each hit one false-alarm cause from [FALSE_POSITIVES.md](FALSE_POSITIVES.md)
many times, so a fix can be tried and measured in minutes. These are **development data**: look at
them, tune on them, re-record them as often as you like. They never go in the report as the result;
that is round 4 ([SHOT_LIST_4.md](SHOT_LIST_4.md)), recorded only when development is finished.

**Time:** 25 takes of 15-25 s, about 15 minutes.

## How to record

Same phone, spot and tempo words as [SHOT_LIST_4.md](SHOT_LIST_4.md) section 1. Files go in
`recordings/drills/`, named exactly as below (`.m4a`). Player digit `7` = drills, so they never mix
with round 4 (`6`). A slip on a clean take: note it in `recordings/drills/notes.txt`.

## The drills

| Drill (piece) | Cause it targets | What to play |
|---|---|---|
| `repeat` (`drill_repeat`) | 5: fast repeated notes | C4 E4 G4 C5 G4 E4 C4, each key 4 times in eighths (0.30 s apart at 100 bpm), end on a long C4 |
| `semitone` (`drill_semitone`) | 6: low semitone down | F3 E3 F3 E3, C3 B2 C3 B2, G3 F#3 G3 F#3, A#2 A2 A#2 A2, C4 B3 C4 B3, long E3. Quarters, 90 bpm |
| `leap` (`drill_leap`) | 1, 8: phantom 4th / 5th / octave | C5 F5 C5 G5, C5 C6 F5 A#5, F5 C6 G5 D6, E5 B5 E5 A5, long C5. Quarters, 90 bpm |
| `ring` (`drill_ring`), 2 hands | 2: ringing bass; latent: C3's 7th partial (A#5) | LH holds C3, F2, G2, C3 (one bar each); RH quarters C4 E4 G4 C5, C4 F4 A4 C5, B3 D4 G4 B4, C5 G4 E4 C4 |
| `together` (`drill_together`), 2 hands | 7: other hand on the sub-harmonic | Both hands struck together, 2 beats each: C3+G4, C3+E5, C3+C5, C3+F4, G2+D4, F2+C4, A2+E4, C3+G4. 80 bpm |

## The takes

| # | File name | Notes |
|---|---|---|
| 1 | `7repeat-1h-clean` | |
| 2 | `7repeat-1h-clean-fast` | about 0.2 s apart |
| 3 | `7repeat-1h-clean-soft` | |
| 4 | `7repeat-1h-clean-loud` | the bright attack that made buns C4 read as C5 |
| 5 | `7repeat-1h-clean-staccato` | |
| 6 | `7semitone-1h-clean` | |
| 7 | `7semitone-1h-clean-slow` | |
| 8 | `7semitone-1h-clean-soft` | |
| 9 | `7semitone-1h-clean-loud` | |
| 10 | `7semitone-1h-clean-legato` | hold each key until the next sounds: the worst case |
| 11 | `7leap-1h-clean` | |
| 12 | `7leap-1h-clean-loud` | |
| 13 | `7leap-1h-clean-soft` | |
| 14 | `7leap-1h-clean-fast` | |
| 15 | `7leap-1h-mistake-extra7` | tap E5 lightly half a beat before RH7 (F5) and let go: cause 3, extra vs "wrong, then corrected" |
| 16 | `7ring-2h-clean` | |
| 17 | `7ring-2h-clean-bassloud` | the A#5 (7th partial) risk is worst here |
| 18 | `7ring-2h-clean-legato` | |
| 19 | `7ring-2h-clean-release` | let the bass keys come up fast and noisily: cause 9, release thump |
| 20 | `7ring-2h-clean-fast` | |
| 21 | `7together-2h-clean` | |
| 22 | `7together-2h-clean-loud` | |
| 23 | `7together-2h-clean-bassloud` | |
| 24 | `7together-2h-clean-soft` | |
| 25 | `7together-2h-mistake-miss3` | leave out RH3 (C5), play only the LH C3: the model must not invent C5 from C3's 4th partial |

## The loop

1. `.venv/bin/python -m eval.cli sync`, label the two mistake takes (and any slip), `import-sheet`.
2. `.venv/bin/python -m eval.cli run --model v3` then
   `.venv/bin/python -m eval.round4_report --prefix 7`: false alarms per drill, tempo, dynamics, touch.
3. Fix one cause, re-run. Keep a fix only if its drill improves **and** `eval.check` shows no
   drop on rounds 1-3 (the guarded scores).
4. Log each kept fix in `eval/V3_LOG.md` with the drill numbers before and after.
5. When no more changes are planned: freeze the model and record round 4.

The drills only use short phrases, so passing them doesn't prove the model works on real pieces;
that is what round 4 checks.
