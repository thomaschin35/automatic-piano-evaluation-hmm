# Recording shot list, round 4: blind false-positive test (the final result)

**Purpose:** the number in the report. Round 3 is no longer blind (both of us fixed the model on
it), so the development scores (~0.97-0.99) say nothing about new playing. **Record this last**:
development happens on the drills ([DRILLS.md](DRILLS.md)) and rounds 1-3. Round 4 is recorded
**only once no more model changes are planned**, then frozen, labelled **without running the model**, scored **once**, and that
score is the final result, good or bad.

**What it measures:** mainly **false alarms**: how often the model flags a note that was played
correctly. So most takes (32 of 44) are played correctly, and they are spread over every situation
where false alarms came from before ([FALSE_POSITIVES.md](FALSE_POSITIVES.md)): two hands with a
ringing bass, fast repeated notes, low and high keys, 4ths/5ths/octaves sounding together, semitone
steps in the bass, soft and loud playing, staccato, legato and noisy key releases, a new piece
(Für Elise). Twelve takes have **one** planned
mistake each: false alarms also happen *around* real mistakes (a mistake given the wrong name), and
they give a small check that mistakes are still found.

**Time:** 44 takes, about 45 minutes. Short on time: the 24 takes marked ★ (about 27 minutes)
still cover every situation. Then the optional groups D (second player or phone) and E (pedal).

---

## 0. Before anyone records: freeze the model

Do this only when development is finished (no more fixes planned).

1. Decide which model is the final one, and write it here **before recording**:
   - primary model: `________` (commit `________`), and optionally one comparison model `________`.
   - Both get scored once; the primary is the headline whichever scores better.
2. Commit everything (`stft_hmm_v3.py`, pieces, this list, `eval/round4_report.py`).
   From now on **no change to the model** until the result is written down.
3. Check the new piece runs: record one practice take of Für Elise that is **not** part of the
   test (any file name outside `recordings/round4/`) and run
   `.venv/bin/python grade.py --audio practice.wav --piece fur_elise`. It only has to finish
   without an error. Don't tune anything on it.

## 1. How to record

- **Phone:** same spot as before, about 1 m from the keyboard. Start a second before the first note,
  stop a second after the last. Quiet room, nobody talking during the take.
- **Files:** `recordings/round4/`, named exactly as in the tables (`.m4a`). Or record in table order as
  "New Recording N" and rename in order afterwards.
- **No pedal** except in group E.
- **Tempo** (use a metronome app for the first bar, then turn it off):

  | Word in the id | Beats per minute (quarter note) | Für Elise (one sixteenth) |
  |---|---|---|
  | `slow` | about 70 | about 0.35 s |
  | (none) = normal | about 100 | about 0.25 s |
  | `fast` | as fast as you can play it cleanly, about 150+ | about 0.18 s |

- **Dynamics:** (none) = your normal touch; `soft` = as quiet as you can while every note still
  sounds; `loud` = strong but not banged; `bassloud` = left hand clearly louder than the right hand.
- **If a take goes differently from the plan** (a slip on a "clean" take, a planned mistake
  forgotten or done differently): **don't redo it**. Write the take number and what happened in
  `recordings/round4/notes.txt` right away. A take with a slip is not thrown away: it is labelled
  with the slip. (Redoing takes until they are perfect would make the set easier than real playing.)

## 2. The pieces

Old pieces are written out in [SHOT_LIST_3.md](SHOT_LIST_3.md) (Twinkle, Ode, Buns, Frère Jacques,
low C, high C, rests) and [SHOT_LIST.md](SHOT_LIST.md) (C major and E major scales, one octave up,
hands an octave apart for two hands).

**Für Elise** (new): the opening, pickup + 8 bars, stopping on the A of the first ending. It is one
unbroken stream of sixteenth notes shared by the hands; the right hand holds the long notes (A4,
B4, C5) while the left hand plays its three notes. One hand = right hand only (keep the rhythm:
hold the long notes for three sixteenths).

| Bar | Sixteenths, in order (L = left hand, else right hand) |
|---|---|
| pickup | E5 D#5 |
| 1 | E5 D#5 E5 B4 D5 C5 |
| 2 | **A4 + L A2**, L E3, L A3, C4 E4 A4 |
| 3 | **B4 + L E2**, L E3, L G#3, E4 G#4 B4 |
| 4 | **C5 + L A2**, L E3, L A3, E4 E5 D#5 |
| 5 | E5 D#5 E5 B4 D5 C5 |
| 6 | **A4 + L A2**, L E3, L A3, C4 E4 A4 |
| 7 | **B4 + L E2**, L E3, L G#3, E4 C5 B4 |
| 8 | **A4 + L A2**, L E3, L A3 (stop) |

## 3. The takes

### A. One hand, played correctly (17)

| # | File | Piece | Play | Why it is in the set |
|---|---|---|---|---|
| 1 ★ | `6ode-1h-clean` | Ode melody | normal | baseline: the tune the model knows best |
| 2 ★ | `6ode-1h-clean-fast` | Ode melody | fast | fast repeated E4 / C4 / D4 |
| 3 ★ | `6twinkle-1h-clean` | Twinkle | normal | repeated notes, 5th jump C4-G4 |
| 4 ★ | `6twinkle-1h-clean-fast` | Twinkle | fast | fast repeats |
| 5 ★ | `6buns-1h-clean-fast` | Hot Cross Buns | fast | eighth-note repeats under 0.35 s (old cause 5) |
| 6 | `6buns-1h-clean-soft` | Hot Cross Buns | soft | soft repeats barely rise |
| 7 | `6buns-1h-clean-loud` | Hot Cross Buns | loud | bright attack: the octave C5 rings out over C4 (partner's sheet) |
| 8 | `6frere-1h-clean-slow` | Frère Jacques | slow | long ringing, low G3 under C4 (old phantom C3) |
| 9 | `6frere-1h-clean-loud` | Frère Jacques | loud | loud partials |
| 10 ★ | `6clow-1h-clean` | low C scale | normal | E3 after F3, B3 after C4 (old cause 6) |
| 11 | `6clow-1h-clean-soft` | low C scale | soft | weak low fundamentals |
| 12 ★ | `6chigh-1h-clean` | high C scale | normal | high keys, E5/B5 phantom (old cause 1) |
| 13 | `6chigh-1h-clean-fast` | high C scale | fast | |
| 14 | `6rests-1h-clean-slow` | rests | slow | silence between notes |
| 15 ★ | `6furelise-1h-clean-slow` | Für Elise RH | slow | new piece: E5-D#5 semitone trill, wide jumps |
| 16 ★ | `6furelise-1h-clean` | Für Elise RH | normal | |
| 17 | `6cmajor-1h-clean-fast` | C major scale | fast | fast stepwise, fingers overlap |

### B. Two hands, played correctly (15)

| # | File | Piece | Play | Why |
|---|---|---|---|---|
| 18 ★ | `6ode-2h-clean` | Ode + bass | normal | ringing C3/G3 under the melody (old cause 2) |
| 19 ★ | `6ode-2h-clean-fast` | Ode + bass | fast | |
| 20 ★ | `6ode-2h-clean-fast-staccato` | Ode + bass | fast, every note short and detached | short notes ring for less than the strike window (partner's sheet) |
| 21 | `6ode-2h-clean-bassloud` | Ode + bass | bass loud | bass partials over the melody |
| 22 | `6ode-2h-clean-release` | Ode + bass | normal, but let every key come up fast and noisily | key-release thump read as a low extra (old cause 9, partner's sheet) |
| 23 ★ | `6twinkle-2h-clean` | Twinkle + bass | normal | F4 over F3, G4 over C3 (octave / 5th) |
| 24 | `6twinkle-2h-clean-fast` | Twinkle + bass | fast | |
| 25 ★ | `6twinkle-2h-clean-bassloud` | Twinkle + bass | bass loud | C3's 7th partial (A#5), ghost G2 |
| 26 | `6twinkle-2h-clean-legato` | Twinkle + bass | normal, smooth legato: each RH key comes up just as the next goes down | ringing between beats read as an extra (partner's sheet). Ordinary legato, not holding a key under the next |
| 27 ★ | `6cmajor-2h-clean` | C major, hands an octave apart | normal | every note has its octave struck with it |
| 28 | `6cmajor-2h-clean-fast` | C major, hands an octave apart | fast | |
| 29 | `6emajor-2h-clean` | E major, hands an octave apart | normal | black keys |
| 30 ★ | `6furelise-2h-clean-slow` | Für Elise | slow | low E2/A2, hands alternate |
| 31 ★ | `6furelise-2h-clean` | Für Elise | normal | |
| 32 | `6furelise-2h-clean-soft` | Für Elise | soft | |

### C. One planned mistake each (12)

Everything else in the take is played correctly at normal tempo, unless the id says otherwise.

| # | File | Piece | The mistake | Label |
|---|---|---|---|---|
| 33 ★ | `6ode-1h-wrong7` | Ode melody | bar 2, 3rd note: play F4 instead of E4 | RH7 wrong_pitch, played F4 |
| 34 ★ | `6twinkle-1h-miss2-fast` | Twinkle, fast | leave out the 2nd C4, keep the beat | RH2 missed |
| 35 | `6frere-1h-extra9` | Frère Jacques | just **before** bar 3's E4, tap D4 lightly, then E4 on its beat | extra after RH8, played D4 |
| 36 ★ | `6clow-1h-late9` | low C scale | pause about one beat before the B3 on the way down | RH9 late |
| 37 ★ | `6furelise-1h-wrong4` | Für Elise RH | bar 1, 2nd note: D5 instead of D#5 | RH4 wrong_pitch, played D5 |
| 38 | `6chigh-1h-restart` | high C scale | play to the A5 on the way down, stop, go back to G5 (start of bar 2), play to the end | restart RH10 -> RH5 |
| 39 | `6chigh-1h-extra4-held` | high C scale | about half a beat **before** F5 (bar 1, 4th note), strike G5 and keep it down while you play F5 on its beat | extra after RH3, played G5 |
| 40 | `6buns-1h-extra10` | Hot Cross Buns | play five C4 eighths instead of four | extra after RH10, played C4 |
| 41 ★ | `6ode-2h-misslh3` | Ode + bass | leave out the bass C3 in bar 3 | LH3 missed |
| 42 | `6twinkle-2h-extra6` | Twinkle + bass | strike the A4 of bar 2 a third time, quickly | extra after RH6, played A4 |
| 43 ★ | `6twinkle-2h-extralh3` | Twinkle + bass | strike the left-hand C3 again, together with the right hand's first G4 (bar 1, 3rd note) | extra after LH1, played C3 |
| 44 ★ | `6furelise-2h-misslh4` | Für Elise | bar 3: leave out the low E2 (keep E3, G#3) | LH4 missed |

### D. Optional: second player or second phone (6), the most valuable extra

Same as the takes named, played by the other one of us, **or** recorded on a different phone.
Write in `notes.txt` which. Add `-p2` to the name: `6ode-1h-clean-p2`, `6twinkle-1h-clean-fast-p2`,
`6clow-1h-clean-p2`, `6ode-2h-clean-p2`, `6furelise-1h-clean-p2`, `6twinkle-2h-clean-p2`.

### E. Optional, out of scope (2): pedal

`6furelise-2h-clean-pedal`, `6ode-2h-clean-pedal`: hold the sustain pedal through each bar as a
pianist would. The model was not built for pedal; these are reported on their own line, never in
the headline.

## 4. What is balanced

The partner's sheet (`v3_false_positives.xlsx`, 7 false-alarm categories with a way to
reproduce each) is covered: octave overtone after an eighth run (5, 7), low octave (10, 11),
neighbour key held into the note (39), other hand's extra bass with a melody note (43), fast
staccato two hands (20), key-release thump (22), ringing between beats (26).

| | Played correctly | One mistake | Total |
|---|---|---|---|
| One hand | 17 | 8 | 25 |
| Two hands | 15 | 4 | 19 |

Tempo: slow 4, normal 30, fast 10. Dynamics: soft 3, loud 2, bass loud 2, normal 37. Touch:
staccato 1, legato 1, noisy release 1, normal 41. Register: low 3, high 4, Für Elise (E2-E5) 7,
middle 30. Tunes: 10 (14 one-hand and two-hand versions), one never seen by the model (Für
Elise). Monophonic is the larger group because it is the project's priority.

## 5. After recording: label, score once, report

1. `.venv/bin/python -m eval.cli sync` registers the files and writes a blank label sheet.
2. **Label from this list plus `notes.txt`.** Then one of us listens to every take once (audio
   only, **no model output**) and notes any slip that `notes.txt` missed. Listening is allowed:
   "blind" means nobody has seen what the model says. Fill the sheet, `import-sheet`, and
   **commit the labels** before scoring. After that, labels change only for a slip that someone
   wrote down *before* scoring.
3. Score once, with the frozen model:
   ```bash
   .venv/bin/python -m eval.cli run --model v3 --take 6*       # or run everything; the report filters
   .venv/bin/python -m eval.round4_report
   ```
   For a comparison model, check out its commit and repeat; both runs are kept in `eval/runs/`.
4. Paste the `round4_report` tables into `eval/V3_LOG.md` as "round 4 BLIND result", with the
   commit and run name, **before looking at any take**. That is the final result.
5. Any fix made after this is reported as "after looking at round 4", next to the blind number,
   never instead of it.

## 6. What goes in the report

- **Headline:** false alarms per 100 correctly played notes, with its 95% interval, and clean takes
  with no flag at all (the "would a student who played it right be told they did?" number).
- The same, split by hands, tempo, dynamics, touch, register and player/phone (the report script prints these).
- False alarms by type, and the list of takes with one.
- From group C: mistakes found with the right type (small sample: 12 mistakes, say so).
- Development numbers (rounds 1-3) next to it, labelled as tuned-on data.
- Pedal (group E) on its own line, as a known limit.
