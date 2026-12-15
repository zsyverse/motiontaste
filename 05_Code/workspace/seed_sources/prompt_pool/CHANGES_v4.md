# Checker v4

Created `check_tasks_v4.py`; **`check_tasks.py` is unchanged** (SHA-256 `a65d6c655558e50b1745640d20136624366a49ce49c4b3b04d11c61d063df567`). Existing tasks, plans, reviews and reports were not edited. Only this document, the new checker and its runtime `.cache/` file were written in the workspace.

## Changes

- Hint detection uses raw word length before stemming and adjacent pairs throughout prompts. Substitute wording needs ≥4 tasks, ≥35% of its group, and fourfold concentration versus outsiders. Hint-word wording is separate: ≥60% in groups of ≥5. Short hint verbs remain eligible. Recent usage above 3% adds **“also common in recent batches”**, never suppresses a finding.
- Added growth, hold and match-cut phrase families; removed reporting truncation. Kept/extended layout and colour exclusions, ignored quotations, prevented artificial pairs across numbers, and compared matching detail levels to reduce length-related false positives.
- Added dictionary caps: mood frames 5%, colon feature glosses 8%, forum pivots 6% (whole-batch denominators; existing revise-batch exemption retained). Reference `like a/an/the` warns per matching task when exceeding 50% of reference tasks.
- Added timing warnings for range/clock endpoints, `at N s`, and explicit one-second countdowns including repeats. Duration equality is allowed; quoted timeline text, milliseconds and accelerated counts are excluded.
- Added atomic, versioned caching keyed by pool nanosecond mtime and size. One ZIP container stores separate pickle members for pool records, exact 5-shingles, compact 8-gram postings, TF-IDF documents/frequencies and palettes. Large indexes load separately. The much larger eval-only index retains only batch-relevant postings/candidates. No lossy hashes.
- Added `--output-dir` and `--legacy-checks` for isolated reporting and parity validation.

## Validation

Ran both versions on the original **v80 and v82 paths**, with new checks disabled in v4 and `PYTHONHASHSEED=0`. A scratch wrapper redirected the original's writes; original plans still loaded normally. **Both Markdown reports and failure JSON files were byte-identical: zero diff lines.** Baseline: v80 194 tasks / 0 failures / 9 warned tasks; v82 180 / 0 / 33. Current-pool counts differ from the historical reviews.

V4 v82 result: **180 tasks, 0 failures, 113 warned tasks**. Counts are distinct tasks.

| Shape | V4 | Review |
|---|---:|---:|
| traced (`trac` stem) | 9/11 | 9/11 |
| grows out of/from a dot/point | 9/18 | 9/18 |
| uncovered | 7/16 | 7/16 |
| Everything (stops and) holds | 8/11 | 8/11 |
| match-cut family, including stays exactly where it is | 11/13 | 11/13 |
| while the / becomes | 7/13; 5/13 | same |
| the camera | 5/7 | 5/7 |
| zoom / morph / fade | 9/11; 7/8; 10/10 | same |
| two frames | 4/5 | 4/5 |
| mood frames | 13/39 | 14/39 |
| colon gloss (15 named + 6 reference) | 21/180 | 21/180 |
| like a/an/the | 16/18 | 17/18 |
| requested forum pivots | 7/84 forum | 27/84 |

Discrepancies: mood recount finds **8** inverted/vibe frames + 3 Pure/Giddy tags + 2 “come across” frames; the review says 9 + 3 + 2. Reference 0105 uses **“like those”**, explaining the extra review match. Forum counts use the four requested phrases, excluding broader variants such as “Here's what I'm after.” Their 7/180 batch share is below 6%, so no cap warnings fire. Teacher `class` also triggers at 6/10; three-task public-body/freelancer phrases remain below the requested floor.

Both reviewed timing errors are caught: **0038 needs ≥9 s in 5 s; 0298 needs ≥60 s in 10 s**. No other v82 timing warnings. **47 focused checks passed**, covering thresholds, exclusions, timing, glosses and cache invalidation. Final cold/warm reports are identical.

## Performance and caveats

Measured wall time and peak RSS using `perf_counter()` / `getrusage()` in separate processes; decimal MB.

| Run | Original | V4 |
|---|---:|---:|
| v85, 13 tasks, warm | 7.89 s / 1,911 MB | 2.81 s / 397 MB |
| v80, legacy parity | 16.48 s / 1,863 MB | 6.44 s / 441 MB |
| v82, final checks, warm | — | 5.77 s / 354 MB |
| v82, cold cache build | — | 8.66 s / 336 MB |

Cache: approximately 81 MiB. Reports, measurements and focused checks: `/tmp/checker-v4-validation/`.

Questionable warnings retained: **`drop` under second-range timing (4/7)** looks incidental; **`dashboard` under loop endings (5/12)** reflects subjects, not an ending formula. Their recent-use warnings inherit that ambiguity. **0127's colon gloss** (“ball circles, fading trail, then two balls”) is borderline content/motion rather than appearance. Broad match-cut `while the` is a statistical clue, not proof of a transition. No obvious false positives were found in the new timing or exact reference-frame warnings.
