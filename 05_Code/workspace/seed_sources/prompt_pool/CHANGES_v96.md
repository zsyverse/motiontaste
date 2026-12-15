# Changes v96

Read `CHANGES_v94.md`, the last 40 lines of `LOG.md`, and `iterations/v92_codex_c/review.md` before editing. Updated `build_candidates.py` and `check_tasks.py` in place after saving byte-for-byte backups as `build_candidates.py.v94.bak` and `check_tasks.py.v94.bak`.

## Planner and SPEC

- Added `hints.layout_hint` to structured briefs and full specs only. Each detail level has its own counter in `HINT_I`; no random draws were added.
- Structured briefs rotate through one paragraph; two paragraphs; three short paragraphs; a short intro plus a numbered list; a short intro plus `- ` bullets; and a requester's message with an aside in brackets.
- Full specs rotate through intro plus timed lines; prose with times inside; intro plus a style note plus timed lines; one dense paragraph; and a list of on-screen texts, then timing.
- Selection skips incompatible layouts: `times inside full sentences` permits only the two prose layouts, and the existing list-of-texts timing hint requires the list-first layout. Existing timing and colour hints are preserved. Colour sentences can precede or follow timing within one paragraph; a style note can describe typography or motion without moving colours away from their assigned position.
- Added one sentence to SPEC rule 20: `layout_hint` names a shape, never a wording.

## Checker

- Removed the active v94 requirement that at least 40% of structured briefs be prose. Replaced it with separate layout-collapse checks for structured briefs and full specs: a shape warns only when its share is **greater than 50%** of that detail level.
- Layout detection counts blank-line-separated paragraphs, numbered lines, bullet lines (`-`, `*`, `•`), and bracketed asides (`[...]`, `【...】`). Paragraph-only layouts are grouped by paragraph count, including paragraphs containing timed lines. List/aside layouts are grouped by their structural features, not exact list length, so changing the number of bullets does not conceal a repeated template. Mixed features receive a combined shape. CRLF and whitespace-only paragraph separators are supported.
- Added caps-dict entries for whole-word `stay(s)` at 15% and `give(s) way to` at 3%; lowered whole-word `remain(s)` from 15% to 12%. Counts are tasks containing the expression, not occurrences.
- Added a task warning for sentence-initial `At N seconds,` when that task's `plan_hints` specifies `times inside full sentences`. It recognizes integers, decimals, singular/plural seconds, line starts, and sentence starts within paragraphs. Other timing hints and missing plans do not trigger this check.
- Added a simple country-name list and common aliases. A country appearing in **more than 15% of all S4 tasks** warns on the matching S4 tasks. Counts use prompt text only; repeated mentions and aliases count once per country per task. English full names are case-insensitive; abbreviations such as `US` are case-sensitive to avoid matching the pronoun `us`. Longest names take precedence, so `South Sudan` does not also count as `Sudan`. This is a literal-name heuristic, not nationality inference or disambiguation of words such as `Turkey` and `Georgia`.
- New batch checks retain the existing all-revision-batch exemption. The per-task timing warning still applies to revisions. Hard-failure rules are unchanged.
- Added `--disable-v96-rules` for parity validation. It restores the v94 prose quota and 15% remain cap and omits all new warnings/report lines. Existing `--disable-v94-caps` and `--legacy-checks` remain independently available.

## Requested planner probe

Executed from `/Users/zhoushengyao/data`:

```sh
python3 seed_sources/prompt_pool/build_candidates.py --name tmp_probe --n 300 --seed 96
```

Result: **39,409 candidates; 87 filled slots** (S4 65, S1 18, S2 4; 18 style families). The existing planner's source availability/exclusions mean `--n 300` is a requested count, not a guarantee of 300 filled slots.

| Detail | layout_hint | Count |
|---|---|---:|
| structured_brief | one paragraph | 5 |
| structured_brief | two paragraphs | 5 |
| structured_brief | three short paragraphs | 4 |
| structured_brief | a short intro plus a numbered list | 4 |
| structured_brief | a short intro plus "- " bullets | 4 |
| structured_brief | a requester's message with an aside in brackets | 4 |
| full_spec | intro plus timed lines | 2 |
| full_spec | prose with times inside | 2 |
| full_spec | intro plus a style note plus timed lines | 2 |
| full_spec | one dense paragraph | 2 |
| full_spec | a list of on-screen texts, then timing | 2 |

All 26 structured briefs and 10 full specs have a layout hint; other details do not. All inline-sentence timing slots have a prose layout. The probe changed `candidates.jsonl`; its original bytes were restored and verified. `iterations/tmp_probe` was deleted. A validation copy of the probe plan is retained outside the project under `/tmp/prompt_pool_v96_validation/`.

## Requested v92 checker run

```sh
PYTHONHASHSEED=0 python3 seed_sources/prompt_pool/check_tasks.py \
  seed_sources/prompt_pool/iterations/v92_codex_c/tasks.jsonl \
  --output-dir /tmp/prompt_pool_v96_validation/v96
```

**111 tasks, 0 hard failures, 83 tasks with warnings**, versus **0 hard failures and 69 tasks with warnings** in the v94 backup checker. This adds 14 newly warned tasks; individual rules overlap.

| New/changed measure | Count | Result |
|---|---:|---|
| Structured briefs: two-paragraph shape | 27/30 (90.0%) | 27 warned; other 3 have three paragraphs |
| Full specs: three-paragraph shape | 16/18 (88.9%) | 16 warned; other 2 have two paragraphs |
| remain(s) | 29/111 (26.1%) | Over 12% cap |
| stay(s) | 33/111 (29.7%) | Over 15% cap |
| give(s) way to | 6/111 (5.4%) | Over 3% cap |
| At N seconds despite inline timing hint | 3/3 eligible tasks | All 3 warned |
| S4 country concentration | 0 countries over cap | No country warnings |

Country task counts out of all 68 S4 tasks: United Kingdom 10 (14.7%), United States 8 (11.8%), India 7 (10.3%), Brazil 6 (8.8%), Kenya 3 (4.4%); Afghanistan, France, Germany, Netherlands, Nigeria, and South Africa each 1 (1.5%). The requested denominator is all S4 tasks, not only the 29 S4 data-chart tasks, so the review's narrow chart-country selection does not exceed this threshold.

## Compatibility and focused validation

- The original `.v94.bak` checker and the edited checker with `--disable-v96-rules` produced **byte-identical stdout, stderr, Markdown report, and failure JSON** on v92. Both used the same report destination and `PYTHONHASHSEED=0`, which stabilizes existing set iteration in report text.
- Hard-failure JSON also remained byte-identical with v96 enabled. Existing iteration tasks, plans, and reports were not edited.
- Both scripts compile. Temporary regression checks passed **643 assertions**, covering repeated rotations; every timing/colour combination from multiple counter positions; all requested shapes; paragraph separators; list lengths; phrase positives/negatives; sentence starts and inline-timing gating; country alias deduplication and name boundaries; exactly 50%/15% versus over-threshold cases; separate denominators; empty/revision batches; and actual probe/v92 counts.
- Validation scripts, probe copy, reports, and output captures are in `/tmp/prompt_pool_v96_validation/`. No additional cache files remained after validation; pre-existing caches were preserved.

Changed project files: the two scripts, `SPEC.md`, this note, and the two requested backups.
