# Changes v94

Updated `build_candidates.py` and `check_tasks.py` in place. Original bytes are backed up as `build_candidates.py.v92.bak` and `check_tasks.py.v92.bak` in this directory.

Read the last 60 lines of LOG.md, v90_plain_codex/review.md, and v92_codex_c/writer_notes.md before implementation.

## Planner

- Forum records (`f3_`, `f4_`, `f5_`) receive content-word TF-IDF cosine clusters at >= 0.5 and overlapping rare-bigram topic keys. Common request boilerplate is excluded; simple plural normalization joins “health bar” and “health bars”. Rare bigrams appear in at least two records and at most 10% of the forum corpus (minimum threshold three). Each topic can occupy at most two primary slots. All 24 current “health bar(s)” records share the capped bigram.
- Source selection now precedes styling. After selection, each forum URL host is capped at floor(actual S1 slots / 5). Overfull hosts first get an eligible unused S1 replacement of the same video type. If none is available, the slot is omitted and the denominator is recomputed. Requested-but-unfilled slots never inflate the cap. Replacements book/release topic and premise counters; styling uses the final source. Forum alternates also respect current topic/host headroom.
- Reviewed all 20 font lists. Family 12 (Vaporwave / synthwave) lists Caveat despite its electronic/VHS variants. Added `FONT_EXCLUSIONS = {12: {"Caveat"}}`; other apparent outliers suit at least one variant in their families. `style_variants.json` is unchanged.
- Early family switches precede font selection. Grave/children/Art Deco switches after selection immediately choose a compatible font. A final guard replaces absent, excluded, or out-of-family hints, and an empty compatible-font list fails explicitly.
- Added a named `FILTERS` entry for infeasible S1/S2 human animation, live action and 3D characters. It scans the complete raw text plus caption before truncation, combining phrases/concepts rather than banning isolated words. Includes the rejected v90 cafe scene. Explicit “No stock footage”, simple stick figures, UI health bars and unrelated geometric 3D references have negative controls. Filtering occurs before primary and alternate selection.

## Checker

Six batch checks use the existing `caps` mechanism. The prose check caps non-prose at 60% using only structured briefs as its denominator. The existing exemption for all-revision batches also applies. Existing caps and hard-failure rules are unchanged.

| New measure | Limit | v90 (123 tasks) | v92 (111 tasks) |
|---|---:|---:|---:|
| Two or more `Label — text` lines | 8% maximum | 11 (8.94%) | 0 |
| Prose structured briefs | 40% minimum | 0/36 (0%) | 30/30 (100%) |
| Defensive anti-misinterpretation disclaimer | 3% maximum | 12 (9.76%) | 1 (0.90%) |
| Sentence starts Put / Place / Label / Set | 10% maximum | 32 (26.02%) | 15 (13.51%) |
| Whole words remain / remains anywhere | 15% maximum | 27 (21.95%) | 29 (26.13%) |
| Wipe euphemisms | 4% maximum | 11 (8.94%) | 1 (0.90%) |

All six thresholds are exceeded by v90. Only imperative starts and remain(s) exceed their thresholds in v92. Prose excludes even a single bullet, numbered-list or label-dash line; the separate label-dash cap requires at least two lines. Hyphenated/multiword labels are recognized, while numeric timing headers are not label-dash headers.

Counts are tasks, not occurrences. These exact definitions differ from the review's wider categories (for example, its imperative audit also included Draw/Show/Credit/Let/Begin/Start). Disclaimer matching targets interpretation/claim/representation guards rather than every ordinary “without” or “rather than” clause. Wipe matching requires directional movement or replacement/reveal, not merely a hand's “moving edge”. These remain heuristic advisory checks.

## Validation

Requested planner command, executed from `/Users/zhoushengyao/data`:

```sh
python3 seed_sources/prompt_pool/build_candidates.py --name tmp_probe --n 300 --seed 94
```

Final result: **39,409 candidates**, **87 filled slots** (S1 21, S2 4, S4 62; 18 families). The new feasibility filter accounts for **24 dropped records**. Forum topic rejection count: **0**; host-cap unfilled slots: **0**; actual S1 host limit: **4**. This probe selected no forum sources after historical-source exclusions, so the forum limits were also exercised separately against fresh and forum-only fixtures. `--n` remains a request, not a guarantee to reuse exhausted sources.

Every probe font belongs to its final family and passes exclusions. Every primary and alternate belongs to the screened candidate set. The requested `iterations/tmp_probe` was deleted after validation; the pre-run `candidates.jsonl` was restored byte-for-byte.

Both requested task files were checked with reports directed to `/tmp/prompt_pool_v94_validation/` to preserve existing iteration reports. Results with new caps: **v90: 0 failing, 83 tasks with warnings; v92: 0 failing, 69 tasks with warnings**. Baseline counts were respectively 0/59 and 0/51.

Added `--disable-v94-caps`, independent of `--legacy-checks`. On both batches, the original `.v92.bak` checker and the modified checker with this flag produced **byte-identical stdout, stderr, Markdown reports and failure JSON**. Runs used the same output directory and `PYTHONHASHSEED=0`, because the original checker uses set iteration in report text. Hard-failure JSON also remained identical with the new caps enabled.

Targeted temporary tests passed 176 assertions, including full-text/cross-field screening, positive and negative phrasing controls, the health-bar topic limit, host replacement and shrinking denominators, exact cap boundaries, and family-switch paths across 98 synthetic slots. A fresh-pool integration produced 300 slots and validated actual planner topic/host limits. Forum-only stress results:

```
forum topic-cap rejections: 47 unique candidates; forum host-cap unfilled slots: 10; S1 host limit: 23; forum hosts: {'casparcgforum.org': 9, 'forums.synfig.org': 21, 'community.plotly.com': 23, 'forum.gdevelop.io': 17, 'discourse.processing.org': 23, 'forum.shotcut.org': 16, 'community.monogame.net': 1, 'blenderartists.org': 2, 'discuss.pencil2d.org': 2, 'huggingface.co': 1}
PASS: max topic 2; hosts {'casparcgforum.org': 9, 'forums.synfig.org': 21, 'community.plotly.com': 23, 'forum.gdevelop.io': 17, 'discourse.processing.org': 23, 'forum.shotcut.org': 16, 'community.monogame.net': 1, 'blenderartists.org': 2, 'discuss.pencil2d.org': 2, 'huggingface.co': 1}
```

Full planner filter counts (first matching reason per record; 6014 total):

| Filter | Dropped |
|---|---:|
| v24 S1 request too short to carry a premise | 295 |
| E1 Stack Exchange ai-train=no | 954 |
| v14 topic or request is a brand or franchise | 444 |
| C1 asks for 3D | 148 |
| E3 request likely written by a model | 40 |
| v30 film, meme, franchise or residual series | 67 |
| v41 political, extremist or epidemic topic (S1/S2) | 147 |
| v34 war or military footage (S1/S2) | 75 |
| v94 infeasible human animation, live action or 3D characters (S1/S2) | 24 |
| v6 gambling, tobacco or drugs | 35 |
| B2 scraper-declared CC0 | 75 |
| v9 sensitive indicator | 16 |
| B5 TED licence unverified | 13 |
| v6 S2 caption names a brand or a famous franchise | 125 |
| C6 series cap | 265 |
| B7 PD mark by unnamed uploader | 4 |
| B9 third-party credits | 8 |
| v2 S2 caption under 15 words, no frames | 938 |
| v39 S2 data-viz of a real or grave topic | 23 |
| C3 3D or TV cartoon | 1233 |
| B3 Vript captions | 191 |
| E10 atrocity or violence topic | 27 |
| v24 celebrity or criminal topic | 73 |
| E4 at most 3 briefs per repository | 2 |
| v35 d1 licence unverified (awaiting user) | 7 |
| F1 scraper-declared licence on Midjourney prompts (like B2; awaiting user) | 785 |

## File scope

This work changes only the two scripts and adds this note plus the two requested backups. Existing tasks, plans, style variants and reports were not edited. Validation scripts/reports are under `/tmp/prompt_pool_v94_validation/`.

A before/after hash audit detected concurrent external updates to `LOG.md`, `pool.jsonl`, `pool_stats.md`, `names_registry.txt`, and new v92 review files. The updated LOG records completion of the v92 review while this work was running. Those external changes were preserved. Validation-created checker caches were removed; no external pool/review changes were rolled back.
