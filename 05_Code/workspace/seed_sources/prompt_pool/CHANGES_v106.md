# F10 and F11 · OpenMotion text studies and long tasks

## Files and decisions

- `crawl_v8/build_openmotion_sources.py` reads the survey and the supplied checkout as text. Its positional argument is the checkout directory. It uses the survey IDs with a sequence or clip suffix, English summaries, style, split tags, guide prose and time tables. It removes fenced demos and board data, strips remote links from prose and preserves a late time table when applying the 3,000-character limit. Aspect selection uses distance in log-ratio space.
- `crawl_v8/h1_openmotion_sources.jsonl` contains 293 English-task sources from 287 catalog and six other text-eligible entries. All are sequences. The 286 reference studies have one overall demo and zero, one or two mechanism demos. No guide has the three mechanism sections required for a clip. Seven catalog rows have a Live-action editing tag alongside another tag, and none has that tag alone. Games and kits are excluded.
- The six non-catalog entries have no `motion.md`. They use the available design guide, template description, registry metadata or starter description. The provenance URL points to an existing file. Presenter Tech has unknown source duration and uses a normal planned duration. Licence evidence uses the quoted TEMPLATE sentence where available, otherwise the available NOTICE or README evidence. The repository text grant and the scope question follow F10. No reference video was fetched.
- The source builder combines named brand, product, credited-author and account fields with a vocabulary taken from the pinned metadata and product titles. A consumer gets the full names alongside a brand-free title. Names inferred from unstructured text and distinctive slogans still need review. Geographic and ordinary language uses can overlap with product names.
- `prompt_pool/build_candidates.py` registers crawl_v8 and writes the full candidate index before applying the plan’s round and mode filters. It preserves prior plan and task reservations and checks pool source IDs directly. OpenMotion source duration and aspect take precedence. Normal slots use a compatible detail for a known duration. Sequence and clip share an entry reservation only inside one plan. Source IDs are reserved separately across iterations. OpenMotion alternates are omitted to avoid reserving a sibling or suggesting a conflicting fixed duration.
- `prompt_pool/candidates.jsonl` was rebuilt with 39,699 records, including 274 OpenMotion candidates after the ordinary source filters. Of these, 162 have a known short duration, 111 exceed 30 seconds, and one has unknown duration.
- Long planning uses draft stream, detail and duration targets. Known S2 timings are rounded half-up to the nearest legal multiple of five, between 35 and 300. A source must fit its type and detail caps. Other slots draw from the allowed steps. Short S1 and S2 sources can serve as fallback material, except for short OpenMotion records. Article URLs, substantial notes and series or indicator metadata are offline proxies for S4 depth. The writer must inspect the material for the actual task. Preferred sources, type compatibility and source reservations can change the realized duration shares.
- `prompt_pool/check_tasks.py` validates the long flag, frame count, length in short-form requests, full-spec word and timed-block floors, and the check count. It interprets digit clock ranges, second ranges, and compound minute/second expressions. Out-of-bounds long timings fail. Missing final-third coverage in a timed brief warns, as does a file with more than 30% duration-led long openings. Reading time keeps the existing character rates and 60% screen-copy budget, including long quoted passages. Detail/shot quotas and batch-form checks use separate duration cohorts. Source names resolve by actual source ID in candidates or the adjacent plan.
- The case-insensitive source-name check ignores these short ordinary words: **arc, bolt, bot, dub, grok, hype, lark, mac, meta, muse, pond, ramp, rive, sol, uber, whop, wise**. The existing global brand and franchise rules still apply. The last-third test recognizes timed checks and explicit closing language. Reviewers assess semantic coverage, order, factual support and padding.
- `prompt_pool/duration_rules.py` shares six duration buckets among checker, merge and audit. Exactly 8 seconds remains in the checker's historical middle bucket. Exactly 15 and 30 remain in the second and third buckets.
- `prompt_pool/final_audit.py` copies the duration helper and candidate index into its checker mirror, recognizes OpenMotion provenance, and reports long distributions separately. `prompt_pool/merge_pool.py` reports durations and long counts independently of the short-task quota denominator. The live merge was not run.
- `prompt_pool/SPEC.md`, `WRITER.md` and `REVIEWER.md` cover section structure, pacing, silent storytelling, check coverage, fact density and removal of brand language. The writer transfers the long flag to task metadata.

## Long type limits (*draft*)

| Type | Long maximum | Why |
|---|---:|---|
| 1 Brand marketing | 180 s | A launch can introduce several features and show each in use. |
| 2 Product and interface demo | 300 s | A walkthrough can follow a complete workflow across screens. |
| 3 Concept explainer | 300 s | A mechanism, worked example and application can each carry a section. |
| 4 Data story | 300 s | Several sourced comparisons can build toward one conclusion. |
| 5 Kinetic text | 60 s | A short sequence of distinct messages can sustain a minute of silent reading. |
| 6 Openers, titles and logo reveals | — | A single reveal resolves in a few beats. |
| 7 Screen elements and overlays | — | Lower thirds and labels accompany another picture. |
| 8 Events and holidays | 120 s | A programme or awards recap can move through several occasions. |
| 9 Sports and game graphics | 90 s | A lineup or bracket can progress through multiple rounds. An individual score card stays short. |
| 10 Stories and characters | 300 s | A simple 2D story can develop and resolve over successive scenes. |
| 11 Visual art and background loops | — | Repeating a visual cycle adds no new section. |

## Dry runs

Both plans contain only primary sources absent from the pool. No writer or production merge ran.

| Measure | v106_openmotion_s2 | v107_long_pilot |
|---|---:|---:|
| Requested / planned | 500 / 141 | 90 / 90 |
| S1 / S2 / S3 / S4 | 0 / 141 / 0 / 0 | 23 / 27 / 0 / 40 |
| Types 1 through 11 | 39 / 46 / 1 / 5 / 22 / 1 / 0 / 6 / 0 / 0 / 21 | 8 / 10 / 31 / 21 / 4 / 0 / 0 / 4 / 0 / 12 / 0 |
| One line / short / structured / full | 28 / 47 / 39 / 27 | 9 / 23 / 31 / 27 |
| Duration bins in ascending order | 34 / 52 / 55 / 0 / 0 / 0 | 0 / 0 / 0 / 41 / 35 / 14 |
| Landscape / portrait / square | 99 / 4 / 38 | 58 / 20 / 12 |

The short run had 163 eligible sources before slot compatibility and batch caps. Its requested 500 exceeds the supply. The long run used 19 OpenMotion sequences among 27 S2 slots. All 27 S2 primaries had a known duration above 30 seconds.

| Stream | Unused eligible before the long pilot | Of these, preferred | Remaining after reserving the pilot |
|---|---:|---:|---:|
| S1 | 1,699 | 461 | 1,676 |
| S2 | 322 | 181 | 295 |
| S4 | 26,198 | 25,779 | 26,158 |

These are unique source IDs with a compatible long type after historical reservations and before batch caps. S2 limits expansion at the draft mix. A fresh 1,000-slot plan would need around 300 S2 sources. Before the pilot that leaves only 22 spare and requires some shorter or duration-unknown sources. With the pilot reserved, the raw S2 supply is five short even before topic and duplicate checks.

## Verification

The scratch checker fixtures include a passing 90-second one-liner and a passing two-minute full spec. Negative cases cover a missing flag, a missing length, four timed blocks at 120 seconds, timing beyond the end in both m:ss and compound minute notation, and a mixed-case source brand in the request or checks. A synthetic guide verifies the positive three-clip threshold, longest mechanism selection and the negative two-clip threshold. Scratch reporting tests cover mixed cohorts and the exact bucket boundaries. All 293 pinned provenance paths and both plans’ primary-source, frame-count, duration and section constraints were checked.

The copied backup checker and updated checker each evaluated the same 10,759-task pool using the production resources and separate scratch report directories. Each had zero hard failures and 5,121 tasks with warnings. The complete warning sections matched byte for byte when the processes inherited the same Python hash seed.

## v109

Long detail targets are 5% one_line, 20% short_brief, 40% structured_brief and 35% full_spec. Their maxima are 45 s, 75 s, 150 s and the video type maximum. For S2 sources longer than 30 s, the planner keeps the nearest five seconds in the source bucket and requires a type that fits both the recorded and rounded times. It redraws an incompatible detail, exchanging detail and cue with another compatible slot when possible. A full_spec section hint starts at or above its timed-block floor, even when several blocks share a single view.

For S1 and S4 the planner budgets 12 s per distinct sentence, list item, table row or section in the offline record. It gives the writer the estimate in `hints.content_points`. S4 estimates use the available topic, concept, abstract, substantive notes and series scope. A bare article link or collection-quality note adds no points. Both primaries and alternates must carry the planned duration. SPEC and WRITER describe how to shorten a brief after reading the source, test every required action and the ending, quote required screen copy, and correct OpenMotion type and shot guesses.

The adjusted checker, synthetic clip, duration-bucket and mixed-reporting fixtures passed. Planner fixtures covered fixed S2 timings at bucket edges, a 220 s continuous view with eleven timed blocks, the three-point minimum and reservations from task shards and unmerged plan alternates. All 10,759 pool tasks passed the checker, with 5,121 receiving warnings.

Of the 90 original pilot tasks, 21 exceeded a new cap (6 one_line, 9 short_brief, 6 structured_brief). Twelve received the new `thin long task` warning for fewer than one sentence or list item per 15 s, with one_line exempt. Eleven hit both rules, for 22 distinct tasks flagged by either.

The offline dry run used `--name v109_long_scale --long --n 1500 --seed 109` with `--dry-run DIR` pointing to scratch. It filled 1,103 slots. S2 supplied 126 of its 450 target slots, the largest shortfall.

| Measure | Planned slots |
|---|---|
| Stream (S1 / S2 / S3 / S4) | 355 / 126 / 0 / 622 |
| Detail (one_line / short_brief / structured_brief / full_spec) | 52 / 217 / 445 / 389 |
| Duration (31–60 / 61–120 / 121–300 s) | 911 / 126 / 66 |
| Video type (1 through 11) | 18 / 110 / 639 / 226 / 13 / 0 / 0 / 8 / 0 / 89 / 0 |

Among unused sources with a compatible long type, 26,014 fell below 35 s of estimated content (1,076 S1 and 24,938 S4). The plan was checked against the pool and all 393 distinct IDs in the plans and task files of v106_openmotion_s2, v107_long_pilot and v108_revise_v106_v107. Overlap was zero, including alternates on both sides.

## v110

The coverage planner reads the independent candidate index and the 1,402 aggregate targets. It reserves primary and alternate IDs from every historical plan, including merged iterations, plus pool, revision and task-shard IDs. Short coverage runs preserve long S2 timings, substantial long-capable S1 requests and a share of recurring S4 subjects for long explainers. Untyped S2 captions enter only when their wording identifies a genre. S4 can tell a story about a subject identified in its title or topic list. An article alternate must support the same primary subject, type and knowledge domain.

Whole-word matching uses category labels, synonyms, plurals and selected Chinese equivalents. A fresh primary category wins before a repeat. Remaining need uses the audited counts for the audited pool snapshot, and a fresh recount after the pool changes. Code-video targets receive double weight. Portable count, placement, ordering and binding demands work across genres. Other added demands respect the target stream and type. Disclosed style cues use the [style-family mapping](audit/bench_coverage/style_to_family.json). Writers record what they actually use and explain dropped hints.

| Published plan | Slots | S1 / S2 / S4 | Distinct categories | Slots with a source-matched primary | Slots with no eligible hint |
|---|---:|---|---:|---:|---:|
| [v110 normal report](iterations/v110_bench_coverage/coverage_report.md) | 3,000 | 361 / 55 / 2,584 | 795 | 1,523 | 344 |
| [v111 long report](iterations/v111_bench_coverage_long/coverage_report.md) | 1,600 | 19 / 4 / 1,577 | 283 | 753 | 313 |

The reports give each requested distribution, the number of targets with unused source matches per stream, and the 20 highest-priority targets left out with reasons. Independent S1 and S2 supply fell short after reservations, timing, topic, duplicate and host limits. S4 took the remaining slots. All nine knowledge domains appear in each plan within the caps. Types 3 and 4 account for 47.9% of v110. V111 has the exact requested aspect and detail counts. Of 180 full specs over two minutes, 60 have length targets above 800 words. Across both plans, 810 distinct target categories appear.

The mechanical source audit compared all 3,366 v110 and 1,831 v111 primary-plus-alternate IDs with one another and with 18,488 historical IDs from the pool and iteration files, including 51 previous plans and the unmerged v106–v109 work. Every intersection was empty. The largest category allocations were 24 and 12. The audit also checked fields against the aggregate catalog, style mapping and cue, domain caps, format, frames, type and detail limits for long slots, and all long full-spec length ranges.

Long full specs retain the 1,000-word ceiling through 60 seconds, then allow 1,200 through 120 seconds and 1,600 above. All 10,759 pool tasks passed the production checker, with 5,121 tasks receiving warnings. Boundary fixtures checked the minimum, maximum and immediately adjacent word counts at 60, 61, 120, 121 and 300 seconds. Checker integration fixtures distinguished five copied words from six, rejected a non-list claim and counted two object labels on one task once for that kind.

Run `python3 -I -B audit/bench_coverage/recount.py [iteration-task-files ...]` from the pool directory to refresh [coverage progress](audit/bench_coverage/coverage_progress.md). The published progress table counts the pool alone. Repeated task IDs and repeated evidence within a task count once. Lexical estimates can differ from the original aggregate audit, which used its own vocabulary and annotations. Run `python3 -I -B audit/bench_coverage/test_v110.py` for the reproducible fixtures.

## v113

The offline build at 2026-12-01 10:24 PST read 1,007 complete crawl_v9 records from 12 collector files. The index contains 40,664 candidates, including 965 from this round (882 open and 83 NC). All 39,699 previous candidate rows are byte-identical. Newly appended records enter on the next rebuild.

The planner keeps the full caption, ordered sections, stage count, brand names, aspect, caption provenance and ordered absolute contact-sheet paths. A missing contact sheet becomes an empty list. The source retains the film language, and zh films produce Chinese requests while other films produce English requests. Writers use all sheets, redraw photographic material in 2D or omit it, and document scientific facts from the source page.

The 150-record institution limit counts shared agency credits against each identified institution. The 12-record limit uses a supplied series or topic cluster. Agency or telescope mentions in prose no longer group unrelated videos into a shared premise in this round. The planner retains the source-ID reservations and the caption near-duplicate check. Fixed long durations use the nearest five seconds within 35–300 s. The planner chooses a compatible video type and redraws an incompatible detail. Short durations keep the recorded seconds with a 3 s floor, including fractions, and the canvas uses the nearest whole frame at 30 fps. Thirteen selected films exceeded 300 s.

Coverage matches the caption and the shows field of every section. A small nonempty round-specific plan permits one use of a category when the usual proportional cap rounds to zero. Of the source-matched primary hints, 37 in the long plan and four in the normal plan draw their evidence solely from the sections.

### Candidate filters

| First matching filter | Records excluded |
|---|---:|
| F12 licence outside the accepted list (crawl_v9; awaiting user) | 31 |
| v41 political, extremist or epidemic topic (S1/S2) | 3 |
| v6 S2 caption names a brand or a famous franchise | 3 |
| v30 film, meme, franchise or residual series | 2 |
| v94 infeasible human animation, live action or 3D characters (S1/S2) | 2 |
| v6 gambling, tobacco or drugs | 1 |
| **Total** | **42** |

### Licence mapping

The table gives the literal labels and record counts before filtering. The Apache classification on the ten dataset-caption records applies to their caption text. Their underlying videos are marked unverified.

| Source licence | Class | Records |
|---|---|---:|
| Apache-2.0 | open | 12 |
| BSD-3-Clause | open | 2 |
| CC-BY | open | 49 |
| CC-BY-2.5 | open | 1 |
| CC-BY-3.0 | open | 15 |
| CC-BY-3.0-DE | open | 51 |
| CC-BY-3.0-NZ | open | 1 |
| CC-BY-4.0 | open | 225 |
| CC-BY-SA | open | 16 |
| CC-BY-SA-2.5-IT | open | 1 |
| CC-BY-SA-3.0 | open | 13 |
| CC-BY-SA-3.0-DE | open | 13 |
| CC-BY-SA-3.0-IGO | open | 15 |
| CC-BY-SA-3.0-IT | open | 1 |
| CC-BY-SA-4.0 | open | 91 |
| CC0-1.0 | open | 7 |
| MIT | open | 136 |
| Public Domain | open | 20 |
| Public domain (NASA) | open | 150 |
| Public domain (Unlicense) | open | 2 |
| Public Domain (US Government) | open | 67 |
| Public Domain Dedication | open | 5 |
| CC BY-NC-SA 3.0 | nc | 2 |
| CC-BY-NC | nc | 5 |
| CC-BY-NC-2.5 | nc | 12 |
| CC-BY-NC-3.0 | nc | 1 |
| CC-BY-NC-4.0 | nc | 2 |
| CC-BY-NC-SA | nc | 14 |
| CC-BY-NC-SA-2.5 | nc | 2 |
| CC-BY-NC-SA-2.5-IT | nc | 2 |
| CC-BY-NC-SA-3.0 | nc | 6 |
| CC-BY-NC-SA-3.0-IT | nc | 1 |
| CC-BY-NC-SA-3.0-US | nc | 3 |
| CC-BY-NC-SA-4.0 | nc | 33 |
| ESA Standard Licence (educational, editorial or informational use) | other | 30 |
| OGL-3.0 | other | 1 |

Labels observed after the production cutoff map as follows. `CC-BY-NC-SA-2.5-SI` → **nc**.

### Production plans

| Measure | [v113_videos_long](iterations/v113_videos_long/plan.jsonl) | [v114_videos](iterations/v114_videos/plan.jsonl) |
|---|---:|---:|
| Requested / planned | 900 / 757 | 300 / 196 |
| Type, 1 through 11 | 24 / 26 / 447 / 176 / 1 / 0 / 0 / 3 / 0 / 80 / 0 | 3 / 2 / 104 / 71 / 0 / 3 / 0 / 2 / 1 / 10 / 0 |
| One line / short / structured / full | 24 / 88 / 262 / 383 | 0 / 3 / 115 / 78 |
| Duration in seconds, 3–<8 / 8–15 / >15–30 / 31–60 / 61–120 / 121–300 | 0 / 0 / 0 / 311 / 255 / 191 | 0 / 9 / 187 / 0 / 0 / 0 |
| Landscape / portrait / square | 641 / 25 / 91 | 160 / 2 / 34 |
| Open / NC / other | 690 / 67 / 0 | 185 / 11 / 0 |
| English / Chinese | 748 / 9 | 193 / 3 |
| Distinct coverage categories | 521 | 193 |
| Slots with a matched primary | 470 | 59 |

All 196 short candidates were planned. Of 769 long candidates, 757 were planned and 12 had no tagged type that permitted the source duration. Eight carried only types reserved for short videos. Four exceeded the long-duration limits of their tagged types. The largest institutional allocations were 138 long and 52 normal. No candidate remained unused because of a group cap.

The audit checked all 953 selected IDs and URLs against one another, the pool and iteration reservations, including alternates. It found zero overlaps across 53 historical plan files and 23,690 reserved IDs from plans, task shards, revisions and the pool. All 1,350 contact-sheet paths in the candidate index resolved to files. The [long coverage report](iterations/v113_videos_long/coverage_report.md) and [normal coverage report](iterations/v114_videos/coverage_report.md) record the target allocations.

The production checker evaluated 10,983 pool tasks with zero hard failures. The baseline also had zero. Both published plans and their reports reproduced byte-for-byte from the production planner with seeds 113 and 114. Regression fixtures covered a 360 s source, fractional seconds, the 3 s floor, name matches in checks, section-only primary matching, licence exclusions and saturation of both group caps.

## v117 风格优先规划（主会话，2026-12-01）

原因：`--coverage` 的规划几乎不分配风格类别（v110 的 3,000 个槽位里只有 83 个、v111 的 1,600 个里只有 9 个带风格类别），128 个 benchmark 风格类别池内只有 1 个达到目标。

- `build_candidates.py --style-first`（不与 `--coverage` 同用时）：来源仍由普通规划选（S1/S2/S3/S4 都可以），风格提示改为全部公开（named_style 40、tokens 45、reference 15），每个槽位由 `audit/bench_coverage/style_alloc.py` 分配一个风格类别，写进 `hints.coverage`（kind 为 style）。
- 分配规则：按剩余缺口最大、已分配最少优先；每个类别在一批里最多约为平均份额的 1.5 倍；约束沿用 `coverage_plan.py` 对风格类别的约束（严肃题材只用 1、2、3、15、16 族；19、20 族只给中国题材；儿童题材和 logo 类的排除）。类别属于 20 个风格族之一时槽位改用该族，否则加 `hints.coverage_look`，规划的族保留在 meta。
- 现有数量按池、v110 已写任务和 v109–v114 的 tasks_all 统计。
- `coverage_plan.py`：`CoveragePlan(style_first=...)` 让风格类别在次要类别里优先；因为该规划只在与来源匹配的少量 S1/S2 来源里选（800 个请求只得到 5 个槽位），实际没有用它排批次。
- 只用类别名和 `how_to_ask` 指引，不读取任何评测提示词。备份在 scratchpad 的 bak_v117。
