# How the main session runs the prompt-pool loop

The user asked on 2026-11-25 to keep optimizing the collected material into task prompts, iteration after iteration,
until the week's usage quota runs out. Each iteration is named `v<k>_<core change>`.

1. **Plan.**
   - Run `python3 seed_sources/prompt_pool/build_candidates.py --name <name> --n <N> --seed <k>`. Round-3 crawl records
     (`crawl_v3/c*.jsonl`) enter automatically as they are written.
   - From the previous `review.json`, write `iterations/<name>/revise.jsonl` with the tasks marked revise or reject.
     Each line holds the task, the reason and the fix.
2. **Write.** Start one writer agent (general-purpose) with the prompt "Read
   /Users/zhoushengyao/data/seed_sources/prompt_pool/WRITER.md and do iteration <name>". Once SPEC is stable, two
   writers may split the slots by range; give each its own `tasks_<part>.jsonl`, then concatenate the parts.
3. **Check.** Re-run `check_tasks.py` on the final `tasks.jsonl`. Hard failures must be 0.
4. **Review.** Start one reviewer agent with the prompt "Read
   /Users/zhoushengyao/data/seed_sources/prompt_pool/REVIEWER.md and review iteration <name>". The reviewer does not see
   the writer's notes first.
5. **Update.**
   - Read `review.md` and `writer_notes.md`.
   - Change SPEC, the plan weights or the checker where the evidence supports it.
   - Run `merge_pool.py`.
   - Add a Chinese entry to `LOG.md`: what changed, the numbers, what was found.
6. Go to step 1. Grow N once review accept rates are high, and add S3 slots once asset files are prepared.

Stop when agents fail on the usage limit or when the user says stop. Before stopping, run `merge_pool.py` and update
`LOG.md`.

## State

**Stopped on 2026-11-25: weekly usage limit (resets 3pm America/Los_Angeles).** The pool has 1,212 tasks with 0 hard
failures, and every batch cap holds pool-wide (check_report_pool.md). To resume:
1. v6_audit_rules: slots done are A 0001–0100 and B 0201–0320. Restart writers for A 0101–0200 → tasks_a2.jsonl and
   B 0321–0400 → tasks_b2.jsonl, with the same prompt as before plus the slot range. Then
   `cat tasks_a.jsonl tasks_a2.jsonl tasks_b.jsonl tasks_b2.jsonl > tasks.jsonl`, check it, and start a reviewer.
2. v7_revise_pool: 14 tasks are not done; find them by diffing revise_*.jsonl against tasks_*.jsonl via meta.replaces.
   They can go into the next revise list.
3. Run merge_pool.py, then `check_tasks.py pool.jsonl`.
4. Raise the S3 share. S3 is 3% of the pool against 15%, because it only started in v6.

Earlier state notes follow.

- v1 + v3_revise_v1: merged; the pool has 240 tasks.
- v2_compat_rules + v5_revise_v2: merged; the pool has 600 tasks. A pool auditor is running (output in
  prompt_pool/audit/; its revise list feeds the next reviser).
- v4_duration_by_type: 400 slots; two writers running (A: 1–200 warm hues, B: 201–400 cool hues). When both are done,
  combine, check and review as for v2.
- S3: the asset library is ready (220 files, 133 packs), and build_candidates.py has an S3 stream (packs usable twice).
- audit_v1: done. Its planner, SPEC (rules 15–20) and checker changes are in. merge_pool.py now also writes
  names_registry.txt. Note: pool.jsonl (1,000) already includes v4, which is not yet reviewed.
- v4 reviewed: 52/8/0. v7_revise_pool: three revisers running on revise_a/b/c (210 each, 630 in total). When done:
  `cat tasks_a.jsonl tasks_b.jsonl tasks_c.jsonl > tasks.jsonl`, re-check, run merge_pool.py, then check_tasks.py on
  pool.jsonl to confirm that the batch caps hold pool-wide.
- style_variants.json is ready (20 families; some directions are tied to variants via `only_for`, and the planner
  respects that).
- v6_audit_rules: 400 slots (S1 153, S2 118, S4 66, S3 63), every slot with hints; two writers running (A 1–200,
  B 201–400). When done: combine, check, start the reviewer, then merge.
- Next, once the v4 review and style_variants.json arrive:
  (a) Build revise lists: audit_v1_revise.json (58), the v4 review's revise and reject verdicts, and v4 or pool tasks
      with premise or name warnings get a deep rewrite. Phrase-template warnings ('·', "under it", "for our"
      openings, format headers, "it ends on") get light edits. Split the work across 2–3 reviser agents by range.
  (b) Plan v6_audit_rules with N=400, all four streams, and two writers, launched only after SPEC is final.
- v2_compat_rules: 360 slots; two writers running (part A slots 1–180 → tasks_a.jsonl, part B 181–360 → tasks_b.jsonl).
  When both finish: `cat tasks_a.jsonl tasks_b.jsonl > tasks.jsonl`, check that source_ids are unique, re-run
  check_tasks.py on tasks.jsonl, then start the reviewer.
