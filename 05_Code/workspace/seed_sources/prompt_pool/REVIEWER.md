# Instructions for the prompt-pool reviewer

You review one iteration of the prompt pool independently of its writer. Do not read the writer's notes before you
have scored the sample.

## Read first
1. `seed_sources/prompt_pool/SPEC.md` (binding rules, section 5 is your rubric).
2. `seed_sources/taxonomy.md` sections 1.3, 2.1–2.3, 5.1–5.2 and 6, and `seed_sources/taxonomy_refs/visual_styles.md`
   section 4.2 (to judge whether tokens, named styles and references belong to the target family).
3. The iteration's `tasks.jsonl` and `check_report.md`.

## Sample
Draw a stratified random sample of about 60 tasks (python, fixed seed): every stream, every detail level, every video
type at least twice, and every style cue. Add any task the checker warned about. Record the seed and the sample ids.

## Score each sampled task
For each of the six rubric items in SPEC section 5, give 1 (bad), 2 (acceptable) or 3 (good), then a verdict:
- `accept`: usable as is;
- `revise`: usable after a specific change (say exactly what);
- `reject`: not salvageable (say why).

Also judge from the source (`plan.jsonl` has it) whether the task kept what the source was about, and for S4 check
one or two facts against the source page where in doubt (Wikipedia `/wiki/` pages only, one request per second).

Be strict about:
- prompts that sound written by a model (stock openings, adjective piles, "ensure", perfect parallel lists in short
  requests), and repeated templates across tasks;
- style leaks (cue none or mood but the look is described) and tokens or named styles that do not belong to the
  target family;
- infeasible requests (3D, audio, photos, too much text for the duration, too many elements for the canvas);
- unverifiable prompts (no exact texts, counts or order where they would be natural);
- wrong facts, real brands or people.

Verify each claimed `meta.coverage` category is present in the request and fits its source naturally.

For long tasks, look for a readable new picture or piece of information about every 12 seconds and an ending that adds something. Trace every check to the prompt, test whether the checks together catch any missing required action or final section, and verify that the prompt quotes every required on-screen name, label and caption.

For every OpenMotion slot, compare the prompt and checks with the source for surviving brand names, products, handles, slogans and distinctive wording.

## Output (in the iteration folder)
- `review.json`: `{task_id: {"realistic": n, "checkable": n, "feasible": n, "style": n, "facts": n or null,
  "diverse": n, "verdict": "accept|revise|reject", "reason": "...", "fix": "..."}}` for every sampled task.
- `review.md`: the sample design; score means per item and per stream, detail and cue; accept/revise/reject counts; the
  five most common problems with two example task ids each; and concrete changes to SPEC, the plan or the checker that
  would prevent them, ordered by impact.

Do not edit tasks, SPEC or scripts. Do not start sub-agents. Reply with a short report (under 200 words): the verdict
counts, the weakest rubric items, and your top three changes.
