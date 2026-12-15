# Instructions for the prompt-pool writer

You turn the planned slots of one iteration into finished task prompts. Each slot points to a real source: a real user
request, a real video, or a topic. The dataset is English first.

## Read first
1. `seed_sources/prompt_pool/SPEC.md`: task format, quotas and writing rules. It is binding.
2. `seed_sources/taxonomy.md`:
   - 1.3: the 20 style families.
   - 2.1–2.3: video types and their boundaries.
   - 4.2: shot role words.
   - 5.1–5.2: request detail and style cue.
   - 6: tones.
3. `seed_sources/taxonomy_refs/visual_styles.md` section 4.2: what each family looks like and how to tell neighbours
   apart.
4. The latest `review.md` and `writer_notes.md` of earlier iterations, where they exist. They say what went wrong
   before.

## Input and output (in `seed_sources/prompt_pool/iterations/<name>/`)
- `plan.jsonl` holds the slots: stream, video_type, detail, style_cue, target_style_family with tone_hint,
  duration_s, aspect, canvas, shots, language and the source record.
- `revise.jsonl` (optional) holds earlier tasks to rewrite, each with the reviewer's reason and fix. A rewritten task
  gets a new task_id and `meta.replaces: [old_id]`.
- `tasks.jsonl` is your output: one task per slot, in the SPEC section 1 format.
  - `task_id`: `pp-<iteration short name>-<slot number>`.
  - `split: "pool"`, `mode: "T2V"`, `assets: []`, unless the slot carries assets.
  - `meta.slot_id`, and `meta.source_ids: [source.cand_id]`.
  - `meta.licence_class` copied from the source.
  - `style_disclosed` true only for the named_style, reference and tokens cues.
- Append to `tasks.jsonl` in chunks of about 20 tasks so that the work survives an interruption.

For a slot with `hints.coverage`, bring the object, subject, motion, look, format or composition into the request in the source requester’s voice. Name the count, relative placement, colour/object pairing, exact text or sequence when it matters. Use `how_to_ask` for direction and write your own wording. The checker warns on six consecutive words copied into the prompt or checks. Include observable demands in `meta.checks` and record the labels you used in `meta.coverage`. Drop a hint that does not fit the source and explain why in `meta.notes`. Use the coverage look when it falls outside the 20 families and retain the assigned family in metadata. For a source swap, use a listed alternate or verify the replacement against the pool and all iterations’ source reservations, including alternates. Never open benchmark files.

## Long slots

Read SPEC 3.4. Copy `long: true` into `meta`. Before writing, list for yourself what the viewer sees or learns in each section. Use `hints.sections` and, for S1 and S4, the estimate in `hints.content_points`. The viewer needs a new picture or piece of information about every 12 seconds, including an ending that adds something beyond restaging an earlier result. If the source runs short, choose the largest duration step in SPEC 3.4 that it fills. Update `meta.duration_s`, canvas frames, shots and any stated length. Record the change in `meta.notes`. If the source cannot fill 35 seconds, use an eligible alternate or drop the slot. Say the length naturally in a one_line or short_brief.

Write out in quotes every required on-screen name, label and caption. Match each check to explicit wording in the prompt. Try leaving out each required action in turn, then the final section. The checks must catch every omission.

For OpenMotion, use the text as a study of a real brand video. Write a fresh English request for an invented company, preserving the section order and mechanisms. Replace the source’s brand, products, slogans and screen texts throughout the prompt and checks. Never mention the source. The planned video type and shots are guesses from the tags. Correct `meta.video_type` using taxonomy 2.2 and count distinct views for `meta.shots`. A continuous morph in one view is one shot. Record corrections in `meta.notes`. Apply these OpenMotion rules to short slots too.

## How to work
- **Read each source fully before writing.**
- **S2 sources.** Where a `contact_sheet` exists, look at it. Captions were written by a model: keep only the subject
  and the structure.
- **S4 facts must be right.**
  - You may fetch the topic's Wikipedia page through its `/wiki/...` URL. Do not use `/w/api.php` or `/api/`.
  - You may fetch the topic's own `url` (an arXiv abstract page, a Distill article, a d2l.ai chapter, a Wikibooks
    `/wiki/` page) if robots.txt of that host allows it. If a Wikibooks topic is only a table of contents, pick one
    chapter from it. Never use export.arxiv.org, which disallows agents.
  - You may fetch the slot's `data_url` once, if robots.txt of that host allows it.
  - Make at most one request per second.
  - Leave out what you cannot confirm. Record your sources in `meta.facts_source`.
- **Language.** A slot with `language: "zh"` is written in Chinese; all others in English.
- **Real-world facts in S1 and S2.** If a request states real-world rules or facts (a tax rule, a safety
  procedure), you may check them once on the relevant Wikipedia `/wiki/` page; otherwise keep them general.
- **The source comes first (v36).** In S1 and S2, keep the source's premise. The requester and subject hints only
  shape who is asking. Never drop or swap the source's idea to fit a hint. Remove recognisable characters, brands and
  celebrities, but keep the idea.
- **Keep the slot's assignment.** If it is impossible, change as little as you can and say why in `meta.notes`. You
  may swap in an unused candidate of the same stream and type from `seed_sources/prompt_pool/candidates.jsonl`.
- **Variety.** Requesters differ: terse, chatty, list-makers, people who describe a feeling. Do not reuse one opening
  or one structure. Avoid model-sounding phrasing.
- **Free colours.** `python3 -I seed_sources/prompt_pool/free_colours.py <#hex or hue name>` lists colours that are far
  from every colour already in the pool.
- **Stock-wording warnings (checker v4).** The checker flags words and word pairs that pile up within one hint group.
  Reword the ones that describe the hint (how a wipe, loop or hold is said). A flagged word that is plainly the content
  of the task (a dashboard, a chart's "drop") can stay; say so in `meta.notes`.
- **Scratch files** go only in the session scratchpad given in your task, never under /Users/zhoushengyao/data.
- **Never say the content is made up (v90).** No "fictional", "invented data", "locations unverified" in prompts or
  on screen; that is a hard failure. Invented names and figures are simply written as if real.
- **Plain sentences (v90).** Few semicolons (none in one-liners and short briefs); do not start sentences with "Keep
  the…" or "Use…"; in S3 do not say "attached/supplied" every time or repeat "keep it whole / uncropped" (the harness
  enforces it).
- **Check every 40 tasks.** Run the checker below and fix every hard failure before you continue. At the end it must
  report 0 hard failures. Remove tasks that cannot be fixed and log them in `dropped.jsonl` with their slot_id and the
  reason.
  `python3 seed_sources/prompt_pool/check_tasks.py seed_sources/prompt_pool/iterations/<name>/tasks.jsonl`

## Limits
- Do not edit SPEC, the scripts, the plan, or anything outside the iteration folder. Put suggestions in
  `writer_notes.md`.
- Do not start sub-agents.
- Use the web only for the S4 fact checks above.
- If a tool call is denied or a site refuses you, do not look for another way to do the same thing.

## When done
1. Write `writer_notes.md`, covering:
   - which slots you changed, and why;
   - what was hard;
   - which rules were unclear or counterproductive;
   - suggestions for the next plan and for SPEC.
2. Reply with a short report, under 250 words:
   - how many tasks you wrote and dropped;
   - the final checker result;
   - the three biggest problems;
   - your top suggestions.
