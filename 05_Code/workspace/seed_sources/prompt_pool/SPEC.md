# Prompt pool: task specification and writing rules

The prompt pool holds the **task prompts** of the dataset: what the model receives before it writes `Scene.tsx`.
Raw material comes from the collection rounds (`seed_sources/crawl_v1`, `crawl_v2`, `crawl_v3`); four streams follow
taxonomy section 11 (S1 real requests, S2 real videos, S3 asset packs, S4 documents and topics). Quotas and labels
follow `seed_sources/taxonomy.md`. Quotas marked *draft* are judgment and get adjusted after review.

## 1. Task format
The harness format (`harness/episode.py`, `task_message`) plus a `meta` object:

```json
{"task_id": "pp-v1-000001", "split": "pool", "mode": "T2V",
 "canvas": {"width": 1920, "height": 1080, "fps": 30, "durationInFrames": 240},
 "assets": [],
 "prompt": "the request text only",
 "reward_config": {"safe_margin_ratio": 0.05, "min_wcag_contrast": 4.5, "require_asset_aspect_lock": false},
 "meta": {"slot_id": "...", "stream": "S1", "source_ids": ["b1_t2v_prompts-vidprom-123"], "licence_class": "nc",
          "language": "en", "video_type": 8, "subtype": "invitation", "target_style_family": 9,
          "style_disclosed": false, "detail": "short_brief", "style_cue": "mood", "tone": ["T6"],
          "subject": "文化艺术", "domain": null, "duration_s": 8, "aspect": "16:9", "shots": 1, "shot_plan": null,
          "checks": ["the text 'Spring Fair' appears", "three stalls appear one after another"],
          "facts_source": null, "notes": ""}}
```

- The model sees the canvas line, then optional `[Input Assets]` and `[Limits]`, then `[Task] <prompt>`. The prompt may
  mention duration or format the way people do ("a 10-second vertical clip"), and must then agree with `canvas`.
- `durationInFrames = duration_s × 30`. Canvas: 16:9 is 1920×1080, 9:16 is 1080×1920, 1:1 is 1080×1080.
- `reward_config.max_static_seconds` only when the task deliberately wants long holds (minimal or editorial pacing);
  the harness default is 1 s, and the final frame may hold up to min(3 s, 30% of the duration).
- `checks`: 2–6 statements for short tasks or 4–10 for long tasks. Each statement must be verifiable on the rendered video and taken from the prompt (exact texts,
  counts, order, colours given as tokens, required elements). They are not shown to the model.

## 2. Quotas (pool level)
| item | values | share |
|---|---|---|
| **Tasks up to 30 s** | | |
| video type | taxonomy 10 | 12 / 12 / 13 / 12 / 9 / 10 / 7 / 9 / 5 / 4 / 7 % |
| detail (5.1) | one_line / short_brief / structured_brief / full_spec | 25 / 35 / 25 / 15 % |
| style cue (5.2) | none / mood / named_style / reference / tokens | 30 / 25 / 15 / 10 / 20 % |
| target style family (1.3, 1.4) | 20 families | family 13 ≤ 8%; 19 and 20 about 3% each; the rest about equal; every family in ≥ 4 types, every type with ≥ 6 families |
| duration (*draft*) | 3–8 s / 8–15 s / 15–30 s | 35 / 40 / 25 % where allowed; from v4 each slot draws within the range of its video type and detail (`TYPE_DUR`, `DETAIL_DUR` in build_candidates.py), so short clips come out nearer 15% |
| shots (*draft*) | 1 / 2–3 / 4+ | about 55 / 30 / 15 %; several shots only from 8 s, 4+ only from 15 s |
| aspect (*draft*) | 16:9 / 9:16 / 1:1 | 55 / 30 / 15 % |
| language | English first | Chinese only when the source is Chinese, no target |
| stream (*draft*) | S1 / S2 / S3 / S4 | 30 / 35 / 15 / 20 %; S3 waits until asset files are prepared |

| Long tasks only (*draft*) | Values | Share |
|---|---|---|
| duration | 31–60 / 61–120 / 121–300 s | 45 / 35 / 20% |
| detail | one_line (≤ 45 s) / short_brief (≤ 75 s) / structured_brief (≤ 150 s) / full_spec (type maximum) | 5 / 20 / 40 / 35% |
| stream | S1 / S2 / S4 | 25 / 30 / 45% |
| shots | distinct views in the finished brief | See 3.4 |

With `--coverage`, the short stream targets are 30% S1, 10% S2 and 60% S4, with about 45% explainers and data stories combined. In long coverage plans the stream targets are 20%, 15% and 65%. The long coverage aspect shares are 75% landscape, 15% portrait and 10% square. The four detail shares are 3%, 12%, 35% and 50% in increasing order. S4 fills stream shortages. Coverage slots offer article alternates when a distinct source can carry the same primary category, type and domain. Section 3.5 describes how to use the hints.

The plan file of each iteration (`plan.jsonl`, from `build_candidates.py`) already assigns every slot its type,
stream, detail, cue, family, duration, aspect, shots and source, plus two `alternates` of the same stream and type.
Keep the assignment unless it is impossible; if you change it, say why in `meta.notes`. Use an alternate when the source
is unusable (check first that it is not another slot's primary source).

Compatibility rules (from v2, applied by the planner, extended in v6): a full_spec names colours and type, so it only
comes with the
tokens, named_style or reference cue, and it is at least 10 s long; for clips of 12 s or less a full_spec of 150
words or more with at least three timings is accepted, and for clips of 13–15 s one of 170 words or more with at least
four timed blocks (v32, v50), and for 16–20 s one of 200 words or more with at least five timed blocks (v36, v50). A timed block is a
sentence or line that starts with a time or time range ("0–3 s:", "At 6 seconds"); vary the boundaries, do not cut the clip into equal four-second blocks. Never pad with requester context to reach a count. For slots up to 30 s, a one_line is at most 8 s with at most 2 shots; a short_brief
has at most 3 shots. For long slots the maximum is 45 s for a one_line, 75 s for a short_brief and 150 s for a structured_brief. A full_spec can run to the type maximum in 3.4. The type maximum applies to every detail. Families 19 (Guochao) and 20 (ink wash) are planned only for Chinese subjects.

## 3. Writing rules

### 3.1 All streams
1. **Write as a requester, at the assigned detail.** Word counts (label.py, English): one_line ≤ 25 words;
   short_brief 26–80; structured_brief 81–250 with ordered segments or a list; full_spec > 250 with at least three
   timed shots or scenes. A one_line still names the subject and one concrete element. Requesters do not write like a
   model: no "Create a visually stunning…", no lists of adjectives, no "ensure that", no headings in short requests.
   Vary openings and structure across tasks.
2. **Checkable.** Quote every on-screen text exactly. Give counts, order and anything the result must show. Put the
   verifiable points into `meta.checks`.
3. **Feasible in the sandbox.** 2D only; no audio, voice-over or music; no photographs, footage or external images
   unless the task has input assets; ≤ 30 s unless the slot is long; no interactivity. Fonts: name a typeface only if it is in the sandbox
   (Inter, Space Grotesk, DM Sans, Nunito, Fredoka, Playfair Display, Fraunces, Instrument Serif, Anton, Bebas Neue,
   Archivo Black, DM Serif Display, Abril Fatface, Orbitron, JetBrains Mono, Space Mono, Press Start 2P, VT323, Caveat,
   Noto Sans SC, Noto Serif SC, ZCOOL XiaoWei, ZCOOL QingKe HuangYou, ZCOOL KuaiLe, Ma Shan Zheng, Long Cang); otherwise
   describe the type ("a heavy condensed sans").
4. **Readable.** All on-screen text together must be readable within the duration: about 20 Latin characters (or 9
   Chinese characters) per second of the time the text is shown. A 6-second clip carries about one headline and a short
   line, not a paragraph.
5. **No real brands, logos, trademarks, celebrities or private people.** Invent names for companies, products, apps,
   teams, leagues, events and people. Public institutions and public-domain facts are fine in explainers.
6. **Correct facts.** Take facts and numbers from the source (the Wikipedia article, the OWID or WDI data) and record
   it in `meta.facts_source`. If you cannot confirm a fact, leave it out.
7. **Do not mention the source** (no "recreate this video", no dataset names, no links).
8. **Write new text.** Keep the requester's intent and subject; do not paste long passages of the source.
9. **No recognisable characters, games, films or franchises**, even unnamed: a round yellow chomper eating dots in a
   maze is Pac-Man; a plumber jumping on blocks is Mario. Invent your own characters and game ideas.
10. **Do not restate the plan.** A one_line or short_brief never opens with the duration (in real one-line requests
    that is about 2.5%; the canvas already carries it). No prompt announces a shot count ("three shots", "in 4
    scenes"); describe the sequence the way people do. A full_spec may number its scenes
    with timings. People open with the occasion, the audience, the product, a question, the problem or the content.
11. **Duration fits the content.** For slots up to 30 s, if the assigned duration is clearly wrong for what the task contains (a 15 s
    payment screen, a 24 s level intro), move it by at most one bin (3–8 / 8–15 / 15–30 s), update the canvas and
    `meta.duration_s`, and say so in `meta.notes`. For long slots use 3.4.

12. **Grave topics (v17).** Deaths, disease, war, hunger and displacement are told soberly: no sales hooks or playful
    endings, a source line on screen, and no commercial requester. Write the source line itself in quotes (`"Source: World Bank, 2022"`), never this rule's wording (v38).
    A ranking needs the whole column checked; a short list labelled "Selected" or in alphabetical order is not a ranking.
12c. **What a full_spec covers (v54, v58; any stream).** The ground colour, the text colour, a typeface, a colour for the
    drawn elements (small items may share one) and where each block's main element sits. Where these go is free: in the
    intro, inside the timed blocks, or in a short style note. Vary the timing notation; about half of full_specs end with
    a note on pacing or easing. The word floors in section 2 are reached with this content, never with filler.
12e. **Names never come from the source author (v84, review v80).** On-screen names, signatures and handles are invented
    and unrelated to the poster's name, username or signature.
12d. **People on screen (v62, review v58).** In S4 explainers a historical figure who is the topic may be named in text
    (name, dates, role), never drawn as a likeness. Entertainers, celebrities and living private people are not put on
    screen; tell the genre, the era or the event instead. About a quarter of mood prompts carry no mood adjective at all:
    the occasion or the audience carries the mood (see `mood_hint`).
12b. **Family fits the subject.** If the target family clearly clashes with the source's subject (Guochao for an
    engine diagram, Art Deco for a banking app's settings screen, glass cards for a boho wedding card), switch to the
    closest plausible family that the batch uses least, and say why in `meta.notes`. Do not use this to drift back to
    the default look.
13. **Say what the viewer sees change.** When `shots` is 2 or more, say what the next picture shows, in the requester's
    words ("then the map gives way to a close-up of the harbour", "after that we're on the price card"). Avoid edit
    jargon: "cut to", "switch to", "jump to" and "move on to" together in at most 5% of tasks (real requests use "cut
    to" about 0.1% of the time). If the content is really one continuous shot, set `shots` to 1 and note it. `checks`
    must not mention cuts the prompt does not mention.
14. **Your own words.** Do not reuse example phrases from this SPEC or from WRITER.md ("it ends on…"), do not use a
    formula sentence such as "Vertical, 12 seconds." in brief after brief, and do not share sentences with other tasks.
    The checker warns on any 8-word sequence shared with another task and on the format formula.

15. **Register and persona (v6).** About a third of one_line requests are terse: 12 words or fewer, possibly lowercase
    or a fragment ("countdown 10 to 0 on a popcorn bucket, pops at zero"); they need not quote text when one concrete
    element is checkable. "We/our" in at most about 40% of tasks: also write as an individual, a freelancer passing on
    a client's brief, an impersonal spec, or a keyword list. The plan's `hints.requester_hint` says who is asking
    unless the source already fixes it.
16. **Subject (v6).** S3 and S4 subjects follow the asset pack or topic; use `hints.subject_hint` only when the source does not fix the subject. S3 assets are never zoomed past the frame. Do not choose the subject to fit
    the target family: Guochao is not a cue for tea houses, Art Deco is not a cue for hotels.
17. **On-screen text and names (v6).** Plain separators ("Sat 14 June, 8 pm"); "·" only in typographic designs. Vary
    calls to action (codes, deadlines, opening hours, handles), not always "Download now". Rotate naming conventions
    (surnames, acronyms, non-English names, plain descriptive names, coined words); avoid the [nature word] +
    gate/field/wick/well/line/side pattern, and check `names_registry.txt` so names do not repeat across tasks.
18. **Mood words (v6).** Use a requester's own words for the tone, not the tone label: "punchy", "loud", "big" rather
    than always "bold"; "airy", "no clutter" rather than always "clean".
19. **Batch caps the checker reports (v6).** "under it / underneath / beneath it" ≤ 12% of tasks, "one after
    another" ≤ 5%, openings of the form "[deliverable] for our/my/a/the …" ≤ 25%, "·" inside on-screen text ≤ 3%, cream
    grounds ≤ 25% of hex palettes; near-identical colours (ΔE < 5) count as reuse.
20. **Plan hints (v6).** `layout_hint` (structured_brief and full_spec slots) names a shape, never a wording.
    `timing_hint`, `colour_hint` and `ending_hint` (full_spec slots; `form_hint` in v60–v62 plans)
    and `mood_hint` (mood slots) name a position or notation for this one task (v60, v64; reviews v56, v60). They say where in the TEXT, not when in
    the video: "the requester's last sentence" means the last sentence of the prompt, not the end of the clip (v78, review v74). They say where,
    not how: choose your own wording, never a stock header ("Scene N (…):", "For the first N seconds", "For the look,") or a
    stock mood shape (verb + -ly adverb, "it should feel", a stand-alone "Make it X." opener). Never paste a hint's wording. `real_user_phrasings` (named_style slots): use at most one of them, built into your own
    sentence; never stack two verbatim (v52, review v48). `hints.style_variant`, `palette_direction` and `font_hint` (from `style_variants.json`) say how
    a disclosed style is realised: follow them for the named_style, reference, tokens and full_spec cues, choosing your
    own hex values within the palette direction. A tokens slot also carries `anchor_hue` (v30): build the main accent hex
    from that hue, and treat the direction's hue list as optional support. The anchor hue never replaces a colour that defines the family (Memphis brights, a quiet-luxury metallic, synthwave neon); keep that colour and note it (review v30). Record the variant name in `meta.style_variant` for every cue.
    `structure_pattern`, `transition_hint`, `entrance_hint` and `frame_stepping` are woven in naturally, never as
    their technical names. Never paste the wording of `style_variants.json` or the hint labels ("on twos", "problem-solution") into the prompt; the checker warns on six-word runs copied from it.

### 3.2 Style cue
- `none`: not a single word about the look; describe what is shown and how it moves, never how it is drawn (no "no navy / no glow" either). Colours that belong to the content are fine (a red envelope, a green traffic
  light); colours of the ground, type or palette are not ("black screen", "white text"). The target family goes only into `meta.target_style_family`, and
  `style_disclosed` is false.
- `mood`: only mood words (taxonomy 6, tones T1–T10) that the target family can answer. `style_disclosed` false.
- `named_style`: name the style the way users do. Use the family's canonical name in at most about a third of tasks;
  otherwise use real users' words (see `seed_sources/crawl_v2/b1_t2v_prompts_style_phrases.jsonl` and the
  graphic-design prompts in `seed_sources/crawl_v3/c8_t2i_design_prompts.jsonl`).
- `reference`: describe a reference in words: a genre, era, medium, place or kind of artefact (a 1960s railway poster,
  an arcade attract screen, a museum wall label, a seed-packet illustration). Vary the frame too: not always "like
  a…" or "inspired by…". No links, no real brand or artist names.
- The checker does not need to detect the cue; write the way a requester would, not toward keywords.
- `tokens`: concrete hex colours, a sandbox font, or layout rules that belong to the target family. Invent a fresh
  palette for each task (look at the family's palette description, then choose your own values); do not reuse a palette
  from another task. The checker warns when a non-grey hex value appears in more than three tasks. Text colours must
  reach 4.5:1 contrast against their background (3:1 only for very large display text); the checker fails pairs below
  3:1 and warns below 4.5:1.
- Never drift into the default look (dark navy, purple or indigo glow, glass cards; family 13) unless the target family
  is 13.

### 3.3 Per stream
- **S1 (real request):** keep what the person wanted, their subject and their kind of wording; fill in what the task
  needs to be checkable and feasible (exact texts, counts, order), and expand or compress to the assigned detail.
  Replace anything infeasible (3D, photos, voice) with a 2D equivalent or drop it.
- **S2 (real video):** if a contact sheet exists (`contact_sheet`), look at it and describe a video like it: subject,
  layout, palette, typography, motion, and for several shots their order. For OpenMotion use the English summary and repository guide in `source.text`. Take the mechanics and section order, invent the product and copy, and omit every source brand. If there is only a caption, it was written by
  a model and may be generic or wrong: keep the subject and structure, drop what is not motion graphics. The prompt
  asks for a new video; it does not describe the source as a source. Do not copy numbers, names or claims from the
  source; for invented companies and products, invent plausible figures. Real statistics belong to S4 tasks with a
  data source. Real statistics in S1 and S2 that you have not checked become invented figures for invented entities.
  In S4, any "top N" or ranking claim must be checked against the whole data column, and the meaning of yes/no
  columns must be read from the indicator definition (some OWID columns are inverted). S4 presentation (v36, review
  v32):
  - Rebase index numbers (deflators, CPI) to one base year before comparing them, or do not compare them.
  - Keep the indicator's exact scope in the on-screen wording ("chief executive", not "head of state or government").
  - Any descending list is a ranking.
  - Show only differences a viewer can see; 10.5% against 10.4% shows nothing.
  - When an article's lead and its own data table disagree, trust the table (review v40: radon boils at about −62 °C).
  - Credit a definition to the body the article names for it.
  - Absolute words on screen ("all", "only", "highest") need the whole table checked.
  - A source line names the data source the article cites (World Bank, WHO, a census); "Source: Wikipedia" only when the
    article itself is the only source (v54).
  - An OWID file that carries a World Bank WDI column code is credited "World Bank WDI, via Our World in Data" (v60).
  - Timings are written in digits ("4 s", "0:04"); the checker counts timed blocks by digits (v60, writer v58).
  - A data chart names its measure and its place on screen, and every point the prompt asks for has a listed value
    (review v42).
  - In S1/S2, the invented entity that replaces unchecked real statistics may be at a different scale from the source (national ticket sales → one cinema).

  S3 tasks never invent figures
  for real places.
- **S3 (asset pack):** the slot carries input images (`assets`, with sizes and descriptions in the plan). Set
  `mode: "I2V"`, copy the `assets` list (file, width, height) into the task, and set
  `reward_config.require_asset_aspect_lock: true`. Every asset must be used and shown large enough to read, without
  stretching or cropping (the harness checks this); wipes that hide part of an asset at rest, scrolling it past the frame,
  zooming in, or cutting one item out of a shared image all count as cropping. Brief overlaps the pack idea itself asks for (a heart bouncing in front of a pattern) are fine if the
  asset is whole at rest. Nothing may rest on top of an asset (titles, frames, figures go beside or below it), except text on a
  blank surface that is meant to be written on (a chalkboard, an empty sign). Naming an asset's own medium ("the woodcut", "the pixel sprite") is allowed under the none cue. Do not write boilerplate such as "keep every asset whole, never cropped" into prompts (the harness checks it anyway), and only name or label what an asset's description says is visible. Refer to the assets the way a requester would ("our logo", "the
  three product shots I attached") and describe them correctly (read their descriptions). Product names visible in a
  screenshot stay as they are, but the prompt invents its own brand around them only if it is consistent with the
  image. Attribution is kept in the asset library, not in the prompt.
- **S4 (topic):** pick one idea small enough for the duration and say what must be shown (the visual metaphor, labels,
  steps). For data stories give the real values (up to 12 numbers in a short task, with units and years) and the chart form.

### 3.4 Long tasks (31-300 s)

Set `meta.long` to true. Before writing, list for yourself what the viewer sees or learns in each section. Give the viewer a new picture or piece of information about every 12 seconds. The ending must add something of its own. Restaging an earlier result does not fill another section. If the source runs short, choose the longest listed duration step it fills, down to 35 seconds. Update `meta.duration_s`, the canvas frame count, shots and any length stated in the prompt. Say why in `meta.notes`. If even 35 seconds is too long, use another eligible source or drop the slot. Leave enough time to read each text under rule 4. Pictures and on-screen text carry the whole story without audio or a narrator.

Write out in quotes every name, label or caption the viewer must read. For a structured_brief or full_spec, give the sections in order and what each shows. A full_spec gives a time range in digits for every section (seconds or m:ss) and describes the look once. Include at least one timed block per 20 seconds, rounded up, with a minimum of five and a maximum required count of 14. Use 300–1,000 words through 60 seconds, 380–1,200 through 120 seconds and 450–1,600 above. Aim for about a third of full specs above 120 seconds to exceed 800 words when the source supports that detail. Use `hints.length_target` to vary the depth of the explanation. Keep the shorter version when adding words would mean padding. A structured_brief stays within 250 words. A one_line or short_brief gives the arc and length in requester words. Open with the subject or situation.

Use a recurring element when it helps the viewer follow the sections, such as a chapter number or a consistent colour for each section. Put 4–10 observable statements in `meta.checks`, spread across the video. Trace each one to explicit wording in the prompt. Check section order and the closing result. Imagine a render that skips a required action or omits the final section. At least one check must fail for each omission.

For S4 use at most 12 numbers per minute and 30 across the whole video. Take every fact from the source and record it in `meta.facts_source`. For S2 section timelines, preserve each section’s purpose and its place in the sequence. Invent the company, product, slogans and screen copy. For every OpenMotion slot, the tags give only a guess at video type and shots. Set `meta.video_type` from the finished request using taxonomy 2.2. A standalone wordmark reveal is type 6 and an interface walkthrough is type 2. Set `meta.shots` to the number of distinct views. A continuous morph in one view counts as one shot. Record corrections in `meta.notes`.

The draft duration steps are 35, 40, 45, 50, 60 / 75, 90, 105, 120 / 150, 180, 240, 300 seconds. For S1 and S4, `hints.content_points` estimates how many distinct points the source record supplies. Allow about 12 seconds per point. A source with fewer than three points cannot fill a long slot. A known S2 duration above 30 seconds takes precedence, rounded to the nearest five seconds within its bucket. Choose a compatible type and redraw the detail if its cap is too low. For the section hint, use the source stage count when available, up to 16. Otherwise aim for one section per 12 seconds, between 4 and 16. A full_spec always has room for its required timed blocks. Several timed blocks may share a view.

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

Standalone transitions, single stings, overlays and repeated loops stay outside long mode.

### 3.5 Coverage hints

Each entry in `hints.coverage` names something to bring into the request. Show the object, explain the content, use the motion, ask for the look or specify the delivery format. Make composition observable through a stated count, a left/right/above relation, a colour bound to a named object, exact lettering or an order of events. Work the demand into the requester’s own phrasing. Treat `how_to_ask` as guidance. Write fresh wording for the prompt and checks. The checker warns on a copied six-word run. Never consult benchmark files.

Put checkable requirements in `meta.checks` and list the category labels actually used in `meta.coverage`. Drop any hint that clashes with the source and explain the omission in `meta.notes`. When a coverage look falls outside the 20 families, use that look in the brief and keep the planned family ID in metadata.

## 4. Checks (`check_tasks.py`)
Schema; canvas and duration; detail and style cue against label.py; on-screen text volume against the duration;
banned terms (3D, voice-over, music, photo, footage, real-brand list); near-duplicates within the pool; overlap with
the eval-only benchmark prompts; quota tallies. A task that fails a check is fixed or dropped.

## 5. Review rubric (reviewer, on a sample of each batch)
Each scored 1–3, then accept, revise or reject with a one-line reason:
1. Realistic: reads like a real requester at that detail level.
2. Checkable: the result could be verified from the prompt.
3. Feasible in the sandbox and within the duration.
4. Style: the cue matches `style_cue`; the target family fits the type and tone; no default-look drift.
5. Facts correct (S4).
6. Diverse: not a template shared with other tasks.

## 6. Files
- `build_candidates.py` → `candidates.jsonl`, `iterations/<name>/plan.jsonl`
- `iterations/<name>/tasks.jsonl` (the writer), `check_report.md` (`check_tasks.py`), `review.md` (the reviewer)
- `pool.jsonl`: accepted tasks of all iterations (`merge_pool.py`)
- `LOG.md`: what each iteration changed and found (Chinese, for the user)
