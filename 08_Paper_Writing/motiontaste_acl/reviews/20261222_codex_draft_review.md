# Independent review of MotionTaste

## 1. Story

MotionTaste adapts agent post-training to code-based video by using feedback on the exact program revision to separate failed actions the student needs to see from repairs it should imitate, then collecting corrections on student states and optimizing delivered videos.

Keep the order of Sections 3–5. Readers need the tool semantics to understand the audit and the audit to understand the mask. The Introduction buries the decision about what to imitate in a tour of four stages, then repeats the tour in the contributions. Lead with the failed write that changes the workspace. That example explains why deleting it can make the next edit unintelligible.

Section 4 establishes a cost of trajectory filtering and a reason to screen standalone drafts. It cannot establish that failure imitation hurts, that the student needs different repairs, or that RL improves delivery. End Section 4 with those distinctions. Present the latter two stages as hypotheses tested by the experiments. Move the compact stage table beside the method overview after correcting its verification column.

## 2. Top issues

1. **The central ablation changes several labels at once.** §6.3, “supervising every reply”. The audit partitions 11,228 replies into 8,576 eligible, 1,762 failed, 429 review requests and 461 reasoning exclusions. All versus eligible cannot identify the effect of failed targets. On identical Stage 2 sequences after identical visual filtering, toggle loss only on explicit failures with usable reasoning. Keep review requests and reasoning exclusions masked in both arms. Report exposure to eligible tokens and updates, since matching total supervised tokens can change how often repairs are seen. Retain all-reply SFT as a recipe baseline.

2. **The central guarantee exceeds the checks.** Introduction, “every reply can be checked by rendering”, and §5.1, “a reply has passed automatic checks”. Plans inherit evidence from a retained scene, a successful file read establishes access, warnings can be eligible, and execution does not validate the supervised reasoning. Replace the guarantee with “We select targets using the evidence available for each action.” Give a small decision table covering plans, writes, edits, reads and submission, including missing diagnostics, warnings and mixed calls. Distinguish loss on a view request from context-only tool output.

3. **The audit measures a different pool from the one used to train.** §5.3, “We therefore remove trajectories whose delivered video fails the frame review”. This can discard the very repairs the mask is meant to retain. The headline 1,525 of 2,467 edits lost precedes the reduction from 2,527 to 2,261 trajectories. Repeat the filter comparison on the 7,550 eligible training replies. Show edits and immediate recoveries retained at each cut, including how the two unavailable final reviews and unreviewed drafts are handled. Explain why a flagged eligible draft costs the whole trajectory instead of just its loss.

4. **A later clean video does not identify a one-step repair.** §4, “the same draft forms a verified repair”, §5.4, “one repair reply”, and the stages table, “visual repairs are verified by the frame review instead of a replay”. A flag can disappear after several edits. Trace the 125 edited drafts no longer flagged at delivery to the 74 visual examples. Require a before/after judgment on the target edit's adjacent revisions or label the example as multi-step. Reconcile 773 repair histories with 782 supervised replies in `wide.repair.supervised` and identify overlap with the 436 immediate recoveries. Scope the replay guarantee to the examples actually replayed.

5. **Recovery can improve because the failures change.** §6.3, “an equal number of the teacher's own repairs”, and process table, “share of explicit failures repaired by the next reply”. Checkpoints encounter different errors. Teacher repairs may also repeat Stage 2 targets while student repairs are fresh. Hold the ordinary, visual and finish examples fixed. Swap only the source of the repair states, matching failure class and token budget, and disclose repeats. Test both policies on the same frozen held-out failure histories and workspaces. Count a no-op or unrelated successful read as unresolved. Report on-policy recovery separately, including terminal failures.

6. **The main evaluation population is ambiguous.** §6.1, “held-out benchmark”, and Appendix B, “including four prompts used during development”. The eight historical records refer to the wider benchmark. Their intersection with the 332 evaluated tasks is unclear. Give the intersection by duration and exposure type. Define the primary table on untouched source groups, quarantine the unresolved case, and put exposed tasks in a sensitivity row. Do not subtract eight from 332 without checking membership.

7. **The visual evidence needs an independent check.** §4, “were repaired by delivery”, and §6.1, “32 for longer videos”. A changed judge decision is weak evidence of repair. Even 32 frames over 300 seconds can miss brief events. Report how the 1,124 drafts were sampled within the edited and unchanged strata. Say “were no longer flagged at delivery.” In addition to paired preferences, have blinded raters watch full videos and judge sampled flagged and unflagged drafts, before/after pairs and individual benchmark items. Report disagreement by duration and temporal versus static item.

8. **Checks mixes two effects.** §6.1, “share of all checklist items that hold”. A system can improve solely by producing more valid outputs. Briefs with more items also carry more weight. Keep unconditional Checks primary. Report the fraction of all items attached to valid outputs and Checks conditional on validity. Their product equals Checks. Compare content on jointly valid briefs as a paired diagnostic. Specify whether an unsubmitted but decodable preview can be Valid, since delivery requires an accepted finish.

9. **Stage 1 removal does not test Finding 3.** §6.3, “We also remove Stage 1.” This removes extra teacher answers, practice writing code and screening together. Compare technical-only selection against technical plus frame review, matching brief mix, answer type and training budget, with the same plan-link rule. Measure first-draft flags as well as preview pass rate. Finding 3 concerns drafts that already passed.

10. **The reward is described as a priority ordering it does not implement.** Introduction, “followed by checklist coverage and a pairwise preference”, and §5.5, “delivery dominates the reward”. Coverage and preference trade equally. Every delivered sample outranks a failure, but expected reward can favor a policy that delivers less often. Write “Undelivered rollouts score zero. Among deliveries, checklist coverage and pairwise win rate have equal weight.” Specify what the pairwise judge sees and chooses between. Match RL variants by rollout budget and updates, replacing the ablation caption's supervised-token criterion for this block.

11. **Trajectory selection does not specify token supervision.** §2, “Video-Coder, for instance, discards trajectories that never render successfully.” That fact alone cannot establish how retained turns are weighted. Define success filtering plus all-reply loss as the paper's operational baseline. Compare Video-Coder on the role of the rendered artifact, AgentRefine on where error labels come from, and LEAP on the correction protocol. Avoid implying that all cited systems implement the baseline.

## 3. Abstract and Introduction rewrite

### Abstract

Code-based video agents write, inspect and revise programs before submitting a rendered video. A failed write can leave code that a later edit must correct. In \mval{wide.train} delivered short-video teacher trajectories, \pc{wide.explicitRate} of replies fail a check, receive a rejected preview or encounter a tool error. Discarding every trajectory with a failure removes \pc{wide.lostRepairRate} of eligible edit replies. We present MotionTaste, a four-stage method for post-training a 9B multimodal agent. Single-turn supervised fine-tuning (SFT) uses screened scene and direct writes and the plans paired with retained scenes. Agentic SFT uses feedback on each revision to select replies for supervision while retaining failed replies in context. Correction SFT adds teacher repairs replayed on the student's own failing states. Reinforcement learning rewards delivery, checklist coverage and pairwise preference among delivered videos. We evaluate the stages on text-to-video briefs for motion graphics. \pending{headline change in Checks against the matched baseline and the effect of masking failed replies}

### Introduction

Replace the opening through the contribution list with the following paragraphs. Keep the overview after the opening and retain the release sentence.

A code-based video agent turns a brief into a program that specifies text, layout and timing \citep{code2video,compass}. In our setting, the agent writes a plan and React scenes, inspects diagnostics and rendered frames, and edits the project before submitting it. A write can change the source even when the resulting program fails to compile. The next edit must match that source exactly. How should a small agent learn from a trajectory in which a failed write makes the subsequent repair understandable?

We study this question in trajectory distillation \citep{fireact,agenttuning,swegym,videocoder}. We call a trajectory delivered when its submitted video passes the delivery check. In \mval{wide.train} delivered short-video teacher trajectories, \pc{wide.affectedRate} contain a failed reply. Training on every reply includes these failures as targets. Discarding every affected trajectory removes \mval{wide.lostRepairs} of \mval{wide.repairs} eligible edit replies. Figure~\ref{fig:repair} illustrates a recovery from an earlier collection.

A separate question arises when we extract a standalone answer. The delivered video may reflect later edits. Even among \mval{wide.draft.total} technically accepted first drafts reviewed from their own code, a multimodal model flags \mval{wide.draft.flawed} when comparing sampled frames with the brief. We therefore screen scene and direct writes using their own renderings and retain plans paired with accepted scenes.

MotionTaste combines this single-turn training with agentic supervised fine-tuning (SFT). Following prior work on masking erroneous turns \citep{agentrefine}, we separate the replies the student reads from those it learns to produce. We reconstruct the workspace after each teacher reply and use the corresponding execution feedback to select targets. In retained trajectories, failed replies and their diagnostics remain visible when the student learns a later edit.

We then test whether the student benefits from corrections in states it reaches itself \citep{ross2011}. At the student's first explicit failure, we ask the teacher for a repair and replay it on a copy of the workspace before admitting it to correction SFT. Finally, we use group-relative policy optimization \citep{shao2024} to train on complete rollouts. Undelivered attempts score zero. Delivered videos receive a base reward and equally weighted terms for coverage of a task-defined checklist and pairwise preference within the group.

We study one teacher and one 9B multimodal student generating motion graphics with Remotion. The benchmark includes \mval{bench.t2v} text-to-video briefs, of which \mval{bench.long} request videos longer than 30 seconds. We compare training recipes under a common interaction budget and examine how target selection affects delivery and checklist coverage. \pending{primary benchmark comparison and matched ablations}

## 4. Experiments the story needs

- Keep the audit figure. Add a compact before/after count of edits and immediate recoveries under the actual Stage 2 filters.
- Keep the main table with the base model, both distillation recipes, cumulative checkpoints and teacher reference. Show paired task-bootstrap intervals for changes in Checks, duration splits and the validity decomposition.
- Make the failure-only loss toggle the primary Stage 2 contrast. Keep whole-trajectory rejection and report resampling. Add a flagged-draft-only mask if defending whole-trajectory visual exclusion.
- Prioritize matched Stage 1 screening over removing Stage 1. Report first-draft technical acceptance and visual flags separately.
- Keep the Stage 3 source swap and common-state recovery test. Add both distillation baselines to the process table. Report repair acceptance by failure class.
- Keep delivery-only, delivery plus coverage and full RL. Report delivery and the fraction of groups with nonzero reward variance. A claim that correction enables RL also needs RL from Stage 2 under equal compute.
- Keep blinded full-video validation of draft flags, item decisions and paired quality. Include temporal items on long videos.
- Drop the gallery, repeated stage screenshots and separate endings and fault plots if space is tight. Fold useful failure counts into the process table. Training reward curves are optional.

## 5. Things that are good and should not be changed

- Keep the distinction between a committed write that fails a check and an edit batch that never applies.
- Keep the causal history and the worked mask example. Together they explain why the exact earlier source matters.
- Keep the checklist fixed before rollout and hidden from the agent, with separate reward and evaluation judges.
- Keep invalid outputs in the primary denominator and the teacher as a reference under the shared harness.
- Keep the explicit limits on generalization from delivered short-video trajectories and the disclosure that the earlier collection overlaps.
