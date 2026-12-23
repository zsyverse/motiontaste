# Final figure review

## Figure 1 — Method overview

**Ten-second read.** The agent revises a video. Training progresses from imitation to student repairs and rollout rewards. The repeated “write” makes the first draft look like the failed write in Stage 2.

1. **Stage 1 input.** “Brief q alone” and “仅需求 q” contradict the adjacent q + plan → scene example. Use “No tool feedback” and “无工具反馈”. Describe the starting point in both captions as single-turn inputs.
2. **Stage 3 states.** “Student’s own states” repeats Stage 4 verbatim, suggesting exclusively student histories. Use “Student + teacher states” and “学生与教师状态”. The method retains teacher repairs and mixes in Stage 2 replies and timely finishes.
3. **Stage 2 mask.** The only zero sits under a failure. Readers could infer that every nonfailed reply receives loss. Replace the right-hand note with “Only eligible replies receive loss” and “仅可监督回复计入损失”. Keep the failed write visible as context.
4. **Panel (a) thumbnails.** Both read 100%, yet the first bar appears empty. Label the specific visible discrepancy under the first frame and clarify in the caption whether (b) illustrates separate trajectories. An apparent visual defect alone does not establish a failed check.
5. **Chinese brief.** “血条耗尽后回满” drops “heroic surge”. Restore the cue with “血条耗尽，英雄爆发后回满，剩三颗心”.

**Verdict — Not ready.** The stage labels misstate the conditioning input and the correction data mix.

## Figure 3 — Step-level analysis

**Ten-second read.** Replies fail even in delivered trajectories. Filtering removes disproportionately many edits. Later-edited drafts attract more flags. The two equal-width bars in (b) can look like separate populations.

1. **Panel (b) denominator.** “Edit replies” could include failed edits. Label the rows “All eligible” and “Eligible edits” (“全部可监督回复” and “可监督编辑回复”). State in the caption that the 2,467 edits are a subset of the 8,576 eligible replies.
2. **Panel (c) caption.** “Passed … and are flagged” suggests a joint rate across all drafts. Use “Among 1,124 reviewed first drafts, all of which passed the technical gate, the bars show the percentage flagged within each row.” Make the same conditioning explicit in Chinese.
3. **Panel (a) grayscale.** The pale tool-error and reasoning swatches become nearly identical, as do rejected preview and review requested. Hatch the two gray categories in both stack and key.
4. **Caption number.** Both proofs say Figure 1. Verify that the integrated manuscript numbers the audit Figure 3 in both languages.

**Verdict — Not ready.** The edit subset and the population behind the flag rates need explicit labels.
