# MotionTaste manuscript sources

This package reproduces the English and Chinese review drafts from one aggregate snapshot. It includes three original preview frames, two scripted renderer frames and the final frame of a student submission from a separate pilot. It contains neither individual reasoning records nor model weights.

Use Python 3.11 or newer, Bash, BibTeX and TeX Live with pdfLaTeX, XeLaTeX, ctex, Fandol, TeX Gyre and Inconsolata. The included ACL review style and bibliography style are used unchanged.

1. After extraction, verify the files with `shasum -a 256 -c MANIFEST.sha256` (or `sha256sum -c MANIFEST.sha256`).
2. Run `bash build.sh --snapshot`. This mode needs no network, external project paths or inference service.
3. Read `out/MotionTaste_en.pdf` and `out/MotionTaste_zh.pdf`. Compile logs are under `.build/`.

The snapshot records input report digests, original panel digests and aggregate measurements. The script regenerates metric macros, checks the historical images and the pilot frame and resolves references through BibTeX. It can reproduce the reported tables and prose. Independent data auditing or retraining requires the underlying project records. The English text is the primary draft. The Chinese text is a reading copy. No submission or redistribution permission is implied.
