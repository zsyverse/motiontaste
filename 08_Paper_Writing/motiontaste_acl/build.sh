#!/usr/bin/env bash
# Build both anonymous manuscripts. The default also refreshes the local audit.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1

if [[ "$#" == 0 ]]; then
  python3 ../video_pipeline verify
  python3 gen/collect.py
elif [[ "$#" != 1 || "$1" != "--snapshot" ]]; then
  echo 'Usage: ./build.sh [--snapshot]' >&2
  exit 2
fi

mkdir -p .build out
python3 gen/typeset.py

build_manuscript() {
  local lang="$1" engine="$2" job="MotionTaste_$1" pass
  for pass in 1 2 3 4; do
    if ! "$engine" -no-shell-escape -interaction=nonstopmode -halt-on-error \
        -jobname="$job" -output-directory=.build "main_$lang.tex" >".build/$job.stdout"; then
      tail -30 ".build/$job.stdout" >&2
      exit 1
    fi
    if [[ "$pass" == 1 ]]; then
      (cd .build && BIBINPUTS=.. BSTINPUTS=.. bibtex "$job" >"$job.bibout") || {
        cat ".build/$job.bibout" >&2
        exit 1
      }
    fi
  done
  if grep -Ein 'overfull|undefined|Missing character|LaTeX Error|Rerun to|re-run to|multiply defined|Warning--' \
      ".build/$job.log" ".build/$job.bibout"; then
    echo "Unresolved typesetting issue in $job" >&2
    exit 1
  fi
  grep -F 'Output written' ".build/$job.log"
}

build_manuscript en pdflatex
build_manuscript zh xelatex
for lang in en zh; do
  cp ".build/MotionTaste_$lang.pdf" out/
done
echo 'Both manuscripts are in out/.'
