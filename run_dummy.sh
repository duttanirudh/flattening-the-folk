#!/usr/bin/env bash
# Smoke test on synthetic audio: proves every stage runs on your machine before real data exists.
# The results are meaningless as music research; the synthetic "generated" clips are built to look flattened.
set -euo pipefail
C=config.dummy.yaml
python scripts/00_make_dummy_data.py --config $C
python scripts/01_prepare_real.py   --config $C
python scripts/03_preprocess.py     --config $C
python scripts/04_embed.py          --config $C
python scripts/05_classify.py       --config $C
python scripts/06_pitch.py          --config $C --no-separate
python scripts/07_build_listening.py --config $C
python scripts/09_index.py          --config $C
python scripts/10_report.py         --config $C
echo
echo "Smoke test finished. Look at outputs_dummy/results/results.md and outputs_dummy/figures/."
echo "Try the listening app: python scripts/08_listening_app.py --config $C"
