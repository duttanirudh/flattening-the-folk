# Proof of concept, analysis half. Run AFTER:
#   1. python scripts/01a_fetch_public_recordings.py --config config.poc.yaml   (then listen + delete wrong files)
#   2. Colab: python scripts/02_generate.py --model musicgen --config config.poc.yaml   (and stable_audio_open)
#      and copy data_poc\generated\ back here
# Then:  .\run_poc_analysis.ps1
$ErrorActionPreference = "Continue"
$C = "config.poc.yaml"
python scripts/01_prepare_real.py    --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/03_preprocess.py      --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/04_embed.py           --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/05_classify.py        --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/06_pitch.py           --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/07_build_listening.py --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/09_index.py           --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/10_report.py          --config $C; if ($LASTEXITCODE) { exit 1 }
Write-Host "`nDone. See outputs_poc\results\results.md and outputs_poc\figures\"
Write-Host "Optional listening test: python scripts/08_listening_app.py --config $C, then rerun 09 and 10."
