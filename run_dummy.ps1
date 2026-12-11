# Windows PowerShell version of run_dummy.sh. Run with:  .\run_dummy.ps1
# (If PowerShell blocks scripts: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)
$ErrorActionPreference = "Continue"
$C = "config.dummy.yaml"
python scripts/00_make_dummy_data.py --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/01_prepare_real.py    --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/03_preprocess.py      --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/04_embed.py           --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/05_classify.py        --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/06_pitch.py           --config $C --no-separate; if ($LASTEXITCODE) { exit 1 }
python scripts/07_build_listening.py --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/09_index.py           --config $C; if ($LASTEXITCODE) { exit 1 }
python scripts/10_report.py          --config $C; if ($LASTEXITCODE) { exit 1 }
Write-Host "`nSmoke test finished. See outputs_dummy\results\results.md and outputs_dummy\figures\"
Write-Host "Try the listening app: python scripts/08_listening_app.py --config $C"
