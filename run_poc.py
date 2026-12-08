"""Run the whole proof of concept in one go, stage by stage.

  fetch -> review (pauses for you) -> generate MusicGen -> generate Stable Audio Open ->
  prepare -> preprocess -> embed -> classify -> pitch -> listening set -> index -> report

Best on Google Colab with a GPU (generation needs one). In a Colab cell:
    %run run_poc.py
On a laptop it runs everything except generation (skipped, with a message), so copy
data_poc/generated/ from Colab first if you want the full analysis.

Options:
  --config config.poc.yaml   (default)
  --from STAGE               restart from a stage, e.g. --from embed after fixing an error
  --skip-review              don't pause to listen (NOT recommended: wrong files skew results)
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = ROOT / "scripts"

STAGES = [
    ("fetch",      [S / "01a_fetch_public_recordings.py"], True),
    ("review",     None, True),
    ("gen_musicgen", [S / "02_generate.py", "--model", "musicgen"], False),
    ("gen_sao",    [S / "02_generate.py", "--model", "stable_audio_open"], False),
    ("prepare",    [S / "01_prepare_real.py"], True),
    ("preprocess", [S / "03_preprocess.py"], True),
    ("embed",      [S / "04_embed.py"], True),
    ("classify",   [S / "05_classify.py"], True),
    ("pitch",      [S / "06_pitch.py"], True),
    ("listening",  [S / "07_build_listening.py"], False),
    ("index",      [S / "09_index.py"], True),
    ("report",     [S / "10_report.py"], True),
]   # (name, command, required: stop the queue if it fails)


def in_notebook():
    """True inside Jupyter, Colab or Kaggle (when started with %run), so audio players can be shown."""
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and "IPKernelApp" in shell.config
    except Exception:
        return False


def has_gpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def run_streamed(cmd):
    """Run a stage and echo its output line by line (so it also shows inside a Colab cell)."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    return proc.wait()


def review(config):
    sys.path.insert(0, str(ROOT))
    from ftf.audio import AUDIO_EXT
    from ftf.config import load_config
    raw = Path(load_config(config)["paths"]["real_raw"])
    files = sorted(p for p in raw.rglob("*") if p.suffix.lower() in AUDIO_EXT)
    print(f"\n{len(files)} fetched files in {raw}")
    print("Listen to them and DELETE any that are not the tradition of their folder")
    print("(lectures, film songs, a different tradition, instrumental-only, very poor audio).")
    show = in_notebook()
    if show:
        from IPython.display import Audio, display
    else:
        print(f"Play them from File Explorer: {raw}")
    for i, p in enumerate(files, start=1):
        print(f"\n[{i}] {p.relative_to(raw)}")
        if show:
            display(Audio(str(p)))
    # The notebook is busy while this waits, so deleting happens here, by number.
    answer = input("\nNumbers of the files to DELETE, separated by spaces (just Enter to keep all): ")
    picked = {int(t) for t in answer.replace(",", " ").split() if t.isdigit()}
    for i in sorted(picked):
        if 1 <= i <= len(files):
            files[i - 1].unlink(missing_ok=True)
            print(f"  deleted [{i}] {files[i - 1].relative_to(raw)}")
    print(f"{len(files) - len(picked)} files kept.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.poc.yaml")
    ap.add_argument("--from", dest="start", choices=[s[0] for s in STAGES])
    ap.add_argument("--skip-review", action="store_true")
    args = ap.parse_args()
    config = str((ROOT / args.config) if not Path(args.config).is_absolute() else args.config)
    gpu = has_gpu()
    names = [s[0] for s in STAGES]
    todo = STAGES[names.index(args.start):] if args.start else STAGES

    print(f"Queue: {' -> '.join(s[0] for s in todo)}")
    print(f"GPU: {'yes' if gpu else 'no (generation will be skipped)'}\n")
    t_all, results = time.time(), []
    for name, cmd, required in todo:
        print(f"\n{'=' * 70}\n>>> {name}\n{'=' * 70}")
        t0 = time.time()
        if name == "review":
            if args.skip_review:
                print("skipped (--skip-review)")
                results.append((name, "skipped"))
                continue
            review(config)
            results.append((name, "done"))
            continue
        if name.startswith("gen_") and not gpu:
            print("No GPU here: skipped. Run this queue on Colab, or copy data_poc/generated/ from Colab.")
            results.append((name, "skipped (no GPU)"))
            continue
        code = run_streamed([sys.executable, *map(str, cmd), "--config", config])
        status = "done" if code == 0 else f"FAILED (exit {code})"
        results.append((name, f"{status}, {time.time() - t0:.0f}s"))
        if code != 0:
            if required:
                print(f"\nStopped at '{name}'. Fix the error, then rerun with:  --from {name}")
                break
            print(f"'{name}' failed but isn't essential; continuing.")

    print(f"\n{'=' * 70}\nSummary ({(time.time() - t_all) / 60:.0f} min)")
    for name, status in results:
        print(f"  {name:<13} {status}")


if __name__ == "__main__":
    main()
