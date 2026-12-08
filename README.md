# Flattening the Folk

**Do AI music generators keep Indian folk traditions apart, or flatten them into one generic "Indian" sound?**

We ask MusicGen and Stable Audio Open for named folk forms (Pandavani, Dadaria, Baul, Bihu, …) and measure
three kinds of loss against real recordings of each form. These combine into one **flattening index (FI)**
per tradition, from 0 (tradition kept) to 1 (fully flattened).

| | Question | Measure | Script |
|---|---|---|---|
| **D** | Can a classifier trained on real recordings recognise the generated forms? | 1 − recall(generated) ÷ recall(real) | `05_classify.py` |
| **S** | Do generated melodies snap to piano notes while real singing drifts? | 1 − pitch deviation(generated) ÷ deviation(real) | `06_pitch.py` |
| **E** | Do expert listeners recognise the generated forms? | 1 − naming rate(generated) ÷ naming rate(real) | `07`, `08` |

FI = the mean of D, S and E, with 95% bootstrap intervals (`09_index.py`). Figures and a results summary
come from `10_report.py`.

## Status: proof of concept (December 2026)

The full pipeline runs end to end. A first run used recordings fetched automatically from Internet Archive
and Wikimedia Commons (58 recordings, 5 traditions; Pandavani returned none), not yet verified by ear.

- **Pitch (S) shows the predicted effect.** Real Baul, Lavani and Bihu singers sit about 12–13 cents from the
  nearest piano note; MusicGen sits at about 2–4, so it snaps melodies onto Western notes.
  Stable Audio Open lands in between.
- **The classifier test (D) can't judge yet.** On real recordings it scored 0.22 against a chance level of 0.20,
  so the fetched data is too noisy to measure lost distinctness.
- **Next:** verified field recordings (at least 3 singers per tradition), expert review, and the blind listening test (E).

---

## What's in the folder

```
config.yaml            the 10 traditions, prompts, every setting (full study)
config.poc.yaml        smaller proof-of-concept run on automatically fetched audio
config.dummy.yaml      settings for the synthetic smoke test
ftf/                   shared code (audio, pitch, embeddings, statistics)
scripts/00..10_*.py    one script per stage, run in order
scripts/01a_fetch_public_recordings.py   fetches openly available recordings (proof of concept)
run_poc.py             runs the whole proof of concept as one queue (Colab / Kaggle / laptop)
run_poc_analysis.ps1   analysis-only part of the proof of concept (Windows)
run_dummy.ps1 / .sh    runs the whole pipeline on synthetic audio
docs/consent_form.md   consent form for singers you record
```

Every script takes `--config` (default `config.yaml`) and is safe to rerun.

## 0. Setup (your laptop)

Python 3.10 or newer.

```powershell
python -m venv music_project
music_project\Scripts\Activate.ps1        # Mac/Linux: source music_project/bin/activate
# install PyTorch for your machine first: https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

If PowerShell refuses to run scripts: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then
`Get-ChildItem -Recurse -Include *.ps1 | Unblock-File`.

You also need **ffmpeg** if any recordings are MP3/M4A (Windows: `winget install ffmpeg`; Mac: `brew install ffmpeg`).

## 1. Smoke test first (about 15 minutes, no GPU)

```powershell
.\run_dummy.ps1          # Mac/Linux: bash run_dummy.sh
```

This makes synthetic "singing" and runs every stage, downloading CLAP (about 750 MB) once.
**Its numbers mean nothing** because the synthetic "generated" audio is built to look flattened.
It only proves the code runs on your machine.

## 2. Collect real recordings (the hard, important part)

**Target per tradition: at least 10 recordings (20 is better) from at least 3 different singers, each 30 s or longer, with singing in it.**
The classifier test keeps every singer entirely in training or entirely in testing, so the number of *singers*
matters more than the number of recordings.

Put files in `data/real_raw/<form_id>/` (folders are created by step 01), then:

```bash
python scripts/01_prepare_real.py
```

This creates `data/real_metadata.csv`. **Fill in `singer_id` for every row** (the same id for the same person
across files), plus `source` and `consent`. Run it again to see the counts per tradition.

**Where to get recordings**
- **Your own field recordings**: Pandavani and Dadaria are in Chhattisgarh, around you. Use the consent form in
  `docs/`. Record in WAV on a phone, close to the singer, with as little crowd noise as you can manage.
- **Archives**: the Archives and Research Centre for Ethnomusicology (ARCE, New Delhi), Sangeet Natak Akademi,
  and public collections on archive.org. Ask your music teacher which ones she trusts.
- **Online videos**: if you analyse audio from YouTube or similar, use it only for analysis, never redistribute
  it, and check with your faculty what your institute allows.
- The NIT Silchar "Indian Folk Music Dataset" on Zenodo contains spectrogram *features* only, not audio. It
  can't be used for the pitch test or with our embeddings, but its paper is good to cite.

If a tradition can't reach 3 singers, remove it from `config.yaml`. Eight well-covered traditions beat twelve thin ones.

## 3. Generate the AI clips (Google Colab, free T4 GPU)

Upload the project folder to Google Drive, open a Colab notebook with a GPU (Runtime → Change runtime type → T4),
and run:

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/flattening-the-folk
!pip -q install -r requirements-gen.txt
from huggingface_hub import login; login()   # needed for Stable Audio Open
```

For Stable Audio Open, first accept its licence on its Hugging Face page (stabilityai/stable-audio-open-1.0),
then create a read token on Hugging Face and paste it when asked.

```python
!python scripts/02_generate.py --model musicgen --limit 4            # quick check: listen to these 4
!python scripts/02_generate.py --model musicgen
!python scripts/02_generate.py --model stable_audio_open
```

Each model makes 220 clips by default: 10 forms × (10 detailed + 10 name-only prompts), plus 20 "generic Indian
folk" control clips. Because it works inside Drive, everything is saved as it goes, so **after a disconnect,
just run the same line again** and it continues. Expect a few hours per model on a T4. If MusicGen runs out of
memory, switch to `facebook/musicgen-small` in `config.yaml`. Download `data/generated/` to your laptop afterwards
(or keep working in Colab for the remaining steps).

**Why the two prompt types and the control?** Detailed prompts give the model every hint (region, instruments).
Name-only prompts test whether the *name alone* means anything to it. The generic prompt is the baseline:
if "Baul" clips are no closer to real Baul than "Indian folk song" clips are, the name added nothing.

## 4. Process and embed

```bash
python scripts/03_preprocess.py   # 10-second segments, all passed through the same filter
python scripts/04_embed.py        # CLAP + MERT embeddings (a GPU helps; CPU works)
```

**The "common channel":** field recordings are noisy and band-limited, and AI output is clean. If we didn't treat
them the same way, a classifier could separate "real" from "AI" by audio quality alone. So every clip, real
or generated, is low-passed at 7 kHz and normalised to the same loudness.

## 5. Classifier test (D)

```bash
python scripts/05_classify.py
```

This prints balanced accuracy on held-out real singers (the ceiling), on generated clips (the transfer), and
on each generator's clips among themselves, plus a real-vs-generated "domain probe" and the name-gain control.
If real-recording accuracy is low for some tradition, the classifier can't see that tradition even in real audio. Then
D isn't reported for it (`min_real_recall` in the config), and you need more or better recordings.

## 6. Pitch test (S)

```bash
pip install demucs                 # optional but recommended: separates the voice from instruments
python scripts/06_pitch.py         # add --no-separate to skip Demucs
```

Demucs is slow on a CPU. Run this step on Colab if you can. For every clip, the script finds the singer's
own tuning (folk singers don't tune to A = 440) and measures how far each moment of the melody sits from the
nearest note of that tuning, in cents (100 cents = one semitone). 0 means perfectly on the notes and 25 means random.

## 7–8. Listening test (E)

```bash
python scripts/07_build_listening.py     # picks 2 real + 2 generated clips per tradition, hides the answers
python scripts/08_listening_app.py       # open http://127.0.0.1:5050
```

- Run it with your music teacher and 3–5 folk musicians, **one at a time, with headphones**. With `--lan`,
  people on the same Wi-Fi can use their phones (the app prints the address).
- 40 clips take about 15–20 minutes. Nobody sees which clips are AI. `listening_test/key.csv` holds the
  answers: don't open it in front of a listener.
- Answers are appended to `listening_test/responses.csv`. Names go only into `listeners.csv`, so keep that
  file private.

## 9–10. Index and report

```bash
python scripts/09_index.py
python scripts/10_report.py
```

The results are in `outputs/results/results.md` (all tables) and `outputs/figures/`:
- `fi_ranked.png`: FI per tradition with 95% intervals, both models marked
- `fi_components.png`: which of D, S and E drives each tradition's score
- `confusion_clap.png`: what the classifier calls each tradition, real vs generated
- `intonation.png`: pitch deviation per clip, real vs each model

Open every figure and check that no labels overlap before putting it in slides.

---

## Reading the results honestly

- **FI is a relative measure.** It compares generated audio with *our* real recordings of each tradition. A
  tradition with few, similar recordings is an easier target. Report the number of singers per tradition next to FI.
- **D depends on the embedding.** We use CLAP for the index and MERT as a check (both in `results/`). If they
  disagree for a tradition, say so.
- **Domain probe near 1.0** means real and generated clips are still separable by recording character after the
  common channel. That doesn't break D (the classifier is trained only on real clips), but mention it.
- **Small expert panel.** 4–6 listeners gives a signal, not proof. Report it as such.
- **Generic Indian music is a valid output.** A model that makes a pleasant generic song isn't "wrong". The
  finding is about whether a *named* tradition survives, which is what matters to the people who sing it.

## Before you start

1. Check ISMIR 2024–2026 and arXiv for "Indian folk" + "music generation" to confirm nobody has published this measurement.
   Cite Mehta et al. (2025), *Music for All* (arXiv:2502.07328), as the closest prior work.
2. Get consent before recording anyone.
3. Run the smoke test.

## Troubleshooting

| Problem | Fix |
|---|---|
| `NoBackendError` / can't read MP3 | install ffmpeg, or convert files to WAV |
| MERT fails to load | set `mert: enabled: false` in `config.yaml`; CLAP alone is enough |
| `some class has only 1 group(s)` | a tradition has one singer; add singers or remove that tradition |
| Colab out of memory | `facebook/musicgen-small`, or `batch_size: 1` |
| Stable Audio Open `401` / gated | accept the licence on Hugging Face and run `login()` again |
| Pitch test: most clips NaN | the clips have little singing; check `n_voiced` in `pitch_clips.csv` |
