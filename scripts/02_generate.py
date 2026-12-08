"""Generate clips with MusicGen and/or Stable Audio Open. Run on a GPU (e.g. Google Colab).

Resumable: clips already listed in prompts.csv are skipped, so just rerun after a disconnect.

Usage:
  python scripts/02_generate.py --model musicgen
  python scripts/02_generate.py --model stable_audio_open     # needs `huggingface-cli login` + licence accepted
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

from ftf.config import GENERIC_FORM, cli, ensure, load_config, stable_seed


def build_jobs(cfg, model):
    g = cfg["generation"]
    voices = g["voices"]
    jobs = []
    for form in cfg["forms"]:
        for k in range(g["n_full_per_form"]):
            template = g["full_templates"][k % len(g["full_templates"])]
            prompt = template.format(name=form["name"], region=form["region"],
                                     instruments=form["instruments"], voice=voices[k % len(voices)])
            jobs.append((form["id"], "full", k, prompt))
        for k in range(g["n_name_only_per_form"]):
            jobs.append((form["id"], "name_only", k, g["name_only_template"].format(name=form["name"])))
    for k in range(g["n_generic_control"]):
        jobs.append((GENERIC_FORM, "generic", k, g["generic_prompt"].format(voice=voices[k % len(voices)])))
    out = []
    for form_id, cond, k, prompt in jobs:
        rel = f"{model}/{form_id}/{model}_{form_id}_{cond}_{k:03d}.wav"
        out.append({"file": rel, "model": model, "form_id": form_id, "condition": cond, "prompt": prompt,
                    "seed": stable_seed(cfg["seed"], model, form_id, cond, k)})
    return out


def vram_gb():
    return torch.cuda.get_device_properties(0).total_memory / 1024 ** 3


class MusicGen:
    def __init__(self, mcfg, duration):
        from transformers import AutoProcessor, MusicgenForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(mcfg["checkpoint"])
        self.model = MusicgenForConditionalGeneration.from_pretrained(mcfg["checkpoint"]).to("cuda")
        self.sr = self.model.config.audio_encoder.sampling_rate
        self.tokens = int(duration * self.model.config.audio_encoder.frame_rate)
        self.guidance = mcfg["guidance_scale"]
        self.batch_size = mcfg.get("batch_size", 4)
        if vram_gb() < 6:                         # e.g. a 4 GB laptop GPU
            self.batch_size = min(self.batch_size, 2)
            print(f"Small GPU ({vram_gb():.1f} GB): batch size {self.batch_size}")

    @torch.no_grad()
    def __call__(self, prompts, seed):
        torch.manual_seed(seed)
        inputs = self.processor(text=prompts, padding=True, return_tensors="pt").to("cuda")
        audio = self.model.generate(**inputs, do_sample=True, guidance_scale=self.guidance,
                                    max_new_tokens=self.tokens)
        return [a[0].float().cpu().numpy() for a in audio]


class StableAudioOpen:
    batch_size = 1

    def __init__(self, mcfg, duration):
        from diffusers import StableAudioPipeline
        self.pipe = StableAudioPipeline.from_pretrained(mcfg["checkpoint"], torch_dtype=torch.float16)
        if vram_gb() < 10:
            # Keep only the part currently working on the GPU; the rest waits in system RAM.
            # Slower, but lets a 4-8 GB laptop GPU run a model that needs more than that.
            self.pipe.enable_model_cpu_offload()
            print(f"Small GPU ({vram_gb():.1f} GB): CPU offload on (slower but fits)")
        else:
            self.pipe = self.pipe.to("cuda")
        self.sr = self.pipe.vae.sampling_rate
        self.duration = float(duration)
        self.cfg = mcfg

    @torch.no_grad()
    def __call__(self, prompts, seed):
        generator = torch.Generator("cuda").manual_seed(seed)
        audios = self.pipe(prompts[0], negative_prompt=self.cfg.get("negative_prompt"),
                           num_inference_steps=self.cfg["steps"], guidance_scale=self.cfg["guidance_scale"],
                           audio_end_in_s=self.duration, num_waveforms_per_prompt=1,
                           generator=generator).audios
        stereo = audios[0].float().cpu().numpy()      # channels x samples
        return [stereo.mean(axis=0)]


MODELS = {"musicgen": MusicGen, "stable_audio_open": StableAudioOpen}


def main():
    parser = cli(__doc__)
    parser.add_argument("--model", required=True, choices=list(MODELS))
    parser.add_argument("--limit", type=int, default=None, help="only generate this many (for a quick test)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if not torch.cuda.is_available():
        sys.exit("No GPU found. Run this on Colab (Runtime > Change runtime type > T4 GPU).")

    root = ensure(cfg["paths"]["generated"])
    log_path = root / "prompts.csv"
    done = set(pd.read_csv(log_path)["file"]) if log_path.exists() else set()
    jobs = [j for j in build_jobs(cfg, args.model) if j["file"] not in done]
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(done)} clips already logged; generating {len(jobs)} with {args.model}.")
    if not jobs:
        return

    mcfg = cfg["generation"]["models"][args.model]
    gen = MODELS[args.model](mcfg, cfg["generation"]["duration_seconds"])
    bs = gen.batch_size
    for start in tqdm(range(0, len(jobs), bs)):
        batch = jobs[start:start + bs]
        waves = gen([j["prompt"] for j in batch], batch[0]["seed"])
        for job, wav in zip(batch, waves):
            path = root / job["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            wav = wav / (np.max(np.abs(wav)) + 1e-9) * 0.9
            sf.write(path, wav, gen.sr)
            row = pd.DataFrame([{**job, "seed": batch[0]["seed"]}])  # seed actually used for this batch
            row.to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
    print("Done.")


if __name__ == "__main__":
    main()
