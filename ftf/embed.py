"""Pretrained audio embedders. Each exposes .name, .sr and .embed(mono_float_array) -> 1-D vector."""
import numpy as np
import torch


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class ClapEmbedder:
    """LAION CLAP trained on music. 512-d audio embedding."""
    name = "clap"

    def __init__(self, checkpoint="laion/larger_clap_music"):
        from transformers import ClapModel, ClapProcessor
        self.device = _device()
        self.model = ClapModel.from_pretrained(checkpoint).to(self.device).eval()
        self.feature_extractor = ClapProcessor.from_pretrained(checkpoint).feature_extractor
        self.sr = self.feature_extractor.sampling_rate  # 48 kHz

    @torch.no_grad()
    def embed(self, y):
        feats = self.feature_extractor(y, sampling_rate=self.sr, return_tensors="pt")
        feats = {k: v.to(self.device) for k, v in feats.items()}
        out = self.model.get_audio_features(**feats)
        if not torch.is_tensor(out):  # some transformers versions return an output object
            out = out.pooler_output if getattr(out, "pooler_output", None) is not None else out[0]
        v = out[0].float().cpu().numpy()
        return v / (np.linalg.norm(v) + 1e-12)


class MertEmbedder:
    """MERT-v1-95M, a self-supervised music model. Mean over time, then over all 13 layers."""
    name = "mert"

    def __init__(self, checkpoint="m-a-p/MERT-v1-95M"):
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        self.device = _device()
        self.model = AutoModel.from_pretrained(checkpoint, trust_remote_code=True).to(self.device).eval()
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(checkpoint, trust_remote_code=True)
        self.sr = self.processor.sampling_rate  # 24 kHz

    @torch.no_grad()
    def embed(self, y):
        inputs = self.processor(y, sampling_rate=self.sr, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs, output_hidden_states=True)
        hidden = torch.stack(out.hidden_states)           # layers x 1 x time x dim
        v = hidden.mean(dim=2).mean(dim=0)[0].float().cpu().numpy()
        return v / (np.linalg.norm(v) + 1e-12)


EMBEDDERS = {"clap": ClapEmbedder, "mert": MertEmbedder}
