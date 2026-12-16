"""Multi-architecture Detector Zoo for TRACE-Spoof (Pipeline P4).

Implements 4 orthogonal anti-spoofing detector families under the SpoofDetector protocol:
1. `aasist`         - Raw-waveform Spectro-Temporal Graph Attention (clovaai/aasist, fp32)
2. `rawnet2`        - Raw-waveform SincConv + ResBlocks + GRU (ASVspoof 2019 LA, fp32)
3. `ssl_aasist_xlsr`- Multilingual XLS-R 300M SSL Audio Classifier (fp16)
4. `wavlm_forensic` - Denoising-pretrained WavLM-Base+ SSL Audio Classifier (fp16)
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch

from tracespoof.config import DetectorEntryConfig
from tracespoof.detectors.aasist_arch import Model as AASISTModel
from tracespoof.detectors.rawnet2_arch import RawNet2Model

AASIST_WEIGHTS_URL = "https://github.com/clovaai/aasist/raw/main/models/weights/AASIST.pth"
RAWNET2_WEIGHTS_URL = (
    "https://huggingface.co/caa-speech-detection-asvspoof2019/rawnet2-plateau/resolve/main/best.pt"
)

AASIST_DEFAULT_DARGS: dict[str, Any] = {
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}


def _download_if_missing(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with part.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1 << 20):
                fh.write(chunk)
    part.replace(dest)
    return dest


class BaseTorchDetector:
    """Shared base for PyTorch anti-spoofing detectors with LLR polarity & GPU cleanup."""

    def __init__(self, detector_id: str, entry: DetectorEntryConfig, root: Path) -> None:
        self.detector_id = detector_id
        self.entry = entry
        self.root = root
        self.device: str = "cpu"
        self.model: torch.nn.Module | None = None
        self.polarity_sign: float = 1.0  # multiplied onto raw LLR so bonafide > spoof

    def load(self, device: str) -> None:
        raise NotImplementedError

    def _forward_raw(self, waveforms_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(raw_llr [B], embeddings [B, D])` as float32 numpy arrays."""
        raise NotImplementedError

    def score_and_embed_batch(self, waveforms_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        llr, emb = self._forward_raw(waveforms_16k)
        return (llr * self.polarity_sign).astype(np.float32, copy=False), emb.astype(
            np.float32, copy=False
        )

    def score_batch(self, waveforms_16k: np.ndarray) -> np.ndarray:
        llr, _ = self.score_and_embed_batch(waveforms_16k)
        return llr

    def calibrate_polarity(
        self,
        bonafide_batch: np.ndarray,
        spoof_batch: np.ndarray,
    ) -> dict[str, float]:
        """Verify positive_bonafide LLR polarity on a calibration mini-set."""
        bon_raw, _ = self._forward_raw(bonafide_batch)
        spf_raw, _ = self._forward_raw(spoof_batch)
        bon_mean = float(np.mean(bon_raw))
        spf_mean = float(np.mean(spf_raw))
        if bon_mean < spf_mean:
            self.polarity_sign = -1.0
        else:
            self.polarity_sign = 1.0
        return {
            "polarity_sign": self.polarity_sign,
            "bonafide_mean_llr": round(bon_mean * self.polarity_sign, 4),
            "spoof_mean_llr": round(spf_mean * self.polarity_sign, 4),
        }

    def unload(self) -> None:
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class AASISTDetector(BaseTorchDetector):
    """Official clovaai/aasist detector (fp32, 297K params, 160-dim embeddings)."""

    def load(self, device: str) -> None:
        self.device = device
        ckpt = _download_if_missing(AASIST_WEIGHTS_URL, self.root / self.entry.weights_file)
        model = AASISTModel(AASIST_DEFAULT_DARGS)
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        model.eval().to(device)
        self.model = model

    @torch.inference_mode()
    def _forward_raw(self, waveforms_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.model is not None
        x = torch.from_numpy(np.ascontiguousarray(waveforms_16k, dtype=np.float32)).to(self.device)
        emb, logits = self.model(x)
        # clovaai/aasist: index 1 = bonafide, index 0 = spoof
        llr = logits[:, 1] - logits[:, 0]
        return llr.detach().cpu().numpy().astype(np.float32), emb.detach().cpu().numpy().astype(
            np.float32
        )


class RawNet2Detector(BaseTorchDetector):
    """RawNet2 SincConv+GRU detector trained on ASVspoof 2019 LA (fp32, 1024-dim embeddings)."""

    def load(self, device: str) -> None:
        self.device = device
        ckpt = _download_if_missing(RAWNET2_WEIGHTS_URL, self.root / self.entry.weights_file)
        model = RawNet2Model()
        obj = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
        model.load_state_dict(sd, strict=True)
        model.eval().to(device)
        self.model = model

    @torch.inference_mode()
    def _forward_raw(self, waveforms_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.model is not None
        x = torch.from_numpy(np.ascontiguousarray(waveforms_16k, dtype=np.float32)).to(self.device)
        emb, logits = self.model(x)
        llr = logits[:, 1] - logits[:, 0]
        return llr.detach().cpu().numpy().astype(np.float32), emb.detach().cpu().numpy().astype(
            np.float32
        )


class HFSequenceDetector(BaseTorchDetector):
    """HuggingFace Transformers Audio Sequence Classifier (XLS-R 300M / WavLM-Base+, fp16)."""

    def __init__(self, detector_id: str, entry: DetectorEntryConfig, root: Path) -> None:
        super().__init__(detector_id, entry, root)
        self.feature_extractor: Any = None
        self.bonafide_idx: int = 0
        self.spoof_idx: int = 1

    def load(self, device: str) -> None:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.device = device
        repo_id = self.entry.backbone_hf
        if not repo_id:
            raise ValueError(f"Detector '{self.detector_id}' missing backbone_hf in detectors.yaml")

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(repo_id)
        model = AutoModelForAudioClassification.from_pretrained(repo_id)

        # Infer bonafide vs spoof index from id2label if available
        id2label = getattr(model.config, "id2label", None) or {}
        for idx_raw, lbl in id2label.items():
            low = str(lbl).lower()
            idx = int(idx_raw)
            if any(tok in low for tok in ("real", "bonafide", "bona", "human", "genuine")):
                self.bonafide_idx = idx
                self.spoof_idx = 1 - idx
                break
            if any(tok in low for tok in ("fake", "spoof", "deepfake", "synth")):
                self.spoof_idx = idx
                self.bonafide_idx = 1 - idx
                break

        model.eval()
        if device.startswith("cuda") and self.entry.precision == "fp16":
            model = model.half()
        model = model.to(device)
        self.model = model

    @torch.inference_mode()
    def _forward_raw(self, waveforms_16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.model is not None and self.feature_extractor is not None
        wav_list = [np.asarray(w, dtype=np.float32) for w in waveforms_16k]
        inputs = self.feature_extractor(
            wav_list,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        use_fp16 = self.device.startswith("cuda") and self.entry.precision == "fp16"
        inputs = {
            k: (
                v.to(self.device, dtype=torch.float16)
                if (use_fp16 and v.is_floating_point())
                else v.to(self.device)
            )
            for k, v in inputs.items()
        }

        captured: list[torch.Tensor] = []
        hook = self.model.base_model.register_forward_hook(
            lambda _m, _inp, out: captured.append(
                (out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]).detach()
            )
        )
        try:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                outputs = self.model(**inputs, output_hidden_states=False)
                logits = outputs.logits.float()
                last_h = captured[0].float()  # (B, T', D)
                emb = last_h.mean(dim=1)  # mean-pooled penultimate representation
        finally:
            hook.remove()
            captured.clear()

        llr = logits[:, self.bonafide_idx] - logits[:, self.spoof_idx]
        return llr.detach().cpu().numpy().astype(np.float32), emb.detach().cpu().numpy().astype(
            np.float32
        )


def build_detector(detector_id: str, entry: DetectorEntryConfig, root: Path) -> BaseTorchDetector:
    """Instantiate the concrete detector implementation for a detectors.yaml entry."""
    if detector_id == "aasist":
        return AASISTDetector(detector_id, entry, root)
    if detector_id == "rawnet2":
        return RawNet2Detector(detector_id, entry, root)
    if entry.backbone_hf:
        return HFSequenceDetector(detector_id, entry, root)
    raise ValueError(f"Unsupported detector_id '{detector_id}'")
