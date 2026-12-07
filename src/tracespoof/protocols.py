"""Extensible plugin protocols for synthesis backends and spoof detectors."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SynthesisBackend(Protocol):
    """Protocol for TTS/voice synthesis backends (e.g., VoiceStudio MCP)."""

    def health_check(self) -> dict[str, Any]:
        """Return backend health metadata (must include status and engine)."""
        ...

    def clone_voice(
        self,
        name: str,
        ref_wav: str,
        ref_text: str,
        lang: str,
        consent_basis: str = "speaker_permission",
    ) -> dict[str, Any]:
        """Register a zero-shot cloned voice profile and return metadata/profile_id."""
        ...

    def describe_voice(self, description: str) -> dict[str, Any]:
        """Parse and validate a voice design description grammar."""
        ...

    def design_voice(self, name: str, description: str, lang: str) -> dict[str, Any]:
        """Register a parametric designed (phantom) voice profile."""
        ...

    def synthesize(
        self,
        text: str,
        profile_id: str,
        lang: str,
        steps: int,
        out_wav: str,
        *,
        speed: float = 1.0,
        trim_engine_silence: bool = True,
    ) -> dict[str, Any]:
        """Synthesize text to a WAV file and return generation telemetry."""
        ...


@runtime_checkable
class SpoofDetector(Protocol):
    """Protocol for PyTorch or ONNX speech anti-spoofing detectors."""

    detector_id: str

    def load(self, device: str) -> None:
        """Load model weights onto the specified device ('cuda' or 'cpu')."""
        ...

    def score_batch(self, waveforms_16k: np.ndarray) -> np.ndarray:
        """Return float32 LLR scores: higher values indicate more likely bonafide."""
        ...
