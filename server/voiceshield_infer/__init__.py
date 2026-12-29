"""VoiceShield neural anti-spoofing inference."""

from .pipeline import MODEL_ID, analyze_pcm, gate_for_probability

__all__ = ["MODEL_ID", "analyze_pcm", "gate_for_probability"]
