"""
Configuration classes for Voice AI Framework.
Defines parameters for audio streaming, model setup, VAD, edge devices, notifications, and RAG.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any
from edgevoiceai.notifications.whatsapp import WhatsAppConfig


@dataclass
class AudioConfig:
    """
    Central configuration object for a VoiceAgent instance.
    Compatible with Raspberry Pi, Linux, macOS, and Windows.
    If `api_key` is omitted, falls back to the `GEMINI_API_KEY` environment variable.
    """
    # Audio Hardware Device Routing (independent input/output)
    input_device: int | str | None = None
    output_device: int | str | None = None

    # Sample Rates
    mic_capture_rate: int = 16000
    gemini_input_rate: int = 16000
    speaker_sample_rate: int = 24000

    # VAD & Barge-in Interruption Thresholds (RMS)
    interrupt_rms_threshold: int = 2500
    ai_interrupt_threshold: int = 2800
    noise_gate_threshold: int = 250
    hang_frames: int = 15
    vad_streak_trigger: int = 4
    pre_buffer_max_frames: int = 8

    # Storage & Local Audio Media
    media_directory: str = "audio_experiences"


@dataclass
class RAGConfig:
    """
    Configuration for the RAG (Retrieval-Augmented Generation) subsystem and vector stores.
    """
    backend: str = "memory"  # "memory", "qdrant", "pinecone"
    embedding_model: str = "gemini-embedding-001"
    dimension: int = 768
    collection_name: str = "knowledge_base"
    default_limit: int = 3
    default_score_threshold: float = 0.45
    qdrant_url: str | None = None
    pinecone_index: str | None = None
    pinecone_namespace: str = ""


@dataclass
class VoiceConfig:
    """
    Central configuration object for a VoiceAgent instance.
    Compatible with Raspberry Pi, Linux, macOS, and Windows.
    """
    api_key: str = ""
    model: str = "gemini-3.1-flash-live-preview"
    voice: str = "Puck"
    system_instruction: str = (
        "You are a real-time conversational Voice AI assistant. "
        "Speak naturally, warmly, and concisely (1 to 2 spoken sentences per turn). "
        "Respond directly like in a real-time phone call, avoiding bullet points or long monologues."
    )
    greeting_message: str | None = "Hello! I am ready to assist you."

    # Modular sub-configurations
    audio: AudioConfig = field(default_factory=AudioConfig)
    rag: RAGConfig | None = None
    whatsapp: WhatsAppConfig | None = None

    # Network & Resilience
    reconnect_delay_seconds: float = 3.0
    ws_base_url: str | None = None
    open_timeout: float = 30.0
    close_timeout: float = 5.0
    ping_interval: float | None = None

    # Flat Audio Hardware Device Routing (for backwards compatibility)
    input_device: int | str | None = None
    output_device: int | str | None = None

    # Flat Sample Rates (for backwards compatibility)
    mic_capture_rate: int = 16000
    gemini_input_rate: int = 16000
    speaker_sample_rate: int = 24000

    # Flat VAD & Barge-in Interruption Thresholds (for backwards compatibility)
    interrupt_rms_threshold: int = 2500
    ai_interrupt_threshold: int = 2800
    noise_gate_threshold: int = 250
    hang_frames: int = 15
    vad_streak_trigger: int = 4
    pre_buffer_max_frames: int = 8

    # Flat Storage & Media
    media_directory: str = "audio_experiences"

    # Logging (opt-in rotating file & structured console tracing)
    log_file: str | None = None
    log_level: str | None = None

    # Optional metadata or custom user parameters
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.api_key:
            if not os.environ.get("GEMINI_API_KEY"):
                _load_dotenv_if_present()
            self.api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if self.log_file is None:
            self.log_file = os.environ.get("EDGEVOICEAI_LOG_FILE", "").strip() or None
        if self.log_level is None:
            self.log_level = os.environ.get("EDGEVOICEAI_LOG_LEVEL", "").strip() or None

        # Sync flat properties with modular AudioConfig
        if self.input_device is not None:
            self.audio.input_device = self.input_device
        else:
            self.input_device = self.audio.input_device

        if self.output_device is not None:
            self.audio.output_device = self.output_device
        else:
            self.output_device = self.audio.output_device

        if self.interrupt_rms_threshold != 2500:
            self.audio.interrupt_rms_threshold = self.interrupt_rms_threshold
        else:
            self.interrupt_rms_threshold = self.audio.interrupt_rms_threshold

        if self.noise_gate_threshold != 250:
            self.audio.noise_gate_threshold = self.noise_gate_threshold
        else:
            self.noise_gate_threshold = self.audio.noise_gate_threshold

        if self.media_directory != "audio_experiences":
            self.audio.media_directory = self.media_directory
        else:
            self.media_directory = self.audio.media_directory


def _load_dotenv_if_present() -> None:
    """Loads key=value pairs from a local .env file without overriding existing env vars."""
    env_path = os.path.join(os.getcwd(), ".env")
    try:
        from dotenv import find_dotenv, load_dotenv  # type: ignore[import-not-found]
        found = find_dotenv(usecwd=True)
        if found:
            load_dotenv(found, override=False)
        elif os.path.isfile(env_path):
            load_dotenv(env_path, override=False)
        return
    except ImportError:
        pass

    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except OSError:
        pass

