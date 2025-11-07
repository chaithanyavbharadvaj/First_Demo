from dataclasses import dataclass


@dataclass
class AppSettings:
    """Runtime configuration for the sign to speech pipeline."""

    camera_index: int = 0
    history_len: int = 5
    min_detection_conf: float = 0.6
    min_tracking_conf: float = 0.6
    min_confidence: float = 0.6
    cooldown_seconds: float = 1.5
    window_name: str = "Sign to Speech"
    tts_rate: int = 165
    enable_audio: bool = True

