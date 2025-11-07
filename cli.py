"""Command line interface for sign to speech demo."""

from __future__ import annotations

import argparse

from sign_speech import AppSettings, main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time sign to speech demo")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--history-len", type=int, default=5, help="Number of frames used for label smoothing")
    parser.add_argument("--min-confidence", type=float, default=0.6, help="Confidence threshold for announcements")
    parser.add_argument("--cooldown", type=float, default=1.5, help="Cooldown in seconds between repeated announcements")
    parser.add_argument("--tts-rate", type=int, default=165, help="Speech rate for TTS engine")
    parser.add_argument("--no-audio", action="store_true", help="Disable text-to-speech output")
    parser.add_argument("--window-name", type=str, default="Sign to Speech", help="Display window title")
    return parser.parse_args()


def run() -> None:
    args = parse_args()
    settings = AppSettings(
        camera_index=args.camera_index,
        history_len=args.history_len,
        min_confidence=args.min_confidence,
        cooldown_seconds=args.cooldown,
        window_name=args.window_name,
        tts_rate=args.tts_rate,
        enable_audio=not args.no_audio,
    )
    main(settings)


if __name__ == "__main__":
    run()

