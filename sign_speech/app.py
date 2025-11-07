"""Application orchestration for the sign-to-speech demo."""

from __future__ import annotations

import contextlib

from .config import AppSettings
from .speech import SpeechSynth
from .video import HandSignStream


def main(settings: AppSettings | None = None) -> None:
    settings = settings or AppSettings()

    with HandSignStream(settings) as stream:
        speaker = SpeechSynth(settings.tts_rate, enabled=settings.enable_audio)
        with contextlib.ExitStack() as stack:
            stack.callback(speaker.shutdown)

            for frame, label, confidence in stream.frames():
                stream.render_overlay(frame, label, confidence)
                if stream.should_announce(label, confidence):
                    stream.last_spoken = label
                    speaker.enqueue(label)
                stream.show(frame)
                if stream.should_quit():
                    break

