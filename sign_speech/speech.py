"""Asynchronous text-to-speech helper."""

from __future__ import annotations

import queue
import threading
from typing import Optional

import pyttsx3


class SpeechSynth:
    def __init__(self, rate: int = 165, enabled: bool = True) -> None:
        self._enabled = enabled
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._engine: Optional[pyttsx3.Engine] = pyttsx3.init() if enabled else None
        if self._engine is not None:
            self._engine.setProperty("rate", rate)

        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while self._running:
            try:
                phrase = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if self._enabled and self._engine is not None:
                try:
                    self._engine.say(phrase)
                    self._engine.runAndWait()
                except Exception:
                    pass

            self._queue.task_done()

    def enqueue(self, text: str) -> None:
        if not text:
            return
        self._queue.put(text)

    def shutdown(self) -> None:
        self._running = False
        self._thread.join(timeout=1)
        if self._enabled and self._engine is not None:
            try:
                self._engine.stop()
            except Exception:
                pass

