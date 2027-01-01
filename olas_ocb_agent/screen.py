"""What a session prints beside its approval questions, from any thread."""

from __future__ import annotations

import contextlib
import sys
import threading
from collections.abc import Iterator


class Screen:
    """Prints at once, or, while a question is open, when it closes: nothing comes after what the question shows."""

    def __init__(self):
        self._lock = threading.Lock()
        self._held: list | None = None  # (stream, text) in order while a question is open

    def write(self, text: str, stream=None) -> None:
        stream = stream or sys.stdout
        with self._lock:
            if self._held is not None:
                self._held.append((stream, text))
            else:
                _put(stream, text)

    def warn(self, text: str) -> None:
        """A warning on stderr. It never raises, so what it is about goes on (a full disk may hold stderr too)."""
        with contextlib.suppress(OSError, ValueError):
            self.write(f"ocb-agent: warning: {text}\n", sys.stderr)

    @contextlib.contextmanager
    def question(self) -> Iterator[None]:
        with self._lock:
            self._held = []
        try:
            yield
        finally:
            with self._lock:
                held, self._held = self._held, None
                for stream, text in held:
                    with contextlib.suppress(OSError, ValueError):  # the answer counts all the same
                        _put(stream, text)


def _put(stream, text: str) -> None:
    stream.write(text)
    stream.flush()


SCREEN = Screen()
