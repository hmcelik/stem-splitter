"""How long a split will still take, worked out from its progress so far."""
from __future__ import annotations

import math

from .i18n import tr


class TimeLeft:
    """Estimate for one song. A split consists of passes, each with a model that is loaded first.
    Passes differ in speed, so the current one is measured, and the ones after it are expected to
    take as long as it does."""

    MIN_DONE = 0.05         # this much of a pass and this many seconds before the first estimate
    MIN_SECONDS = 3.0

    def __init__(self):
        self._pass = 0
        self._waiting_since = 0.0           # loading the model since then
        self._load = 0.0                    # seconds it took to load the last model
        self._start: tuple[float, float] | None = None      # (time, done) at the first chunk
        self._done = 0.0
        self._finish: float | None = None
        self._shown: int | None = None      # minutes

    def update(self, now: float, number: int, count: int, done: float | None) -> None:
        """Pass `number` of `count` is at `done` (0 to 1), or None while its model downloads or loads."""
        if number != self._pass:
            self._pass, self._start, self._done = number, None, 0.0
            self._waiting_since = now
        if done is None:
            # Reported again and again only during a download. That can't be foreseen, so it moves
            # the finish, and it doesn't count as loading: the next model may be there already.
            if self._finish is not None:
                self._finish += now - self._waiting_since
            self._waiting_since = now
            return
        if self._start is None:
            self._load = now - self._waiting_since
            self._start, self._done = (now, done), done
            return
        if done <= self._done:
            return
        self._done = done
        spent, part = now - self._start[0], done - self._start[1]
        if part < self.MIN_DONE or spent < self.MIN_SECONDS:
            return
        whole = spent / part
        finish = now + whole * (1 - done) + (count - number) * (self._load + whole)
        # Follow changes slowly, so that one slow chunk doesn't make the number jump.
        self._finish = finish if self._finish is None else self._finish + 0.2 * (finish - self._finish)

    def text(self, now: float) -> str:
        """Such as "about 6 min left", or nothing as long as there isn't enough to go on."""
        if self._finish is None:
            return ""
        minutes = max(math.ceil((self._finish - now) / 60), 1)
        if self._shown is not None and minutes == self._shown + 1:
            minutes = self._shown           # no flicker between two numbers
        self._shown = minutes
        if minutes == 1:
            return tr("less than a minute left")
        if minutes < 60:
            return tr("about {minutes} min left", minutes=minutes)
        hours, rest = divmod(5 * round(minutes / 5), 60)
        return (tr("about {hours} h {minutes} min left", hours=hours, minutes=rest) if rest
                else tr("about {hours} h left", hours=hours))
