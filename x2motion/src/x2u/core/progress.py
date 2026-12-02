"""Terminal progress bars (tqdm on stderr; a silent stand-in when tqdm is missing or disabled)."""

from __future__ import annotations

import sys


class _NullBar:
    n = 0

    def update(self, n=1):
        self.n += n

    def set_postfix_str(self, *a, **kw):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def bar(total: int | None = None, desc: str | None = None, unit: str = "it",
        enabled: bool = True):
    """A progress bar; ``total=None`` shows a counter with a rate instead of a percentage."""
    if not enabled:
        return _NullBar()
    try:
        from tqdm import tqdm
    except ImportError:
        return _NullBar()
    return tqdm(total=total or None, desc=desc, unit=unit, dynamic_ncols=True, file=sys.stderr,
                smoothing=0.1)


def advance_to(b, position: int):
    """Move a bar to ``position`` (video sources can skip frames, so count by frame index)."""
    if position > b.n:
        b.update(position - b.n)
