"""filenestd stdout: plain status lines and log/slog TextHandler records.

A peer's log holds every incarnation of the process, appended. Lines are
either plain (``p2p address: /ip4/...``, ``api address: 127.0.0.1:7201``)
or slog text records::

    time=2026-10-05T10:01:02.345+05:30 level=WARN msg="overlay: forward index" cid=bafy... err="..."

Values containing spaces, ``=`` or quotes are Go-quoted (``strconv.Quote``).
A process killed mid-write can leave a truncated line; it parses as far as
it is well formed and never raises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

_PAIR = re.compile(r'([^\s=]+)=("(?:[^"\\]|\\.)*"|\S*)')
_ESCAPES = {
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "v": "\v",
    "\\": "\\",
    '"': '"',
    "'": "'",
}
_HEX_DIGITS = {"x": 2, "u": 4, "U": 8}
P2P_PREFIX = "p2p address: "
API_PREFIX = "api address: "


@dataclass(frozen=True, slots=True)
class LogLine:
    """One parsed line. Plain lines have no time and an empty level; their
    ``msg`` is the whole line."""

    t: float | None
    """Unix seconds on the orchestrator's clock (machine clock + offset)."""
    level: str
    """``DEBUG``, ``INFO``, ``WARN``, ``ERROR``; empty for a plain line."""
    msg: str
    attrs: dict[str, str] = field(default_factory=dict)
    incarnation: int = 0
    """0 for the first start of the process, 1 after the first restart, ..."""


@dataclass(frozen=True, slots=True)
class PeerLog:
    """All lines of one peer's log."""

    lines: list[LogLine]
    starts: int
    """Number of times the process came up (``api address:`` lines)."""


def unquote(value: str) -> str:
    """Decode a Go ``strconv.Quote`` string (with its quotes). A value
    without surrounding quotes, or with a malformed escape, is returned
    as it is."""
    if len(value) < 2 or value[0] != '"' or value[-1] != '"':
        return value
    body, out, i = value[1:-1], [], 0
    while i < len(body):
        c = body[i]
        if c != "\\" or i + 1 == len(body):
            out.append(c)
            i += 1
            continue
        e = body[i + 1]
        if e in _ESCAPES:
            out.append(_ESCAPES[e])
            i += 2
        elif e in _HEX_DIGITS:
            n = _HEX_DIGITS[e]
            try:
                out.append(chr(int(body[i + 2 : i + 2 + n], 16)))
            except ValueError:
                return value
            i += 2 + n
        else:
            out.append(c)
            i += 1
    return "".join(out)


def parse_time(text: str) -> float:
    """RFC 3339 (any fractional precision, ``Z`` or numeric offset) to Unix
    seconds; raises ValueError if it is not one."""
    return datetime.fromisoformat(text).timestamp()


def parse_line(line: str, offset: float = 0.0) -> LogLine:
    """Parse one stdout line. ``offset`` is added to slog timestamps to put
    them on the orchestrator's clock. A line that is not a slog record,
    whose time does not parse or that was cut off inside a quoted value is
    returned as a plain line."""
    line = line.rstrip("\r\n")
    if not line.startswith("time="):
        return LogLine(t=None, level="", msg=line)
    attrs: dict[str, str] = {}
    pos = 0
    while pos < len(line):
        m = _PAIR.match(line, pos)
        if m is None:
            break
        if m.group(2).startswith('"') and (len(m.group(2)) < 2 or not m.group(2).endswith('"')):
            # An unterminated quote: the line was cut off (the process died
            # mid-write); it is not a record.
            return LogLine(t=None, level="", msg=line)
        attrs[m.group(1)] = unquote(m.group(2))
        pos = m.end()
        while pos < len(line) and line[pos] == " ":
            pos += 1
    try:
        t = parse_time(attrs.pop("time")) + offset
    except ValueError:
        return LogLine(t=None, level="", msg=line)
    level = attrs.pop("level", "")
    msg = attrs.pop("msg", "")
    return LogLine(t=t, level=level, msg=msg, attrs=attrs)


def read_log(path: Path, offset: float = 0.0) -> PeerLog:
    """Read a peer's log, numbering incarnations.

    A new incarnation begins at a ``p2p address:`` line once the current one
    has printed its ``api address:`` line (each start prints its p2p
    addresses and then its API address). Records a restarted process logs
    before its first address line are counted with the previous
    incarnation. A missing file is an empty log.
    """
    if not path.exists():
        return PeerLog(lines=[], starts=0)
    lines: list[LogLine] = []
    starts, incarnation, served = 0, 0, False
    with path.open(encoding="utf-8", errors="replace") as f:
        for raw in f:
            if not raw.strip():
                continue
            parsed = parse_line(raw, offset)
            if parsed.level == "" and parsed.msg.startswith(P2P_PREFIX) and served:
                incarnation, served = incarnation + 1, False
            if parsed.level == "" and parsed.msg.startswith(API_PREFIX):
                served, starts = True, starts + 1
            lines.append(LogLine(parsed.t, parsed.level, parsed.msg, parsed.attrs, incarnation))
    return PeerLog(lines=lines, starts=starts)
