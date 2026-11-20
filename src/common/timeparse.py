"""One place for timestamp parsing. Every module that reads or writes timestamps uses this."""
from __future__ import annotations

from datetime import datetime

# Formats tried, in order, when the source does not state one.
KNOWN_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%SZ",
    "%m/%d/%Y",
    "%m/%d/%Y %H:%M:%S",
)

_EPOCH = datetime(1970, 1, 1)


def parse_known(text: str) -> datetime | None:
    """Parse text with KNOWN_FORMATS, then ISO-8601 (a trailing Z means UTC). None if nothing fits."""
    text = text.strip()
    if not text:
        return None
    for date_format in KNOWN_FORMATS:
        try:
            return datetime.strptime(text, date_format)
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def is_timestamp(text: str) -> bool:
    return parse_known(text) is not None


def standardize(text: str) -> str:
    """ISO-8601 text for a known format, or the text unchanged when it cannot be parsed."""
    parsed = parse_known(text)
    return text if parsed is None else parsed.isoformat()


def parse_naive(text: str) -> datetime:
    """Like parse_known but raises ValueError, and drops any timezone (the value is read as UTC)."""
    parsed = parse_known(text)
    if parsed is None:
        raise ValueError(f"unrecognised timestamp: {text!r}")
    return parsed.replace(tzinfo=None) if parsed.tzinfo is not None else parsed


def parse_with_format(text: str, time_format: str) -> datetime:
    """Parse with a source-specific strptime format, such as '%Y-%jT%H:%M:%S.%f'."""
    return datetime.strptime(text.strip(), time_format)


def to_iso(parsed: datetime) -> str:
    """The text stored in samples.ts: ISO-8601 with microseconds."""
    return parsed.isoformat(timespec="microseconds")


def normalize_iso(text: str) -> str:
    """Re-write ISO-8601 text in the samples.ts form."""
    return to_iso(datetime.fromisoformat(text))


def iso_to_seconds(ts: str) -> float:
    """Seconds since 1970-01-01 for ISO-8601 text read as UTC."""
    return (datetime.fromisoformat(ts) - _EPOCH).total_seconds()
