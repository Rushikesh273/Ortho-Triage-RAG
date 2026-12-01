from datetime import datetime


def _parse(value):
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def fmt_time(value) -> str:
    """Turn a stored ISO timestamp into a readable date and time, e.g. '28 Nov 2026, 16:43'."""
    if not value:
        return "not recorded"
    dt = _parse(value)
    return dt.strftime("%d %b %Y, %H:%M") if dt else str(value)


def fmt_clock(value) -> str:
    """'16:43' for today, otherwise '28 Nov, 16:43'."""
    dt = _parse(value)
    if not dt:
        return "not recorded"
    if dt.date() == datetime.now().date():
        return dt.strftime("%H:%M")
    return dt.strftime("%d %b, %H:%M")


def ago(value, now: datetime | None = None) -> str:
    """'just now', '12 min ago', '3 h 5 min ago', '2 days ago'."""
    dt = _parse(value)
    if not dt:
        return ""
    minutes = int(((now or datetime.now()) - dt).total_seconds() // 60)
    if minutes < 1:
        return "just now"
    if minutes < 60:
        return f"{minutes} min ago"
    hours, mins = divmod(minutes, 60)
    if hours < 24:
        return f"{hours} h {mins} min ago" if mins else f"{hours} h ago"
    days = hours // 24
    return f"{days} day{'s' if days != 1 else ''} ago"


def duration_between(start, end) -> str:
    a, b = _parse(start), _parse(end)
    if not a or not b:
        return ""
    minutes = max(0, int((b - a).total_seconds() // 60))
    if minutes < 60:
        return f"{minutes} min"
    hours, mins = divmod(minutes, 60)
    return f"{hours} h {mins} min"
