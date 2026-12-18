from datetime import date, datetime


def format_rupees(paise):
    """1299900 -> 'Rs 12,999' (Indian digit grouping, paise shown only if non-zero)."""
    rupees, rem = divmod(int(paise), 100)
    digits = str(rupees)
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups + [tail])
    text = f"Rs {digits}"
    if rem:
        text += f".{rem:02d}"
    return text


def format_date(iso):
    """'2027-01-12' -> '12 January 2027'."""
    d = datetime.strptime(iso, "%Y-%m-%d").date()
    return f"{d.day} {d.strftime('%B %Y')}"


def parse_date(iso):
    return datetime.strptime(iso, "%Y-%m-%d").date()


def days_between(later, earlier):
    if isinstance(later, str):
        later = parse_date(later)
    if isinstance(earlier, str):
        earlier = parse_date(earlier)
    return (later - earlier).days


def today_from_config(cfg):
    return date.fromisoformat(cfg["fixture_today"])
