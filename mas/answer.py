"""Pull the final numeric answer out of a model's text and compare it with gold."""
import re

_NUM = r"-?\$?\s*\d[\d,]*(?:\.\d+)?"


def _clean(s: str):
    s = s.replace("$", "").replace(",", "").strip().rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return None
    return x


def extract_answer(text: str):
    """Prefer the '#### <number>' line we ask every agent to end with; otherwise
    fall back to the last number in the text. Returns a float or None."""
    if not text:
        return None
    m = re.findall(r"####\s*(" + _NUM + ")", text)
    if m:
        return _clean(m[-1])
    m = re.findall(r"(?:final answer|answer is)[^\d\-$]*(" + _NUM + ")", text, flags=re.I)
    if m:
        return _clean(m[-1])
    m = re.findall(_NUM, text)
    return _clean(m[-1]) if m else None


def same(a, b, tol=1e-4) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


def fmt(x) -> str:
    if x is None:
        return "None"
    return str(int(x)) if float(x).is_integer() else f"{x:g}"
