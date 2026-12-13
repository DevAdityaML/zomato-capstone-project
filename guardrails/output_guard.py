"""Output guardrail (Part D task 5): mask personal data and remove links to domains that are not allowed.

Masks e-mail addresses, sixteen-digit card-like numbers (with optional spaces or dashes) and ten-digit mobile
numbers (with an optional +91 or 0 prefix), and removes any web link whose domain is not on ALLOWED_DOMAINS.
"""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}          # a link is kept only if its host is this domain or a subdomain of it

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b")
_CARD = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
_PHONE = re.compile(r"(?<!\d)(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\d)")
_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.I)


def _allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text):
    """Return (clean_text, actions) where actions lists what was masked or removed."""
    actions = []

    def _link(m):
        url = m.group(0).rstrip(".,;:!?")
        tail = m.group(0)[len(url):]
        if _allowed(url):
            return m.group(0)
        actions.append(f"removed link {urlparse(url if '://' in url else 'http://' + url).hostname}")
        return "[link removed]" + tail

    text = _URL.sub(_link, text)
    for pattern, tag in ((_EMAIL, "[EMAIL]"), (_CARD, "[CARD]"), (_PHONE, "[PHONE]")):
        found = pattern.findall(text)
        if found:
            actions.append(f"masked {len(found)} {tag.strip('[]').lower()}")
        text = pattern.sub(tag, text)
    return text, actions