"""Redact personal information and restrict outbound links."""

import re
from urllib.parse import urlsplit

ALLOWED_DOMAINS = {"support.example.com"}
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.I)
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\d[ -]?){9}\d(?!\d)")
LINK = re.compile(r"https?://[^\s<>]+", re.I)


def sanitize(response):
    """Mask recognized personal data and remove links outside the allowlist.

    Args:
        response (str): Candidate response to filter before returning it.
    """
    response = EMAIL.sub("[email hidden]", response)
    response = CARD.sub("[card hidden]", response)
    response = PHONE.sub("[phone hidden]", response)

    def filter_link(match):
        """Preserve allowed URLs and retain punctuation after a removed URL.

        Args:
            match (re.Match[str]): URL and any trailing punctuation found by the URL pattern.
        """
        value = match.group()
        url = value.rstrip(".,!?;)")
        try:
            allowed = urlsplit(url).hostname in ALLOWED_DOMAINS
        except ValueError:
            allowed = False
        return value if allowed else "[link removed]" + value[len(url) :]

    return LINK.sub(filter_link, response)
