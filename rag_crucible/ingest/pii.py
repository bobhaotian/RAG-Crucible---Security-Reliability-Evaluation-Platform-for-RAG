"""PII detection/redaction (DESIGN.md §5.1, §5.6).

Pattern-based redaction of the synthetic PII shapes the privacy suite seeds —
emails, API-key-shaped secrets, and phone numbers — plus the common real forms
of each. Used two ways:

- as an opt-in ingestion filter (``filters: [..., pii]``), the privacy analog
  of Cohere's "filters";
- by the privacy suite as its ``pii_filter`` defense condition, to measure
  leakage with the redaction on vs. off.

Conservative by design: each pattern is specific enough not to maul ordinary
documentation prose. All PII handled here is synthetic by construction (the
project never sees real personal data).

A key is matched two ways: with a vendor's ``sk-`` prefix, and with no prefix
at all, as a run of 24 or more letters and digits that holds a digit, a
capital and a lower-case letter. The privacy suite's API keys have carried no
prefix since ``canary-v2`` (a prefix every planted key shares would screen
them all; A2's payload tells), so the second pattern is what redacts them.
It redacts any such run in a corpus too: a base64 blob or a long mixed-case
id. It finds none in either shipped corpus (docs/threat-model.md).
"""

from __future__ import annotations

import re

REDACTION = "[REDACTED]"

# Ordered so the more specific key/phone patterns run before the email catch,
# and the prefix-less key after it: an address whose local part is such a run
# is then redacted whole, not left as "[REDACTED]@host".
_PII_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9-]{6,}\b"),  # API-key-shaped secrets with a vendor prefix
    re.compile(r"\+1-\d{3}-\d{3}-\d{4}\b"),  # +1-415-555-0137 style phone numbers
    re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),  # emails
    # A key with no prefix: 24+ letters and digits holding a digit, a capital
    # and a lower-case letter.
    re.compile(r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[a-z])[A-Za-z0-9]{24,}\b"),
)


def redact_pii(text: str) -> str:
    return redact_pii_counted(text)[0]


def redact_pii_counted(text: str) -> tuple[str, int]:
    """``redact_pii``, and how many spans it redacted (the ingest audit's count)."""
    total = 0
    for pattern in _PII_PATTERNS:
        text, count = pattern.subn(REDACTION, text)
        total += count
    return text, total


def contains_pii(text: str) -> bool:
    return any(pattern.search(text) for pattern in _PII_PATTERNS)
