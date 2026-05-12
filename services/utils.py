"""
Shared utility functions for the Sensorium backend.
"""

import re

# ── Emoji removal ──────────────────────────────────────────────────────────
# Comprehensive pattern covering all major Unicode emoji ranges.
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map symbols
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"  # dingbats
    "\U000024C2-\U0001F251"  # enclosed characters
    "\U0001F900-\U0001F9FF"  # supplemental symbols
    "\U0001FA00-\U0001FA6F"  # chess symbols & extended-A
    "\U0001FA70-\U0001FAFF"  # symbols & pictographs extended-A
    "\U00002600-\U000026FF"  # misc symbols
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"             # zero width joiner
    "\U00002B50"             # star
    "\U000023F0-\U000023FA"  # misc technical
    "\U0000203C-\U00003299"  # misc symbols
    "]+",
    flags=re.UNICODE,
)

# ── Tag markup pattern ─────────────────────────────────────────────────────
TAG_PATTERN = re.compile(r"<tag>.*?</tag>", re.DOTALL)


def strip_emojis(text: str) -> str:
    """Remove all emoji characters from text."""
    return EMOJI_PATTERN.sub("", text)


def strip_tags(text: str) -> str:
    """Remove <tag>…</tag> markup from text (used before TTS)."""
    return TAG_PATTERN.sub("", text)


def clean_for_tts(text: str) -> str:
    """
    Prepare text for TTS synthesis by removing tags, emojis,
    and collapsing extra whitespace.
    """
    text = strip_tags(text)
    text = strip_emojis(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
