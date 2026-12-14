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

# ── Tag & exhibit-JSON markup patterns ─────────────────────────────────────
TAG_PATTERN = re.compile(
    r"<(tag|think)(?:\s[^>]*)?>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
UNCLOSED_TAG_PATTERN = re.compile(
    r"<(?:tag|think)(?:\s[^>]*)?>.*$",
    re.IGNORECASE | re.DOTALL,
)
JSON_TAG_PATTERN = re.compile(
    r'\{\s*(?:"category"\s*:\s*"[^"]*"\s*,\s*"tag"\s*:\s*"[^"]*"'
    r'|"tag"\s*:\s*"[^"]*"\s*,\s*"category"\s*:\s*"[^"]*")\s*\}',
    re.IGNORECASE | re.DOTALL,
)

_OPEN_TAG_RE = re.compile(r"^<(tag|think)(?:\s[^>]*)?>", re.IGNORECASE)
_OPEN_TAG_PARTIAL_RE = re.compile(
    r"^<(?:t(?:a(?:g(?:\s[^>]*)?)?|h(?:i(?:n(?:k(?:\s[^>]*)?)?)?)?)?)?$",
    re.IGNORECASE,
)
_CLOSE_TAG_RES = {
    "tag": re.compile(r"</tag\s*>", re.IGNORECASE),
    "think": re.compile(r"</think\s*>", re.IGNORECASE),
}

# ── Markdown patterns (streaming + full-text) ──────────────────────────────
_LINE_HR_RE = re.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}(?:\r?\n)")
_LINE_HR_EOF_RE = re.compile(r"^[ \t]*(?:[-*_][ \t]*){3,}$")
_LINE_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+")
_LINE_QUOTE_RE = re.compile(r"^[ \t]*>[ \t]?")
_LINE_BULLET_RE = re.compile(r"^[ \t]*[-*+•][ \t]+")
_LINE_PREFIX_PARTIAL_RE = re.compile(
    r"^[ \t]*(?:#{1,6}|[-*_](?:[ \t]*[-*_])*|[+•]|>)?$"
)

_CODE_FENCE_LINE_RE = re.compile(r"^```[a-zA-Z0-9_+-]*[ \t]*\r?\n")
_CODE_FENCE_PARTIAL_RE = re.compile(r"^```[a-zA-Z0-9_+-]*[ \t]*\r?$")
_MD_LINK_RE = re.compile(r"^(!?)\[([^\]]*)\]\(([^)\n]*)\)")
_MD_LINK_PARTIAL_RE = re.compile(r"^!?\[[^\]]*(?:\](?:\([^)\n]*)?)?$")
_MD_ITALIC_UNDER_RE = re.compile(r"^_([^_\n]+?)_(?![A-Za-z0-9_])")
_MD_ITALIC_UNDER_PARTIAL_RE = re.compile(r"^_[^_\n]{0,120}$")

# Leaked Gemma 4 thinking-channel marker ("thought\n") or degeneration loops.
_THOUGHT_LOOP_RE = re.compile(r"(?:\bthought\b[\s\n]*){2,}", re.IGNORECASE)
_LEADING_THOUGHT_RE = re.compile(r"^[ \t]*thought[ \t]*\r?\n+", re.IGNORECASE)
_LEADING_THOUGHT_PARTIAL_RE = re.compile(r"^[ \t]*t(?:h(?:o(?:u(?:g(?:h(?:t[ \t]*\r?)?)?)?)?)?)?$", re.IGNORECASE)

# Earliest character in a chunk that may start a tag, JSON tag, or Markdown construct.
_TRIGGER_RE = re.compile(r"[<{*`~_!\[\n]")


def is_degenerate_thought_loop(text: str) -> bool:
    """Return True if an LLM response degenerated into Gemma's 'thought\\nthought...' loop."""
    if not text or not text.strip():
        return False
    if _THOUGHT_LOOP_RE.search(text):
        return True
    cleaned = re.sub(r"\bthought\b", "", text, flags=re.IGNORECASE).strip()
    return not cleaned


def _could_be_json_tag_prefix(buf: str) -> bool:
    """Return True if buf (starting with '{') may still complete a category/tag JSON object."""
    if len(buf) > 250 or "}" in buf:
        return False
    rest = buf[1:].lstrip()
    if not rest:
        return True
    if not rest.startswith('"'):
        return False
    inner = rest[1:].lower()
    for key in ('category"', 'tag"'):
        if key.startswith(inner) or inner.startswith(key):
            return True
    return False


class StreamSanitizer:
    """Stateful streaming sanitizer for LLM token chunks.

    Removes emojis, `<tag>...</tag>` / `<think>...</think>` blocks, bare
    `{"category": ..., "tag": ...}` JSON objects, and Markdown formatting
    (`**bold**`, `*italic*`, `_italic_`, `~~strike~~`, `# headings`, bullets,
    blockquotes, code fences/inline code, links, horizontal rules) — even when
    split across token chunks.
    """

    def __init__(self) -> None:
        self._buf: str = ""
        self._emitted_any: bool = False
        self._last_char: str = ""
        self._just_stripped: bool = False
        self._at_line_start: bool = True

    def _emit(self, text: str) -> str:
        if not text:
            return ""
        if not self._emitted_any:
            text = text.lstrip(" \t")
        elif self._just_stripped and (not self._last_char or self._last_char.isspace()):
            text = text.lstrip(" \t")
        if not text:
            return ""
        self._emitted_any = True
        self._just_stripped = False
        self._last_char = text[-1]
        self._at_line_start = text[-1] == "\n"
        return text

    def _handle_line_start(self, final: bool) -> tuple[bool, bool]:
        """Try to strip Markdown line-start prefixes (headings, bullets, quotes, HRs).

        Returns (consumed_or_changed, need_more_input).
        """
        m = _LINE_HR_RE.match(self._buf)
        if m:
            self._buf = self._buf[m.end():]
            self._just_stripped = True
            self._at_line_start = True
            return True, False

        if final and _LINE_HR_EOF_RE.match(self._buf):
            self._buf = ""
            self._just_stripped = True
            return True, False

        m = _LINE_HEADING_RE.match(self._buf)
        if m:
            self._buf = self._buf[m.end():]
            self._just_stripped = True
            self._at_line_start = False
            return True, False

        m = _LINE_QUOTE_RE.match(self._buf)
        if m:
            self._buf = self._buf[m.end():]
            self._just_stripped = True
            # Stay at line start so nested "> - item" or "> # heading" is also stripped.
            self._at_line_start = True
            return True, False

        m = _LINE_BULLET_RE.match(self._buf)
        if m:
            self._buf = self._buf[m.end():]
            self._just_stripped = True
            self._at_line_start = False
            return True, False

        if not final and _LINE_PREFIX_PARTIAL_RE.match(self._buf):
            # Could still become "### ", "- ", "> ", or "---\n".
            return False, True

        # Not a Markdown line prefix; leave line-start mode (unless a tag comes first).
        if not self._buf.startswith(("<", "{")):
            self._at_line_start = False
        return False, False

    def _drain(self, final: bool) -> str:
        out: list[str] = []

        while self._buf:
            # Strip leaked Gemma 4 leading "thought\n" markers before any real text is emitted.
            if not self._emitted_any:
                m_th = _LEADING_THOUGHT_RE.match(self._buf)
                if m_th:
                    self._buf = self._buf[m_th.end():]
                    self._just_stripped = True
                    self._at_line_start = True
                    continue
                if not final and _LEADING_THOUGHT_PARTIAL_RE.match(self._buf):
                    break
                if final and self._buf.strip().lower() == "thought":
                    self._buf = ""
                    break

            if self._at_line_start:
                # If a <tag> or JSON tag starts the line, strip it before checking line-start Markdown.
                if not self._buf.startswith(("<", "{")):
                    consumed, need_more = self._handle_line_start(final=final)
                    if consumed:
                        continue
                    if need_more:
                        break

            m = _TRIGGER_RE.search(self._buf)
            if not m:
                out.append(self._emit(self._buf))
                self._buf = ""
                break

            idx = m.start()
            if idx > 0:
                out.append(self._emit(self._buf[:idx]))
                self._buf = self._buf[idx:]

            ch = self._buf[0]

            # ── Newline ────────────────────────────────────────────────────
            if ch == "\n":
                # Drop leading blank lines if nothing has been emitted yet.
                if not self._emitted_any:
                    self._buf = self._buf[1:]
                    self._at_line_start = True
                    continue
                out.append(self._emit("\n"))
                self._buf = self._buf[1:]
                continue

            # ── XML tags (<tag>, <think>) ──────────────────────────────────
            if ch == "<":
                open_match = _OPEN_TAG_RE.match(self._buf)
                if open_match:
                    tag_name = open_match.group(1).lower()
                    close_match = _CLOSE_TAG_RES[tag_name].search(
                        self._buf, open_match.end()
                    )
                    if close_match:
                        self._buf = self._buf[close_match.end():]
                        self._just_stripped = True
                        continue
                    if final:
                        self._buf = ""
                        self._just_stripped = True
                        break
                    break
                if not final and _OPEN_TAG_PARTIAL_RE.match(self._buf):
                    break
                if final and _OPEN_TAG_PARTIAL_RE.match(self._buf) and len(self._buf) > 1:
                    self._buf = ""
                    break
                out.append(self._emit("<"))
                self._buf = self._buf[1:]
                continue

            # ── Bare JSON tag ({"category": ..., "tag": ...}) ──────────────
            if ch == "{":
                json_match = JSON_TAG_PATTERN.match(self._buf)
                if json_match:
                    self._buf = self._buf[json_match.end():]
                    self._just_stripped = True
                    continue
                if not final and _could_be_json_tag_prefix(self._buf):
                    break
                out.append(self._emit("{"))
                self._buf = self._buf[1:]
                continue

            # ── Asterisks (**bold**, *italic*) ─────────────────────────────
            if ch == "*":
                if not final and self._buf == "*":
                    break
                if self._buf.startswith("**"):
                    # Strip all consecutive asterisks (** or ***).
                    stripped = self._buf.lstrip("*")
                    self._buf = stripped
                    self._just_stripped = True
                    continue
                # Preserve standalone multiplication operator like "2 * 3".
                prev_is_space = (not self._last_char) or self._last_char.isspace()
                next_is_space = len(self._buf) > 1 and self._buf[1].isspace()
                if prev_is_space and next_is_space and self._emitted_any:
                    out.append(self._emit("*"))
                    self._buf = self._buf[1:]
                else:
                    self._buf = self._buf[1:]
                    self._just_stripped = True
                continue

            # ── Backticks (`code` and ```fences```) ────────────────────────
            if ch == "`":
                if not final and self._buf in ("`", "``"):
                    break
                if self._buf.startswith("```"):
                    fence_match = _CODE_FENCE_LINE_RE.match(self._buf)
                    if fence_match:
                        self._buf = self._buf[fence_match.end():]
                        self._just_stripped = True
                        self._at_line_start = True
                        continue
                    if not final and _CODE_FENCE_PARTIAL_RE.match(self._buf) and len(self._buf) < 40:
                        break
                    # Inline or EOF ``` — strip the backticks themselves.
                    self._buf = self._buf.lstrip("`")
                    self._just_stripped = True
                    continue
                self._buf = self._buf[1:]
                self._just_stripped = True
                continue

            # ── Strikethrough (~~text~~) — keep single ~ (e.g. "~1,5 m") ──
            if ch == "~":
                if not final and self._buf == "~":
                    break
                if self._buf.startswith("~~"):
                    self._buf = self._buf[2:]
                    self._just_stripped = True
                    continue
                out.append(self._emit("~"))
                self._buf = self._buf[1:]
                continue

            # ── Underscores (__bold__, _italic_) — preserve snake_case ─────
            if ch == "_":
                if not final and self._buf == "_":
                    break
                if self._buf.startswith("__"):
                    self._buf = self._buf.lstrip("_")
                    self._just_stripped = True
                    continue
                prev_is_word = bool(self._last_char) and (
                    self._last_char.isalnum() or self._last_char == "_"
                )
                if not prev_is_word:
                    m_under = _MD_ITALIC_UNDER_RE.match(self._buf)
                    if m_under:
                        inner = m_under.group(1)
                        # Re-inject inner text without the surrounding underscores so nested
                        # Markdown inside _..._ is also sanitized.
                        self._buf = inner + self._buf[m_under.end():]
                        self._just_stripped = True
                        continue
                    if not final and _MD_ITALIC_UNDER_PARTIAL_RE.match(self._buf):
                        break
                out.append(self._emit("_"))
                self._buf = self._buf[1:]
                continue

            # ── Links [label](url) and images ![alt](url) ──────────────────
            if ch == "!" or ch == "[":
                if ch == "!" and not final and self._buf == "!":
                    break
                if ch == "!" and not self._buf.startswith("!["):
                    out.append(self._emit("!"))
                    self._buf = self._buf[1:]
                    continue
                m_link = _MD_LINK_RE.match(self._buf)
                if m_link:
                    label = m_link.group(2)
                    self._buf = label + self._buf[m_link.end():]
                    self._just_stripped = True
                    continue
                if not final and len(self._buf) < 250 and _MD_LINK_PARTIAL_RE.match(self._buf):
                    break
                out.append(self._emit(ch))
                self._buf = self._buf[1:]
                continue

        return "".join(out)

    def feed(self, chunk: str) -> str:
        """Process one streamed chunk and return the sanitized text safe to emit."""
        if not chunk:
            return ""
        self._buf += strip_emojis(chunk)
        return self._drain(final=False)

    def flush(self) -> str:
        """Flush any buffered text at the end of the stream, dropping unclosed tags."""
        if not self._buf:
            return ""
        result = self._drain(final=True)
        self._buf = ""
        return result


def strip_emojis(text: str) -> str:
    """Remove all emoji characters from text."""
    return EMOJI_PATTERN.sub("", text)


def strip_tags(text: str) -> str:
    """Remove <tag>…</tag>, <think>…</think>, and bare exhibit JSON tags from text."""
    text = TAG_PATTERN.sub("", text)
    text = UNCLOSED_TAG_PATTERN.sub("", text)
    text = JSON_TAG_PATTERN.sub("", text)
    return text


def sanitize_output(text: str) -> str:
    """Sanitize a complete LLM response string (tags, JSON tags, Markdown, emojis)."""
    sanitizer = StreamSanitizer()
    return sanitizer.feed(text) + sanitizer.flush()


def clean_for_tts(text: str) -> str:
    """
    Prepare text for TTS synthesis by removing tags, Markdown, emojis,
    and collapsing extra whitespace.
    """
    text = sanitize_output(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
