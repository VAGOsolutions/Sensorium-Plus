"""Unit tests for streaming and non-streaming LLM output sanitization."""

from services.utils import (
    StreamSanitizer,
    clean_for_tts,
    is_degenerate_thought_loop,
    sanitize_output,
    strip_tags,
)


def _run_stream(chunks: list[str]) -> str:
    s = StreamSanitizer()
    out = [s.feed(c) for c in chunks]
    out.append(s.flush())
    return "".join(out)


def test_strip_leading_tag_single_chunk():
    text = '<tag>{"category": "Roboter", "tag": "Gesicht"}</tag> Der Roboter hat ein freundliches Gesicht!'
    assert sanitize_output(text) == "Der Roboter hat ein freundliches Gesicht!"


def test_strip_tag_split_across_token_chunks():
    chunks = [
        "<", "tag", ">", '{"', "category", '": "', "Roboter", '", "',
        "tag", '": "', "Gesicht", '"}</', "tag", ">",
        " Der ", "Roboter ", "hat ", "ein ", "Gesicht!",
    ]
    assert _run_stream(chunks) == "Der Roboter hat ein Gesicht!"


def test_strip_multiple_inline_tags_no_double_spaces():
    text = (
        '<tag>{"category": "Synchrotron", "tag": "Modul"}</tag> '
        'Das Synchrotron besteht aus neun Segmenten, in denen '
        '<tag>{"category": "Synchrotron", "tag": "Magnet"}</tag> '
        'Magnete und der '
        '<tag>{"category": "Synchrotron", "tag": "Kanal"}</tag> '
        'Kanal sitzen.'
    )
    expected = (
        "Das Synchrotron besteht aus neun Segmenten, in denen "
        "Magnete und der Kanal sitzen."
    )
    assert sanitize_output(text) == expected
    assert _run_stream(list(text)) == expected


def test_strip_bare_json_tag_without_xml_wrapper():
    text = '{"category": "Roboter", "tag": "Gesicht"} Der Roboter sieht freundlich aus.'
    expected = "Der Roboter sieht freundlich aus."
    assert sanitize_output(text) == expected
    assert _run_stream(list(text)) == expected


def test_strip_bare_json_tag_reversed_keys():
    text = 'Hallo {"tag": "Sensoren", "category": "Roboter"} Welt!'
    expected = "Hallo Welt!"
    assert sanitize_output(text) == expected
    assert _run_stream(list(text)) == expected


def test_strip_think_block_and_emojis():
    text = "<think>internal reasoning</think> Hallo! 😊 Wie geht's?"
    expected = "Hallo!  Wie geht's?"
    assert sanitize_output(text) == expected
    assert _run_stream(list(text)) == expected


def test_preserves_normal_angle_brackets_and_braces():
    text = "Bei 10 < 20 und {normale Klammern} bleibt alles erhalten."
    assert sanitize_output(text) == text
    assert _run_stream(list(text)) == text


def test_drops_unclosed_tag_at_eof():
    text = 'Der Roboter <tag>{"category": "Roboter", "tag": "Gesi'
    assert sanitize_output(text) == "Der Roboter "
    assert _run_stream(list(text)) == "Der Roboter "


def test_strip_tags_and_clean_for_tts():
    raw = '<tag>{"category": "Roboter", "tag": "Gesicht"}</tag> **Hallo** 😊 {"category": "Roboter", "tag": "Display"} *Welt*!'
    assert "<tag>" not in strip_tags(raw)
    assert "category" not in strip_tags(raw)
    assert clean_for_tts(raw) == "Hallo Welt!"


def test_case_insensitive_tag_removal():
    text = '<TAG>{"category": "Roboter", "tag": "Gesicht"}</TAG> Hallo!'
    assert sanitize_output(text) == "Hallo!"
    assert _run_stream(list(text)) == "Hallo!"


# ── Markdown sanitization tests ────────────────────────────────────────────

def test_strip_markdown_bold_italic_strike_code():
    text = "**Rhino** ist ein *schlauer* __Roboter__ mit _vielen_ ~~alten~~ neuen `Sensoren`!"
    expected = "Rhino ist ein schlauer Roboter mit vielen alten neuen Sensoren!"
    assert sanitize_output(text) == expected
    assert _run_stream(list(text)) == expected


def test_strip_markdown_headings_bullets_quotes_and_hr():
    text = (
        "### Der Rhino-Roboter\n"
        "> Ein echtes Highlight!\n"
        "---\n"
        "- **Sensoren**: Er erkennt Hindernisse.\n"
        "* *Display*: Man kann mit ihm sprechen.\n"
    )
    expected = (
        "Der Rhino-Roboter\n"
        "Ein echtes Highlight!\n"
        "Sensoren: Er erkennt Hindernisse.\n"
        "Display: Man kann mit ihm sprechen.\n"
    )
    assert sanitize_output(text) == expected
    assert _run_stream(list(text)) == expected


def test_strip_markdown_links_images_and_code_fences():
    text = (
        "Schau dir [das Synchrotron](https://example.com) an "
        "und ![Foto](img.png) hier:\n"
        "```python\n"
        "print(42)\n"
        "```\n"
    )
    expected = "Schau dir das Synchrotron an und Foto hier:\nprint(42)\n"
    assert sanitize_output(text) == expected
    assert _run_stream(list(text)) == expected


def test_preserves_german_hyphens_tilde_math_and_snake_case():
    text = "Der Rhino-Roboter ist ~1,5 m groß (6-12 Jahre), 2 * 3 = 6 und snake_case bleibt!"
    assert sanitize_output(text) == text
    assert _run_stream(list(text)) == text


def test_combined_tag_and_markdown_streaming():
    text = '<tag>{"category": "Roboter", "tag": "Gesicht"}</tag> ### **Das Gesicht**\n- Es ist *freundlich*!'
    expected = "Das Gesicht\nEs ist freundlich!"
    assert sanitize_output(text) == expected
    assert _run_stream(list(text)) == expected


def test_strip_gemma_leading_thought_marker():
    text = "thought\nHallo! Ich bin Pfiffikus."
    assert sanitize_output(text) == "Hallo! Ich bin Pfiffikus."
    assert _run_stream(list(text)) == "Hallo! Ich bin Pfiffikus."


def test_detect_gemma_thought_loop():
    assert is_degenerate_thought_loop("thought\nthought\nthought\n")
    assert is_degenerate_thought_loop("thought")
    assert not is_degenerate_thought_loop("Der Roboter nutzt Sensoren.")
    assert not is_degenerate_thought_loop("I thought about the exhibit.")
