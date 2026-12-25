"""Script-aware language detection with bounded sampling for long documents."""

import re
import unicodedata

from lingua import (
    LanguageDetector,
    LanguageDetectorBuilder,
)


GENERAL_DETECTOR: LanguageDetector = (
    LanguageDetectorBuilder
    .from_all_spoken_languages()
    .build()
)

ARABIC_SCRIPT_DETECTOR: LanguageDetector = (
    LanguageDetectorBuilder
    .from_all_languages_with_arabic_script()
    .build()
)

CYRILLIC_SCRIPT_DETECTOR: LanguageDetector = (
    LanguageDetectorBuilder
    .from_all_languages_with_cyrillic_script()
    .build()
)


MIN_SCRIPT_LETTERS = 40
MIN_SCRIPT_WORDS = 8
MIN_SCRIPT_WORD_RATIO = 0.30

# Cap per-document character analysis to 12,000 chars (start + middle + end)
# so 1M-char books detect language in milliseconds with identical accuracy.
MAX_DETECTION_SAMPLE_CHARS = 12_000


def _sample_text_for_detection(text: str) -> str:
    """Return a representative start/middle/end sample for very long texts."""
    if len(text) <= MAX_DETECTION_SAMPLE_CHARS:
        return text

    window = MAX_DETECTION_SAMPLE_CHARS // 3
    mid_start = max(0, (len(text) - window) // 2)
    return "\n\n".join(
        (
            text[:window],
            text[mid_start : mid_start + window],
            text[-window:],
        )
    )


def _get_script(
    char: str,
) -> str | None:
    """Classify a single Unicode letter into arabic, cyrillic, or latin script."""
    name = unicodedata.name(
        char,
        "",
    )

    if "ARABIC" in name:
        return "arabic"

    if "CYRILLIC" in name:
        return "cyrillic"

    if "LATIN" in name:
        return "latin"

    return None


def _count_script_letters(
    text: str,
) -> dict[str, int]:
    """Count letters belonging to each supported script family."""
    counts = {
        "arabic": 0,
        "cyrillic": 0,
        "latin": 0,
    }

    for char in text:

        if not char.isalpha():
            continue

        script = _get_script(char)

        if script is not None:
            counts[script] += 1

    return counts


def _extract_script_text(
    text: str,
    script_name: str,
) -> str:
    """Keep only characters matching script_name so Latin jargon does not skew detection."""
    characters = []

    for char in text:

        if _get_script(char) == script_name:
            characters.append(char)

        else:
            characters.append(" ")

    return "".join(
        characters
    )


def _count_script_words(
    text: str,
    script_name: str,
) -> int:
    """Count whitespace-delimited tokens belonging to one script."""
    script_text = _extract_script_text(
        text,
        script_name,
    )

    return len(
        re.findall(
            r"\S+",
            script_text,
        )
    )


def _detect_from_script(
    text: str,
    script_name: str,
) -> str | None:
    """Run script-restricted Lingua detection and return ISO 639-1 code."""
    script_text = _extract_script_text(
        text,
        script_name,
    ).strip()

    if not script_text:
        return None

    if script_name == "arabic":

        language = (
            ARABIC_SCRIPT_DETECTOR
            .detect_language_of(
                script_text
            )
        )

    elif script_name == "cyrillic":

        language = (
            CYRILLIC_SCRIPT_DETECTOR
            .detect_language_of(
                script_text
            )
        )

    else:

        language = (
            GENERAL_DETECTOR
            .detect_language_of(
                script_text
            )
        )

    if language is None:
        return None

    return language.iso_code_639_1.name.lower()


def detect_language(
    text: str,
) -> str | None:
    """Detect the dominant ISO 639-1 language code of a text or long document."""
    text = text.strip()

    if not text:
        return None

    sample = _sample_text_for_detection(text)

    counts = _count_script_letters(
        sample
    )

    total_letters = sum(
        counts.values()
    )

    if total_letters == 0:
        return None

    # Check Arabic-script content independently from
    # Latin technical terms such as Network, Server, SLA, etc.
    arabic_words = _count_script_words(
        sample,
        "arabic",
    )

    arabic_word_ratio = (
        arabic_words
        / max(
            len(
                sample.split()
            ),
            1,
        )
    )

    if (
        counts["arabic"] >= MIN_SCRIPT_LETTERS
        and arabic_words >= MIN_SCRIPT_WORDS
        and arabic_word_ratio >= MIN_SCRIPT_WORD_RATIO
    ):

        language = _detect_from_script(
            sample,
            "arabic",
        )

        if language is not None:
            return language

    # Apply the same principle to Cyrillic text
    # that may contain English technical terms.
    cyrillic_words = _count_script_words(
        sample,
        "cyrillic",
    )

    cyrillic_word_ratio = (
        cyrillic_words
        / max(
            len(
                sample.split()
            ),
            1,
        )
    )

    if (
        counts["cyrillic"] >= MIN_SCRIPT_LETTERS
        and cyrillic_words >= MIN_SCRIPT_WORDS
        and cyrillic_word_ratio >= MIN_SCRIPT_WORD_RATIO
    ):

        language = _detect_from_script(
            sample,
            "cyrillic",
        )

        if language is not None:
            return language

    # Fall back to general detection for normal
    # single-language or mostly Latin documents.
    language = (
        GENERAL_DETECTOR
        .detect_language_of(sample)
    )

    if language is None:
        return None

    return language.iso_code_639_1.name.lower()
