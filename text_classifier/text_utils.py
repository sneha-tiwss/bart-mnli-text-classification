"""Utilities for preparing customer review text."""


def preprocess_text(text: str) -> str:
    """Validate and normalize whitespace in a text string.

    Args:
        text: The review or other text to preprocess.

    Returns:
        The text with leading, trailing, and repeated whitespace normalized.

    Raises:
        TypeError: If ``text`` is not a string.
        ValueError: If ``text`` is empty or contains only whitespace.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    normalized = " ".join(text.split())
    if not normalized:
        raise ValueError("text must not be empty or whitespace-only")

    return normalized
