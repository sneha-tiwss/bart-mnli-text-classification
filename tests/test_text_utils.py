import pytest

from text_classifier.text_utils import preprocess_text


def test_normal_text_is_unchanged():
    assert preprocess_text("Excellent customer service") == "Excellent customer service"


def test_leading_and_trailing_whitespace_is_removed():
    assert preprocess_text("  Great product!  ") == "Great product!"


def test_multiple_spaces_and_newlines_are_normalized():
    text = "Fast   delivery\nand  good quality"
    assert preprocess_text(text) == "Fast delivery and good quality"


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_and_whitespace_only_strings_raise_value_error(text):
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        preprocess_text(text)


@pytest.mark.parametrize("text", [None, 42, 3.14, [], {}, True])
def test_invalid_input_types_raise_type_error(text):
    with pytest.raises(TypeError, match="text must be a string"):
        preprocess_text(text)


def test_punctuation_is_preserved():
    text = "  Is this worth $50? Yes—it's great!!!  "
    assert preprocess_text(text) == "Is this worth $50? Yes—it's great!!!"
