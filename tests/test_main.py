from unittest.mock import Mock, patch

import pytest

from main import format_result, main
from text_classifier.classifier import InferenceError, ModelLoadError


@patch("main.ZeroShotTextClassifier")
def test_valid_command_line_arguments(mock_classifier_class, capsys):
    classifier = Mock()
    classifier.classify.return_value = {
        "sequence": "Battery drains quickly",
        "labels": ["Battery", "Delivery"],
        "scores": [0.8, 0.2],
    }
    mock_classifier_class.return_value = classifier

    exit_code = main([
        "--text", "Battery drains quickly",
        "--labels", "Battery,Delivery",
    ])

    captured = capsys.readouterr()
    assert exit_code == 0
    classifier.classify.assert_called_once_with(
        "Battery drains quickly",
        ["Battery", "Delivery"],
        multi_label=False,
    )
    assert "Original review:" in captured.out
    assert "Battery drains quickly" in captured.out


@patch("builtins.input", side_effect=["Fast delivery", "Quality,Service"])
@patch("main.ZeroShotTextClassifier")
def test_interactive_input(mock_classifier_class, mock_input, capsys):
    classifier = Mock()
    classifier.classify.return_value = {
        "sequence": "Fast delivery",
        "labels": ["Quality", "Service"],
        "scores": [0.7, 0.3],
    }
    mock_classifier_class.return_value = classifier

    exit_code = main([])

    assert exit_code == 0
    classifier.classify.assert_called_once_with(
        "Fast delivery",
        ["Quality", "Service"],
        multi_label=False,
    )


@patch("builtins.input", return_value="")
def test_missing_text_interactively(mock_input, capsys):
    exit_code = main(["--labels", "A,B"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Text must not be empty" in captured.err


@patch("builtins.input", return_value="")
def test_missing_labels_interactively(mock_input, capsys):
    exit_code = main(["--text", "Some review"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Candidate labels must not be empty" in captured.err


@pytest.mark.parametrize(
    "labels",
    [["A"], ["A,"], [" ,B"], ["A,B,A"]],
)
def test_invalid_or_insufficient_candidate_labels(labels, capsys):
    exit_code = main(["--text", "Review", "--labels", *labels])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Error:" in captured.err


@patch("main.ZeroShotTextClassifier")
def test_multi_label_flag(mock_classifier_class):
    classifier = Mock()
    classifier.classify.return_value = {
        "sequence": "Review",
        "labels": ["A", "B"],
        "scores": [0.6, 0.4],
    }
    mock_classifier_class.return_value = classifier

    exit_code = main([
        "--text", "Review",
        "--labels", "A,B",
        "--multi-label",
    ])

    assert exit_code == 0
    assert classifier.classify.call_args.kwargs["multi_label"] is True


@patch("main.ZeroShotTextClassifier")
def test_correct_ranked_output_format(mock_classifier_class, capsys):
    classifier = Mock()
    classifier.classify.return_value = {
        "sequence": "Review",
        "labels": ["First", "Second", "Third"],
        "scores": [0.75, 0.2, 0.05],
    }
    mock_classifier_class.return_value = classifier

    exit_code = main(["--text", "Review", "--labels", "First,Second,Third"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "- First: 0.7500" in captured.out
    assert "- Second: 0.2000" in captured.out
    assert "- Third: 0.0500" in captured.out
    assert captured.out.index("First") < captured.out.index("Second")
    assert captured.out.index("Second") < captured.out.index("Third")


@patch("main.ZeroShotTextClassifier")
def test_model_loading_error(mock_classifier_class, capsys):
    mock_classifier_class.side_effect = ModelLoadError("Unable to load model")

    exit_code = main(["--text", "Review", "--labels", "A,B"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error: Unable to load model" in captured.err


@patch("main.ZeroShotTextClassifier")
def test_inference_error(mock_classifier_class, capsys):
    classifier = Mock()
    classifier.classify.side_effect = InferenceError("Inference failed")
    mock_classifier_class.return_value = classifier

    exit_code = main(["--text", "Review", "--labels", "A,B"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Error: Inference failed" in captured.err


@patch("main.ZeroShotTextClassifier")
def test_input_type_error(mock_classifier_class, capsys):
    classifier = Mock()
    classifier.classify.side_effect = TypeError("candidate labels must be a list")
    mock_classifier_class.return_value = classifier

    exit_code = main(["--text", "Review", "--labels", "A,B"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Error: candidate labels must be a list" in captured.err


def test_format_result():
    formatted = format_result(
        "A",
        {
            "sequence": "A",
            "labels": ["A", "B", "C"],
            "scores": [0.1234, 0.1, 0.5678],
        },
    )
    assert formatted.startswith("Original review:\nA\n\nPredicted labels:\n")
    assert "- A: 0.1234" in formatted
    assert "- B: 0.1000" in formatted
    assert "- C: 0.5678" in formatted


def test_format_result_displays_supplied_review_not_cleaned_sequence():
    review = "Battery   drains\nquickly"

    formatted = format_result(
        review,
        {
            "sequence": "Battery drains quickly",
            "labels": ["Battery", "Delivery"],
            "scores": [0.8, 0.2],
        },
    )

    assert formatted.startswith(f"Original review:\n{review}\n\nPredicted labels:\n")
    assert "Battery drains quickly" not in formatted


@patch("main.ZeroShotTextClassifier")
def test_labels_containing_commas_are_split(mock_classifier_class):
    classifier = Mock()
    classifier.classify.return_value = {
        "sequence": "Review",
        "labels": ["Price", "value", "Delivery"],
        "scores": [0.5, 0.3, 0.2],
    }
    mock_classifier_class.return_value = classifier

    exit_code = main(["--text", "Review", "--labels", "Price, value", "Delivery"])

    assert exit_code == 0
    classifier.classify.assert_called_once_with(
        "Review",
        ["Price", "value", "Delivery"],
        multi_label=False,
    )


def test_help_explains_that_labels_cannot_contain_commas(capsys):
    main(["--help"])

    help_text = " ".join(capsys.readouterr().out.split())
    assert "Commas always separate candidate labels" in help_text
    assert "a label cannot contain a comma" in help_text


@patch("builtins.input", side_effect=KeyboardInterrupt)
def test_ctrl_c_returns_130(mock_input, capsys):
    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 130
    assert "Operation cancelled by the user." in captured.err
    assert captured.out == ""


@patch("builtins.input", side_effect=EOFError)
def test_end_of_input_returns_2(mock_input, capsys):
    exit_code = main([])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "Error: no input provided" in captured.err
    assert "cancelled" not in captured.err
    assert captured.out == ""


def test_invalid_cli_arguments(capsys):
    exit_code = main(["--unknown-option"])

    captured = capsys.readouterr()
    assert exit_code == 2
    assert "unrecognized arguments" in captured.err


def test_help_returns_success(capsys):
    exit_code = main(["--help"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "usage:" in captured.out
