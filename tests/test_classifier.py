import math
from unittest.mock import Mock, patch

import pytest

from text_classifier.classifier import (
    DEFAULT_MODEL_REVISION,
    InferenceError,
    ModelLoadError,
    ZeroShotTextClassifier,
)

EXPECTED_REVISION = "d7645e127eaf1aefc7862fd59a17a5aa8558b8ce"


@patch("text_classifier.classifier.pipeline")
def test_default_model_initialization(mock_pipeline):
    mock_pipeline_instance = Mock()
    mock_pipeline.return_value = mock_pipeline_instance

    classifier = ZeroShotTextClassifier()

    assert classifier.model_name == "facebook/bart-large-mnli"
    assert classifier.pipeline is mock_pipeline_instance
    mock_pipeline.assert_called_once_with(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        revision=EXPECTED_REVISION,
        device=-1,
    )


@patch("text_classifier.classifier.pipeline")
def test_custom_model_initialization(mock_pipeline):
    mock_pipeline_instance = Mock()
    mock_pipeline.return_value = mock_pipeline_instance

    classifier = ZeroShotTextClassifier(model_name="custom/model")

    assert classifier.model_name == "custom/model"
    assert classifier.pipeline is mock_pipeline_instance
    mock_pipeline.assert_called_once_with(
        "zero-shot-classification",
        model="custom/model",
        revision=None,
        device=-1,
    )


def test_default_revision_constant_is_exact_full_commit_hash():
    assert DEFAULT_MODEL_REVISION == EXPECTED_REVISION
    assert len(DEFAULT_MODEL_REVISION) == 40
    assert all(char in "0123456789abcdef" for char in DEFAULT_MODEL_REVISION)


@patch("text_classifier.classifier.pipeline")
def test_default_model_is_pinned_to_default_revision(mock_pipeline):
    classifier = ZeroShotTextClassifier()

    assert classifier.revision == EXPECTED_REVISION
    assert mock_pipeline.call_args.kwargs["revision"] == EXPECTED_REVISION


@patch("text_classifier.classifier.pipeline")
def test_custom_model_does_not_inherit_default_revision(mock_pipeline):
    classifier = ZeroShotTextClassifier(model_name="custom/model")

    assert classifier.revision is None
    assert mock_pipeline.call_args.kwargs["revision"] is None


@patch("text_classifier.classifier.pipeline")
@pytest.mark.parametrize("model_name", ["facebook/bart-large-mnli", "custom/model"])
def test_explicit_revision_overrides_default(mock_pipeline, model_name):
    classifier = ZeroShotTextClassifier(model_name=model_name, revision="main")

    assert classifier.revision == "main"
    assert mock_pipeline.call_args.kwargs["revision"] == "main"


@patch("text_classifier.classifier.pipeline")
def test_model_loading_failure_message_includes_revision(mock_pipeline):
    original_error = OSError("revision not found")
    mock_pipeline.side_effect = original_error

    with pytest.raises(ModelLoadError) as exc_info:
        ZeroShotTextClassifier()

    assert str(exc_info.value) == (
        "Failed to load zero-shot classification model "
        f"'facebook/bart-large-mnli' at revision '{EXPECTED_REVISION}'"
    )
    assert exc_info.value.__cause__ is original_error


@patch("text_classifier.classifier.pipeline")
def test_model_loading_failure_message_omits_revision_when_unpinned(mock_pipeline):
    mock_pipeline.side_effect = OSError("model files unavailable")

    with pytest.raises(ModelLoadError) as exc_info:
        ZeroShotTextClassifier(model_name="custom/model")

    assert str(exc_info.value) == (
        "Failed to load zero-shot classification model 'custom/model'"
    )


@patch("text_classifier.classifier.pipeline")
def test_pipeline_is_configured_for_cpu(mock_pipeline):
    ZeroShotTextClassifier()

    assert mock_pipeline.call_args.kwargs["device"] == -1


@patch("text_classifier.classifier.pipeline")
def test_model_loading_failure_raises_custom_exception(mock_pipeline):
    mock_pipeline.side_effect = OSError("model files unavailable")

    with pytest.raises(
        ModelLoadError,
        match="Failed to load zero-shot classification model 'facebook/bart-large-mnli'",
    ):
        ZeroShotTextClassifier()


@patch("text_classifier.classifier.pipeline")
def test_original_exception_is_preserved_as_cause(mock_pipeline):
    original_error = OSError("network failure")
    mock_pipeline.side_effect = original_error

    with pytest.raises(ModelLoadError) as exc_info:
        ZeroShotTextClassifier(model_name="custom/model")

    assert exc_info.value.__cause__ is original_error


@patch("text_classifier.classifier.pipeline")
def test_normal_classification(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Fast delivery and good quality",
        "labels": ["quality", "shipping"],
        "scores": [0.8, 0.2],
    }
    mock_pipeline.return_value = pipeline_instance

    classifier = ZeroShotTextClassifier()
    result = classifier.classify(
        "  Fast   delivery\nand good quality  ",
        ["quality", "shipping"],
    )

    assert result == {
        "sequence": "Fast delivery and good quality",
        "labels": ["quality", "shipping"],
        "scores": [0.8, 0.2],
    }


@patch("text_classifier.classifier.pipeline")
def test_correct_pipeline_arguments(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Good product",
        "labels": ["quality", "service"],
        "scores": [0.7, 0.3],
    }
    mock_pipeline.return_value = pipeline_instance

    classifier = ZeroShotTextClassifier()
    classifier.classify("  Good   product  ", ["quality", "service"])

    pipeline_instance.assert_called_once_with(
        "Good product",
        candidate_labels=["quality", "service"],
        multi_label=False,
    )


@patch("text_classifier.classifier.pipeline")
def test_multi_label_defaults_to_false(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": ["A", "B"],
        "scores": [0.6, 0.4],
    }
    mock_pipeline.return_value = pipeline_instance

    ZeroShotTextClassifier().classify("Text", ["A", "B"])

    assert pipeline_instance.call_args.kwargs["multi_label"] is False


@patch("text_classifier.classifier.pipeline")
def test_multi_label_can_be_enabled(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": ["A", "B"],
        "scores": [0.6, 0.4],
    }
    mock_pipeline.return_value = pipeline_instance

    ZeroShotTextClassifier().classify("Text", ["A", "B"], multi_label=True)

    assert pipeline_instance.call_args.kwargs["multi_label"] is True


@pytest.mark.parametrize("candidate_labels", [None, "quality", ("quality", "service"), 42])
def test_invalid_candidate_label_types(candidate_labels):
    with pytest.raises(TypeError, match="candidate_labels must be a list"):
        ZeroShotTextClassifier.__new__(ZeroShotTextClassifier).classify(
            "Text",
            candidate_labels,
        )


@pytest.mark.parametrize("candidate_labels", [[], ["quality"]])
def test_fewer_than_two_labels(candidate_labels):
    with pytest.raises(ValueError, match="at least two labels"):
        ZeroShotTextClassifier.__new__(ZeroShotTextClassifier).classify(
            "Text",
            candidate_labels,
        )


@pytest.mark.parametrize("candidate_labels", [["quality", ""], ["quality", "   "]])
def test_empty_or_whitespace_only_labels(candidate_labels):
    with pytest.raises(ValueError, match="empty or whitespace-only"):
        ZeroShotTextClassifier.__new__(ZeroShotTextClassifier).classify(
            "Text",
            candidate_labels,
        )


@pytest.mark.parametrize(
    "candidate_labels",
    [
        ["quality", "quality"],
        ["quality", "  quality  "],
        ["Quality", "quality"],
        ["Quality", " QUALITY "],
    ],
)
def test_duplicate_labels_after_trimming_and_ignoring_case(candidate_labels):
    with pytest.raises(ValueError, match="duplicates"):
        ZeroShotTextClassifier.__new__(ZeroShotTextClassifier).classify(
            "Text",
            candidate_labels,
        )


def test_non_string_candidate_label_type():
    with pytest.raises(TypeError, match="every candidate label must be a string"):
        ZeroShotTextClassifier.__new__(ZeroShotTextClassifier).classify(
            "Text",
            ["quality", 42],
        )


@patch("text_classifier.classifier.pipeline")
def test_labels_are_trimmed_before_inference_and_in_result(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": ["Billing", "Refund"],
        "scores": [0.65, 0.35],
    }
    mock_pipeline.return_value = pipeline_instance

    result = ZeroShotTextClassifier().classify("Text", [" Billing ", "Refund"])

    pipeline_instance.assert_called_once_with(
        "Text",
        candidate_labels=["Billing", "Refund"],
        multi_label=False,
    )
    assert result["labels"] == ["Billing", "Refund"]


@patch("text_classifier.classifier.pipeline")
def test_label_capitalization_is_preserved(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": ["Battery", "Delivery"],
        "scores": [0.7, 0.3],
    }
    mock_pipeline.return_value = pipeline_instance

    result = ZeroShotTextClassifier().classify("Text", ["Battery", "Delivery"])

    assert pipeline_instance.call_args.kwargs["candidate_labels"] == [
        "Battery",
        "Delivery",
    ]
    assert result["labels"] == ["Battery", "Delivery"]


@patch("text_classifier.classifier.pipeline")
def test_inference_error_is_wrapped(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.side_effect = RuntimeError("inference failed")
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(
        InferenceError,
        match="Failed to classify text with model 'facebook/bart-large-mnli'",
    ):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])


@patch("text_classifier.classifier.pipeline")
def test_original_inference_exception_is_preserved_as_cause(mock_pipeline):
    pipeline_instance = Mock()
    original_error = RuntimeError("inference failed")
    pipeline_instance.side_effect = original_error
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(InferenceError) as exc_info:
        ZeroShotTextClassifier().classify("Text", ["A", "B"])

    assert exc_info.value.__cause__ is original_error


@pytest.mark.parametrize("multi_label", ["false", 1, None, []])
def test_invalid_multi_label_values(multi_label):
    with pytest.raises(TypeError, match="multi_label must be a boolean"):
        ZeroShotTextClassifier.__new__(ZeroShotTextClassifier).classify(
            "Text",
            ["A", "B"],
            multi_label=multi_label,
        )


@patch("text_classifier.classifier.pipeline")
@pytest.mark.parametrize(
    "result",
    [
        {},
        {"sequence": "Text", "labels": ["A", "B"]},
        {"sequence": "Text", "scores": [0.6, 0.4]},
    ],
)
def test_pipeline_result_missing_keys(mock_pipeline, result):
    pipeline_instance = Mock()
    pipeline_instance.return_value = result
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(InferenceError, match="malformed pipeline output|missing required key"):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])


@patch("text_classifier.classifier.pipeline")
@pytest.mark.parametrize("sequence", [None, 42, ["Text"]])
def test_pipeline_result_invalid_sequence(mock_pipeline, sequence):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": sequence,
        "labels": ["A", "B"],
        "scores": [0.6, 0.4],
    }
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(InferenceError, match="malformed pipeline output"):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])


@patch("text_classifier.classifier.pipeline")
@pytest.mark.parametrize(
    "labels",
    [None, "A", ["A"], ["A", ""], ["A", "   "], ["A", 42]],
)
def test_pipeline_result_invalid_labels(mock_pipeline, labels):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": labels,
        "scores": [0.6, 0.4],
    }
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(InferenceError, match="malformed pipeline output"):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])


@patch("text_classifier.classifier.pipeline")
@pytest.mark.parametrize(
    "scores",
    [
        None,
        "0.6",
        [0.6, True],
        [0.6, math.nan],
        [0.6, math.inf],
        [0.6, -math.inf],
        [0.6, "high"],
    ],
)
def test_pipeline_result_invalid_scores(mock_pipeline, scores):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": ["A", "B"],
        "scores": scores,
    }
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(InferenceError, match="malformed pipeline output"):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])


@patch("text_classifier.classifier.pipeline")
@pytest.mark.parametrize(
    ("labels", "scores"),
    [(["A", "B"], [0.6]), (["A"], [0.6, 0.4])],
)
def test_pipeline_result_mismatched_label_and_score_counts(
    mock_pipeline,
    labels,
    scores,
):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": labels,
        "scores": scores,
    }
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(InferenceError, match="equal lengths"):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])


@patch("text_classifier.classifier.pipeline")
def test_pipeline_result_valid_output(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": ["Billing", "Refund"],
        "scores": [0.65, 0.35],
    }
    mock_pipeline.return_value = pipeline_instance

    result = ZeroShotTextClassifier().classify("Text", ["Billing", "Refund"])

    assert result == {
        "sequence": "Text",
        "labels": ["Billing", "Refund"],
        "scores": [0.65, 0.35],
    }


@patch("text_classifier.classifier.pipeline")
def test_pipeline_result_reordered_labels_are_valid(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": ["C", "A", "B"],
        "scores": [0.5, 0.3, 0.2],
    }
    mock_pipeline.return_value = pipeline_instance

    result = ZeroShotTextClassifier().classify("Text", ["A", "B", "C"])

    assert result["labels"] == ["C", "A", "B"]
    assert result["scores"] == [0.5, 0.3, 0.2]


@patch("text_classifier.classifier.pipeline")
@pytest.mark.parametrize(
    "labels",
    [
        ["A", "Unexpected"],
        ["A", "A"],
        ["A", "b"],
        ["A", " B "],
    ],
    ids=["unexpected", "missing-duplicated", "substituted-case", "substituted-padding"],
)
def test_pipeline_result_labels_must_match_requested_labels(mock_pipeline, labels):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": labels,
        "scores": [0.6, 0.4],
    }
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(
        InferenceError,
        match="labels must match the requested candidate labels",
    ):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])


@patch("text_classifier.classifier.pipeline")
@pytest.mark.parametrize(
    ("labels", "scores", "message"),
    [([], [], "labels must not be empty"), (["A"], [], "scores must not be empty")],
)
def test_pipeline_result_rejects_empty_lists(mock_pipeline, labels, scores, message):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": labels,
        "scores": scores,
    }
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(InferenceError, match=message):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])


@patch("text_classifier.classifier.pipeline")
def test_pipeline_result_rejects_score_that_overflows_float(mock_pipeline):
    pipeline_instance = Mock()
    pipeline_instance.return_value = {
        "sequence": "Text",
        "labels": ["A", "B"],
        "scores": [10**400, 0.1],
    }
    mock_pipeline.return_value = pipeline_instance

    with pytest.raises(InferenceError, match="finite numeric values"):
        ZeroShotTextClassifier().classify("Text", ["A", "B"])
