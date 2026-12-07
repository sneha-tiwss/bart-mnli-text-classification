# BART-MNLI Text Classification

## Project Overview

This project implements zero-shot customer review classification using Hugging Face Transformers and the `facebook/bart-large-mnli` model.

Users can provide their own candidate labels without task-specific model training. The same review can therefore be classified across categories such as product quality, delivery issues, customer service, or sentiment.

## Features

- Loads `facebook/bart-large-mnli` through a Hugging Face zero-shot classification pipeline.
- Uses CPU inference explicitly.
- Preprocesses review text and normalizes unnecessary whitespace.
- Validates text input and candidate labels.
- Trims surrounding whitespace from candidate labels before inference, preserving their capitalization.
- Rejects duplicate candidate labels, ignoring surrounding whitespace and letter case.
- Supports both single-label and multi-label classification.
- Returns pipeline-ranked labels and their model scores.
- Provides clear custom exceptions for model-loading and inference failures.

## Portfolio Highlights

- Python 3.10 implementation with type hints and reusable classes.
- Hugging Face Transformers and `facebook/bart-large-mnli` zero-shot inference.
- CPU-based model execution and candidate-label validation.
- Defensive input, pipeline-output, and exception handling.
- pytest coverage with mocked pipeline responses.
- Command-line interface with interactive and argument-based input.

## Project Structure

```text
bart-mnli-text-classification/
├── .gitignore
├── text_classifier/
│   ├── __init__.py
│   ├── classifier.py
│   └── text_utils.py
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py
│   ├── test_main.py
│   └── test_text_utils.py
├── examples/
│   ├── evaluate_classifier.py
│   ├── evaluate_sentiment.py
│   └── evaluate_sentiment_hypotheses.py
├── main.py
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

The `main.py` CLI accepts review text and custom candidate labels as command-line arguments. If either value is omitted, it prompts for the missing input interactively and accepts comma-separated labels. The optional `--multi-label` mode enables independent label scoring, and the CLI prints the original review with ranked labels and their scores.

## Installation

### Tested environment

The project was tested with Python 3.10.12 on Linux x86_64. Python 3.10 is the minimum version because the code uses Python 3.10 type-hint syntax. Other Python versions and operating systems have not been tested.

PyTorch 2.5.1 wheel availability varies by platform and Python version. For example, PyTorch 2.5.1 does not publish wheels for Intel-based macOS or for Python 3.14. Check the [PyTorch installation page](https://pytorch.org/get-started/locally/) for your platform before installing.

The dependency files are:

- `requirements.txt`: runtime dependencies (`torch`, `transformers`).
- `requirements-dev.txt`: runtime dependencies plus `pytest` for running the test suite.

### Steps

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the CPU-only PyTorch build first:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
```

Then install the remaining pinned requirements. Installing PyTorch first preserves the CPU-only build, because `torch==2.5.1` in the requirements files is already satisfied by it.

To run the classifier only, install the runtime requirements:

```bash
python -m pip install -r requirements.txt
```

To also run the test suite, install the development requirements instead (they include the runtime requirements):

```bash
python -m pip install -r requirements-dev.txt
```

## Quick Start

Run the CLI with custom candidate labels:

```bash
python main.py --text "The phone battery drains quickly after a full charge." --labels "Battery and Performance,Delivery Issues,Customer Service"
```

Run the test suite (requires `requirements-dev.txt` to be installed, as described in Installation):

```bash
python -m pytest -v
```

## Model Requirements

The `facebook/bart-large-mnli` model weights are downloaded from Hugging Face when `ZeroShotTextClassifier` is first created, if they are not already cached. Unit tests use mocked pipeline responses, so they do not load or download the real model.

For reproducibility, the default model is pinned to Hugging Face commit `d7645e127eaf1aefc7862fd59a17a5aa8558b8ce` (`DEFAULT_MODEL_REVISION` in `text_classifier/classifier.py`). Passing `revision=` explicitly overrides this default. Custom model names are not pinned automatically: unless `revision=` is given, they use the Hugging Face Hub's default branch.

Once the pinned model is in the local Hugging Face cache, setting `HF_HUB_OFFLINE=1` lets the classifier run without network access. Offline mode cannot download missing files, so with an empty cache, model loading fails with a `ModelLoadError`.

## Usage

```python
from text_classifier.classifier import ZeroShotTextClassifier

classifier = ZeroShotTextClassifier()

review = "The phone battery drains quickly after a full charge."
candidate_labels = [
    "Battery and Performance",
    "Delivery Issues",
    "Customer Service",
]

result = classifier.classify(
    review,
    candidate_labels,
    multi_label=False,
)

print(result["sequence"])
print(result["labels"])
print(result["scores"])
```

The returned dictionary contains these explicitly named keys:

- `"sequence"`: the preprocessed input text.
- `"labels"`: the trimmed candidate labels, each exactly once, ranked in descending pipeline score order.
- `"scores"`: model scores corresponding to each ranked label.

This example uses the same review and labels as the Quick Start command, so it returns the same ranked labels and scores shown in [CLI Output](#cli-output).

Set `multi_label=True` when candidate labels may apply independently rather than as mutually exclusive categories.

## Architecture / Workflow

```text
Input text -> whitespace preprocessing -> BART-MNLI zero-shot pipeline -> candidate-label scores -> ranked output
```

The classifier validates the text and candidate labels, sends the preprocessed review to the Hugging Face pipeline with `multi_label` set explicitly, and returns the pipeline-ranked labels and scores.

The `main.py` CLI accepts review text and custom candidate labels interactively or as arguments.

## CLI Output

Running the Quick Start command produced the following output in the tested environment (CPU, `torch==2.5.1`, `transformers==4.46.3`). Scores may differ slightly across library versions, hardware, or model revisions, and are not benchmark results:

```text
Original review:
The phone battery drains quickly after a full charge.

Predicted labels:
- Battery and Performance: 0.8899
- Delivery Issues: 0.0772
- Customer Service: 0.0328
```

## Evaluation

The project includes small, illustrative evaluation scripts. Each experiment uses the same six manually written reviews but changes the candidate-label wording:

- Topic classification with `examples/evaluate_classifier.py`: 5/6 correct, 83.33% accuracy.
- Short sentiment labels with `examples/evaluate_sentiment.py`: 4/6 correct, 66.67% accuracy.
- Descriptive sentiment hypotheses with `examples/evaluate_sentiment_hypotheses.py`: 6/6 correct, 100% accuracy.

The descriptive sentiment hypotheses are passed as candidate labels, so the pipeline also inserts them into its default template, `"This example is {}."`. For example, the model sees "This example is The customer is satisfied with the product or service.." rather than the hypothesis sentence alone. The 6/6 result was obtained with this template.

These values demonstrate how candidate-label design can affect zero-shot predictions on the included examples only. They do not establish production accuracy or a statistically reliable benchmark.

Run the evaluation scripts as modules from the project root, so that the `text_classifier` package can be imported:

```bash
python -m examples.evaluate_classifier
python -m examples.evaluate_sentiment
python -m examples.evaluate_sentiment_hypotheses
```

Running a script by file path (for example, `python examples/evaluate_classifier.py`) is not supported and fails with `ModuleNotFoundError: No module named 'text_classifier'`.

## Limitations

- Pipeline scores are not calibrated probabilities. In single-label mode (the default), scores are normalized across the supplied candidate labels and sum to approximately 1. In multi-label mode, each label is scored independently, so the scores do not sum to 1.
- Candidate-label wording and description quality can significantly affect predictions.
- The Hugging Face pipeline does not compare the review with each label directly: it inserts every candidate label into its default hypothesis template, `"This example is {}."`. This project does not change that template, so long or descriptive labels can produce awkward hypothesis sentences.
- The evaluations contain only six manually written examples per experiment and are not reliable production benchmarks.
- CPU inference can be slower than GPU inference.
- The model requires external weights; model-loading or inference may fail without network access or sufficient cached/downloaded model files.
- The model was trained on English-language NLI data (MultiNLI), and this project has only been evaluated on English reviews. Predictions for other languages are not reliable.
- The first real run downloads the model from Hugging Face; the cached model files take approximately 1.6 GB of disk space.
- Loading the model and classifying one review used about 1.7 GB of peak memory (RAM) in the tested CPU environment.
- Long inputs may be truncated: BART supports at most 1,024 token positions, and this limit covers the review and the hypothesis sentence together. When an input is too long, only the review is truncated; the text beyond the limit is dropped without a warning, which can make predictions unreliable.
- Multi-label mode (`--multi-label` or `multi_label=True`) does not apply a threshold or decide automatically which labels apply; users must choose their own threshold.
- The CLI splits every `--labels` value on commas, so a single label that contains a comma (for example, `"Price, value"`) becomes two separate labels.

## Future Improvements

- Add a larger and more diverse evaluation dataset.
- Add performance benchmarking and runtime comparison.
- Add more robust evaluation metrics, such as precision, recall, confusion matrices, and macro or weighted averages.
- Enhance the command-line interface with additional configuration options and more flexible input/output handling.

## Acknowledgements / Third-party References

This project uses third-party models, research, and software. It does not include or redistribute model weights; they are downloaded from Hugging Face at runtime.

- **Model:** [`facebook/bart-large-mnli`](https://huggingface.co/facebook/bart-large-mnli), published by Meta AI (formerly Facebook AI) on Hugging Face. The Hugging Face model card lists the model's license as MIT. That license applies to the model, not to this project's source code.
- **BART:** Lewis et al. (2019). *BART: Denoising Sequence-to-Sequence Pre-training for Natural Language Generation, Translation, and Comprehension.* [arXiv:1910.13461](https://arxiv.org/abs/1910.13461)
- **MultiNLI (training data for the model):** Williams et al. (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference.* [arXiv:1704.05426](https://arxiv.org/abs/1704.05426)
- **NLI-based zero-shot classification:** Yin et al. (2019). *Benchmarking Zero-shot Text Classification: Datasets, Evaluation and Entailment Approach.* [arXiv:1909.00161](https://arxiv.org/abs/1909.00161)
- **Hugging Face Transformers:** the [`transformers`](https://github.com/huggingface/transformers) library provides the zero-shot classification pipeline used for model loading and inference.
