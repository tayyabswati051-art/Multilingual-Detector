# Multilingual Detector

A Python NLP application that detects **English**, **Urdu Script**, **Roman Urdu**, and **Mixed English + Roman Urdu** text. It demonstrates basic text preprocessing and uses Logistic Regression as its active machine-learning classifier.

**Assignment scope:** The supplied PDF lists *Language Detection (English vs Urdu)* as a project topic. The four-class implementation extends that topic with Roman Urdu and Mixed text. The PDF permits other relevant project topics subject to prior instructor approval, so confirm this extension with the instructor before final submission.

## Objectives

- Accept text and return a readable language prediction.
- Demonstrate tokenization, stopword removal, English stemming and lemmatization, and text classification.
- Preserve Urdu script and Roman Urdu spelling during preprocessing.

## Project structure

```text
app.py                         Streamlit application
src/                           Preprocessing, prediction, data, training, and evaluation code
data/                          Original and processed datasets plus source notes
models/roman_urdu_v1_clean_eval/ Active four-class vectorizer and Logistic Regression model
reports/roman_urdu_v1_clean_eval/ Active held-out evaluation and confusion matrix
tests/                         Unit tests for preprocessing, data, prediction, and training
requirements.txt               Python package requirements
```

The original English/Urdu pipeline and the earlier Roman Urdu V1 files are retained as historical project work. The Streamlit app uses only the clean-evaluation four-class model directory above.

## Dataset

The locally prepared dataset is `data/processed/roman_urdu_v1_clean_eval/clean_labeled.csv`. It contains 18,444 labeled records. Dataset files are not committed to this repository; the source and labeling notes are documented below and in `data/roman_urdu_v1/SOURCES.md`.



| Class | Records |
| --- | ---: |
| English | 3,313 |
| Urdu Script | 3,235 |
| Roman Urdu | 9,853 |
| Mixed | 2,043 |

During preparation, 79 normalized-text groups had conflicting labels. Their connected components were excluded without guessing or changing labels, removing 158 records. The saved grouped split has 14,780 training records and 3,664 held-out test records. Dataset preparation outputs are local; the repository contains source notes rather than the processed CSV files.

The project combines CLEU English/Urdu pairs, the UCI Roman Urdu Data Set, and a Codesaviours code-switching dataset. The UCI sentiment field is not used as a language label. UCI labels were assigned using documented language-marker rules; code-switch labels were aggregated from the source's word tags. These are not all individually human-verified labels. The UCI source declares CC BY 4.0; the Codesaviours dataset card declares CC BY 4.0; CLEU requires attribution and states CC BY-NC-SA 4.0. See the source notes for provenance limits and required attribution. Public availability does not replace checking the upstream terms before reuse.

## NLP preprocessing

The shared preprocessing in `src/roman_urdu_preprocessing.py` is used by the training vectorizer and the active prediction pipeline:

- Unicode normalization, whitespace cleanup, and tokenization handle Latin and Urdu-script text.
- English and Urdu stopword lists are applied to their respective tokens.
- English tokens use NLTK WordNet lemmatization followed by English stemming.
- Roman Urdu spelling is retained; English stemming and lemmatization are not applied to Roman Urdu or Urdu-script tokens.
- Character features retain normalized text patterns that can help represent Roman Urdu spelling variation.

WordNet is a separate NLTK data download. The setup steps below install it into the project's virtual environment.

## Logistic Regression and evaluation

`src/clean_eval.py` trains Logistic Regression using the saved clean-evaluation dataset and fixed split. TF-IDF is fitted on training text only. `GroupShuffleSplit` was used to select the split from 256 candidate splits with random seed 42. Groups connect existing `split_group_id` records, CLEU pair IDs, and identical nonempty keys from `normalize_text()`. This keeps linked records together and prevents normalized-text overlap across the split.

The application uses one machine-learning classifier: Logistic Regression. Its saved evaluation in `reports/roman_urdu_v1_clean_eval/evaluation.json` uses the 3,664 held-out records:

| Metric | Score |
| --- | ---: |
| Accuracy | 0.9604 (96.04%) |
| Macro precision | 0.9494 (94.94%) |
| Macro recall | 0.9395 (93.95%) |
| Macro F1 | 0.9442 (94.42%) |

The confusion matrix is saved as `logistic_regression_confusion_matrix.svg`. These metrics describe the saved Logistic Regression classifier on this test set. The application can return an earlier result from its explicit language-evidence rules or input checks, so these scores are not a separate end-to-end evaluation of every application path. Training and test records share source families; the result does not establish generalization to entirely unseen sources.

## Install and run

Use Python and the existing project requirements. No specific Python version is declared in the project configuration.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
.venv\Scripts\python.exe -m nltk.downloader -d .venv\nltk_data wordnet
streamlit run app.py
```

To run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

The app loads the saved model artifacts and does not train models when it starts. Re-running training or evaluation requires downloading/preparing the documented datasets first; the processed dataset files are not included in this repository.

## Limitations and references

Roman Urdu uses Latin letters and has many spelling variants. Its dataset labels include marker-based curation, and the code-switch source has incomplete upstream collection provenance. Mixed text can be difficult to label consistently. Short or ambiguous input may request more context. Model probabilities are estimates, not guarantees.

Dataset references and source details: `data/README.md` and `data/roman_urdu_v1/SOURCES.md`. Historical experiment files remain in their original folders for project history; they are not used by the application. The active application uses Logistic Regression as its only machine-learning classifier.


