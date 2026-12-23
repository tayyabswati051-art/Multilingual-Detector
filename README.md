# Multilingual Detector

A Python NLP application that identifies **English**, **Urdu Script**, **Roman Urdu**, and **Mixed English + Urdu** text.

**Live Demo:** [Open Multilingual Detector](https://multilingual-detector-fmc5m3jvds2cvsmj3qmgdx.streamlit.app/)

The project uses one trained machine-learning classifier: **Logistic Regression**. Small language-evidence checks handle clear script or word-marker cases; these checks are rules, not a second machine-learning model.

## Objectives

- Accept text and display a clear language result.
- Demonstrate tokenization, stopword removal, English stemming, lemmatization, and text classification.
- Preserve Urdu script and Roman Urdu spelling during preprocessing.

## Project structure

```text
app.py                         Streamlit application
src/                           Prediction, preprocessing, data, and evaluation code
data/                          Dataset source notes and local input data
models/multilingual/           Saved TF-IDF vectorizer and Logistic Regression model
reports/multilingual/          Held-out evaluation and confusion matrix
tests/                         Unit tests for the application and NLP pipeline
requirements.txt               Python package requirements
```

## Dataset

The prepared four-class dataset contains **18,444 labeled records**:

| Class | Records |
| --- | ---: |
| English | 3,313 |
| Urdu Script | 3,235 |
| Roman Urdu | 9,853 |
| Mixed | 2,043 |

The dataset combines the Cross-Language English-Urdu Corpus (CLEU), the UCI Roman Urdu Data Set, and the Codesaviours code-switching dataset. UCI sentiment labels are not used as language labels. UCI language labels are assigned using documented marker rules; code-switch labels are aggregated from the source word tags. These labels are not all independently human-verified. Source, license, attribution, and labeling details are recorded in `data/multilingual/SOURCES.md` and `data/README.md`.

Processed data files are local and are not committed to GitHub. The repository includes the saved model artifacts needed to run the application.

## NLP preprocessing

The shared pipeline in `src/multilingual_preprocessing.py` is used by the training vectorizer and prediction code:

- Unicode normalization and tokenization handle Latin and Urdu-script text.
- English and Urdu stopword lists are applied to their respective tokens.
- English tokens use NLTK WordNet lemmatization followed by English stemming.
- Roman Urdu and Urdu-script tokens keep their original word forms.
- Character TF-IDF features retain spelling patterns, including Roman Urdu variations.

## Machine-learning model and results

The application uses **Logistic Regression only** as its trained classifier. The model is stored in `models/multilingual/`. TF-IDF is fitted on training text only. A grouped train/test split keeps linked records and normalized duplicate text on the same side.

The saved evaluation in `reports/multilingual/evaluation.json` uses 3,664 held-out records:

| Metric | Score |
| --- | ---: |
| Accuracy | 96.04% |
| Macro precision | 94.94% |
| Macro recall | 93.95% |
| Macro F1 | 94.42% |

Accuracy is the share of all test examples predicted correctly. Macro F1 averages the F1 score across the four classes, giving each class equal weight. The confusion matrix is `reports/multilingual/logistic_regression_confusion_matrix.svg`.

These scores describe the saved Logistic Regression classifier on the held-out test set. They are not a separate end-to-end score for the app's rule-based checks and input validation. The train and test sets share source families, so the results do not prove performance on entirely unseen sources.

## Install and run

Use Python and the packages in `requirements.txt`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet
streamlit run app.py
```

To run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

The app loads the saved model and does not train it at startup.

## Limitations and assignment scope

Roman Urdu has many spelling variations. Some dataset labels use documented marker-based curation rather than independent human annotation. The Codesaviours source has incomplete upstream collection details. Mixed-language text can be difficult to label consistently, and very short or unclear input may require more context.

The assignment PDF lists **Language Detection (English vs Urdu)** as a project topic. This implementation extends that topic to four classes. The PDF also says a different relevant topic requires prior instructor approval; confirm that the four-class extension is acceptable to the instructor.

## References

Dataset sources and attribution details: `data/README.md` and `data/multilingual/SOURCES.md`. Tools used include Python, NLTK, scikit-learn, pandas, and Streamlit.
