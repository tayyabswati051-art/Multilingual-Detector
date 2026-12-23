# Held-out model evaluation

## Data used

- Held-out rows evaluated: 1,294
- English rows: 647
- Urdu rows: 647
- Saved training rows: 5,176 (not passed to prediction)
- Train/test group overlap: False
- Vectorizer fitting record: training_data_only
- Original pair IDs crossing the boundary: 0
- No original pair_id values cross the train/test boundary; every source pair stayed on one side.

Evaluation loaded the saved vectorizer and classifiers and used transform/predict on held-out rows. It did not fit or retrain any artifact.

## Metrics

| Approach | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| Rule-based baseline | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |

Precision, recall, and F1 are macro averages across English and Urdu. Accuracy is the fraction of all predictions that match the true label. The rule baseline can return mixed or insufficient; evaluation counts those as abstentions, incorrect for accuracy and missed for recall. Confusion matrices include an abstain column.

- **Accuracy:** correct predictions divided by all test examples.
- **Precision:** among predictions of a language, how many truly have that language.
- **Recall:** among examples of a language, how many were found.
- **F1-score:** a combined score that balances precision and recall.
- **Confusion matrix:** counts correct and mistaken predictions; rows are true labels and columns are predicted labels.

## Confusion matrices

The shaded cell contains the number of examples. Diagonal cells are correct predictions.

### Multinomial Naive Bayes

![Multinomial Naive Bayes confusion matrix](confusion_matrix_multinomial_naive_bayes.svg)

### Logistic Regression

![Logistic Regression confusion matrix](confusion_matrix_logistic_regression.svg)

### Rule-based baseline

![Rule-based baseline confusion matrix](confusion_matrix_rule_based_baseline.svg)

## Interpretation limits

These scores describe this held-out portion of CLEU, a text-reuse corpus. They do not establish performance on casual conversation, social media, other domains, or Roman Urdu. The rule-based baseline uses script cues and is not machine learning.
