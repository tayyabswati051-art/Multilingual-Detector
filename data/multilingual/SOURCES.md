# Multilingual Detector: data sources and label decisions

This file records the sources and label decisions used for the multilingual extension. The CLEU archive and its original English/Urdu labels are retained as one source of the multilingual dataset.

## Included sources

### CLEU

CLEU is the project's existing English/Urdu-script source, with 3,235 pairs.
The Lancaster University source identifies the license as Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 (CC BY-NC-SA 4.0):
https://ucrel.lancs.ac.uk/textreuse/cleu.php
https://doi.org/10.17635/lancaster/researchdata/176
Rows retain their original `pair_id`; `english` becomes `english` and `urdu`
becomes `urdu_script`.

### UCI Roman Urdu Data Set

Official record: https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set
DOI: https://doi.org/10.24432/C58325
The record lists 20,000 instances, Zareen Sharf as creator, 2018 donation, and
CC BY 4.0. The downloaded ZIP was inspected: it contains a headerless CSV with
three fields (comment text, sentiment, and an irregular spillover field).
The actual CSV contains 20,229 rows, not the page's 20,000; 113 blank text
values and one missing text value were found. Sentiment counts are Neutral
8,929, Positive 6,013, Negative 5,286, and one misspelling (`Neative`).
Sentiment labels
are never used as language labels, features, or model targets. The third field
is ignored. The CSV includes Roman Urdu, English-only, and code-switched text,
so the corpus name alone is not used to label each row.

Rows are screened with a documented, conservative phrase/word marker policy
in `src/roman_urdu_data.py`. Roman Urdu rows need multiple Urdu-language
markers. English rows need multiple English cues and no Urdu markers. Mixed
rows need Urdu markers plus English-switch cues, or script mixing. Unclear
rows are excluded. These are weak, rule-guided labels, not independent human
annotations. The corpus is not treated as uniformly Roman Urdu.

### Code-switching Codesaviours dataset

Dataset card and files: https://huggingface.co/datasets/Zainab-Binte-Khalid/code-switching-codesaviours-si26-zainab
The card declares CC BY 4.0 and describes personally collected/manual
annotations. The downloaded CSV was inspected: it has `sentence`, `word`, and
`label` columns, 21,370 word rows and 1,901 distinct sentences. Its observed
labels are URD 13,008, ENG 8,360, and MIX 2. Because the card does not identify all original
collection URLs, that provenance limitation is retained here. Missing word
rows cause the affected sentence to be excluded. Sentence labels are derived
from the complete observed label set: both ENG and URD means `mixed`; URD
without ENG means `roman_urdu`; ENG without URD means `english`. MIX by itself
is not interpreted as an English/Urdu language label.

## Grouping, duplicates, and validation

Every retained CLEU pair stays together. All words from a code-switch sentence
are aggregated before splitting. Identical normalized text with conflicting
labels is excluded. Duplicate texts with a consistent label share one
`split_group_id`, so they cannot leak across training and test sets. Missing,
blank, non-string, and malformed records are excluded and counted in the
generated audit report. Source names and original pair/sentence identifiers
are preserved.

## Not used

Sentiment labels from UCI are not language labels. Other candidate corpora
were not included where access, license scope, or source provenance could not
be verified adequately. No generated examples are used as training data.
