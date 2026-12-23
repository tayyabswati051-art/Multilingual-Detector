# Dataset record

## Source and license

- **Name:** Cross-Language English-Urdu Corpus (CLEU)
- **Maintainer:** UCREL & NLPT, Lancaster University
- **Official page:** https://ucrel.lancs.ac.uk/textreuse/cleu.php
- **Permanent record:** https://doi.org/10.17635/lancaster/researchdata/176
- **Published size:** 3,235 English-Urdu sentence/passage pairs.
- **Published pair categories:** near copy 751; paraphrased copy 1,751; independently written 733.
- **License on the official page:** CC BY-NC-SA 4.0.
- **Attribution:** cite the corpus and retain its license notice. The official page currently displays its publication reference as "Publication under review"; check the current citation text before publishing.

The official page was checked on 2026-12-01. The archive was downloaded from that page. Its ZIP contains `corpus-final.xml` (2,502,935 uncompressed bytes) and a macOS metadata directory entry. The XML is UTF-8. Only the XML corpus file is processed. The original archive is at `data/raw/CLEU.zip` and is ignored by Git.

## Archive structure and labels

The XML root is `CLEU_Corpus`. It contains 6,470 passage elements named `r` or `v`. Each element has an `id` and `classification` attribute plus passage text. An Urdu ID has a `P` marker after its numeric article ID; removing that marker gives the corresponding English passage ID. The parser stores the language-specific ID in `record_id` and the shared ID in `pair_id`.

The XML category codes are `P`, `V`, and `I`. The official page names the categories but does not explain these XML abbreviations. The project maps P to paraphrased copy, V to near copy, and I to independently written because counts in the archive match the official counts exactly after counting both languages: P = 3,502 rows (1,751 pairs), V = 1,502 rows (751 pairs), and I = 1,466 rows (733 pairs). This mapping is an inference from the count match, not an XML codebook supplied by Lancaster.

## Validation results

The validated CSV has 6,470 rows: 3,235 English and 3,235 Urdu, with 3,235 unique pair IDs and both language records for each pair. No rows were missing or blank, no record IDs repeated, and no Urdu-labeled row lacked Arabic-derived script. There are 409 repeated passage strings within a language. Those rows are retained because they have different source record IDs and may have different pair/category context. Exact repeated source records (same record ID) are removed by validation.

The output file `data/processed/cleu_labeled.csv` has these columns:

- `pair_id` - original shared English/Urdu pair ID.
- `record_id` - original language-specific XML ID.
- `language` - `english` or `urdu`, inferred from the ID marker.
- `category` - descriptive text-reuse category.
- `text` - passage text with surrounding whitespace collapsed.
- `split_group_id` - connected group for future data splitting. Both sides of each pair stay together. Pairs with identical NFKC-normalized text in the same language are also linked.

## Preprocessing and validation decisions

1. Read only `corpus-final.xml` from the ZIP; do not extract or process the macOS metadata entry.
2. Parse UTF-8 XML directly, preserving the source text and original IDs.
3. Infer language using the observed `P` marker in IDs. Do not infer that a script heuristic is a machine-learning model.
4. Map only the observed P, V, and I category codes, using the count-based mapping described above.
5. Collapse repeated whitespace around/in passage text. Skip records with malformed IDs, missing/unknown categories, blank text, or no Urdu-script character when labeled Urdu. None of these checks removed rows in the inspected archive.
6. Remove duplicate source records by `record_id`. Keep repeated text under different IDs and link the corresponding pairs through `split_group_id` to prevent exact repeated text from crossing a future train/test boundary.
7. A future train/test split must use `split_group_id`; fit preprocessing/vectorization only on training data and reserve the test data for final evaluation.

Preprocessing functions and explicit stopword lists are documented in `src/preprocessing.py`. Unit-test strings are synthetic examples for checking code behavior, not model training data or evidence of performance.
