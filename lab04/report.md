# Lab 4: Data pipeline and quality

## Goal
Build a data pipeline for UCI Adult that is reproducible and does not leak test data.

**Problem definition.** The task is to predict whether a person earns more than 50K dollars a year from 14 census features: 6 numeric and 8 categorical. It is a binary classification problem, and only 23.9% of people are in the positive class. A model that always answers "no" would already reach about 76% accuracy, so F1 is reported together with accuracy. Two constraints apply. No statistic may be learned from the test rows, and one command must rebuild the same processed data, confirmed by a hash. The data is from 1994 and contains sensitive attributes, so the model is for coursework only and must not be used for decisions about people.

## Method
One command runs everything: `python lab04/src/pipeline.py`

1. **Ingest:** 48,842 rows and 15 columns, not modified.
2. **Validate:** types, ranges, missing values, duplicates. Report only, nothing dropped.
3. **Split** 70/30, stratified, before any cleaning.
4. **Clean:** drop exact duplicates from train only, clip numeric features to the train 1st/99th percentiles, impute with the train median or mode. Test rows get the same transformation but none are removed.
5. **Derive** `capital_net` and `hours_per_age`.
6. **Save** the transformer, config and SHA256.

## Results

| Check | Found |
|---|---|
| Type violations | 0 |
| Range violations (age, hours, gain, loss) | 0 |
| Missing: workclass / occupation / native-country | 2,799 / 2,809 / 857 |
| Exact duplicate rows | 52 in the full data; 24 removed from train |
| Same features, different income label | 5 groups, 10 rows |
| 50 random rows against the data dictionary | 0 flagged |

OpenML already delivers `?` as null, so both are counted as missing. The 50 rows were checked with rules (ranges, husband/wife against sex and marital status, gain and loss together, degree against age) and are saved in `results/label_review_50_rows.csv`.

| Features | Accuracy | F1 |
|---|---|---|
| Original | 0.8540 | 0.6601 |
| With derived features | **0.8578** | **0.6696** |

Train has 34,165 rows, test 14,653, with 107 columns after encoding.

SHA256: `747c94920b2e081762cf61d5b30b7b849dc3f94505c2875e5b18d33426b2f46a`

See also the [data card](data_card.md).

## Conclusions
1. The data is clean in types and ranges. Its real problem is missing values, and workclass and occupation are missing in nearly the same number of rows.
2. Two simple derived features helped a little: 0.4 points of accuracy and almost 1 point of F1.
3. Splitting first is what prevents leakage, because every median, mode and percentile then comes from train only. The hash makes it easy to confirm that a rerun gives the same data.
