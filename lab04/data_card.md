# Data card: UCI Adult (Census Income)

| | |
|---|---|
| Source | Becker and Kohavi, UCI Machine Learning Repository, loaded from OpenML (`adult`, version 2, ID 1590) |
| Origin | 1994 US Census database |
| License | CC BY 4.0 (UCI) |
| Size | 48,842 rows, 14 features + income label |
| Positive class (>50K) | 23.9% |
| Missing | workclass 2,799, occupation 2,809, native-country 857 |
| Processed data | 34,165 train and 14,653 test rows, 107 columns |
| SHA256 | `747c94920b2e081762cf61d5b30b7b849dc3f94505c2875e5b18d33426b2f46a` |

**Known biases.** The data is from one country and one year, and 50K dollars in 1994 is worth far more today. Men and white people are over-represented, and high income is less frequent for women and for some racial groups. A model will learn these patterns. Missing values are filled with the most common category, which favours the majority.

**Privacy.** There are no names, but age, occupation, race, sex and country together could help identify someone. `fnlwgt` is a census sampling weight, not a personal attribute.

**Suitable use.** Teaching, pipeline testing and fairness analysis. Not for hiring, credit or any decision about real people.
