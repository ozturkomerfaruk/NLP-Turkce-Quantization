# TurBLiMP manuscript tables

Deltas compare each quantized configuration with its own model's FP16 reference. The cross-model contrast is the Qwen3-8B delta minus the EuroLLM-9B delta on matched pairs.

## Overall accuracy and decision changes

| Model | Precision | Score | n | Accuracy % | Δ pp | Preference changes | New errors | Corrections |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EuroLLM-9B | fp16 | mean | 15150 | 86.55 | — | — | — | — |
| EuroLLM-9B | fp16 | total | 15150 | 93.72 | — | — | — | — |
| EuroLLM-9B | int8 | mean | 15150 | 86.36 | -0.19 | 365 | 197 | 168 |
| EuroLLM-9B | int8 | total | 15150 | 93.37 | -0.35 | 309 | 181 | 128 |
| EuroLLM-9B | nf4 | mean | 15150 | 86.13 | -0.43 | 503 | 284 | 219 |
| EuroLLM-9B | nf4 | total | 15150 | 93.51 | -0.20 | 391 | 211 | 180 |
| Qwen3-8B-Base | fp16 | mean | 15150 | 64.58 | — | — | — | — |
| Qwen3-8B-Base | fp16 | total | 15150 | 69.52 | — | — | — | — |
| Qwen3-8B-Base | int8 | mean | 15150 | 62.01 | -2.57 | 2524 | 1457 | 1067 |
| Qwen3-8B-Base | int8 | total | 15150 | 68.01 | -1.51 | 2433 | 1331 | 1102 |
| Qwen3-8B-Base | nf4 | mean | 15150 | 64.92 | 0.34 | 1940 | 944 | 996 |
| Qwen3-8B-Base | nf4 | total | 15150 | 70.56 | 1.04 | 1843 | 843 | 1000 |

## Within-model precision effects and INT8 equivalence

| Model | Precision | Score | Test family | Δ pp | Interval pp | Holm p | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EuroLLM-9B | int8 | mean | precision_effects | -0.19 | -0.44 to 0.06 | 0.265 | difference_not_detected |
| EuroLLM-9B | int8 | mean | int8_equivalence | -0.19 | -0.40 to 0.02 | 2.21e-10 | equivalent |
| EuroLLM-9B | int8 | total | precision_effects | -0.35 | -0.58 to -0.12 | 0.0127 | difference_detected |
| EuroLLM-9B | int8 | total | int8_equivalence | -0.35 | -0.54 to -0.15 | 2.16e-08 | equivalent |
| EuroLLM-9B | nf4 | mean | precision_effects | -0.43 | -0.75 to -0.10 | 0.0285 | difference_detected |
| EuroLLM-9B | nf4 | total | precision_effects | -0.20 | -0.50 to 0.09 | 0.265 | difference_not_detected |
| Qwen3-8B-Base | int8 | mean | precision_effects | -2.57 | -3.26 to -1.89 | 1.02e-12 | difference_detected |
| Qwen3-8B-Base | int8 | mean | int8_equivalence | -2.57 | -3.15 to -2.00 | 1 | equivalence_not_demonstrated |
| Qwen3-8B-Base | int8 | total | precision_effects | -1.51 | -2.20 to -0.82 | 5.86e-05 | difference_detected |
| Qwen3-8B-Base | int8 | total | int8_equivalence | -1.51 | -2.09 to -0.93 | 1 | equivalence_not_demonstrated |
| Qwen3-8B-Base | nf4 | mean | precision_effects | 0.34 | -0.28 to 0.97 | 0.281 | difference_not_detected |
| Qwen3-8B-Base | nf4 | total | precision_effects | 1.04 | 0.40 to 1.67 | 0.00265 | difference_detected |

Intervals are 95% for the precision effects and 90% for the prespecified ±1 pp INT8 TOST.

## Cross-model precision-effect contrasts

| Precision | Score | Euro Δ pp | Qwen Δ pp | Qwen − Euro pp | 95% CI pp | Holm p | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| int8 | mean | -0.19 | -2.57 | -2.38 | -3.12 to -1.65 | 9.4e-10 | difference_detected |
| int8 | total | -0.35 | -1.51 | -1.16 | -1.89 to -0.43 | 0.00372 | difference_detected |
| nf4 | mean | -0.43 | 0.34 | 0.77 | 0.08 to 1.47 | 0.0295 | difference_detected |
| nf4 | total | -0.20 | 1.04 | 1.24 | 0.54 to 1.94 | 0.00158 | difference_detected |

## Descriptive resources

| Model | Precision | Weights GB | Peak GPU GB | Peak CPU GB | Scoring min | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- |
| EuroLLM-9B | fp16 | 18.30 | 18.35 | 2.57 | 23.35 | 327.92 |
| EuroLLM-9B | int8 | 10.21 | 10.32 | 3.03 | 118.72 | 64.50 |
| EuroLLM-9B | nf4 | 6.28 | 6.40 | 3.02 | 43.42 | 176.36 |
| Qwen3-8B-Base | fp16 | 16.38 | 16.45 | 2.67 | 25.51 | 349.60 |
| Qwen3-8B-Base | int8 | 9.44 | 9.58 | 2.72 | 104.17 | 85.61 |
| Qwen3-8B-Base | nf4 | 6.07 | 6.20 | 3.13 | 43.67 | 204.23 |

Archived and new software matched for PyTorch: True; listed Python packages: True. Compare memory and time within each model as descriptive single-run measurements. Token counts differ by model; scoring time excludes loading, warm-up, weight serialization and checkpoint writes. GB uses 10⁹ bytes.

## Category accuracy (%)

### EuroLLM-9B

| Category | n | FP16 Mean | FP16 Total | INT8 Mean | INT8 Total | NF4 Mean | NF4 Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subject_agreement | 934 | 92.51 | 93.58 | 92.93 | 93.90 | 91.22 | 93.36 |
| argument_structure_transitive | 835 | 95.45 | 97.49 | 94.37 | 96.41 | 94.85 | 97.13 |
| nominalization | 945 | 88.47 | 95.13 | 88.78 | 95.03 | 88.15 | 95.98 |
| irregular_forms | 948 | 99.89 | 100.00 | 99.68 | 100.00 | 99.68 | 100.00 |
| anaphor_agreement | 941 | 90.12 | 95.01 | 90.12 | 94.26 | 91.07 | 95.11 |
| argument_structure_ditransitive | 951 | 93.69 | 96.64 | 93.80 | 96.85 | 94.53 | 96.95 |
| binding | 939 | 99.68 | 98.40 | 99.15 | 97.76 | 99.25 | 98.40 |
| determiners | 963 | 100.00 | 93.35 | 99.90 | 92.11 | 100.00 | 90.97 |
| ellipsis | 994 | 73.04 | 73.04 | 73.04 | 73.04 | 71.03 | 71.03 |
| island_effects | 986 | 58.62 | 79.01 | 60.04 | 78.30 | 58.92 | 80.22 |
| npi_licensing | 934 | 77.84 | 97.00 | 77.73 | 97.22 | 77.09 | 96.57 |
| passives | 946 | 36.15 | 99.68 | 36.36 | 99.47 | 34.67 | 99.89 |
| quantifiers | 948 | 97.26 | 99.89 | 96.41 | 99.79 | 95.36 | 99.79 |
| relative_clauses | 976 | 84.73 | 83.91 | 82.17 | 82.68 | 84.84 | 84.02 |
| scrambling | 942 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| suspended_affixation | 968 | 99.90 | 99.69 | 99.69 | 99.38 | 99.79 | 99.17 |

### Qwen3-8B-Base

| Category | n | FP16 Mean | FP16 Total | INT8 Mean | INT8 Total | NF4 Mean | NF4 Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subject_agreement | 934 | 72.70 | 60.60 | 67.24 | 56.32 | 69.91 | 58.89 |
| argument_structure_transitive | 835 | 53.29 | 50.54 | 51.14 | 49.34 | 54.01 | 50.90 |
| nominalization | 945 | 70.69 | 77.35 | 64.02 | 71.01 | 69.74 | 74.07 |
| irregular_forms | 948 | 98.00 | 98.00 | 90.30 | 90.19 | 98.10 | 98.10 |
| anaphor_agreement | 941 | 55.47 | 52.92 | 56.85 | 53.67 | 59.94 | 59.19 |
| argument_structure_ditransitive | 951 | 59.10 | 60.46 | 56.89 | 59.10 | 55.52 | 58.36 |
| binding | 939 | 22.04 | 19.49 | 25.99 | 23.00 | 25.35 | 22.15 |
| determiners | 963 | 97.61 | 38.73 | 88.37 | 39.67 | 99.27 | 47.25 |
| ellipsis | 994 | 37.42 | 37.42 | 36.32 | 36.32 | 34.10 | 34.10 |
| island_effects | 986 | 46.55 | 95.03 | 48.48 | 95.13 | 49.29 | 95.84 |
| npi_licensing | 934 | 73.55 | 94.00 | 68.84 | 93.68 | 74.20 | 94.97 |
| passives | 946 | 17.97 | 99.89 | 18.82 | 99.68 | 18.39 | 99.79 |
| quantifiers | 948 | 80.70 | 99.79 | 72.89 | 99.05 | 78.59 | 99.79 |
| relative_clauses | 976 | 55.23 | 55.64 | 56.76 | 56.15 | 57.58 | 57.58 |
| scrambling | 942 | 93.52 | 92.57 | 91.51 | 90.98 | 95.33 | 95.01 |
| suspended_affixation | 968 | 99.07 | 78.82 | 97.11 | 73.76 | 99.17 | 81.82 |

## Supplementary analyses

CSV files include category intervals, HTZ heterogeneity tests, template and independent-pair analyses, exact McNemar tests, token-length strata, predicate exclusions, previous-four and new-twelve subsets, and cross-model decision overlap.
