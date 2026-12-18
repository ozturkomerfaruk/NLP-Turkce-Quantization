# Working manuscript revision: EuroLLM-9B

This is a results-free drafting file. It replaces the original manuscript's Sections 3 and 4 after the new experiment is complete and audited. It is not a report of EuroLLM-9B findings. The previous 1.7B results must not be copied into new result tables.

## Proposed title

Weight Quantization and the Stability of Turkish Grammatical Judgments in EuroLLM-9B

## 3. Data and Task

### 3.1. Categories and Pair Construction

The publicly available TurBLiMP benchmark (Başar et al., 2025) was obtained from the project repository at revision `297de13fb7a0ce524fe32e8b175c6b5255d66960`. All 16 grammatical categories were included. Each source CSV contained 1,000 ordered sentence pairs, yielding 16,000 source records. Leading and trailing whitespace was removed from both alternatives. Records with a missing sentence or identical alternatives were excluded, and exact duplicate ordered pairs were removed while preserving the first occurrence and its linguistic metadata. This procedure excluded 20 invalid records, ten each from Anaphor Agreement and Quantifiers, and 830 within-category duplicates. No identical ordered pair occurred across categories. The resulting benchmark contains 15,150 unique valid pairs. Source CSV checksums, the cleaned dataset checksum, category counts, and original pair identifiers are recorded in the dataset manifest.

The four categories evaluated in the earlier 1.7B study account for 3,662 of these pairs. The other 12 categories account for 11,488 pairs. These subsets are identified for descriptive analysis, but they originate from the same benchmark and do not constitute an independent external validation set. Category sizes differ after cleaning; therefore, both pair-weighted and category-weighted accuracy are reported.


**Table 1. TurBLiMP pair counts after cleaning**

| Category | Source rows | Invalid | Exact duplicates | Retained |
| --- | ---: | ---: | ---: | ---: |
| Subject Agreement | 1,000 | 0 | 66 | 934 |
| Argument Structure Transitive | 1,000 | 0 | 165 | 835 |
| Nominalization | 1,000 | 0 | 55 | 945 |
| Irregular Forms | 1,000 | 0 | 52 | 948 |
| Anaphor Agreement | 1,000 | 10 | 49 | 941 |
| Argument Structure Ditransitive | 1,000 | 0 | 49 | 951 |
| Binding | 1,000 | 0 | 61 | 939 |
| Determiners | 1,000 | 0 | 37 | 963 |
| Ellipsis | 1,000 | 0 | 6 | 994 |
| Island Effects | 1,000 | 0 | 14 | 986 |
| Npi Licensing | 1,000 | 0 | 66 | 934 |
| Passives | 1,000 | 0 | 54 | 946 |
| Quantifiers | 1,000 | 10 | 42 | 948 |
| Relative Clauses | 1,000 | 0 | 24 | 976 |
| Scrambling | 1,000 | 0 | 58 | 942 |
| Suspended Affixation | 1,000 | 0 | 32 | 968 |
| **Total** | **16,000** | **20** | **830** | **15,150** |

### 3.2. Benchmark Outcome and Analysis Samples

Each pair contains a benchmark-preferred sentence and a minimally different alternative. The outcome is whether a model assigns a strictly higher score to the preferred sentence. A tie counts as incorrect and is separately recorded. Original TurBLiMP labels are retained even for potentially context-dependent constructions. Accordingly, accuracy measures agreement with benchmark labels, not an independent assessment of grammatical acceptability.

The primary analysis uses all 15,150 pairs. Micro Accuracy gives every pair equal weight. Macro Accuracy is the unweighted mean of the 16 category accuracies. All inferential contrasts use pair-weighted outcomes. Category-specific estimates and the earlier four-category and newly included 12-category subsets are reported descriptively.

## 4. Methods

### 4.1. Model Configurations and Provenance

The experiment evaluates the base, rather than instruction-tuned, version of EuroLLM-9B (`utter-project/EuroLLM-9B`) at Hugging Face revision `86235dc27d03d13efe2dede31fcfdd54e0c77000`. According to its model card, the model has approximately 9.154 billion parameters and supports Turkish among 35 languages. The same source revision is loaded for three inference-only configurations: FP16, BitsAndBytes LLM.int8 with an outlier threshold of 6, and BitsAndBytes NF4 with double quantization and FP16 computation. These settings differ from the affine MLX quantization used in the earlier 1.7B experiments, so cross-study differences cannot isolate model scale. The comparisons in this study are paired within EuroLLM-9B, with FP16 as the reference.

The model revision, quantization settings, tokenizer BOS and EOS identifiers, software versions, Git commit, and checksums of serialized weight files are recorded. No model fine-tuning is performed. Colab's A100 GPU is used for model inference. The original weights are downloaded to Colab from the gated Hugging Face repository after the account's access conditions have been accepted.

### 4.2. Sentence Scoring

Each sentence is scored independently at a sentence batch size of one. Automatic insertion of special tokens is disabled. The tokenizer's BOS token is explicitly prepended as context for predicting the first sentence token but excluded from the score; no EOS token is appended. The observed token log probabilities are selected from FP32 log-softmax values. Their sum gives the Total score, and dividing by the number of scored sentence tokens gives the Mean score. Both scores come from one forward pass per sentence. For each pair, the preference margin is the benchmark-preferred sentence's score minus the alternative's score. A positive margin is correct, a negative margin is incorrect, and a zero margin is a tie. Token ID sequences are saved and required to match across the three precision configurations.

### 4.3. Paired Outcomes and Runtime Checks

For each pair, precision level, and scoring method, the analysis records the correctness indicator, tie status, and three-way preference decision. Comparing a quantized configuration with FP16 identifies stable correct decisions, stable incorrect decisions, newly introduced errors, corrected errors, and changed preferences. The pair-level correctness difference is −1 for a new error, +1 for a correction, and 0 when correctness is unchanged. Its mean multiplied by 100 is the net accuracy effect in percentage points. Accuracy changes and preference changes are reported separately, since a tied score can affect these counts differently.

The pilot evaluates two pairs from each of the 16 categories before full scoring. Full scoring uses atomic 100-pair checkpoints, giving 152 chunks per precision configuration. An interrupted run verifies completed chunks and resumes at the first missing chunk. The final audit checks the expected 15,150 ordered pair identifiers, dataset checksum, source revision, finite scores, decision consistency, equal-length Mean–Total ranking consistency, and identical tokenization across precisions. Statistical analysis begins only after all three full runs pass this audit.

### 4.4. Statistical Inference

The analysis protocol was specified before EuroLLM-9B results were examined but was informed by the prior 1.7B study, so it is not a blind preregistration. Pairs are grouped into approximate grammatical-template clusters based on their category and normalized sentence stems after matching leading discourse words have been removed. Scalar accuracy contrasts use CR2 cluster-robust covariance estimates with Satterthwaite degrees of freedom and nominal 95% confidence intervals (Pustejovsky & Tipton, 2018). An independent-pair sensitivity analysis treats each pair as its own cluster. Exact McNemar tests compare new errors with corrections.

The ±1.00 percentage-point equivalence margin from the earlier study is retained for INT8 versus FP16. Two one-sided tests (TOST) use nominal 90% confidence intervals, and equivalence conclusions use Holm-adjusted p-values below .05. The effect of NF4 across all 16 categories is tested using an HTZ Wald test of 15 equality contrasts. Singular or otherwise invalid covariance estimates are reported as unestimable. Holm families are prespecified as four precision effects, two INT8 equivalence tests, two NF4 category heterogeneity tests, and five scoring-method comparisons. The planned family size is retained when a test is unestimable. The exact software versions and session information are saved with the results.

### 4.5. Resource Measurement and Linguistic Sensitivity

Resource measurements include the byte count of model weights actually serialized from each loaded configuration, model memory footprint, peak CUDA allocated and reserved memory, sampled peak process RSS, model loading time, and total scoring time. Scoring time sums CUDA-synchronized processing intervals and excludes model loading, warm-up, weight serialization, and checkpoint writes. All three configurations use the same A100 GPU type, sentence batch size, and 15,150-pair input. Since each configuration is run once and sequentially, resource comparisons are descriptive.

An exploratory sensitivity screen flags Nominalization pairs whose source `critical_region` exactly matches `şaşırdı`, `tepki gösterdi`, or `inanıyor`. The benchmark labels and all pairs remain in the primary analysis. Accuracy effects are compared descriptively with the flagged pairs included and excluded. Illustrative decision changes may be discussed as linguistic hypotheses; no independent human acceptability judgments are implied.

## Result and discussion gate

Sections 5–8 and the Abstract require the audited score files and statistical tables. Every numeric result, equivalence claim, category interpretation, and resource ratio will be derived from those files. The final article will describe the earlier 1.7B work only if it is clearly separated as prior evaluation; it will not pool its MLX-affine results with the new BitsAndBytes comparisons.
