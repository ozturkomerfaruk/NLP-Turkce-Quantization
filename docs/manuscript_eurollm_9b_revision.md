# Weight Quantization and the Stability of Turkish Grammatical Judgments in EuroLLM-9B

## Abstract

Weight quantization can reduce the memory needed to run a language model, but a similar aggregate benchmark score may conceal changed decisions on individual texts. We evaluated the EuroLLM-9B base model in FP16, LLM.int8, and NF4 configurations on 15,150 cleaned Turkish minimal pairs from all 16 TurBLiMP categories. Each sentence was scored by Mean and Total token log probability. Paired accuracy effects were assessed with grammatical-template cluster-robust intervals, Holm-adjusted tests, and a prespecified ±1 percentage-point equivalence margin for INT8. Relative to FP16, INT8 changed accuracy by −0.19 points under Mean and −0.35 under Total; NF4 changed it by −0.43 and −0.20 points. Adjusted tests detected the INT8 Total and NF4 Mean losses, while INT8 met the aggregate equivalence criterion under both methods. Nevertheless, INT8 changed 309–365 pair preferences and NF4 changed 391–503. Total scoring exceeded Mean accuracy by 7.00–7.39 points, with substantial variation by token length. NF4 category heterogeneity was unestimable under the prespecified omnibus test because several categories had zero observed effect variance. Quantization reduced serialized weight size and peak allocated GPU memory but increased scoring time in the recorded A100 runs. The findings support assessing model substitutions with paired decisions, explicit scoring rules, and task-specific reference judgments rather than aggregate accuracy alone.

Keywords: Weight quantization, Turkish, grammatical judgments, EuroLLM-9B, minimal pairs, measurement validity

## 1. Introduction

Computational social science increasingly relies on natural language processing methods to classify texts and identify topics, attitudes, and other characteristics of written content. Large language models can also be used in these processes to analyze and classify texts and measure features relevant to a particular research question. However, the reliability of the resulting analyses depends on the characteristics of the model and its validation for the intended research task (Grimmer & Stewart, 2013). Running language models locally also introduces technical constraints, particularly regarding storage capacity and memory requirements. Weight quantization addresses these constraints by representing model parameters at lower numerical precision. Nevertheless, it is important to determine whether quantization changes the decisions made by a model and how such changes may affect the reliability of research findings.

This study investigates the effects of weight quantization on Turkish grammatical judgments produced by language models. Its primary objective is to determine the extent to which grammatical preferences are preserved when a model is converted to a lower-precision version and how any resulting changes affect accuracy. Two distinct evaluation criteria are considered. The first concerns whether the quantized model selects the same sentences as its FP16 reference configuration. The second concerns whether these preferences agree with the sentences designated as correct by the benchmark. Agreement between two model configurations does not necessarily indicate that their decisions are correct. Similarly, a decision that differs from the FP16 reference does not always represent an error, as quantization may also correct a previously incorrect preference. Consequently, comparing overall accuracy alone is insufficient. It is also necessary to examine which decisions change, how many new errors are introduced, and how many previous errors are corrected.

Turkish frequently encodes grammatical information in suffixes attached to word stems, including person distinctions in verbal inflection (Senturia, 2025). For example, geldim (“I came”) consists of the verb stem gel- (“come”), the past-tense suffix -di-, and the first-person singular suffix -m. This structure allows relatively small morphological changes to affect grammatical properties such as person, tense, and agreement. Minimal pairs, which consist of sentences differing in a targeted grammatical feature, therefore provide a controlled setting for examining whether language models remain sensitive to such distinctions. This study evaluates all 16 categories in TurBLiMP to examine a wider range of Turkish grammatical constructions.

The study compares the FP16, LLM.int8, and NF4 configurations of the same EuroLLM-9B base model. All three configurations are evaluated on 15,150 cleaned Turkish minimal pairs. Sentence preferences are determined using Mean and Total token log probabilities. The analysis examines overall accuracy, individual decision changes, category-specific effects, token-length patterns, a prespecified ±1 percentage-point equivalence margin for INT8, and descriptive resource use.

The main contribution of this study is an evaluation approach that goes beyond comparing aggregate performance metrics by examining individual decisions made by different numerical-precision configurations of the same language model. This approach makes it possible to distinguish newly introduced errors from corrected errors, assess differences across grammatical categories, and identify variation associated with scoring methods. In doing so, the study provides a reproducible framework for evaluating whether a lower-precision language model can appropriately replace an existing configuration in computational social research. Nevertheless, consistency in grammatical judgments represents only one aspect of a language model's reliability. Applications involving sentiment analysis, political attitudes, or other social-scientific constructs require additional validation using task-specific data, reference judgments, and evaluation criteria.

## 2. Related Work

### 2.1. Reduced Precision and the Evaluation of Model Substitutions

Running large language models locally introduces technical requirements, particularly in terms of storage capacity and memory usage. Weight quantization addresses these constraints by representing learned model parameters using fewer bits. Research on low-precision inference has introduced various techniques that differ in how quantization is applied and which parameters are selected for reduced-precision representation. For example, post-training methods differ in whether they quantize weights alone or both weights and activations, and in how they use calibration data (Zhu et al., 2024). The present study compares two post-training weight quantization configurations of a single model with its FP16 reference. LLM.int8 and NF4 differ in representation and computation settings; their effects are evaluated separately.

Recent work has evaluated post-training quantization on language-specific tasks (Poimanov & Shutov, 2025). Aggregate benchmark scores can obscure quantization effects on the linguistic distinctions relevant to a particular research task. Differences in grammatical structures across languages further highlight the importance of language-specific evaluation. Here, the claims are limited to one EuroLLM-9B model revision, two BitsAndBytes quantization configurations, two scoring methods, and the evaluated benchmark.

### 2.2. Minimal Pairs, Scoring Methods, and Measurement Validity

One approach to evaluating a language model's ability to distinguish grammatical structures is to compare minimal pairs of sentences that differ in a targeted grammatical feature. The BLiMP benchmark applies this approach to English by evaluating model preferences across different grammatical constructions (Warstadt et al., 2020). TurBLiMP applies a similar minimal-pair evaluation framework to Turkish grammatical phenomena (Başar et al., 2025). In such evaluations, the objective is to determine which of two sentences a model considers more probable and whether that preference agrees with the sentence designated as correct by the benchmark. This approach enables grammatical preferences to be evaluated independently of the model's text generation abilities, instruction-following behavior, or explanations of its own decisions.

The scoring method used to compare sentences can directly influence evaluation outcomes. Total log probability is calculated by summing the conditional log probabilities of the tokens in a sentence. However, as the number of tokens increases, the total score may decrease even when the additional tokens have relatively high probabilities. Mean log probability, in contrast, divides the total score by the number of evaluated tokens, allowing comparisons based on average predictability per token. When two sentences contain the same number of tokens, both methods produce the same ranking, apart from possible numerical rounding differences. When token lengths differ, however, the methods may favor different sentences. For this reason, the present study evaluates both Mean and Total scoring methods and examines the extent to which the observed results depend on the selected scoring approach.

In computational social science, measurement validity depends not only on the technical performance of a method but also on how its outputs are interpreted and used within a particular research context (Adcock & Collier, 2001). Comparing model-generated annotations with human judgments provides one approach to validating language model outputs for social research (Gilardi et al., 2023). In the present study, accuracy is evaluated against the reference sentence preferences defined by the TurBLiMP benchmark. By comparing the decisions of FP16 and quantized model configurations on identical sentence pairs, the analysis identifies which preferences change and whether these changes are concentrated in particular grammatical categories. This approach provides evidence about the extent to which a model preserves its decisions on the evaluated grammatical distinctions after quantization. However, such findings do not, by themselves, establish that the models will demonstrate comparable reliability in other social-scientific text analysis tasks. These applications require their own task-specific reference labels, error criteria, and acceptable thresholds for changes in performance.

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

## 5. Results

### 5.1. Overall Accuracy and Paired Decision Changes

All 15,150 pairs passed the provenance, checkpoint, tokenization, score, and decision audit. There were no tied preferences. Table 2 reports pair-weighted and category-weighted accuracy for all three precision configurations and both scoring methods. Under Mean scoring, FP16 accuracy was 86.55%; INT8 and NF4 were lower by 0.19 and 0.43 percentage points, respectively. Under Total scoring, FP16 accuracy was 93.72%; the corresponding changes were −0.35 and −0.20 percentage points. Macro estimates were close to the corresponding micro estimates, but the two measures answer different weighting questions.

**Table 2. Accuracy and paired changes in the full 16-category sample**

| Method | Precision | Micro % | Macro % | Change from FP16, pp | New errors | Corrections | Changed preferences |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean | FP16 | 86.55 | 86.71 | Reference | — | — | — |
| Mean | INT8 | 86.36 | 86.51 | −0.19 | 197 | 168 | 365 |
| Mean | NF4 | 86.13 | 86.28 | −0.43 | 284 | 219 | 503 |
| Total | FP16 | 93.72 | 93.86 | Reference | — | — | — |
| Total | INT8 | 93.37 | 93.51 | −0.35 | 181 | 128 | 309 |
| Total | NF4 | 93.51 | 93.66 | −0.20 | 211 | 180 | 391 |

Source. Audited full-sample score tables. A tie counts as incorrect; none occurred. The change from FP16 is the paired difference in Micro Accuracy. Changed preferences count different three-way pair decisions, irrespective of correctness.

The INT8 preferences agreed with FP16 on 97.59% of pairs under Mean and 97.96% under Total. NF4 agreement was 96.68% and 97.42%, respectively. Thus small net accuracy differences accompanied hundreds of individual preference changes. In the four categories previously evaluated in the 1.7B study, NF4 changed Mean accuracy by −0.60 percentage points and Total accuracy by +0.08 points; in the other 12 categories, the corresponding changes were −0.37 and −0.30 points. These are descriptive subsets from the same benchmark rather than external replications.

The grammatical-template CR2 estimates for INT8−FP16 were −0.19 points under Mean (95% CI [−0.44, +0.06]; Holm-adjusted p = .265) and −0.35 under Total (95% CI [−0.58, −0.12]; adjusted p = .013). For NF4−FP16, the estimates were −0.43 under Mean (95% CI [−0.75, −0.10]; adjusted p = .029) and −0.20 under Total (95% CI [−0.50, +0.09]; adjusted p = .265). Thus the adjusted tests detected an INT8 loss under Total and an NF4 loss under Mean, while the other two precision effects were not detected. Exact McNemar p-values for the four contrasts, in the same order, were .143, .003, .004, and .129; these are unadjusted secondary checks of the error–correction asymmetry.

INT8 met the prespecified ±1.00-point aggregate equivalence criterion under both methods. Its nominal 90% CR2 interval was [−0.40, +0.02] points for Mean (Holm-adjusted TOST p = 2.21 × 10⁻¹⁰) and [−0.54, −0.15] for Total (adjusted p = 2.16 × 10⁻⁸). The independent-pair sensitivity analysis retained the same four detected-versus-undetected precision decisions and both INT8 equivalence decisions. Equivalence of pair-weighted accuracy within this margin does not imply that individual pair preferences agree.

### 5.2. Category-Level Patterns

Accuracy differed substantially across the 16 categories. For example, FP16 Mean accuracy was 36.2% for Passives, 58.6% for Island Effects, and 100.0% for Determiners and Scrambling. The Total scores sometimes changed these category profiles sharply: FP16 Passives accuracy rose to 99.7%, whereas Determiners accuracy fell to 93.4%. These values are agreement rates with benchmark-preferred sentences under particular scoring rules, not direct human acceptability measurements.

The NF4 Mean change ranged from −2.0 points in Ellipsis to +1.0 point in Anaphor Agreement; its Total change ranged from −2.4 points in Determiners to +1.2 points in Island Effects. Descriptive changes for INT8 are retained in the archived category table. Some categories were at or close to ceiling, limiting observable changes in correctness despite potential changes in score margins.

**Table 3. Category accuracy under Mean scoring**

| Category | Pairs | FP16 % | INT8 % | NF4 % |
| --- | ---: | ---: | ---: | ---: |
| Anaphor Agreement | 941 | 90.12 | 90.12 | 91.07 |
| Argument Structure (Ditransitive) | 951 | 93.69 | 93.80 | 94.53 |
| Argument Structure (Transitive) | 835 | 95.45 | 94.37 | 94.85 |
| Binding | 939 | 99.68 | 99.15 | 99.25 |
| Determiners | 963 | 100.00 | 99.90 | 100.00 |
| Ellipsis | 994 | 73.04 | 73.04 | 71.03 |
| Irregular Forms | 948 | 99.89 | 99.68 | 99.68 |
| Island Effects | 986 | 58.62 | 60.04 | 58.92 |
| Nominalization | 945 | 88.47 | 88.78 | 88.15 |
| NPI Licensing | 934 | 77.84 | 77.73 | 77.09 |
| Passives | 946 | 36.15 | 36.36 | 34.67 |
| Quantifiers | 948 | 97.26 | 96.41 | 95.36 |
| Relative Clauses | 976 | 84.73 | 82.17 | 84.84 |
| Scrambling | 942 | 100.00 | 100.00 | 100.00 |
| Subject Agreement | 934 | 92.51 | 92.93 | 91.22 |
| Suspended Affixation | 968 | 99.90 | 99.69 | 99.79 |

Source. Audited full-sample score tables.

**Table 4. Category accuracy under Total scoring**

| Category | Pairs | FP16 % | INT8 % | NF4 % |
| --- | ---: | ---: | ---: | ---: |
| Anaphor Agreement | 941 | 95.01 | 94.26 | 95.11 |
| Argument Structure (Ditransitive) | 951 | 96.64 | 96.85 | 96.95 |
| Argument Structure (Transitive) | 835 | 97.49 | 96.41 | 97.13 |
| Binding | 939 | 98.40 | 97.76 | 98.40 |
| Determiners | 963 | 93.35 | 92.11 | 90.97 |
| Ellipsis | 994 | 73.04 | 73.04 | 71.03 |
| Irregular Forms | 948 | 100.00 | 100.00 | 100.00 |
| Island Effects | 986 | 79.01 | 78.30 | 80.22 |
| Nominalization | 945 | 95.13 | 95.03 | 95.98 |
| NPI Licensing | 934 | 97.00 | 97.22 | 96.57 |
| Passives | 946 | 99.68 | 99.47 | 99.89 |
| Quantifiers | 948 | 99.89 | 99.79 | 99.79 |
| Relative Clauses | 976 | 83.91 | 82.68 | 84.02 |
| Scrambling | 942 | 100.00 | 100.00 | 100.00 |
| Subject Agreement | 934 | 93.58 | 93.90 | 93.36 |
| Suspended Affixation | 968 | 99.69 | 99.38 | 99.17 |

Source. Audited full-sample score tables.

The prespecified 15-contrast HTZ omnibus test of equal NF4 effects across 16 categories was unestimable under both scoring methods. NF4 changed no correctness outcomes in Determiners and Scrambling under Mean and in Irregular Forms and Scrambling under Total, leaving zero variance for those category effects and a singular covariance matrix. Category-specific nominal 95% CR2 intervals can still describe observed effects where variance exists: under Mean, the NF4 effect was −1.90 points in Quantifiers [−3.14, −0.66] and +0.96 in Anaphor Agreement [+0.10, +1.82]; under Total, it was −2.39 in Determiners [−3.90, −0.88] and +1.22 in Island Effects [−0.28, +2.71]. These intervals are unadjusted and do not replace the unestimable omnibus test. Full category estimates and intervals are archived with the analysis outputs.

### 5.3. Scoring Method and Token Length

Total scoring produced higher full-sample accuracy than Mean in all three configurations: the differences were 7.16 points for FP16, 7.00 points for INT8, and 7.39 points for NF4. The scoring methods gave identical rankings for the 7,057 pairs whose alternatives had equal token counts. Among the 4,445 pairs for which the benchmark-preferred sentence was shorter, FP16 Mean accuracy was 68.82%, compared with 96.13% for Total. Among the 3,648 pairs for which it was longer, the corresponding values were 99.67% and 96.13%. This pattern shows why the scoring rule must be stated explicitly; the aggregate advantage of Total does not establish a generally better grammatical judgment method.

The paired grammatical-template CR2 Total−Mean accuracy differences were +7.16 points for FP16 (95% CI [+6.51, +7.81]), +7.00 for INT8 ([+6.36, +7.65]), and +7.39 for NF4 ([+6.70, +8.07]); each Holm-adjusted p-value was below .001. The change in the quantization effect between Total and Mean was −0.16 points for INT8 (95% CI [−0.39, +0.07]; adjusted p = .258) and +0.22 for NF4 ([−0.07, +0.51]; adjusted p = .258). The independent-pair sensitivity analysis retained the same detected-versus-undetected decisions. These are within-model scoring comparisons; they do not establish that Total scoring is generally preferable for all linguistic tasks.

### 5.4. Predicate Sensitivity and Illustrative Decision Changes

The prespecified exploratory screen flagged 48 Nominalization pairs whose annotated critical region matched one of the three selected predicates. After excluding them, the NF4−FP16 effect changed from −0.43 to −0.46 points under Mean and from −0.20 to −0.23 points under Total. The analogous INT8 effects changed from −0.19 to −0.20 and from −0.35 to −0.36 points. The screen therefore did not reverse the full-sample direction of these descriptive contrasts. It does not establish the acceptability of individual alternatives.

The screen comprised 19 pairs annotated with `şaşırdı`, 19 with `tepki gösterdi`, and ten with `inanıyor`. Within these 48 pairs, NF4 changed three Mean and three Total preferences in the `şaşırdı` group, one Mean and no Total preferences in the `tepki gösterdi` group, and none in the `inanıyor` group. INT8 changed one preference under both methods, in the `şaşırdı` group. In `nominalization:0057`, FP16 Mean preferred “Fakat şirketin yatırım kararlarını hızla aldığına çoğu çalışan şaşırdı.” over the benchmark-preferred “Fakat şirketin yatırım kararlarını hızla almasına çoğu çalışan şaşırdı.” (margin −0.026), whereas NF4 favored the benchmark sentence (+0.013). In `nominalization:0893`, FP16 Mean preferred “İlk toplantının ertelendiğine katılımcılar tepki gösterdi.” over the benchmark-preferred “İlk toplantının ertelenmesine katılımcılar tepki gösterdi.” (−0.044), whereas NF4 favored the benchmark sentence (+0.126). These examples describe model preferences relative to supplied labels; discourse-sensitive interpretations require separate human assessment.

Two Subject Agreement pairs illustrate that decision changes can run in both directions. For pair `subject_agreement:0167`, the benchmark-preferred sentence is “Sen ne kadar güzel resim yapıyorsun.” and the alternative is “O ne kadar güzel resim yapıyorsun.” Under Mean scoring, FP16 preferred the benchmark sentence (margin +0.161 log-probability units), whereas NF4 preferred the alternative (−0.061). For pair `subject_agreement:0143`, the benchmark-preferred sentence is “Ben yarın İstanbul'a gideceğim.” and the alternative is “Biz yarın İstanbul'a gideceğim.” FP16 preferred the alternative (−0.106), whereas NF4 preferred the benchmark sentence (+0.178). These are illustrative benchmark-labeled cases, not independent acceptability judgments or estimates of category-wide effect size.

### 5.5. Descriptive Resource Use

Table 5 presents measurements from one sequential run per configuration on the same Colab A100. Serialized model weights occupied 18.30 GB in FP16, 10.21 GB in INT8, and 6.28 GB in NF4. Peak allocated GPU memory fell from 18.35 GB to 10.32 GB and 6.40 GB, respectively. However, synchronized scoring took 1,401 seconds in FP16, 7,123 seconds in INT8, and 2,605 seconds in NF4. Thus lower memory use came with longer measured scoring time in this implementation. These single-run values do not estimate run-to-run variability or generalize to other hardware and kernels.

**Table 5. Single-run resource measurements for EuroLLM-9B**

| Precision | Serialized weights, GB | Peak allocated GPU, GB | Peak process RSS, GB | Scoring time, min | Tokens per second |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 18.30 | 18.35 | 2.57 | 23.35 | 327.92 |
| INT8 | 10.21 | 10.32 | 3.03 | 118.72 | 64.50 |
| NF4 | 6.28 | 6.40 | 3.02 | 43.42 | 176.36 |

Source. Archived Colab resource and checkpoint measurements. GB is decimal 10⁹ bytes. Scoring time excludes model loading, warm-up, weight serialization, and checkpoint writes.

## 6. Discussion

### 6.1. Quantization, Accuracy, and Decision Stability

The paired EuroLLM-9B evaluation shows why aggregate accuracy and individual decision stability must be reported together. The net changes from FP16 are less than one percentage point under both scoring rules, yet INT8 changes 309–365 pair preferences and NF4 changes 391–503. New errors are partly offset by corrections. The cluster-robust tests detected the INT8 loss under Total and the NF4 loss under Mean; the corresponding other-method losses were not detected after adjustment. At the same time, INT8 met the prespecified ±1-point aggregate equivalence criterion under both methods. A model substitution could therefore preserve a headline accuracy rate within an acceptable margin while assigning different labels to particular texts. Whether that is acceptable depends on the research task, the costs of different errors, and the precision required for individual annotations. The equivalence analysis assesses aggregate INT8 accuracy; it does not certify decision-level interchangeability.

The 16-category evaluation also reveals wide baseline differences. Under Mean scoring, FP16 matches the benchmark on every Determiners and Scrambling pair but on only about one third of Passives pairs. These category results should be interpreted as conditional on the benchmark sentences, labels, and scoring rule. They cannot be turned into claims about a model's general linguistic competence or the human acceptability of a specific sentence. The two illustrated Subject Agreement pairs show how NF4 can both introduce and correct a benchmark disagreement, but they are examples selected from the observed transitions rather than representative estimates.

### 6.2. Scoring and Resource Trade-offs

Total scoring yields higher overall benchmark accuracy than Mean scoring in all three precision configurations, while the comparison by relative token length shows that the difference is partly structured by sentence length. The two scores are derived from the same token probabilities and agree on equal-length pairs. Consequently, scoring-rule selection is part of the measurement design, not a harmless implementation detail. For a new application, the rule should be selected using criteria appropriate to that task and fixed before evaluating a model substitution.

The measured weight sizes and GPU allocations make the lower-memory benefit concrete: INT8 and NF4 reduce stored weights and peak allocated GPU memory relative to FP16. In this run, however, both quantized configurations took longer to score the benchmark. The implementation, batch size, kernels, and A100 hardware may all affect this trade-off. The resource results establish what was observed in this single setup; they are insufficient to claim a general speed advantage or penalty.

### 6.3. Implications for Social-Scientific Text Analysis

For social-scientific annotation, the evaluation pattern is transferable: compare the incumbent and replacement configurations on identical texts, specify an independent reference criterion, count new errors and corrections, examine subgroups relevant to the construct, and set an acceptable change margin before inspecting the results. A grammatical minimal-pair benchmark is useful for controlled sensitivity analysis, especially when small Turkish suffix or agreement changes are consequential. It does not validate sentiment, political stance, or other social-scientific measurements. Those uses require their own sampling design, coding scheme, reference judgments, and checks of whether configuration changes alter substantive conclusions.

## 7. Limitations

This experiment evaluates one base-model revision, two BitsAndBytes quantization configurations, one GPU type, and one Turkish minimal-pair benchmark. It cannot separate effects of model scale from architecture, training data, or quantization algorithm by comparing with the earlier 1.7B study. The 16 TurBLiMP categories have unequal retained pair counts and do not reflect the frequency of grammatical constructions in naturally occurring Turkish text. Possible benchmark overlap with the model's pretraining data was not assessed. The four-category subset from the earlier study and the additional 12 categories are drawn from the same benchmark, so the latter are not an external replication sample.

Benchmark-preferred labels were retained for every pair. Some constructions may depend on discourse context, dialect, or semantic interpretation, and the examples were not independently judged by Turkish-language experts. The predicate screen is exploratory and covers only three nominated critical regions. The results therefore measure agreement with the supplied labels under the specified scoring procedure. The source-based clustering is approximate: of 10,440 inferred clusters, 9,075 contain only one pair. Related examples may remain in different clusters, and the cluster-robust and independent-pair analyses address different assumptions about dependence.

The 15-contrast NF4 heterogeneity test across 16 categories was prespecified to be reported as unestimable if its covariance matrix was singular. Several categories showed no within-category variation in the observed NF4 accuracy effect, making that omnibus test rank-deficient. Category estimates and intervals remain descriptive and should not be read as proof of heterogeneous effects. Finally, all resource measurements come from one sequential run per configuration. They do not quantify timing or memory variability across repeated runs, hardware, or inference engines.

## 8. Conclusion

Across 15,150 cleaned pairs in all 16 TurBLiMP categories, EuroLLM-9B's INT8 and NF4 configurations changed relatively few net benchmark-correct decisions compared with FP16, but hundreds of individual sentence preferences changed. Mean and Total scoring also produced markedly different aggregate accuracy and category profiles. Quantization reduced serialized weight size and peak allocated GPU memory in the recorded A100 runs, while scoring took longer. The study supports a paired, decision-level evaluation of model substitutions with a fixed scoring rule, explicit accuracy margins, and task-specific reference judgments. Its results should be used to guide validation of this EuroLLM-9B configuration on the intended downstream task, rather than to assume that aggregate grammatical accuracy transfers to other measurements.

## 9. Research Transparency

### 9.1. Data and Code Availability

The TurBLiMP dataset is publicly available at the repository revision identified in Section 3.1. The study repository contains the cleaned 15,150-pair dataset, code, model and dataset revision identifiers, and analysis scripts. The full score checkpoints and statistical outputs are archived in the study Drive folder and will be deposited with the research materials. Model weights are not redistributed.

### 9.2. Ethics and Consent

This study examines sentences from an existing grammatical benchmark and the scores assigned to them by language models. No human participants were recruited, no participant responses were collected, and no identifiable personal records were analyzed. Ethics-committee approval and participant consent were therefore considered not applicable to this design. No formal ethics-committee approval or exemption was obtained.

### 9.3. AI Use Declaration

OpenAI Codex was used to assist with the development of experimental and analysis code and the preparation of this manuscript revision. The author reviewed the code, analyses, interpretations, and reported results and assumes responsibility for the final manuscript.

### 9.4. Funding and Competing Interests

This research received no specific grant from funding agencies in the public, commercial, or not-for-profit sectors. The author declares no conflicts of interest.

## References

Adcock, R., & Collier, D. (2001). Measurement validity: A shared standard for qualitative and quantitative research. American Political Science Review, 95(3), 529–546. https://doi.org/10.1017/S0003055401003100

Bamyaci, E., Häussler, J., & Kabak, B. (2014). The interaction of animacy and number agreement: An experimental investigation. Lingua, 148, 254–277. https://doi.org/10.1016/j.lingua.2014.06.005

Başar, E., Padovani, F., Jumelet, J., & Bisazza, A. (2025). TurBLiMP: A Turkish benchmark of linguistic minimal pairs (Version 2). arXiv. https://doi.org/10.48550/ARXIV.2506.13487

Gilardi, F., Alizadeh, M., & Kubli, M. (2023). ChatGPT outperforms crowd workers for text-annotation tasks. Proceedings of the National Academy of Sciences, 120(30), e2305016120. https://doi.org/10.1073/pnas.2305016120

Gordon, A. Y., & Salzman, P. (2008). Optimality of the Holm procedure among general step-down multiple testing procedures. Statistics & Probability Letters, 78(13), 1878–1884. https://doi.org/10.1016/j.spl.2008.01.055

Grimmer, J., & Stewart, B. M. (2013). Text as data: The promise and pitfalls of automatic content analysis methods for political texts. Political Analysis, 21(3), 267–297. https://doi.org/10.1093/pan/mps028

Lakens, D. (2017). Equivalence tests: A practical primer for t tests, correlations, and meta-analyses. Social Psychological and Personality Science, 8(4), 355–362. https://doi.org/10.1177/1948550617697177

Martins, P. H., Fernandes, P., Alves, J., Guerreiro, N. M., Rei, R., Alves, D. M., Pombal, J., Farajian, A., Faysse, M., Klimaszewski, M., Colombo, P., Haddow, B., De Souza, J. G. C., Birch, A., & Martins, A. F. T. (2025). EuroLLM: Multilingual language models for Europe. Procedia Computer Science, 255, 53–62. https://doi.org/10.1016/j.procs.2025.02.260

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2), 153–157. https://doi.org/10.1007/BF02295996

Poimanov, D. R., & Shutov, M. S. (2025). Exploring posttraining quantization of large language models: An efficiency evaluation with a focus on Russian-language tasks. Automatic Documentation and Mathematical Linguistics, 59(Suppl. 5), S437–S446. https://doi.org/10.3103/S0005105525701389

Pustejovsky, J. E., & Tipton, E. (2018). Small-sample methods for cluster-robust variance estimation and hypothesis testing in fixed effects models. Journal of Business & Economic Statistics, 36(4), 672–683. https://doi.org/10.1080/07350015.2016.1247004

Senturia, I. (2025). A morphosyntactic analysis of the Turkish inflectional system. Glossa: A Journal of General Linguistics, 10(1), 18721. https://doi.org/10.16995/glossa.18721

Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F., & Bowman, S. R. (2020). BLiMP: The benchmark of linguistic minimal pairs for English. Transactions of the Association for Computational Linguistics, 8, 377–392. https://doi.org/10.1162/tacl_a_00321

Zhu, X., Li, J., Liu, Y., Ma, C., & Wang, W. (2024). A survey on model compression for large language models. Transactions of the Association for Computational Linguistics, 12, 1556–1577. https://doi.org/10.1162/tacl_a_00704
