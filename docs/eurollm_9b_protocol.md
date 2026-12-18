# EuroLLM-9B, 16-category TurBLiMP protocol

Status: fixed before any EuroLLM-9B results have been observed. The design draws on the existing 1.7B manuscript and is therefore not a blind preregistration. The Qwen3-8B Colab results are outside this study.

## Sources and experimental units

- Base model: [`utter-project/EuroLLM-9B`](https://huggingface.co/utter-project/EuroLLM-9B), revision `86235dc27d03d13efe2dede31fcfdd54e0c77000`. It is distinct from the Instruct model. Its gated files require the user's accepted access conditions and `HF_TOKEN` in Colab Secrets. The model card describes 9.154B parameters, including embeddings and LM head; the simple 9B-based storage estimates in the pasted plan are only approximations.
- TurBLiMP source revision: `297de13fb7a0ce524fe32e8b175c6b5255d66960`. Use the checked-in `data/full_16/turblimp_16.jsonl` and `manifest.json`, SHA-256 `2980f7da1ec292c53a08b222dbf60cb9e72fb815af97c1b525d42709efc5ad64`. The 16 source CSVs have 16,000 rows. The frozen cleaning procedure leaves 15,150 unique valid ordered pairs: 20 invalid rows (10 each in Anaphor Agreement and Quantifiers) and 830 within-category duplicates are excluded. There are no duplicate ordered pairs across categories. The existing four-category subset contains 3,662 pairs; the other 12 categories contain 11,488 pairs. These are benchmark subsets, not independent external validation.
- A pair is the analysis unit. The TurBLiMP preferred and alternative labels stay fixed. Ties are incorrect and reported separately. A category-weighted macro accuracy accompanies pair-weighted micro accuracy. Hypothesis tests concern pair-weighted effects.

## GPU runs

Run on one Colab A100, sequentially: FP16 reference, BitsAndBytes LLM.int8 (`llm_int8_threshold=6`), and BitsAndBytes NF4 (`bnb_4bit_use_double_quant=True`, FP16 compute). These are three configurations of the same pinned model. No fine-tuning. The LLM.int8 path retains outlier computation at higher precision; it is not a pure integer model. The prior 1.7B MLX affine results are not pooled with these BitsAndBytes results. [BitsAndBytes documentation](https://huggingface.co/docs/transformers/quantization/bitsandbytes).

For every sentence, disable automatic special tokens, prepend the tokenizer BOS as context, score all sentence tokens but not BOS, append no EOS, cast logits to FP32 for log-softmax, and save the sum and per-token mean from the same forward pass. Save token IDs to check identity across precisions. A positive preferred-minus-alternative margin is correct. The pilot uses two pairs per category. Full runs use 100-pair atomic checkpoints, with 152 chunks per precision and 45,450 pair evaluations in all. Results and model metadata persist on Drive.

Record the actual serialized weight files' byte counts and SHA-256 digests; do not use the downloaded BF16 source size as the size of a quantized model. Record model memory footprint, peak CUDA allocated and reserved bytes, sampled peak process RSS, loading time, and scoring time. Exclude model loading, warm-up, weight serialization, and checkpoint writes from scoring time. A single sequential run per precision supports descriptive resource comparisons only. Record installed software versions and the cloned Git commit. GPU runs cannot be certified before the user's model access is enabled and the Colab cells have run.

## Analyses from saved scores

1. For Mean and Total separately, report micro and macro accuracy and category accuracy for all three precisions, plus int8-minus-FP16 and NF4-minus-FP16 effects in percentage points.
2. Report stable correct, stable incorrect, new errors, corrections, changed preferences, agreement, and ties. The exact McNemar test uses new errors and corrections.
3. Use the manuscript's category plus normalized-stem cluster rule, CR2 covariance, Satterthwaite degrees of freedom, nominal 95% intervals, and one-cluster-per-pair sensitivity analysis. Report cluster sizes and singleton counts.
4. For int8, conduct TOST with ±1 percentage point bounds, nominal 90% intervals, and Holm-adjusted decisions at α=.05. The equivalence family has two tests, one per scoring method.
5. For NF4 category effect heterogeneity, use a 16-category model and 15 equality contrasts with an HTZ Wald test. A singular or invalid covariance is *unestimable*. The family has two tests, one per method.
6. Other Holm families: four precision effects and five scoring comparisons. Retain planned family sizes when a test is unestimable. The two dependence assumptions are reported separately, with the template clusters primary.
7. Describe shorter, equal, and longer preferred-sentence token groups; confirm Mean and Total rankings match at equal length. Describe the Nominalization predicate screen for `şaşırdı`, `tepki gösterdi`, and `inanıyor` with and without flagged pairs. Interpret example sentences only as exploratory without human assessment.

## Manuscript revision gate

Revise the manuscript's Abstract, Sections 1–9, tables, and figures only after all three full runs pass the checkpoint audit and the R analysis completes. Do not carry forward 1.7B numerical findings as 9B findings. Retain the prior 1.7B work only as clearly labeled background if it serves the final article. The new claim is an *intra-model* FP16-versus-quantized comparison; differences across 1.7B and 9B cannot isolate model scale because the quantization implementation and compute platform also differ.
