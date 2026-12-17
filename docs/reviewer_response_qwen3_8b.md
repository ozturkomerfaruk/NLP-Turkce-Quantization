# Hakem yanıtı taslağı: 16 kategori ve 8B model

Bu metin, makalenin ilgili yöntem ve sonuç bölümleri yeni deneyle güncellendikten sonra yanıt mektubuna uyarlanmalıdır. [Tam tablo ve ham puanlar](../results/colab_qwen3_8b/) bu depoda bulunmaktadır.

## Yanıt mektubu için İngilizce taslak

Thank you for highlighting the limited category coverage and the need for a model at a scale where quantization has a clearer practical motivation. We extended the evaluation to all 16 TurBLiMP categories (15,150 distinct minimal pairs) and added Qwen3-8B-Base at a pinned model revision. We scored the same pairs in BF16 and 4-bit bitsandbytes NF4 on an NVIDIA A100 GPU, using identical tokenization and scoring rules within the new comparison. Both full runs and their pair-level checkpoints are archived.

Across all pairs, BF16 and NF4 achieved 64.76% and 65.35% accuracy, respectively, using mean token log probability; with total log probability, the values were 69.52% and 71.03%. The 4-bit condition therefore did not show a uniform accuracy reduction. Category-level changes went in both directions: for mean scoring, NF4 was higher in 11 categories and lower in 5. We report all category-level results and both scoring rules, including pairwise decision changes, rather than relying only on an aggregate.

We also clarified the scope of the conclusion. This extension concerns one 8B model and one 4-bit method. The earlier 1.7B experiments used MLX affine Q4, whereas the new CUDA experiment uses NF4; consequently, differences between those experiments cannot be attributed to model size alone. The 8B results address the requested practical scale and broader category coverage, while further models and quantization methods remain outside the present comparison.

## Makaleye eklenebilecek kısa sonuç paragrafı

To assess whether the findings extend beyond the four selected categories and smaller models, we evaluated Qwen3-8B-Base on all 16 TurBLiMP categories (15,150 distinct minimal pairs) in BF16 and 4-bit NF4. Mean log-probability accuracy was 64.76% in BF16 and 65.35% in NF4; total log-probability accuracy was 69.52% and 71.03%, respectively. The quantized model used less peak allocated GPU memory during scoring (5.79 versus 15.32 GiB), although its accumulated scoring time was longer (42.8 versus 25.4 minutes). Accuracy changes differed by category, so the result does not support a general claim that 4-bit quantization always harms Turkish grammatical judgments. Because this 8B extension uses a different quantizer and backend from the earlier 1.7B experiment, cross-experiment differences should not be read as a controlled model-size effect.

These paragraphs should be placed beside the full 16-category table and the methods described in [the experiment protocol](colab_qwen3_8b.md). Do not use the aggregate alone to claim statistical significance or equivalence.
