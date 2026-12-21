# Matched Qwen3-8B-Base results

Qwen3-8B-Base was evaluated in FP16, LLM.int8, and NF4 on the same 15,150 cleaned pairs from all 16 TurBLiMP categories as EuroLLM-9B. The paired comparisons use each model's own FP16 reference. The original four-category cohort and its 1,000/2,662 split are also analyzed.

- [Full verified archive](qwen3_8b_matched_manuscript_bundle.zip) contains all 456 full-run checkpoints, all three pilots, runtime and score records, statistical tables, and reproduction scripts.
- [Comparison tables](manuscript_tables.md) report accuracy, preference changes, equivalence tests, matched contrasts, and resource measurements.
- [Colab notebook](../../notebooks/qwen3_8b_matched_colab.ipynb) includes the verified memory-efficient CR2 and HTZ implementation. Scalar, omnibus, and Subject Agreement results were checked against clubSandwich 0.7.1.

The archived EuroLLM-9B reference is pinned to commit `9f55f4bf11fdcc0c41623c992b84abfc31ddc60d`. Qwen3-8B-Base was pinned to revision `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`. Qwen ran on an A100-SXM4 80 GB. EuroLLM ran on an A100 40 GB. Resource results are descriptive within each model.

Archive SHA-256 `e7048c0327de62efb59f83eebd6f09ed586a28f3e78602da21392e839e96fdaa`.
