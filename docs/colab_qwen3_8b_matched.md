# Matched Qwen3-8B-Base and EuroLLM-9B evaluation

Use [the matched Colab notebook](../notebooks/qwen3_8b_matched_colab.ipynb) on an A100 runtime. It embeds the pinned 15,150-pair TurBLiMP manifest, original four-category cohort and archived EuroLLM-9B inputs. The notebook starts with execution disabled. Select the runtime, run the setup cells, and enable the execution flag before running the three validated pilots.

The Qwen3-8B-Base FP16, LLM.int8 and NF4 runs use one pinned upstream model revision and the same datasets and scoring protocol as the EuroLLM-9B main experiment. Results and verified checkpoints persist in the configured Drive output directory. The final archive includes the new per-pair checkpoints, provenance, analyses and manuscript tables, with the older EuroLLM results anchored to commit 9f55f4bf11fdcc0c41623c992b84abfc31ddc60d.

The corresponding notebook sections first analyze Qwen3-8B-Base and then join its results with the archived EuroLLM-9B pair inputs. The older 1,000/2,662 split is reproduced within the 3,662 original four-category pairs, and a separate full-sample analysis covers all 16 categories. The earlier Qwen3 BF16/NF4 exploration remains documented in [its own run record](colab_qwen3_8b.md).

Colab assigned an A100-SXM4 80 GB to the matched Qwen run. The archived EuroLLM used an A100 40 GB. Within-model timing and memory are descriptive, and any cross-model resource comparison must disclose the GPU variant.

The [verified results](../results/qwen3_8b_matched/) include the whole checkpoint archive and the comparison tables. The analysis cell installs the archived R scripts, which calculate CR2 and HTZ without allocating a matrix over all cluster pairs. The results were checked against clubSandwich 0.7.1 on reference cases.
