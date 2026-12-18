# EuroLLM-9B TurBLiMP results

The Colab notebook evaluated `utter-project/EuroLLM-9B` at revision
`86235dc27d03d13efe2dede31fcfdd54e0c77000` on the 15,150-pair,
16-category dataset with SHA256
`2980f7da1ec292c53a08b222dbf60cb9e72fb815af97c1b525d42709efc5ad64`.
FP16, LLM.int8, and NF4 each completed 152 full checkpoints. The audit accepted
all 15,150 pairs in 10,440 approximate template clusters.

The `statistical_analysis/` directory contains the audited pair input, accuracy,
decision-transition, token-length, predicate, resource, category-interval, and
cluster-robust test tables, plus environment and R session details.
`results.zip` contains those 14 analysis files, all 456 full checkpoints and
their three environment files, and the three pilot checkpoints and environment
files: 479 files total. Its SHA256 is
`4a6d90059628fc2e1f7224b3caaacf1a85ad273f4c351c11a407e1fc07b758ef`.
The zip was tested after download. Model weights are not included.

The Colab notebook is at
<https://colab.research.google.com/drive/18EevC9hDItQuB2t8SBrddCvV5njeB9MC>.
The complete manuscript source is `docs/manuscript_eurollm_9b_revision.md`;
`scripts/build_eurollm_manuscript_revision.py` renders the desktop DOCX from
that source and the original manuscript styles.
