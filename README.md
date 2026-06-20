# Minimal reproduction — arXiv:2601.00814

Cross-lingual ontology alignment via **contextualized vector projections**
(the CIDER-LM method from *Semantic Alignment of Multilingual Knowledge Graphs
via Contextualized Vector Projections*).

## What it does

Smallest configuration that still demonstrates the paper's core claim:

```
verbalize entities -> LaBSE multilingual embeddings -> cosine similarity
   -> Hungarian one-to-one assignment -> threshold filtering -> P/R/F1
```

It aligns a small bilingual (EN/DE) ontology of classes and compares three
methods, reproducing the paper's central result that the verbalized
multilingual-embedding pipeline beats a lexical string-match baseline on
non-cognate cross-lingual labels (e.g. *River*/*Fluss*).

## Run

```bash
bash run.sh
```

Outputs `EVAL.md` and `.openresearch/artifacts/{metrics,predictions}.json`.

- `data/ontology_en_de.json` — bilingual ontology + gold reference alignment
- `align.py` — verbalization, embedding, matching, evaluation
