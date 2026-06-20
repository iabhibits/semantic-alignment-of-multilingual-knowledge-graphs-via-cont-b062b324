# Reproduction — arXiv:2601.00814 (CIDER-LM)

Cross-lingual ontology alignment via **contextualized vector projections**, from
*Semantic Alignment of Multilingual Knowledge Graphs via Contextualized Vector
Projections*. The paper ships no public code; this repo reimplements the method
end to end from the paper's description.

## Pipeline

```
ontology ingestion
  -> HermiT-style subclass reasoning enrichment   (config: hermit_reasoning)
  -> natural-language verbalization               (config: verbalization)
  -> contrastive fine-tuning of the encoder       (config: fine_tuning)
  -> multilingual embeddings (LaBSE) + cosine similarity
  -> type/domain constraint masking               (config: type_constraints)
  -> Hungarian one-to-one assignment
  -> mutual top-k confirmation                    (config: mutual_top_k)
  -> threshold filtering
  -> Precision / Recall / F1 vs. reference alignment
```

Each component is a flag in `config.json`. Component ablations flip one flag,
so every experiment runs the same command over different config.

## Run

```bash
bash run.sh
```

Installs deps, builds the dataset, runs the configured pipeline, writes
`EVAL.md`, and renders charts into `images/`.

## Headline result

Contextual multilingual embeddings beat lexical string matching on the
cross-lingual class-matching task:

![baseline vs CIDER-LM](images/baseline_vs_cider.png)

| Method | Precision | Recall | F1 |
|---|---|---|---|
| String Match (baseline) | 0.50 | 0.24 | 0.32 |
| **CIDER-LM (Full, LaBSE)** | **0.85** | **0.92** | **0.89** |

The component ablation is flat at this small scale (a strong encoder saturates
the easy gold pairs); see `report/report.md` for the full analysis.

![ablation F1](images/ablation_f1.png)

## Layout

| Path | What |
|---|---|
| `align.py` | verbalization, embedding, fine-tuning, matching, evaluation |
| `config.json` | component flags + encoder/threshold settings |
| `data/build_ontology.py` | generates the OAEI-MultiFarm-style EN/DE ontology |
| `make_charts.py` | renders the result charts from `results.json` |
| `report/report.md` | full reproduction report |
| `images/` | result charts |
