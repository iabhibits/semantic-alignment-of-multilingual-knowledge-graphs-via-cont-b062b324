---
repo: "iabhibits/semantic-alignment-of-multilingual-knowledge-graphs-via-cont-b062b324"
cpu: "cpu5g"
vcpus: 8
---

The core claim reproduces: contextual multilingual embeddings of verbalized ontology entities align cross-lingual classes far better than lexical string matching. On an EN-DE OAEI-MultiFarm-style set the full CIDER-LM pipeline reaches F1 0.89 versus 0.32 for string matching. The paper's component-ablation ordering (Table II) does NOT reproduce at this small scale. No public code exists for the paper, so the pipeline was reimplemented from the method description. CPU-only, ~2 minutes per run, ~$0.03 per run.

## At a glance

| | This reproduction | Full replication (paper) |
|---|---|---|
| Scope | EN-DE, core claim + ablation | OAEI-2022 MultiFarm, all language pairs |
| Dataset | 29+29 synthetic classes, 25 gold | Full MultiFarm ontologies (hundreds of entities) |
| Encoder | LaBSE (and distiluse) | LaBSE / XLM-R, fine-tuned |
| Reasoner | subclass enrichment in Python | Java HermiT over OWL |
| Hardware | 1x cpu5g (8 vCPU) | 1 GPU for fine-tuning |
| Compute time | ~2 min/run, 13 runs | days (data + fine-tune + eval) |
| Cost | ~$0.40 total | not estimated |
| Outcome | core claim reproduced; ablation partial | F1 0.71 EN-DE |

## What was run

```bash
bash run.sh
```

- Encoder: `sentence-transformers/LaBSE` (round 1), `distiluse-base-multilingual-cased-v2` (round 2).
- Dataset: `data/build_ontology.py` generates `data/ontology_en_de_hard.json`, a bilingual class ontology with the difficulty traits the paper's error analysis names: near-synonym distractors, structural divergence, lexical gaps, metadata sparsity.
- Pipeline (`align.py`): verbalize entities, embed, cosine similarity, type-constraint masking, Hungarian one-to-one assignment, mutual top-k, threshold filter, then P/R/F1 versus the reference alignment.
- Each component is a flag in `config.json`. Ablations flip one flag on a branch, so every run executes the same `bash run.sh` over different config.

This is a fair test of the central mechanism: the same verbalize-embed-match-filter chain on a cross-lingual class-matching task with a lexical baseline as the floor.

## Results

| Claim | Paper value | Measured | Verdict |
|---|---|---|---|
| Embeddings beat lexical matching | CIDER-LM 0.71 vs String 0.40 (EN-DE) | 0.89 vs 0.32 | reproduced |
| High recall from contextual embeddings | 0.78 recall | 0.92 recall | reproduced |
| Verbalization is the top contributor | -0.14 to -0.18 F1 when removed | +0.02 F1 when removed | failed |
| Fine-tuning contributes | -0.11 F1 when removed | 0.00 F1 when removed | failed |
| HermiT reasoning contributes | -0.04 F1 when removed | 0.00 F1 when removed | failed |

![Precision/Recall/F1: string-match baseline vs full CIDER-LM pipeline.](images/baseline_vs_cider.png)

![Component ablation F1 (LaBSE). Removing components barely moves F1.](images/ablation_f1.png)

- The main claim is robust. String matching collapses to recall 0.24 because half the gold pairs are non-cognates (Hospital/Krankenhaus, River/Fluss). The encoder recovers them with cosine scores 0.88 to 0.95.
- The ablation is flat. Zero-shot LaBSE already scores 0.88, so verbalization, fine-tuning, and reasoning have no headroom.
- Swapping in a weaker encoder (round 2) gave an identical ablation, confirming the flatness is dataset-bound, not encoder-bound.
- All 4 false positives are the planted near-synonym distractors (College/Hochschule, Clinic/Klinik, Stream/Bach, Journalist/Journalist), matching the paper's "near-synonym confusion" failure mode.

## What had to change

- No released code. The paper links no repository, so `align.py`, the verbalization templates, the matching, and the ablation flags were written from the method description.
- HermiT replaced by Python subclass enrichment. The paper uses the Java HermiT OWL reasoner. The reproduction appends the inferred superclass to the verbalization, which is the effect reasoning provides without a JVM.
- OAEI MultiFarm replaced by a synthetic EN-DE set. The real benchmark requires an external ontology download. The synthetic set encodes the paper's stated difficulty traits to keep the run self-contained.
- **`ImportError: Please install datasets to use this function`** during `model.fit`. Cause: recent `sentence-transformers` routes `.fit()` through the `datasets` library. Fix: add `datasets` to `requirements.txt`.
- Fine-tuning trains on half the gold pairs only, held out from a single test split, to avoid memorizing the full evaluation alignment.

## Path to full replication

- Download OAEI-2022 MultiFarm ontologies (24 language pairs) and parse RDF/OWL: ~1 day of data work, no GPU.
- Run real HermiT over each ontology for axiom materialization: CPU, hours.
- Fine-tune LaBSE / XLM-R per the paper with proper train/test ontology splits: ~1 GPU, hours per pair.
- Evaluate all pairs and aggregate: CPU.
- Estimated total: low tens of GPU-hours plus a day of CPU data work. Dollar range not estimated without the real data sizes.

## Caveats

- The synthetic dataset is small (25 gold pairs) and clean, which is why the ablation does not separate components. The paper's ablation effects appear at MultiFarm scale with genuinely ambiguous and sparse entities.
- Verbalization quality here is high (hand-written comments). Real ontologies have sparser metadata, where verbalization should matter more.
- Absolute F1 (0.89) is not comparable to the paper's 0.71; different dataset, different difficulty.
- Only the EN-DE direction is tested. The paper covers many language pairs.
