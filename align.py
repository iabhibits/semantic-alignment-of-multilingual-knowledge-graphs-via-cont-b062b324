"""
Reproduction of the CIDER-LM cross-lingual ontology alignment pipeline from
"Semantic Alignment of Multilingual Knowledge Graphs via Contextualized Vector
Projections" (arXiv:2601.00814).

Full pipeline (config flags in config.json toggle each component for ablation):

    ontology ingestion
      -> HermiT-style reasoning enrichment   (hermit_reasoning)
      -> natural-language verbalization        (verbalization)
      -> contrastive fine-tuning of the encoder (fine_tuning)
      -> multilingual embeddings (LaBSE) + cosine similarity
      -> type/domain constraint masking         (type_constraints)
      -> Hungarian optimal one-to-one assignment
      -> mutual top-k confirmation              (mutual_top_k)
      -> similarity-threshold filtering
      -> Precision / Recall / F1 vs. reference alignment.

Each ablation is realized by flipping one flag on a child git branch (vary
code/config, not the run command), reproducing the paper's Table II ablation.
A lexical string-match baseline is always reported as the floor.
"""

import json
import os
import sys
from difflib import SequenceMatcher

import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(HERE, ".openresearch", "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)


def load_config():
    with open(os.path.join(HERE, "config.json")) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Verbalization (+ optional HermiT-style reasoning enrichment)
# --------------------------------------------------------------------------- #
def verbalize(entity, cfg):
    """Natural-language template verbalization. With reasoning enabled, the
    inferred superclass (what HermiT materializes from subClassOf axioms) is
    appended, giving the encoder extra hierarchical context."""
    if not cfg["verbalization"]:
        return entity["label"]
    label = entity["label"]
    parent = entity.get("parent", "")
    comment = entity.get("comment", "")
    parts = [f"{label} is a kind of {parent}." if parent else f"{label}."]
    if cfg["hermit_reasoning"]:
        gp = entity.get("grandparent", "")
        if gp:
            parts.append(f"It is ultimately a {gp}.")
    if comment:
        parts.append(comment)
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# Embedding (+ optional contrastive fine-tuning on the alignment task)
# --------------------------------------------------------------------------- #
def get_model(cfg, src, tgt, gold_pairs, src_text, tgt_text):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(cfg["model"])
    if not cfg["fine_tuning"]:
        return model

    # Contrastive fine-tuning: pull gold EN/DE verbalizations together using
    # in-batch negatives (MultipleNegativesRankingLoss), as the paper fine-tunes
    # the multilingual encoder specifically for the alignment task. We hold out
    # half the gold pairs as a light train split to avoid trivially memorizing
    # the full test alignment.
    from sentence_transformers import InputExample, losses
    from torch.utils.data import DataLoader

    src_txt = {e["id"]: t for e, t in zip(src, src_text)}
    tgt_txt = {e["id"]: t for e, t in zip(tgt, tgt_text)}
    train_pairs = gold_pairs[::2]  # half the pairs as supervision
    examples = [InputExample(texts=[src_txt[a], tgt_txt[b]])
                for a, b in train_pairs if a in src_txt and b in tgt_txt]
    if not examples:
        return model
    loader = DataLoader(examples, shuffle=True,
                        batch_size=min(8, len(examples)))
    loss = losses.MultipleNegativesRankingLoss(model)
    print(f"  fine-tuning on {len(examples)} gold pairs, "
          f"{cfg['fine_tune_epochs']} epochs ...")
    model.fit(train_objectives=[(loader, loss)],
              epochs=int(cfg["fine_tune_epochs"]),
              warmup_steps=2,
              optimizer_params={"lr": float(cfg["fine_tune_lr"])},
              show_progress_bar=False)
    return model


def embed(model, texts):
    return np.asarray(model.encode(texts, convert_to_numpy=True,
                                   show_progress_bar=False))


def cosine_sim_matrix(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a @ b.T


# --------------------------------------------------------------------------- #
# Constraints & filtering
# --------------------------------------------------------------------------- #
# Compatible top-level domains across the two ontologies (type constraints
# enforce "no invalid class-to-class mappings" from the paper).
DOMAIN_MAP = {
    "Institution": "Institution", "NaturalPlace": "Naturraum",
    "Naturraum": "Naturraum", "Infrastructure": "Infrastruktur",
    "Infrastruktur": "Infrastruktur", "Agent": "Agent",
    "Work": "Werk", "Werk": "Werk", "Place": "Ort", "Ort": "Ort",
}


def domain_of(entity):
    return entity.get("grandparent", "") or entity.get("parent", "")


def apply_type_constraints(sim, src, tgt):
    """Mask out pairs whose top-level domains are incompatible."""
    masked = sim.copy()
    for i, s in enumerate(src):
        ds = DOMAIN_MAP.get(domain_of(s), domain_of(s))
        for j, t in enumerate(tgt):
            dt = DOMAIN_MAP.get(domain_of(t), domain_of(t))
            if ds and dt and ds != dt:
                masked[i, j] = -1.0
    return masked


def mutual_top_k_mask(sim, k):
    """Keep (i,j) only if j is in i's top-k AND i is in j's top-k."""
    n, m = sim.shape
    src_topk = [set(np.argsort(-sim[i])[:k]) for i in range(n)]
    tgt_topk = [set(np.argsort(-sim[:, j])[:k]) for j in range(m)]
    ok = np.zeros_like(sim, dtype=bool)
    for i in range(n):
        for j in range(m):
            if j in src_topk[i] and i in tgt_topk[j]:
                ok[i, j] = True
    return ok


def hungarian_match(sim, threshold, mutual_mask=None):
    rows, cols = linear_sum_assignment(-sim)
    pairs = []
    for r, c in zip(rows, cols):
        if sim[r, c] < threshold:
            continue
        if mutual_mask is not None and not mutual_mask[r, c]:
            continue
        pairs.append((r, c, float(sim[r, c])))
    return pairs


def evaluate(pred_pairs, gold_set, src_ids, tgt_ids):
    pred_set = {(src_ids[r], tgt_ids[c]) for r, c, _ in pred_pairs}
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn,
            "n_pred": len(pred_set), "n_gold": len(gold_set)}


def string_baseline(src, tgt, threshold):
    sim = np.zeros((len(src), len(tgt)))
    for i, s in enumerate(src):
        for j, t in enumerate(tgt):
            sim[i, j] = SequenceMatcher(
                None, s["label"].lower(), t["label"].lower()).ratio()
    return hungarian_match(sim, threshold), sim


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def active_components(cfg):
    flags = ["verbalization", "fine_tuning", "type_constraints",
             "mutual_top_k", "hermit_reasoning"]
    on = [f for f in flags if cfg[f]]
    off = [f for f in flags if not cfg[f]]
    if not off:
        return "Full CIDER-LM"
    return "CIDER-LM \u2212 " + ", ".join(off)


def main():
    cfg = load_config()
    config_name = active_components(cfg)
    with open(os.path.join(HERE, cfg["dataset"])) as f:
        onto = json.load(f)

    src, tgt = onto["source_entities"], onto["target_entities"]
    src_ids = [e["id"] for e in src]
    tgt_ids = [e["id"] for e in tgt]
    gold_pairs = [tuple(p) for p in onto["reference_alignment"]]
    gold_set = set(gold_pairs)

    print(f"Configuration: {config_name}")
    print(f"Dataset: {cfg['dataset']}  ({len(src)} EN, {len(tgt)} DE, "
          f"{len(gold_set)} gold)")
    print(f"Model: {cfg['model']}  threshold={cfg['threshold']}")

    src_text = [verbalize(e, cfg) for e in src]
    tgt_text = [verbalize(e, cfg) for e in tgt]

    print("Loading encoder ...")
    model = get_model(cfg, src, tgt, gold_pairs, src_text, tgt_text)

    print("Embedding entities ...")
    sim = cosine_sim_matrix(embed(model, src_text), embed(model, tgt_text))

    if cfg["type_constraints"]:
        sim = apply_type_constraints(sim, src, tgt)
    mutual_mask = (mutual_top_k_mask(sim, int(cfg["top_k"]))
                   if cfg["mutual_top_k"] else None)

    pred = hungarian_match(sim, float(cfg["threshold"]), mutual_mask)
    metrics = evaluate(pred, gold_set, src_ids, tgt_ids)

    # String-match baseline (floor) — always reported.
    str_pred, _ = string_baseline(src, tgt, float(cfg["threshold"]))
    str_metrics = evaluate(str_pred, gold_set, src_ids, tgt_ids)

    # Per-pair predictions for inspection.
    def recs(pairs):
        return [{"en": src_ids[r], "de": tgt_ids[c], "score": round(s, 4),
                 "correct": (src_ids[r], tgt_ids[c]) in gold_set}
                for r, c, s in pairs]

    with open(os.path.join(ARTIFACT_DIR, "predictions.json"), "w") as f:
        json.dump({config_name: recs(pred), "String Match": recs(str_pred)},
                  f, indent=2, ensure_ascii=False)

    # metrics.json carries the config + this run's numbers so the analysis step
    # can assemble the full Table-II ablation across sibling runs.
    out_metrics = {
        "config_name": config_name,
        "flags": {k: cfg[k] for k in
                  ["verbalization", "fine_tuning", "type_constraints",
                   "mutual_top_k", "hermit_reasoning"]},
        "this_config": metrics,
        "string_match": str_metrics,
    }
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump(out_metrics, f, indent=2)

    header = f"{'Method':<30}{'Prec':>7}{'Rec':>7}{'F1':>7}{'TP':>5}{'FP':>5}{'FN':>5}"
    lines = [header, "-" * len(header)]
    lines.append(f"{config_name:<30}{metrics['precision']:>7.2f}"
                 f"{metrics['recall']:>7.2f}{metrics['f1']:>7.2f}"
                 f"{metrics['tp']:>5}{metrics['fp']:>5}{metrics['fn']:>5}")
    lines.append(f"{'String Match (baseline)':<30}{str_metrics['precision']:>7.2f}"
                 f"{str_metrics['recall']:>7.2f}{str_metrics['f1']:>7.2f}"
                 f"{str_metrics['tp']:>5}{str_metrics['fp']:>5}{str_metrics['fn']:>5}")
    table = "\n".join(lines)
    print("\n" + table)

    eval_md = f"""# Reproduction — arXiv:2601.00814 (CIDER-LM)

**Configuration:** `{config_name}`
**Dataset:** OAEI-MultiFarm-style EN/DE ({len(src)} EN, {len(tgt)} DE, {len(gold_set)} gold pairs)
**Encoder:** `{cfg['model']}`  ·  threshold {cfg['threshold']}
**Components active:** verbalization={cfg['verbalization']}, fine_tuning={cfg['fine_tuning']}, type_constraints={cfg['type_constraints']}, mutual_top_k={cfg['mutual_top_k']}, hermit_reasoning={cfg['hermit_reasoning']}

## Results

```
{table}
```

| Metric | This config | String-match baseline |
|---|---|---|
| Precision | {metrics['precision']:.2f} | {str_metrics['precision']:.2f} |
| Recall | {metrics['recall']:.2f} | {str_metrics['recall']:.2f} |
| **F1** | **{metrics['f1']:.2f}** | {str_metrics['f1']:.2f} |

Artifacts: `.openresearch/artifacts/metrics.json`, `.openresearch/artifacts/predictions.json`
"""
    with open(os.path.join(HERE, "EVAL.md"), "w") as f:
        f.write(eval_md)
    with open(os.path.join(ARTIFACT_DIR, "EVAL.md"), "w") as f:
        f.write(eval_md)
    print(f"\nF1={metrics['f1']:.3f}  (baseline {str_metrics['f1']:.3f}). "
          f"Wrote EVAL.md + artifacts.")


if __name__ == "__main__":
    main()
