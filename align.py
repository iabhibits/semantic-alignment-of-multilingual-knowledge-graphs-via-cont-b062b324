"""
Minimal reproduction of the cross-lingual ontology alignment pipeline from
"Semantic Alignment of Multilingual Knowledge Graphs via Contextualized Vector
Projections" (arXiv:2601.00814), the CIDER-LM method.

Core mechanism reproduced end to end:
    verbalize ontology entities (natural-language templates)
      -> embed with a multilingual sentence transformer (LaBSE)
      -> cosine-similarity matrix between EN and DE entities
      -> Hungarian algorithm for optimal one-to-one assignment
      -> similarity-threshold filtering
      -> Precision / Recall / F1 vs. the reference alignment.

Central claim under test: the contextual-embedding pipeline aligns
cross-lingual entities far better than a lexical (string-match) baseline,
which fails when labels are not cognates (e.g. River vs. Fluss).
"""

import json
import os
import sys
from difflib import SequenceMatcher

import numpy as np
from scipy.optimize import linear_sum_assignment

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            ".openresearch", "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

# Similarity threshold for confidence filtering (paper retains only
# high-confidence matches above a threshold).
THRESHOLD = float(os.environ.get("ALIGN_THRESHOLD", "0.55"))
MODEL_NAME = os.environ.get("ALIGN_MODEL", "sentence-transformers/LaBSE")


def verbalize(entity):
    """Natural-language template verbalization of an ontology entity.

    Mirrors the paper's template: 'A [label] is a [parent class] which is
    [attribute/comment].' Uses label, parent class, and comment so the
    embedding captures semantic context rather than just the surface label.
    """
    label = entity["label"]
    parent = entity.get("parent", "")
    comment = entity.get("comment", "")
    parts = [f"{label} is a kind of {parent}." if parent else f"{label}."]
    if comment:
        parts.append(comment)
    return " ".join(parts)


def cosine_sim_matrix(a, b):
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    return a @ b.T


def hungarian_match(sim, threshold):
    """Optimal one-to-one assignment via the Hungarian algorithm, then keep
    only pairs whose similarity exceeds the confidence threshold."""
    # linear_sum_assignment minimizes cost -> negate similarity.
    rows, cols = linear_sum_assignment(-sim)
    pairs = []
    for r, c in zip(rows, cols):
        if sim[r, c] >= threshold:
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
    """Lexical baseline: align by best label-string similarity (Levenshtein-
    style ratio) + Hungarian assignment. This is the paper's 'String Match'
    baseline and is expected to fail on non-cognate cross-lingual labels."""
    sim = np.zeros((len(src), len(tgt)))
    for i, s in enumerate(src):
        for j, t in enumerate(tgt):
            sim[i, j] = SequenceMatcher(
                None, s["label"].lower(), t["label"].lower()).ratio()
    return hungarian_match(sim, threshold)


def embed(texts):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL_NAME)
    return np.asarray(model.encode(texts, convert_to_numpy=True,
                                   show_progress_bar=False,
                                   normalize_embeddings=False))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "data", "ontology_en_de.json")) as f:
        onto = json.load(f)

    src = onto["source_entities"]
    tgt = onto["target_entities"]
    src_ids = [e["id"] for e in src]
    tgt_ids = [e["id"] for e in tgt]
    gold_set = {(a, b) for a, b in onto["reference_alignment"]}

    src_text = [verbalize(e) for e in src]
    tgt_text = [verbalize(e) for e in tgt]

    print(f"Loaded ontology: {len(src)} EN entities, {len(tgt)} DE entities, "
          f"{len(gold_set)} gold pairs.")
    print(f"Model: {MODEL_NAME}  |  threshold: {THRESHOLD}")

    # ---- CIDER-LM embedding pipeline (verbalized) ----
    print("Embedding verbalized entities with multilingual encoder ...")
    src_emb = embed(src_text)
    tgt_emb = embed(tgt_text)
    sim = cosine_sim_matrix(src_emb, tgt_emb)
    emb_pairs = hungarian_match(sim, THRESHOLD)
    emb_metrics = evaluate(emb_pairs, gold_set, src_ids, tgt_ids)

    # ---- Ablation: label-only embeddings (no verbalization) ----
    src_emb_lbl = embed([e["label"] for e in src])
    tgt_emb_lbl = embed([e["label"] for e in tgt])
    sim_lbl = cosine_sim_matrix(src_emb_lbl, tgt_emb_lbl)
    lbl_pairs = hungarian_match(sim_lbl, THRESHOLD)
    lbl_metrics = evaluate(lbl_pairs, gold_set, src_ids, tgt_ids)

    # ---- String-match baseline ----
    str_pairs = string_baseline(src, tgt, THRESHOLD)
    str_metrics = evaluate(str_pairs, gold_set, src_ids, tgt_ids)

    # ---- Dump per-pair predictions for inspection ----
    def pairs_records(pairs):
        return [{"en": src_ids[r], "de": tgt_ids[c], "score": round(s, 4),
                 "correct": (src_ids[r], tgt_ids[c]) in gold_set}
                for r, c, s in pairs]

    predictions = {
        "cider_lm_verbalized": pairs_records(emb_pairs),
        "embedding_label_only": pairs_records(lbl_pairs),
        "string_match": pairs_records(str_pairs),
    }
    with open(os.path.join(ARTIFACT_DIR, "predictions.json"), "w") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    results = {
        "CIDER-LM (verbalized)": emb_metrics,
        "Embedding (label-only)": lbl_metrics,
        "String Match (baseline)": str_metrics,
    }
    with open(os.path.join(ARTIFACT_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- Console + EVAL.md ----
    header = f"{'Method':<28}{'Prec':>7}{'Rec':>7}{'F1':>7}{'TP':>5}{'FP':>5}{'FN':>5}"
    lines = [header, "-" * len(header)]
    for name, m in results.items():
        lines.append(f"{name:<28}{m['precision']:>7.2f}{m['recall']:>7.2f}"
                     f"{m['f1']:>7.2f}{m['tp']:>5}{m['fp']:>5}{m['fn']:>5}")
    table = "\n".join(lines)
    print("\n" + table)

    claim_holds = emb_metrics["f1"] > str_metrics["f1"]
    verdict = ("PASS: verbalized multilingual-embedding alignment beats the "
               "string-match baseline."
               if claim_holds else
               "FAIL: embedding pipeline did not beat string match.")
    print("\n" + verdict)

    eval_md = f"""# Minimal Reproduction — arXiv:2601.00814 (CIDER-LM)

Cross-lingual ontology alignment via verbalized multilingual embeddings.

**Task:** align {len(src)} EN classes to {len(tgt)} DE classes (gold: {len(gold_set)} pairs).
**Encoder:** `{MODEL_NAME}`  ·  **threshold:** {THRESHOLD}
**Pipeline:** verbalize → embed → cosine sim → Hungarian assignment → threshold.

## Results

```
{table}
```

## Core claim

The paper's central claim is that contextualized multilingual embeddings of
verbalized entities align cross-lingual ontology entities far better than
lexical/string-matching baselines (which fail on non-cognate labels such as
*River*/*Fluss*, *Hospital*/*Krankenhaus*).

- CIDER-LM (verbalized) F1 = **{emb_metrics['f1']:.2f}**
- String-match baseline F1 = **{str_metrics['f1']:.2f}**
- Label-only embedding F1 = **{lbl_metrics['f1']:.2f}** (verbalization ablation)

**Verdict: {verdict}**

Per-pair predictions: `.openresearch/artifacts/predictions.json`
Raw metrics: `.openresearch/artifacts/metrics.json`
"""
    with open(os.path.join(here, "EVAL.md"), "w") as f:
        f.write(eval_md)
    # Also surface EVAL.md as an artifact.
    with open(os.path.join(ARTIFACT_DIR, "EVAL.md"), "w") as f:
        f.write(eval_md)

    print(f"\nWrote EVAL.md and artifacts to {ARTIFACT_DIR}")
    sys.exit(0 if claim_holds else 1)


if __name__ == "__main__":
    main()
