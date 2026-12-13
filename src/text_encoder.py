"""
Phase 2: Text Embeddings
========================
Uses Sentence-BERT to convert product text into dense vector embeddings.
We then compute cosine similarity between pairs and evaluate a text-only baseline.

Model: all-mpnet-base-v2 (best quality/speed tradeoff for semantic similarity)
"""

import pandas as pd
import numpy as np
import torch
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
from sklearn.metrics import (classification_report, roc_auc_score,
                             average_precision_score, confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
import time

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR    = Path(__file__).parent.parent / "data"
MODELS_DIR  = Path(__file__).parent.parent / "models"
OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# ── Config ─────────────────────────────────────────────────────────────────
MODEL_NAME  = "all-mpnet-base-v2"   # swap to "all-MiniLM-L6-v2" for faster/lighter
BATCH_SIZE  = 128                   # reduce to 64 if you hit memory issues
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD   = 0.5                   # cosine similarity threshold for match/no-match


# ── 1. Load Pairs ──────────────────────────────────────────────────────────

def load_pairs(split: str = "train", data_dir: Path = DATA_DIR,
               max_rows: int = None) -> pd.DataFrame:
    """
    Load train / val / test pairs produced in Phase 1.

    Args:
        split   : 'train', 'val', or 'test'
        max_rows: cap rows for quick testing (None = load all)
    """
    path = data_dir / f"{split}_pairs.parquet"
    if not path.exists():
        raise FileNotFoundError(f"No {split} pairs found at {path}. Run data_prep.py first.")

    df = pd.read_parquet(path)
    if max_rows:
        df = df.sample(n=min(max_rows, len(df)), random_state=42).reset_index(drop=True)

    # Fill any residual NaN text
    df["text_a"] = df["text_a"].fillna("").astype(str)
    df["text_b"] = df["text_b"].fillna("").astype(str)
    print(f"📂 Loaded {split} split: {len(df):,} pairs  "
          f"(pos={df['label'].sum():,}, neg={(df['label']==0).sum():,})")
    return df


# ── 2. Load Model ──────────────────────────────────────────────────────────

def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """Download and cache Sentence-BERT model."""
    print(f"\n🤖 Loading model: {model_name}  (device: {DEVICE})")
    model = SentenceTransformer(model_name, device=DEVICE)
    print(f"   Embedding dim : {model.get_sentence_embedding_dimension()}")
    print(f"   Max seq length: {model.max_seq_length}")
    return model


# ── 3. Encode Texts ────────────────────────────────────────────────────────

def encode_texts(texts: list[str], model: SentenceTransformer,
                 batch_size: int = BATCH_SIZE,
                 desc: str = "Encoding") -> np.ndarray:
    """
    Convert a list of text strings into embeddings.
    Returns a float32 numpy array of shape (N, embedding_dim).
    """
    print(f"\n⚡ {desc}: {len(texts):,} texts  |  batch_size={batch_size}  |  device={DEVICE}")
    t0 = time.time()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True   # L2-normalize → cosine sim = dot product
    )
    print(f"   ✅ Done in {time.time()-t0:.1f}s  |  shape: {embeddings.shape}")
    return embeddings.astype(np.float32)


# ── 4. Compute Cosine Similarities ────────────────────────────────────────

def compute_similarities(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """
    Fast cosine similarity between paired embeddings.
    Since embeddings are L2-normalised, this is just the dot product.
    Returns array of shape (N,) with values in [-1, 1].
    """
    similarities = (emb_a * emb_b).sum(axis=1)   # element-wise dot product
    return similarities


# ── 5. Evaluate Text-Only Baseline ────────────────────────────────────────

def evaluate(similarities: np.ndarray, labels: np.ndarray,
             threshold: float = THRESHOLD, split: str = "val") -> dict:
    """
    Evaluate the cosine-similarity-based classifier.

    A pair is predicted as a match if similarity >= threshold.
    """
    preds = (similarities >= threshold).astype(int)

    auc     = roc_auc_score(labels, similarities)
    ap      = average_precision_score(labels, similarities)
    cm      = confusion_matrix(labels, preds)
    report  = classification_report(labels, preds,
                                    target_names=["No Match", "Match"],
                                    output_dict=True)

    print(f"\n{'='*50}")
    print(f"📊 TEXT-ONLY BASELINE — {split.upper()} SET")
    print(f"{'='*50}")
    print(f"   AUC-ROC              : {auc:.4f}")
    print(f"   Avg Precision (AP)   : {ap:.4f}")
    print(f"   Threshold used       : {threshold}")
    print(f"\n{classification_report(labels, preds, target_names=['No Match','Match'])}")

    return {"auc": auc, "ap": ap, "threshold": threshold,
            "report": report, "confusion_matrix": cm,
            "similarities": similarities, "preds": preds}


# ── 6. Find Best Threshold ────────────────────────────────────────────────

def find_best_threshold(similarities: np.ndarray, labels: np.ndarray,
                        n_steps: int = 100) -> float:
    """
    Sweep thresholds and pick the one that maximises F1 on the val set.
    Only call this on val — never on test (that would be cheating).
    """
    best_f1, best_thresh = 0.0, 0.5
    for thresh in np.linspace(0.1, 0.9, n_steps):
        preds = (similarities >= thresh).astype(int)
        from sklearn.metrics import f1_score
        f1 = f1_score(labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, thresh

    print(f"\n🎯 Best threshold on val: {best_thresh:.3f}  (F1={best_f1:.4f})")
    return float(best_thresh)


# ── 7. Save Embeddings ────────────────────────────────────────────────────

def save_embeddings(emb_a: np.ndarray, emb_b: np.ndarray,
                    split: str, models_dir: Path = MODELS_DIR):
    """Save embeddings to disk so Phase 4 (fusion) can reuse them."""
    np.save(models_dir / f"{split}_emb_a_text.npy", emb_a)
    np.save(models_dir / f"{split}_emb_b_text.npy", emb_b)
    print(f"💾 Saved {split} text embeddings → {models_dir}")


# ── 8. Plot Results ───────────────────────────────────────────────────────

def plot_results(results: dict, split: str = "val",
                 outputs_dir: Path = OUTPUTS_DIR):
    """Plot similarity distribution and confusion matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Text-Only Baseline — {split.upper()} set", fontsize=13)

    # Similarity distribution
    ax = axes[0]
    sims = results["similarities"]
    lbls = results.get("labels", None)
    if lbls is not None:
        ax.hist(sims[lbls == 1], bins=60, alpha=0.6, color="steelblue", label="Match (1)")
        ax.hist(sims[lbls == 0], bins=60, alpha=0.6, color="tomato",    label="No Match (0)")
    else:
        ax.hist(sims, bins=60, color="steelblue")
    ax.axvline(results["threshold"], color="black", linestyle="--", label=f"Threshold={results['threshold']:.2f}")
    ax.set_xlabel("Cosine Similarity")
    ax.set_ylabel("Count")
    ax.set_title("Similarity Distribution")
    ax.legend()

    # Confusion matrix
    ax2 = axes[1]
    cm = results["confusion_matrix"]
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2,
                xticklabels=["No Match", "Match"],
                yticklabels=["No Match", "Match"])
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    ax2.set_title("Confusion Matrix")

    plt.tight_layout()
    out_path = outputs_dir / f"text_baseline_{split}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"📊 Plot saved → {out_path}")
    plt.show()


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Load a sample for quick dev (remove max_rows for full training) ───
    # On 16GB RAM, 100K val pairs is fine; full val (~177K) also works
    VAL_ROWS   = 50_000    # set to None to use all val pairs
    TRAIN_ROWS = 100_000   # we don't train SBERT here — just embed for baseline

    # Load model
    model = load_model()

    # ── Val set evaluation ─────────────────────────────────────────────────
    val_df = load_pairs("val", max_rows=VAL_ROWS)

    emb_a_val = encode_texts(val_df["text_a"].tolist(), model, desc="Encoding val text_a")
    emb_b_val = encode_texts(val_df["text_b"].tolist(), model, desc="Encoding val text_b")
    sims_val  = compute_similarities(emb_a_val, emb_b_val)

    # Find best threshold on val (never on test!)
    best_thresh = find_best_threshold(sims_val, val_df["label"].values)

    # Evaluate with best threshold
    results_val = evaluate(sims_val, val_df["label"].values,
                           threshold=best_thresh, split="val")
    results_val["labels"] = val_df["label"].values

    # Save val embeddings for Phase 4
    save_embeddings(emb_a_val, emb_b_val, "val")

    # Plot
    plot_results(results_val, split="val")

    # ── Test set evaluation ────────────────────────────────────────────────
    print("\n🧪 Running on test set with best threshold from val...")
    test_df   = load_pairs("test", max_rows=VAL_ROWS)
    emb_a_tst = encode_texts(test_df["text_a"].tolist(), model, desc="Encoding test text_a")
    emb_b_tst = encode_texts(test_df["text_b"].tolist(), model, desc="Encoding test text_b")
    sims_tst  = compute_similarities(emb_a_tst, emb_b_tst)

    results_test = evaluate(sims_tst, test_df["label"].values,
                            threshold=best_thresh, split="test")
    results_test["labels"] = test_df["label"].values
    save_embeddings(emb_a_tst, emb_b_tst, "test")
    plot_results(results_test, split="test")

    # ── Also embed train pairs for Phase 4 (fusion model training) ────────
    print("\n📦 Embedding train pairs for Phase 4...")
    train_df   = load_pairs("train", max_rows=TRAIN_ROWS)
    emb_a_trn  = encode_texts(train_df["text_a"].tolist(), model, desc="Encoding train text_a")
    emb_b_trn  = encode_texts(train_df["text_b"].tolist(), model, desc="Encoding train text_b")
    save_embeddings(emb_a_trn, emb_b_trn, "train")

    # Save similarity scores and best threshold for Phase 4
    np.save(MODELS_DIR / "val_sims_text.npy",   sims_val)
    np.save(MODELS_DIR / "test_sims_text.npy",  sims_tst)
    np.save(MODELS_DIR / "train_sims_text.npy",
            compute_similarities(emb_a_trn, emb_b_trn))

    thresh_path = MODELS_DIR / "best_threshold.txt"
    thresh_path.write_text(str(best_thresh))
    print(f"\n✅ Best threshold saved → {thresh_path}")
    print("\n🎉 Phase 2 complete! Text embeddings and baseline ready for Phase 3: Image Encoder.")
