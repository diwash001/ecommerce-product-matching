"""
Phase 1: Data Preparation (DuckDB version)
==========================================
Uses DuckDB to query parquet files directly — no RAM spike from loading
the full dataset. Only the final filtered rows are brought into memory.

Dataset: https://github.com/amazon-science/esci-data
"""

import pandas as pd
import numpy as np
import duckdb
from pathlib import Path
from sklearn.model_selection import train_test_split

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)


# ── 1. Load Data via DuckDB ────────────────────────────────────────────────

def load_esci_data(data_dir: Path = DATA_DIR, max_products: int = None):
    """
    Load the Amazon ESCI dataset using DuckDB.

    DuckDB reads parquet files like a database — it only pulls the rows
    and columns you actually need into RAM, so you can work with the full
    dataset comfortably on 16GB.

    Args:
        max_products: cap on number of US products to load (None = all ~400K).
                      Useful for quick testing. For full training use None.
    Returns:
        products_df : cleaned product catalogue
        examples_df : query-product relevance pairs (US locale, E/C/I labels only)
    """
    products_path = str(data_dir / "shopping_queries_dataset_products.parquet")
    examples_path = str(data_dir / "shopping_queries_dataset_examples.parquet")

    from pathlib import Path as _Path
    if not _Path(products_path).exists() or not _Path(examples_path).exists():
        print("⚠️  Dataset files not found in data/")
        print("   Please download from: https://github.com/amazon-science/esci-data")
        print("   and place the .parquet files in the data/ folder.")
        print("\n   Generating a small MOCK dataset so you can run the pipeline now...\n")
        return _generate_mock_data(data_dir)

    con = duckdb.connect()
    print("📂 Querying dataset via DuckDB (US locale only)...")

    # ── Load examples: US locale, skip Substitute (ambiguous label) ───────
    examples_df = con.execute(f"""
        SELECT example_id, query, query_id, product_id, esci_label, split
        FROM read_parquet('{examples_path}')
        WHERE product_locale = 'us'
          AND esci_label IN ('E', 'C', 'I')
    """).df()
    print(f"✅ Examples loaded: {len(examples_df):,} rows")

    # ── Load products linked to those examples only ────────────────────────
    valid_ids = examples_df["product_id"].unique().tolist()

    # DuckDB IN clause has limits for huge lists — write IDs to a temp table
    con.execute("CREATE TEMP TABLE valid_ids (product_id VARCHAR)")
    con.executemany("INSERT INTO valid_ids VALUES (?)", [[pid] for pid in valid_ids])

    limit_clause = f"LIMIT {max_products}" if max_products else ""
    products_df = con.execute(f"""
        SELECT p.product_id,
               p.product_title,
               p.product_description,
               p.product_bullet_point,
               p.product_brand,
               p.product_color
        FROM read_parquet('{products_path}') p
        INNER JOIN valid_ids v ON p.product_id = v.product_id
        WHERE p.product_locale = 'us'
        {limit_clause}
    """).df()

    con.close()
    print(f"✅ Products loaded: {len(products_df):,} rows")
    print(f"   💡 RAM used for data: ~{(products_df.memory_usage(deep=True).sum() + examples_df.memory_usage(deep=True).sum()) / 1e6:.0f} MB")
    return products_df, examples_df


def _generate_mock_data(data_dir: Path):
    """Creates a small mock dataset so the pipeline runs end-to-end immediately."""
    products = pd.DataFrame([
        {"product_id": f"P{i:03d}", "product_title": t, "product_description": d,
         "product_bullet_point": b, "product_brand": br, "product_color": c}
        for i, (t, d, b, br, c) in enumerate([
            ("Wireless Bluetooth Headphones", "Over-ear noise cancelling headphones with 30hr battery", "Noise cancelling | 30hr battery | USB-C", "SoundMax", "Black"),
            ("Bluetooth Over-Ear Headset",    "Premium wireless headset with ANC and 28hr playtime",    "ANC | 28hr playtime | Foldable",          "AudioPro", "Black"),
            ("Running Shoes Men Size 10",     "Lightweight mesh running shoes with cushioned sole",      "Breathable | Cushioned | Durable",        "SpeedFit",  "Blue"),
            ("Men's Athletic Sneakers",       "Sport sneakers ideal for jogging and gym workouts",       "Lightweight | Non-slip | Machine washable","FlexRun",  "Blue"),
            ("Stainless Steel Water Bottle",  "32oz vacuum insulated bottle keeps drinks cold 24hrs",    "BPA free | Leakproof | 32oz",             "HydroKing", "Silver"),
            ("Insulated Sports Bottle 1L",    "Double-wall insulated bottle for hot and cold drinks",    "Vacuum insulated | Wide mouth | 1L",      "CoolSip",   "Silver"),
            ("Laptop Stand Adjustable",       "Ergonomic aluminium stand for laptops up to 17 inch",    "Adjustable height | Aluminium | Portable", "DeskMate", "Grey"),
            ("Portable Laptop Riser",         "Foldable laptop stand compatible with MacBook and PC",    "Foldable | Lightweight | Universal",      "ErgoPro",  "Grey"),
            ("USB-C Hub 7-in-1",              "Multiport adapter with HDMI, USB 3.0, SD card reader",   "7 ports | 4K HDMI | 100W PD",            "HubTech",  "Silver"),
            ("Mechanical Gaming Keyboard",    "TKL mechanical keyboard with RGB backlight, red switches","RGB | TKL | Red switches | Anti-ghosting","KeyMaster", "Black"),
        ])
    ])
    examples = pd.DataFrame([
        {"query_id": "Q001", "query": "bluetooth headphones",   "product_id": "P000", "esci_label": "E", "split": "train"},
        {"query_id": "Q001", "query": "bluetooth headphones",   "product_id": "P001", "esci_label": "E", "split": "train"},
        {"query_id": "Q001", "query": "bluetooth headphones",   "product_id": "P002", "esci_label": "I", "split": "train"},
        {"query_id": "Q002", "query": "running shoes men",      "product_id": "P002", "esci_label": "E", "split": "train"},
        {"query_id": "Q002", "query": "running shoes men",      "product_id": "P003", "esci_label": "E", "split": "train"},
        {"query_id": "Q002", "query": "running shoes men",      "product_id": "P000", "esci_label": "C", "split": "train"},
        {"query_id": "Q003", "query": "insulated water bottle", "product_id": "P004", "esci_label": "E", "split": "val"},
        {"query_id": "Q003", "query": "insulated water bottle", "product_id": "P005", "esci_label": "E", "split": "val"},
        {"query_id": "Q004", "query": "laptop stand ergonomic", "product_id": "P006", "esci_label": "E", "split": "val"},
        {"query_id": "Q004", "query": "laptop stand ergonomic", "product_id": "P007", "esci_label": "E", "split": "test"},
        {"query_id": "Q005", "query": "usb hub multiport",      "product_id": "P008", "esci_label": "E", "split": "test"},
        {"query_id": "Q005", "query": "usb hub multiport",      "product_id": "P009", "esci_label": "C", "split": "test"},
    ])
    print(f"✅ Mock data created: {len(products)} products, {len(examples)} examples")
    return products, examples


# ── 2. Explore Data ────────────────────────────────────────────────────────

def explore_data(products_df: pd.DataFrame, examples_df: pd.DataFrame):
    """Print a summary of the dataset."""
    print("\n" + "="*55)
    print("📊 DATASET OVERVIEW")
    print("="*55)
    print(f"\n🗂  Products : {len(products_df):,} rows")
    print(f"🔗 Examples : {len(examples_df):,} rows")

    print("\n📌 ESCI Label Distribution:")
    label_map = {"E": "Exact", "S": "Substitute", "C": "Complement", "I": "Irrelevant"}
    for label, count in examples_df["esci_label"].value_counts().items():
        pct = count / len(examples_df) * 100
        bar = "█" * int(pct / 2)
        print(f"   {label_map.get(label, label):12s} ({label}): {count:8,}  {bar} {pct:.1f}%")

    print("\n🔍 Missing Values in Products:")
    missing = products_df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("   None ✅")
    else:
        for col, n in missing.items():
            print(f"   {col}: {n:,} ({n/len(products_df)*100:.1f}% missing)")

    if "split" in examples_df.columns:
        print("\n✂️  Pre-defined Splits in Examples:")
        for split, count in examples_df["split"].value_counts().items():
            print(f"   {split:6s}: {count:,}")
    print("="*55 + "\n")


# ── 3. Clean Products ──────────────────────────────────────────────────────

def clean_products(products_df: pd.DataFrame) -> pd.DataFrame:
    """
    - Fill missing text with empty string
    - Combine title + description + bullets into one `text` field
    - Deduplicate on product_id
    """
    for col in ["product_title", "product_description", "product_bullet_point"]:
        if col in products_df.columns:
            products_df[col] = products_df[col].fillna("").str.strip()

    products_df["text"] = (
        products_df.get("product_title",        pd.Series("", index=products_df.index)) + " | " +
        products_df.get("product_description",  pd.Series("", index=products_df.index)) + " | " +
        products_df.get("product_bullet_point", pd.Series("", index=products_df.index))
    ).str.strip(" |")

    before = len(products_df)
    products_df = products_df.drop_duplicates(subset="product_id").reset_index(drop=True)
    print(f"🧹 Cleaned: {before:,} → {len(products_df):,} products (removed {before - len(products_df):,} duplicates)")
    return products_df


# ── 4. Create Pairs ────────────────────────────────────────────────────────

def create_pairs(products_df: pd.DataFrame,
                 examples_df: pd.DataFrame,
                 neg_ratio: int = 1,
                 max_pairs_per_query: int = 10,
                 random_state: int = 42) -> pd.DataFrame:
    """
    Build product-product pairs for binary matching.

    Positive : two Exact-match products for the same query  → label 1
    Negative : one Exact + one Complement/Irrelevant        → label 0

    Args:
        neg_ratio          : negatives per positive (default 1:1)
        max_pairs_per_query: cap pairs per query to avoid explosion on popular queries
    """
    rng = np.random.default_rng(random_state)
    prod_lookup = products_df.set_index("product_id")["text"].to_dict()

    positive_pairs, negative_pairs = [], []

    for query_id, group in examples_df.groupby("query_id"):
        exact     = group[group["esci_label"] == "E"]["product_id"].tolist()
        non_exact = group[group["esci_label"].isin(["C", "I"])]["product_id"].tolist()

        # Positive pairs
        pos_candidates = [
            (exact[i], exact[j])
            for i in range(len(exact))
            for j in range(i + 1, len(exact))
            if exact[i] in prod_lookup and exact[j] in prod_lookup
        ]
        if len(pos_candidates) > max_pairs_per_query:
            idx = rng.choice(len(pos_candidates), max_pairs_per_query, replace=False)
            pos_candidates = [pos_candidates[i] for i in idx]

        for pid_a, pid_b in pos_candidates:
            positive_pairs.append({"product_id_a": pid_a, "product_id_b": pid_b,
                                    "text_a": prod_lookup[pid_a], "text_b": prod_lookup[pid_b],
                                    "label": 1})

        # Negative pairs
        if exact and non_exact:
            n_neg = min(len(pos_candidates) * neg_ratio, max_pairs_per_query)
            for _ in range(n_neg):
                pid_a = rng.choice(exact)
                pid_b = rng.choice(non_exact)
                if pid_a in prod_lookup and pid_b in prod_lookup:
                    negative_pairs.append({"product_id_a": pid_a, "product_id_b": pid_b,
                                           "text_a": prod_lookup[pid_a], "text_b": prod_lookup[pid_b],
                                           "label": 0})

    pairs_df = pd.DataFrame(positive_pairs + negative_pairs)
    print(f"✅ Created {len(positive_pairs):,} positive and {len(negative_pairs):,} negative pairs")
    return pairs_df.sample(frac=1, random_state=random_state).reset_index(drop=True)


# ── 5. Split ───────────────────────────────────────────────────────────────

def split_pairs(pairs_df, val_size=0.15, test_size=0.15, random_state=42):
    n = len(pairs_df)
    n_test = max(2, int(n * test_size))
    n_val  = max(2, int((n - n_test) * (val_size / (1 - test_size))))
    min_cls = pairs_df["label"].value_counts().min()
    stratify = pairs_df["label"] if min_cls >= n_test else None
    train_val, test = train_test_split(pairs_df, test_size=n_test,
                                       random_state=random_state, stratify=stratify)
    min_tv = train_val["label"].value_counts().min()
    strat_tv = train_val["label"] if min_tv >= n_val else None
    train, val = train_test_split(train_val, test_size=n_val,
                                  random_state=random_state, stratify=strat_tv)
    print(f"\u2702\ufe0f  Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ── 6. Save ────────────────────────────────────────────────────────────────

def save_splits(train, val, test, data_dir: Path = DATA_DIR):
    train.to_parquet(data_dir / "train_pairs.parquet", index=False)
    val.to_parquet(data_dir   / "val_pairs.parquet",   index=False)
    test.to_parquet(data_dir  / "test_pairs.parquet",  index=False)
    print(f"💾 Saved splits to {data_dir}")


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Load (set max_products=None for the full dataset) ─────────────────
    products_df, examples_df = load_esci_data(max_products=None)

    # ── Explore ───────────────────────────────────────────────────────────
    explore_data(products_df, examples_df)

    # ── Clean ─────────────────────────────────────────────────────────────
    products_df = clean_products(products_df)

    # ── Create pairs ──────────────────────────────────────────────────────
    pairs_df = create_pairs(products_df, examples_df,
                            neg_ratio=1, max_pairs_per_query=10)
    print(pairs_df.head())

    # ── Split ─────────────────────────────────────────────────────────────
    train, val, test = split_pairs(pairs_df)

    # ── Save ──────────────────────────────────────────────────────────────
    save_splits(train, val, test)

    print("\n🎉 Phase 1 complete! Ready for Phase 2: Text Embeddings.")
