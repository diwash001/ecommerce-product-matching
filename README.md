# 🛒 E-commerce Product Matching

Match product listings across retailers using **text + image signals**.

## Project Structure
```
product_matching/
├── data/               # Raw and processed datasets
├── notebooks/          # Exploratory notebooks
├── src/                # Source modules
│   ├── data_prep.py    # Data loading & pair creation
│   ├── text_encoder.py # Sentence-BERT embeddings
│   ├── image_encoder.py# EfficientNet embeddings
│   └── fusion.py       # Multimodal classifier
├── models/             # Saved model weights
├── outputs/            # Results, plots, reports
├── requirements.txt
└── README.md
```

## Phases
- [x] Phase 1 — Data Prep
- [ ] Phase 2 — Text Embeddings
- [ ] Phase 3 — Image Embeddings
- [ ] Phase 4 — Multimodal Fusion
- [ ] Phase 5 — Evaluation & Analysis
