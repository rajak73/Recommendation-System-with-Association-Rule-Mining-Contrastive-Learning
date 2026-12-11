# Recommendation System with Association Rule Mining and Contrastive Learning

A research notebook from a project at the **National Institute of Technology, Patna** (April 2025). The idea ("PrecisionRec"): mine **positive and negative association rules** from shopping baskets, use them as positive/negative pairs to learn **item embeddings with contrastive learning**, and initialise a **Transformer-based SASRec** next-item recommender with those embeddings.

Everything lives in one Jupyter notebook, `RS_AR_CL.ipynb`. There are no separate scripts.

---

## What's in this repository

| File | What it is |
|---|---|
| `RS_AR_CL.ipynb` | The full pipeline: rule mining → contrastive item embeddings → SASRec training and evaluation (Recall@k, NDCG@k). A commented-out item-kNN baseline is at the end. |
| `Dunnhumby.csv`, `TaFeng.csv`, `Valuedshopper.csv` | Transaction data with columns `CUSTOMER_ID`, `ORDER_NUMBER`, `MATERIAL_NUMBER` (integer ids). The notebook uses `Dunnhumby.csv`; change the file names in the notebook to use another dataset. |
| `requirements.txt` | Python packages the notebook imports, plus JupyterLab. |

---

## How the notebook works

1. **Baskets** — group purchases by `CUSTOMER_ID`. By default rules are mined from the first 200 customers (`MAX_CUSTOMERS`; set it to `None` for all customers — much slower).
2. **Association rules** — frequent 1- and 2-itemsets (`minsupp`), phi correlation, and confidence give positive rules (X → Y) and negative rules (X → ¬Y). Redundant and overlapping rules are filtered.
3. **Contrastive item embeddings** — each positive rule is a positive pair, each negative rule a negative pair. A 16-dimensional `nn.Embedding` is trained with a cosine-embedding contrastive loss (positive pairs pulled together, negative pairs pushed below a cosine-similarity margin).
4. **SASRec** — each customer's sequence (all but the last item) trains a 2-layer Transformer encoder whose item embeddings start from the learned vectors; the last item is held out for Recall@5/10 and NDCG@5/10.

---

## Running it

```bash
git clone https://github.com/rajak73/Recommendation-System-with-Association-Rule-Mining-Contrastive-Learning.git
cd Recommendation-System-with-Association-Rule-Mining-Contrastive-Learning

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter lab RS_AR_CL.ipynb
```

Run the cells top to bottom (the SASRec cell needs the embeddings learned in the cells above it). A GPU is used automatically if PyTorch can see one.

---

## Results

| Dataset | Recall@10 | NDCG@10 |
|---|---|---|
| Dunnhumby | to be regenerated | to be regenerated |

The metrics printed in the notebook (Dunnhumby Recall@10 0.1357, NDCG@10 0.0906) come from a run in which SASRec was initialised with **random** item embeddings, the contrastive encoder had not been trained, and the padding mask was inverted. They are therefore a baseline, not results of the proposed method. Re-run the notebook to get numbers for the full pipeline. An earlier version of this README also listed Ta-Feng results; no run in this repository produces them.

---

## Known limitations

- Rule mining uses a 200-customer subset by default and only considers frequent 2-itemsets, so many negatively correlated pairs are never evaluated.
- Positive pairs greatly outnumber negative pairs (about 156k vs 2k in the original run).
- The cleaned rule lists from `remove_weaker_symmetric_rules` are computed but not used for training.
- No validation split, early stopping or learning-rate scheduling yet.
- The CSV files are committed to the repository; check the original datasets' terms (Dunnhumby, Ta-Feng, Kaggle "Acquire Valued Shoppers") before redistributing them.

---

## Future work

- Integrate **Graph Neural Networks (GNNs)** for better item relationship modeling.
- Support **real-time recommendation** using streaming data.
- Extend to **multi-modal data** (text, image) for richer embeddings.

---

## Contributing

Issues and pull requests are welcome.

## License

No license file has been added yet, so all rights are reserved by default. Add a `LICENSE` file (for example MIT) if you want others to reuse the code.
