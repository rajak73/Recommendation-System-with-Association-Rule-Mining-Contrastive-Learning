# Recommendation System with Association Rule Mining and Contrastive Learning

A research notebook from a project at the **National Institute of Technology, Patna** (April 2025). The idea ("PrecisionRec"): mine **positive and negative association rules** from shopping baskets, use them as positive/negative pairs to learn **item embeddings with contrastive learning**, and initialise a **Transformer-based SASRec** next-item recommender with those embeddings.

Everything lives in one Jupyter notebook, `RS_AR_CL.ipynb`. There are no separate scripts.

---

## What's in this repository

| File | What it is |
|---|---|
| `RS_AR_CL.ipynb` | The full pipeline: rule mining → contrastive item embeddings → SASRec training and evaluation (Recall@k, NDCG@k). A popularity baseline on the same split follows; a commented-out item-kNN baseline is at the end. |
| `Dunnhumby.csv`, `TaFeng.csv`, `Valuedshopper.csv` | Transaction data with columns `CUSTOMER_ID`, `ORDER_NUMBER`, `MATERIAL_NUMBER` (integer ids). The notebook uses `Dunnhumby.csv`; change the file names in the notebook to use another dataset. |
| `requirements.txt` | Python packages the notebook imports, plus JupyterLab. |

---

## How the notebook works

1. **Baskets** — each customer's last purchase is held out first (it is the item SASRec is tested on), and the remaining purchases are grouped by `CUSTOMER_ID`, so the rules and embeddings never see a test item. By default rules are mined from the first 200 customers (`MAX_CUSTOMERS`; set it to `None` for all customers — much slower).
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

Run the cells top to bottom (the SASRec cell needs the embeddings learned in the cells above it). Only the SASRec cell uses a GPU, and only if PyTorch can see one; rule mining (plain Python) and the contrastive encoder always run on the CPU. On CPU a full run takes about 3 hours: roughly 45 minutes of rule mining and 2.5 hours of SASRec training.

---

## Results

Dunnhumby, all 5,632 customers. Each customer's last purchase is the test item. One run on CPU, seed 42; the outputs are saved in the notebook.

| Method | Recall@5 | NDCG@5 | Recall@10 | NDCG@10 |
|---|---|---|---|---|
| Popularity (most-bought training items) | 0.0985 | 0.0562 | 0.1104 | 0.0599 |
| SASRec initialised with the rule-based contrastive embeddings | **0.1007** | **0.0763** | **0.1234** | **0.0836** |

SASRec beats popularity by 1.3 points of Recall@10 and 2.4 points of NDCG@10. Most of the gain is in ranking the right item higher, not in finding more of them. With one seed and no run of SASRec from random embeddings on the fixed code, this does not yet show how much the association-rule embeddings add on their own; that ablation is the next experiment. Ta-Feng and Valued Shoppers have not been run.

Earlier versions of this README quoted Recall@10 0.1357 and NDCG@10 0.0906. Those came from a broken run (random embeddings, an untrained encoder, an inverted padding mask) and are not comparable.

---

## Known limitations

- Rule mining uses a 200-customer subset by default and only considers frequent 2-itemsets, so many negatively correlated pairs are never evaluated.
- With 200 baskets, `minsupp=0.005` is a support of one basket, so the support filter keeps every item in those baskets and every pair bought together even once (3,933 items and 892,415 pairs in the run above). Only the correlation and confidence thresholds prune rules.
- Positive pairs greatly outnumber negative pairs (157,858 vs 1,868 in the run above).
- The cleaned rule lists from `remove_weaker_symmetric_rules` are computed but not used for training. They hold the same rules anyway: `filter_redundant_rules` already keeps one rule per item pair.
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

[MIT](LICENSE). You may reuse the code and the notebook; keep the copyright notice.
