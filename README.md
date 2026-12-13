# Sentiment and Themes in Amazon Fashion Reviews

Text mining and machine learning on Amazon Fashion product reviews, built as the final project for **INFO 585** at Montclair State University (M.S. Information Management & Business Analytics, Fall 2026).

## Research question

> How accurately can models infer ratings-based sentiment, and what themes emerge from fashion reviews?

## Purpose

Customer reviews hold a lot of unstructured feedback about fit, quality and price that star ratings alone don't capture. This project tests whether review text can predict whether a customer was satisfied, and uses unsupervised methods to surface the recurring themes behind that satisfaction or dissatisfaction. The goal is to show how a retailer could use review text to prioritise product fit, quality and customer-support issues.

## Data

- **Source:** [McAuley Lab Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), `Amazon_Fashion` category
- **Eligible reviews:** 2,384,017 (text of at least 10 characters and a valid 1–5 star rating)
- **Working sample:** a reproducible 50,000-review uniform reservoir sample (seed 42), reduced to **48,886** after removing exact-duplicate text
- **Sentiment labels:** 1–2 stars = negative (9,789), 3 stars = neutral (5,017), 4–5 stars = positive (34,080)

The raw `Amazon_Fashion.jsonl.gz` file is not included in this repository because of its size. Download it from the source above.

## Methods

| Step | What it does |
|---|---|
| Preprocessing | Reservoir sampling, exact-text deduplication, mapping of `text`/`rating` to `reviewText`/`overall` |
| Exploratory analysis | Star rating and sentiment class distributions |
| Cosine similarity | TF-IDF (unigrams and bigrams) nearest-neighbour review pairs and a similarity heatmap |
| Clustering | Five-cluster K-Means (original and balanced samples) and Agglomerative Hierarchical Clustering (cosine, average linkage), compared by silhouette score and visualised with 2-D SVD projections |
| Topic modelling | Five-topic Latent Dirichlet Allocation (LDA) |
| Classification | Naive Bayes, Logistic Regression and Linear SVM on binary sentiment (neutral excluded), 80/20 stratified split, TF-IDF fitted inside each training pipeline to avoid leakage |
| Error analysis | Review of misclassified reviews and model limitations |

## Tools

- Python, Jupyter / Google Colab
- pandas, NumPy, SciPy
- scikit-learn (TF-IDF, K-Means, Agglomerative Clustering, LDA, Truncated SVD, Naive Bayes, Logistic Regression, Linear SVM, evaluation metrics)
- Matplotlib

## Key results

### Sentiment classification (binary, 8,774 test reviews)

| Model | Accuracy | Macro F1 | Negative F1 | Positive F1 |
|---|---|---|---|---|
| Naive Bayes | 0.857 | 0.730 | 0.545 | 0.915 |
| Logistic Regression (balanced) | 0.901 | 0.866 | 0.797 | 0.934 |
| **Linear SVM (balanced)** | **0.906** | **0.868** | **0.798** | **0.939** |

### Themes from clustering and topic modelling

Both K-Means and LDA point to the same handful of recurring themes:

- **Sizing and fit:** size, small, large, ordered, fit
- **Comfort and material:** comfortable, soft, material, dress, perfect
- **Quality and price:** good quality, cheap, price, looks
- **Gifts and emotional satisfaction:** cute, loved, gift, daughter, happy

## Insights gained

1. **Review text predicts sentiment well.** Linear SVM and Logistic Regression both reach about 90% accuracy, so text alone can flag unhappy customers even without a star rating.
2. **Accuracy hides class imbalance.** About 70% of reviews are positive. Naive Bayes scores 86% accuracy but catches only 38% of negative reviews. Class-balanced models raise negative recall to 84–88%, which is what matters for spotting problems. Macro F1 is the more honest metric here.
3. **Fit is the biggest pain point.** Sizing and fit appear as a distinct cluster and topic, and many misclassified reviews mix praise with a sizing complaint ("really did like it, but I need a half size smaller"). Better size guidance is the clearest business opportunity.
4. **Short reviews don't cluster cleanly.** Silhouette scores were very low (about 0.01 for K-Means, 0.002 for Agglomerative), and Agglomerative Clustering put almost all reviews in one group, with small clusters for photo-related and Spanish-language reviews. Themes overlap heavily, so cluster labels should be read as rough groupings, not sharp segments.
5. **Bag-of-words has limits.** Mixed feedback, sarcasm, delivery complaints and rating noise caused most errors. TF-IDF cosine similarity matches shared words but misses paraphrases and synonyms.

## Limitations and next steps

- Results come from a single train/test split. Cross-validation on the training set is needed before reporting a final, unbiased estimate.
- Neutral (3-star) reviews were excluded from classification. A three-class model is a natural extension.
- Transformer-based embeddings (for example, sentence-BERT) could improve both similarity matching and clustering.

## Repository structure

```
├── ADM_Amazon_Fashion.ipynb   # Full analysis notebook
├── fashion_results/           # Generated tables and charts
│   ├── summary.json
│   ├── model_scores.csv, complete_model_evaluation.csv
│   ├── cluster_terms.csv, agglomerative_terms.csv, clustering_comparison.csv
│   ├── lda_topics.csv
│   ├── similar_pairs.csv, similar_pairs_200.csv
│   └── *.png                  # Ratings, clusters, heatmap, confusion matrices, model comparison
└── README.md
```

## How to run

1. Open `ADM_Amazon_Fashion.ipynb` in Google Colab.
2. Upload `Amazon_Fashion.jsonl.gz` (keep the `.gz` compression) to your Google Drive at `MyDrive/Amazon_Fashion.jsonl.gz`.
3. If imports fail, run `pip install pandas numpy scikit-learn matplotlib`.
4. Run all cells. The full pipeline reads the compressed file and writes every output to `fashion_results/`. It may take several minutes.

## Team

INFO 585 group project by Delicate Mpofu, Suchitha, Maureen and Sara.
