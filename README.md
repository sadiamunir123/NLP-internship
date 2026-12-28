# NLP Internship: Learning Notebooks (from Text Preprocessing to Transformers)

My notebooks from a 12-day NLP roadmap: preprocessing, TF-IDF, word embeddings, transformers, and a capstone project on Roman Urdu sentiment analysis.

**Capstone project (code and live demo):** https://github.com/sadiamunir123/Roman-urdu-sentiment

## Notebooks
| Day | Notebook | Topic |
|---|---|---|
| 1 | `day01_text_preprocessing.ipynb` | Cleaning, tokenization, stopwords, stemming and lemmatization (NLTK, spaCy) |
| 2 | `day02_bow_tfidf.ipynb` | Bag-of-Words, TF-IDF, n-grams, precision / recall / F1 |
| 3 | `day03_checkpoint_pipeline.ipynb` | Checkpoint: raw text to TF-IDF to Logistic Regression on IMDB with train / validation / test |
| 4 | `day04_word2vec.ipynb` | Why embeddings, Word2Vec, cosine similarity |
| 5 | `day05_glove_fasttext_viz.ipynb` | GloVe, FastText, analogies, PCA and t-SNE |
| 6 | `day06_tfidf_vs_embeddings_sms_spam.ipynb` | Checkpoint: TF-IDF vs embeddings on SMS spam |
| 7 | `day07_transformers_pipelines.ipynb` | Contextual embeddings, attention, Hugging Face pipelines |
| 8 | `day08_finetune_distilbert.ipynb` | Fine-tuning DistilBERT vs feature extraction |
| 9 | `day09_checkpoint_evaluate_explain.ipynb` | Checkpoint: test-set evaluation, error analysis, attention and occlusion |
| 10 | `day10_capstone_data_baselines.ipynb` | Capstone: data audit and baselines (Roman Urdu) |
| 11 | `day11_capstone_transformers.ipynb` | Capstone: transformers, comparison and error analysis |

Small result files: `day9_test_results.csv`, `day10_baseline_results.csv`, `day11_test_results.csv`, `day11_validation_results.csv`.

## How I worked
- Baselines first, then more complex models.
- A separate validation set for decisions; the test set is used once at the end.
- Small differences are reported as small (bootstrap intervals), and label noise is discussed where it matters.

## Notes
- Datasets are downloaded from the Hugging Face Hub or the UCI repository when a notebook runs. They are **not** included here.
- Trained models are **not** included (too large). Days 8, 9 and 11 are much faster on a GPU (for example Google Colab).
- The notebooks of days 10 and 11 use a social-media dataset that contains abusive language; some printed examples may be offensive.

## Run
Python 3.12 and a virtual environment. Each notebook installs what it needs in its first cells (`%pip install ...`).
