"""Paragraph topic clustering with TF-IDF, SVD, and Gaussian Mixture Models."""

import json
import os
import re
import string
import urllib.request

import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.sparse import diags
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import normalize

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)

STOP = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
BOOK_URL = "https://www.gutenberg.org/files/55/55-0.txt"
BOOK_FILE = "oz.txt"


def simple_tokenize(text):
    text = text.lower()
    text = re.sub(r"[\r\n\-]", " ", text)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = [t for t in text.split() if t and not t.isdigit() and t not in STOP]
    return [LEMMATIZER.lemmatize(t) for t in tokens]


def load_book():
    if not os.path.exists(BOOK_FILE):
        print("Downloading The Wonderful Wizard of Oz from Project Gutenberg...")
        urllib.request.urlretrieve(BOOK_URL, BOOK_FILE)
    with open(BOOK_FILE, "r", encoding="utf-8") as f:
        raw = f.read()

    start_re = re.search(
        r"\*\*\*\s*START OF (THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*", raw, flags=re.IGNORECASE
    )
    end_re = re.search(
        r"\*\*\*\s*END OF (THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*", raw, flags=re.IGNORECASE
    )
    if start_re and end_re:
        raw = raw[start_re.end():end_re.start()]
    else:
        m = re.search(r"\bCHAPTER\s+I\b", raw, flags=re.IGNORECASE)
        if m:
            raw = raw[m.start():]
    return raw


def build_tfidf(paragraphs):
    tokenized = [" ".join(simple_tokenize(p)) for p in paragraphs]
    vect = CountVectorizer(min_df=2)
    x_counts = vect.fit_transform(tokenized)
    terms = np.array(vect.get_feature_names_out())
    n_docs = x_counts.shape[0]

    row_sums = np.asarray(x_counts.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    tf = diags(1.0 / row_sums).dot(x_counts.astype(float))

    df = np.asarray((x_counts > 0).sum(axis=0)).ravel()
    idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0

    tfidf = tf.dot(diags(idf))
    x_norm = normalize(tfidf, norm="l2", axis=1, copy=True)
    return x_norm, terms


def run_gmm(x_dense, n_components=10, svd_dim=100):
    dim = min(svd_dim, x_dense.shape[0] - 1, x_dense.shape[1])
    svd = TruncatedSVD(n_components=dim, random_state=42) if dim >= 2 else None
    x_red = svd.fit_transform(x_dense) if svd else x_dense

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        random_state=0,
        max_iter=200,
        verbose=1,
    )
    gmm.fit(x_red)
    return gmm, svd, x_red


if __name__ == "__main__":
    raw = load_book()
    paragraphs = [p.strip() for p in re.split(r"\n[ \n]*\n", raw) if p.strip()]
    print(f"Total paragraphs: {len(paragraphs)}")

    x_sparse, terms = build_tfidf(paragraphs)
    x_dense = x_sparse.toarray()
    print("TF-IDF matrix ready, shape:", x_dense.shape)

    n_components = 10
    gmm, svd, x_red = run_gmm(x_dense, n_components=n_components)
    print(f"GMM converged: {gmm.converged_}")

    means_term_space = gmm.means_.dot(svd.components_) if svd else gmm.means_
    component_top_words = []

    for comp_idx in range(n_components):
        mean_vec = means_term_space[comp_idx]
        top_idx = np.argsort(np.abs(mean_vec))[::-1][:10]
        top_terms = terms[top_idx].tolist()
        top_values = mean_vec[top_idx].tolist()
        component_top_words.append((comp_idx, list(zip(top_terms, top_values))))

        print(f"\nComponent {comp_idx} - Top 10 words:")
        for t, v in zip(top_terms, top_values):
            print(f"  {t:20s} {v:+.4f}")

    resp = gmm.predict_proba(x_red)
    top_paragraphs = []
    for comp_idx in range(n_components):
        doc_idx = int(np.argmax(resp[:, comp_idx]))
        top_paragraphs.append((comp_idx, doc_idx, float(resp[doc_idx, comp_idx]), paragraphs[doc_idx]))
        print(f"\nComponent {comp_idx} - Best paragraph (index {doc_idx}, posterior={resp[doc_idx, comp_idx]:.4f}):")
        print(f"{paragraphs[doc_idx][:500]}...\n")

    results = {
        "terms": terms.tolist(),
        "component_top_words": [
            {"component": int(c), "top_terms": [{"term": t, "value": float(v)} for t, v in items]}
            for c, items in component_top_words
        ],
        "component_best_paragraphs": [
            {
                "component": int(c),
                "doc_idx": int(idx),
                "posterior": float(post),
                "paragraph": para[:1000],
            }
            for c, idx, post, para in top_paragraphs
        ],
    }

    with open("gmm_paragraphs_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)