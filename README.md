# GMM Paragraph Clustering

Topic analysis of book paragraphs using TF-IDF, SVD dimensionality reduction, and a Gaussian Mixture Model (GMM).

## Pipeline

1. Download book text from Project Gutenberg at runtime
2. Split into paragraphs, tokenize, remove stopwords, lemmatize
3. Build TF-IDF term-document matrix
4. Reduce dimensions with TruncatedSVD
5. Fit Gaussian Mixture Model (10 components, full covariance)
6. Extract top-10 weighted words per component and highest-posterior paragraph per component
7. Save results to `gmm_paragraphs_results.json`

## Run

```bash
pip install -r requirements.txt
python gmm_clustering.py

Dataset Note
Uses The Wonderful Wizard of Oz from Project Gutenberg (ebook #55). Text is downloaded at runtime and not stored in the repository.