"""Shared FastText and BioWordVec transformers, so pickled pipelines load from 02a, 02b and
demo/app.py.

The models live in module globals (FT_MODEL, BWV_MODEL), set by the caller,
not in constructor params: GridSearchCV deepcopies the pipeline, fasttext
objects cannot be deepcopied, and gensim vectors would bloat the pickles.
"""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin

# Set by the importing script; read at transform() time.
FT_MODEL = None  # gensim KeyedVectors (02a, demo/app.py)
BWV_MODEL = None  # fasttext model (02b, demo/app.py)


class FastTextVectorizer(BaseEstimator, TransformerMixin):
    """Mean FastText vector per document, using the global FT_MODEL."""

    def __init__(self, dim=300):
        self.dim = dim

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        model = FT_MODEL
        vectors = []
        for text in X:
            words = str(text).lower().split()
            word_vecs = []
            if model is not None:
                for w in words:
                    try:
                        word_vecs.append(model[w])
                    except KeyError:
                        pass
            if word_vecs:
                vectors.append(np.mean(word_vecs, axis=0).astype(np.float32))
            else:
                vectors.append(np.zeros(self.dim, dtype=np.float32))
        return csr_matrix(np.vstack(vectors))


class BioWordVecVectorizer(BaseEstimator, TransformerMixin):
    """Mean BioWordVec vector per document, using the global BWV_MODEL.

    get_word_vector() builds OOV words from subword n-grams, so no token is skipped.
    """

    def __init__(self, dim=200):
        self.dim = dim

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        model = BWV_MODEL
        vectors = []
        for text in X:
            words = str(text).lower().split()
            if words and model is not None:
                word_vecs = [model.get_word_vector(w) for w in words]
                vectors.append(np.mean(word_vecs, axis=0).astype(np.float32))
            else:
                vectors.append(np.zeros(self.dim, dtype=np.float32))
        return csr_matrix(np.vstack(vectors))
