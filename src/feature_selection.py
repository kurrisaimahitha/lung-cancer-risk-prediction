from __future__ import annotations

import numpy as np
from sklearn.feature_selection import mutual_info_classif


def mrmr_select(X, y, feature_names: list[str], k: int = 20, *, random_state: int = 42):
    """A practical mRMR-like selector using mutual information (relevance) and redundancy.

    - Relevance: Mutual information between feature and target
    - Redundancy: average absolute correlation with already selected features

    This keeps the implementation lightweight and works well for tabular datasets.
    """

    if k >= X.shape[1]:
        return feature_names

    # relevance scores
    relevance = mutual_info_classif(X, y, discrete_features=False, random_state=random_state)

    selected: list[int] = []
    candidates = list(range(X.shape[1]))

    # pick the best relevance first
    first = int(np.argmax(relevance))
    selected.append(first)
    candidates.remove(first)

    # precompute correlation matrix for redundancy
    corr = np.corrcoef(X, rowvar=False)
    corr = np.nan_to_num(corr)

    while len(selected) < k and candidates:
        best_idx = None
        best_score = -np.inf

        for idx in candidates:
            # redundancy: average absolute correlation with selected
            red = np.mean([abs(corr[idx, s]) for s in selected]) if selected else 0.0
            score = relevance[idx] - red
            if score > best_score:
                best_score = score
                best_idx = idx

        selected.append(int(best_idx))
        candidates.remove(int(best_idx))

    return [feature_names[i] for i in selected]

