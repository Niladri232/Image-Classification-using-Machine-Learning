import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class PCAProcessor:
    """
    Standardization + PCA.

    Both transformations are fitted only on X_train.
    """

    def __init__(self, variance_target: float = 0.95, random_state: int = 42):
        self.scaler = StandardScaler()
        self.pca = PCA(
            n_components=variance_target,
            svd_solver="full",
            random_state=random_state,
        )

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.fit_transform(X_train)
        return self.pca.fit_transform(X_scaled)

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)

    @property
    def n_components_(self) -> int:
        return int(self.pca.n_components_)

    @property
    def explained_variance_ratio_sum_(self) -> float:
        return float(self.pca.explained_variance_ratio_.sum())
