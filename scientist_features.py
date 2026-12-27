"""Resource-bounded compositional feature engineering, fitted inside CV pipelines."""
from sklearn.preprocessing import PolynomialFeatures

class BoundedPolynomial(PolynomialFeatures):
    """Permit second-order interactions only, with no more than 16 encoded features."""
    def _check_bounds(self, x):
        if self.degree != 2 or self.include_bias or len(x.shape)!=2 or not 1<=x.shape[1]<=16 or x.shape[0]>10000:
            raise ValueError("Polynomial feature composition exceeds the approved size/degree budget")
    def fit(self, X, y=None):
        self._check_bounds(X)
        return super().fit(X,y)
    def transform(self, X):
        self._check_bounds(X)
        return super().transform(X)

