"""
Linear regression trained with batch gradient descent, written from scratch.

scikit-learn's LinearRegression and Ridge solve for the coefficients in closed
form (least squares / a linear solve). This module solves the *same* problem
the way it's taught in class, by gradient descent on the mean squared error,
so we can check that our understanding matches the library: both should land
on the same predictions.

Objective (alpha = 0 is plain OLS, alpha > 0 is Ridge):

    J(w, b) = 1/(2n) * sum_i (y_i - x_i.w - b)^2  +  alpha/(2n) * ||w||^2

The 1/n scaling only changes the step size, not the minimizer, so with the
same alpha this is exactly the problem sklearn's Ridge solves (the intercept
b is not penalized, matching sklearn).

Gradients:
    dJ/dw = -(1/n) X^T r + (alpha/n) w        where r = y - Xw - b
    dJ/db = -(1/n) sum(r)

Step size: the loss is a quadratic whose curvature is at most
L = largest eigenvalue of (X^T X + alpha I)/n (plus the intercept
direction). Any step size below 2/L converges; we use 1/L, the standard
safe choice, so no learning rate needs hand-tuning.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class LinearRegressionGD(RegressorMixin, BaseEstimator):
    """Least-squares linear regression fit by full-batch gradient descent.

    Parameters
    ----------
    alpha : float
        L2 penalty (0 = ordinary least squares, >0 = Ridge).
    max_iter : int
        Maximum number of gradient steps.
    tol : float
        Stop when the gradient norm falls below this.
    lr : float or None
        Step size. None = 1/L (see module docstring).

    After fit(): coef_, intercept_, n_iter_, and loss_history_ (the
    objective J after every step, for plotting convergence).
    """

    def __init__(self, alpha=0.0, max_iter=20_000, tol=1e-6, lr=None):
        self.alpha = alpha
        self.max_iter = max_iter
        self.tol = tol
        self.lr = lr

    def _loss(self, X, y, w, b):
        r = y - X @ w - b
        return (r @ r + self.alpha * (w @ w)) / (2 * len(y))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape

        # Center X and y. With a free intercept, the optimal b is
        # mean(y) - mean(X).w, so solving for w on centered data and then
        # recovering b is equivalent, and it decouples the intercept from
        # the other directions (which makes descent much faster).
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean

        if self.lr is None:
            # Largest eigenvalue of Xc^T Xc / n, via its largest singular value.
            top_sv = np.linalg.norm(Xc, ord=2) if p else 0.0
            L = (top_sv ** 2 + self.alpha) / n
            lr = 1.0 / L if L > 0 else 1.0
        else:
            lr = self.lr

        w = np.zeros(p)
        history = []
        for it in range(1, self.max_iter + 1):
            r = yc - Xc @ w
            grad = -(Xc.T @ r) / n + (self.alpha / n) * w
            w -= lr * grad
            history.append(self._loss(Xc, yc, w, 0.0))
            if np.linalg.norm(grad) < self.tol:
                break

        self.coef_ = w
        self.intercept_ = y_mean - x_mean @ w
        self.n_iter_ = it
        self.loss_history_ = np.array(history)
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
