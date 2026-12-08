"""Affine residual mean and precision factors fitted by alternating optimization."""

import warnings

import numpy as np
from scipy.optimize import LinearConstraint, minimize


class BiconvexAlternatingEstimator:
    """Estimate a conditional mean and the lower factor of a precision matrix.

    Pass lower-triangular entry pairs to enforce a negative sign on those
    entries at the modeling observations. The default starts at a feasible
    covariance fitted from the residuals.
    """

    def __init__(
        self, d, p, lambda1=1e-4, lambda2=1e-4, max_iter=10, tol=1e-4,
        phys_constraints=(), *, historical=False, diag_epsilon=1e-4,
        sign_epsilon=1e-4, init_ridge=1e-6,
    ):
        self.d = d
        self.p = p
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.max_iter = max_iter
        self.tol = tol
        self.historical = historical
        self.diag_epsilon = diag_epsilon
        self.sign_epsilon = sign_epsilon
        self.init_ridge = init_ridge

        self.diagonal = np.arange(d)
        self.rows, self.cols = np.tril_indices(d, k=-1)
        indices = dict(zip(zip(self.rows, self.cols), range(len(self.rows))))
        try:
            self.sign_indices = [d + indices[tuple(pair)] for pair in phys_constraints]
        except KeyError as error:
            raise ValueError(f"Constraint {error.args[0]} is outside the strict lower triangle") from error

    def _unpack(self, design, coefficients):
        values = design @ coefficients.T
        factor = np.zeros((len(design), self.d, self.d))
        factor[:, self.diagonal, self.diagonal] = values[:, :self.d]
        factor[:, self.rows, self.cols] = values[:, self.d:]
        return values, factor

    def _initialize(self, design, residuals):
        width = self.p + 1
        self.mean_coef_ = np.linalg.lstsq(design, residuals, rcond=None)[0]
        centered = residuals - design @ self.mean_coef_
        covariance = centered.T @ centered / len(centered)

        ridge = self.init_ridge
        if self.historical:
            self.mean_coef_ = np.zeros((width, self.d))
            factor = np.eye(self.d)
        else:
            for _ in range(10):
                try:
                    precision = np.linalg.inv(covariance + ridge * np.eye(self.d))
                    factor = np.linalg.cholesky((precision + precision.T) / 2)
                    break
                except np.linalg.LinAlgError:
                    ridge *= 10
            else:
                raise np.linalg.LinAlgError("Unable to initialize a positive-definite precision")
        margin = 1e-6
        factor[self.diagonal, self.diagonal] = factor.diagonal().clip(min=self.diag_epsilon + margin)
        off = factor[self.rows, self.cols].copy()
        positions = np.asarray(self.sign_indices, dtype=int) - self.d
        off[positions] = np.minimum(off[positions], -self.sign_epsilon - margin)
        factor[self.rows, self.cols] = off
        self.factor_coef_ = np.zeros((self.d + len(self.rows), width))
        self.factor_coef_[:, -1] = np.concatenate((factor.diagonal(), off))
        self.init_factor_ = factor.copy()

    def _constraints(self, design):
        """Build the constant Jacobian of the affine constraints once per fit."""
        n, w = design.shape
        constrained = [*range(self.d), *self.sign_indices]
        matrix = np.zeros((len(constrained) * n, self.factor_coef_.size))
        for block, feature in enumerate(constrained):
            sign = 1 if feature < self.d else -1
            matrix[block * n:(block + 1) * n, feature * w:(feature + 1) * w] = sign * design
        lower = np.repeat(
            [self.diag_epsilon] * self.d + [self.sign_epsilon] * len(self.sign_indices), n
        )
        return LinearConstraint(matrix, lower, np.inf)

    def _update_mean(self, design, residuals):
        _, factor = self._unpack(design, self.factor_coef_)
        transpose = factor.transpose(0, 2, 1)
        lhs = (transpose[..., None] * design[:, None, None, :]).reshape(
            len(design) * self.d, self.d * (self.p + 1)
        )
        rhs = (transpose @ residuals[..., None]).ravel()
        estimate = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        self.mean_coef_ = estimate.reshape(self.d, self.p + 1).T

    def _covariance_loss(self, flat, design, centered):
        coefficients = flat.reshape(self.factor_coef_.shape)
        values, factor = self._unpack(design, coefficients)
        diagonal = values[:, :self.d]
        if np.any(diagonal <= 0):
            return np.inf, np.zeros_like(flat)

        if self.historical:
            transformed = (factor @ centered[..., None])[..., 0]
            derivative = transformed[:, :, None] * centered[:, None, :]
        else:
            transformed = (factor.transpose(0, 2, 1) @ centered[..., None])[..., 0]
            derivative = centered[:, :, None] * transformed[:, None, :]
        loss = (-np.log(diagonal).sum() + 0.5 * np.square(transformed).sum()) / len(design)

        derivative[:, self.diagonal, self.diagonal] -= 1 / diagonal
        diagonal_gradient = derivative[:, self.diagonal, self.diagonal]
        off_gradient = derivative[:, self.rows, self.cols]
        packed = np.column_stack((diagonal_gradient, off_gradient))
        gradient = packed.T @ design / len(design)

        weights = np.repeat([self.lambda1, self.lambda2], [self.d, len(self.rows)])[:, None]
        slopes = coefficients[:, :-1]
        gradient[:, :-1] += 2 * weights * slopes
        loss += np.sum(weights * slopes**2)
        return loss, gradient.ravel()

    def fit(self, x, residuals):
        x, residuals = np.asarray(x, dtype=float), np.asarray(residuals, dtype=float)
        if not len(x) or x.shape != (len(x), self.p) or residuals.shape != (len(x), self.d):
            raise ValueError("Expected nonempty 2D input and residual arrays with their specified dimensions")
        design = np.column_stack((x, np.ones(len(x))))
        self._initialize(design, residuals)
        constraints = self._constraints(design)

        for iteration in range(self.max_iter):
            previous_mean = self.mean_coef_.copy()
            previous_factor = self.factor_coef_.ravel().copy()
            self._update_mean(design, residuals)
            centered = residuals - design @ self.mean_coef_
            result = minimize(
                self._covariance_loss, previous_factor, args=(design, centered),
                method="SLSQP", jac=True, constraints=constraints,
                options={"maxiter": 50, "ftol": 1e-5},
            )
            if not np.isfinite(result.fun) or np.any(constraints.A @ result.x < constraints.lb - 1e-7):
                raise RuntimeError(f"Covariance optimization returned an invalid iterate: {result.message}")
            if not result.success:
                warnings.warn(f"SLSQP terminated at a feasible iterate: {result.message}", RuntimeWarning)
            self.factor_coef_ = result.x.reshape(self.factor_coef_.shape)
            self.n_iter_ = iteration + 1
            delta = np.linalg.norm(self.mean_coef_ - previous_mean) + np.linalg.norm(result.x - previous_factor)
            if delta < self.tol:
                break
        return self

    def predict_factor(self, x):
        design = np.column_stack((x, np.ones(len(x))))
        _, factor = self._unpack(design, self.factor_coef_)
        return design @ self.mean_coef_, factor

    def predict(self, x):
        mean, factor = self.predict_factor(x)
        precision = factor @ factor.transpose(0, 2, 1)
        return mean, np.linalg.inv(precision + 1e-8 * np.eye(self.d))
