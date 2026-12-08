"""Two-output regression-to-classification-to-regression baseline."""

from contourpy import contour_generator
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from sklearn.ensemble import RandomForestClassifier

from .regions import Prediction, conformal_threshold


class MR2C2R:
    def __init__(self, bins, trees, max_depth, seed, jobs):
        self.bins = bins
        self.classifier = RandomForestClassifier(
            n_estimators=trees, max_depth=max_depth, random_state=seed, n_jobs=jobs,
        )

    def fit(self, x, residuals):
        self.lower_ = residuals.min(axis=0) - 1e-8
        self.upper_ = residuals.max(axis=0) + 1e-8
        edges = np.linspace(self.lower_, self.upper_, self.bins + 1)
        self.bin_centers_ = tuple(((edges[:-1] + edges[1:]) / 2).T)
        fractions = (residuals - self.lower_) / (self.upper_ - self.lower_)
        indices = (fractions * self.bins).astype(int).clip(0, self.bins - 1)
        labels = indices[:, 0] * self.bins + indices[:, 1]
        self.classifier.fit(x, labels)
        return self

    def _interpolators(self, x):
        for probability in self.classifier.predict_proba(x):
            grid = np.zeros(self.bins**2)
            grid[self.classifier.classes_] = probability
            yield RegularGridInterpolator(
                self.bin_centers_, -grid.reshape(self.bins, self.bins),
                bounds_error=False, fill_value=0.0,
            )

    def evaluate(self, fold, alphas, grid_size, protocol, n_geometry):
        cal_scores = np.array([
            interpolate(target)[0]
            for interpolate, target in zip(self._interpolators(fold.x_cal), fold.res_cal, strict=True)
        ])
        if protocol == "historical":
            thresholds = [
                np.quantile(
                    cal_scores, min(1.0, np.ceil((len(cal_scores) + 1) * (1 - alpha)) / len(cal_scores)),
                    method="higher",
                )
                for alpha in alphas
            ]
        else:
            thresholds = [conformal_threshold(cal_scores, alpha) for alpha in alphas]

        scores = np.empty(len(fold.x_test))
        areas = np.empty((len(alphas), len(scores)))
        contours = [[] for _ in alphas]
        x_axis, y_axis = np.linspace(self.lower_, self.upper_, grid_size).T
        grid_x, grid_y = np.meshgrid(x_axis, y_axis, indexing="ij")
        points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        cell_area = np.prod((self.upper_ - self.lower_) / (grid_size - 1))
        for row, interpolate in enumerate(self._interpolators(fold.x_test)):
            scores[row] = interpolate(fold.res_test[row])[0]
            grid_scores = interpolate(points)
            for i, threshold in enumerate(thresholds):
                areas[i, row] = np.count_nonzero(grid_scores <= threshold) * cell_area
                if row < n_geometry:
                    contours[i].append(
                        _boundary(x_axis, y_axis, grid_scores, threshold, fold.base_test[row])
                    )
        return {
            alpha: Prediction(scores <= threshold, areas[i],
                              dict(kind="contours", paths=contours[i]) if n_geometry else None)
            for i, (alpha, threshold) in enumerate(zip(alphas, thresholds, strict=True))
        }


def _boundary(x_axis, y_axis, grid_scores, threshold, base):
    if threshold >= grid_scores.max():
        xs, xe = x_axis[[0, -1]]
        ys, ye = y_axis[[0, -1]]
        paths = [np.array([[xs, ys], [xe, ys], [xe, ye], [xs, ye], [xs, ys]])]
    else:
        z = grid_scores.reshape(len(x_axis), len(y_axis)).T
        paths = contour_generator(x=x_axis, y=y_axis, z=z).lines(threshold)
    return [(path + base).tolist() for path in paths]
