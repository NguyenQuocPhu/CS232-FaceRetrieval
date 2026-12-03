"""Method 1, FIRST VERSION (v0): HSV colour histogram. Kept for comparison;
the final method 1 is the LBP histogram in method.py.

v0 design: aligned 112x112 face, HSV H x S histogram (16x8 bins), 2x2 grid,
histogram intersection (Swain & Ballard, "Color Indexing", IJCV 1991).
Result: Hit@5 7/10. Failure: colour depends on lighting more than on identity
(query Q06), which motivated switching to LBP (see README.md, RELATED_WORK.md).
"""
import cv2
import numpy as np

from faceret.base import RetrievalMethod


class ColorHistogram(RetrievalMethod):
    name = "hsv_histogram"

    def __init__(self, h_bins=16, s_bins=8, v_bins=1, grid=2, metric="intersection",
                 color_space="hsv"):
        self.h_bins, self.s_bins, self.v_bins = h_bins, s_bins, v_bins
        self.grid = grid
        self.metric = metric
        self.color_space = color_space

    def describe(self):
        return (f"Color histogram ({self.color_space.upper()} {self.h_bins}x{self.s_bins}x{self.v_bins} bins, "
                f"{self.grid}x{self.grid} grid, {self.metric})")

    def _cell_hist(self, cell):
        if self.color_space == "hsv":
            img = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV)
            ranges = [0, 180, 0, 256, 0, 256]
        else:  # rgb (OpenCV channel order B,G,R)
            img = cell
            ranges = [0, 256, 0, 256, 0, 256]
        hist = cv2.calcHist([img], [0, 1, 2], None,
                            [self.h_bins, self.s_bins, self.v_bins], ranges).flatten()
        return hist / (hist.sum() + 1e-8)

    def embed(self, face_bgr):
        h, w = face_bgr.shape[:2]
        g = self.grid
        cells = []
        for i in range(g):
            for j in range(g):
                cell = face_bgr[i * h // g:(i + 1) * h // g, j * w // g:(j + 1) * w // g]
                cells.append(self._cell_hist(cell))
        return np.concatenate(cells).astype(np.float32) / (g * g)

    def similarity(self, q, X):
        if self.metric == "intersection":
            return np.minimum(X, q[None, :]).sum(axis=1)
        if self.metric == "chi2":
            return -0.5 * (((X - q) ** 2) / (X + q + 1e-10)).sum(axis=1)
        if self.metric == "bhattacharyya":
            return np.sqrt(X * q[None, :]).sum(axis=1)
        raise ValueError(self.metric)
