"""Method 1 (Nguyễn Quốc Phú): HSV color histogram of the aligned face.

Design choices (each can be changed for the ablation in methods/color_histogram/ablation.py):
- Input: the aligned 112x112 face crop (shared with method 2), so the
  background / clothes do not dominate the histogram.
- Color space HSV instead of RGB: Hue and Saturation describe skin/hair color
  and are less sensitive to brightness than R,G,B. We use only H and S
  (2D histogram, 16 x 8 bins) and drop V by default to reduce the effect of
  lighting.
- Spatial grid 2x2: one histogram per quadrant, concatenated. A single global
  histogram loses all layout; a grid keeps a bit of "where" the colors are
  (hair on top, skin in the middle, beard/mouth at the bottom).
- Each cell histogram is L1-normalised (sums to 1), so image size doesn't matter.
- Similarity: histogram intersection (sum of min) by default; chi-square and
  Bhattacharyya are also available.
"""
import cv2
import numpy as np

from faceret.base import RetrievalMethod


class ColorHistogram(RetrievalMethod):
    name = "color_histogram"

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
