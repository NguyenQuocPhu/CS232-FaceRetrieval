"""Method 1 (Nguyễn Quốc Phú): LBP histogram + chi-square.

Pipeline (4 steps):
    image -> cut face box, 112x112, gray -> LBP code per pixel (0..255)
          -> 4x4 grid, one 256-bin histogram per cell -> compare with chi-square

Based on Ahonen, Hadid, Pietikäinen, "Face Recognition with Local Binary
Patterns", ECCV 2004 (simplified: plain 256 codes, no alignment, no weights).
The first version of this method, an HSV colour histogram, is kept in
hsv_histogram.py for comparison (see README.md and ablation.py).
"""
import cv2
import numpy as np

from faceret.base import RetrievalMethod
from faceret.face import crop_box, face_box_crop

# The 8 neighbours, read clockwise from the top-left corner. Neighbour k gives
# bit k of the code. Any fixed order works; it only has to be the same for
# every pixel and every image.
NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


class LBPHistogram(RetrievalMethod):
    name = "lbp_histogram"

    def __init__(self, grid=4, size=112, metric="chi2"):
        self.grid = grid
        self.size = size
        self.metric = metric

    def describe(self):
        return f"LBP histogram (gray, 256 codes, {self.grid}x{self.grid} grid, {self.metric})"

    # ------------------------------------------------------------------ step 1
    def preprocess(self, img_bgr):
        # Only the face BOX, no eye/mouth alignment: with a coarse 4x4 grid,
        # each cell (~28x28 px) is about the size of an eye, so a few pixels of
        # misalignment barely move features across cells. Measured: alignment
        # did not help this method (it matters for deep embeddings, not here).
        face = face_box_crop(img_bgr, self.size)
        # Gray: LBP only compares brightness, colour adds little (tested:
        # LBP on R,G,B separately gave the same Hit@5 for 3x the features).
        return cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)

    def preprocess_box(self, img_bgr, box):
        # Same as preprocess(), for a given face box (group photos: one image,
        # several faces).
        return cv2.cvtColor(crop_box(img_bgr, box, self.size), cv2.COLOR_BGR2GRAY)

    # ------------------------------------------------------------------ step 2
    @staticmethod
    def lbp_codes(gray):
        """Each pixel -> 8-bit code: bit k = 1 if neighbour k >= centre.

        Why it works: the code only records whether neighbours are brighter or
        darker, not by how much. A global lighting change (+30 brightness, or
        x0.5 darker) keeps every comparison, so the code is unchanged. Colour
        histograms change completely in that case (our failure case Q06).
        Each code is a tiny local shape: edge, corner, spot or flat area.
        """
        c = gray.astype(np.int16)
        p = np.pad(c, 1, mode="edge")          # border pixels reuse their own value
        h, w = c.shape
        code = np.zeros((h, w), np.int32)
        for k, (dy, dx) in enumerate(NEIGHBOURS):
            neighbour = p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]   # whole image shifted at once
            code |= (neighbour >= c).astype(np.int32) << k
        return code

    # ------------------------------------------------------------------ step 3
    def embed(self, gray):
        """4x4 grid of 256-bin histograms -> one vector of 16*256 = 4096 numbers.

        Why a grid: a single histogram for the whole face says "how many eye
        corners" but not "where". Two different faces can have the same counts
        in different places. One histogram per cell compares eye with eye,
        mouth with mouth. Measured Hit@5: 1x1 = 6/10, 2x2 = 9/10, 4x4 = 10/10,
        8x8 = 10/10, 14x14 = 8/10 (cells too small: 64 pixels for 256 bins
        give noisy, mostly-empty histograms and are sensitive to misalignment).
        """
        code = self.lbp_codes(gray)
        h, w = code.shape
        g = self.grid
        hists = []
        for i in range(g):
            for j in range(g):
                cell = code[i * h // g:(i + 1) * h // g, j * w // g:(j + 1) * w // g]
                hist = np.bincount(cell.ravel(), minlength=256).astype(np.float32)
                # Proportions instead of counts: comparison does not depend on
                # the cell size in pixels.
                hists.append(hist / hist.sum())
        return np.concatenate(hists) / (g * g)

    # ------------------------------------------------------------------ step 4
    def similarity(self, q, X):
        """Higher = more similar (so chi-square distance is negated).

        chi2 = sum (q_i - x_i)^2 / (q_i + x_i): each bin's difference is divided
        by the bin's size. Big bins (flat skin, common to everyone) naturally
        fluctuate a lot, so a difference there is mostly noise; the same
        difference in a rare bin (eye corner, lip edge) is real and carries
        identity. Same reasoning as the chi-square test in statistics, and the
        measure used by Ahonen et al. Histogram intersection is kept as an
        option (gave the same Hit@5 on our data).
        """
        if self.metric == "chi2":
            return -(((X - q) ** 2) / (X + q + 1e-10)).sum(axis=1)   # 1e-10: avoid 0/0 on empty bins
        if self.metric == "intersection":
            return np.minimum(X, q).sum(axis=1)
        raise ValueError(self.metric)
