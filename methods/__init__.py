"""Registry of retrieval methods: one sub-folder per method (= per team member).

    lbp_histogram/    Method 1 - Nguyễn Quốc Phú (+ its first version, hsv_histogram)
    deep_embedding/   Method 2 - Lê Quang Trung

Each folder exports a subclass of faceret.base.RetrievalMethod named `Method`.
Replacing a method only touches that folder; this file does not change.
"""
from faceret.base import RetrievalMethod

from .deep_embedding import Method as DeepEmbeddingMethod
from .lbp_histogram import BaselineV0 as HSVHistogramV0
from .lbp_histogram import Method as LBPHistogramMethod

# Order = column order in results/results_table.md (v0 last, for comparison)
METHODS = {cls.name: cls for cls in (LBPHistogramMethod, DeepEmbeddingMethod, HSVHistogramV0)}

for _cls in METHODS.values():
    assert issubclass(_cls, RetrievalMethod), f"{_cls} must inherit RetrievalMethod"


def get_method(name: str, **kwargs) -> RetrievalMethod:
    return METHODS[name](**kwargs)
