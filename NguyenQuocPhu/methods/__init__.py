"""Registry of retrieval methods in this folder (Nguyễn Quốc Phú, method 1).

    lbp_histogram/    final method 1 (LBP histogram) + its first version (HSV histogram)

Method 2 (deep embedding, Lê Quang Trung) lives in ../LeQuangTrung/.
Each method is a subclass of faceret.base.RetrievalMethod.
"""
from faceret.base import RetrievalMethod

from .lbp_histogram import BaselineV0 as HSVHistogramV0
from .lbp_histogram import Method as LBPHistogramMethod

# Order = column order in the results tables (v0 last, for comparison)
METHODS = {cls.name: cls for cls in (LBPHistogramMethod, HSVHistogramV0)}

for _cls in METHODS.values():
    assert issubclass(_cls, RetrievalMethod), f"{_cls} must inherit RetrievalMethod"


def get_method(name: str, **kwargs) -> RetrievalMethod:
    return METHODS[name](**kwargs)
