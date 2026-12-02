"""Registry of retrieval methods: one sub-folder per method (= per team member).

    color_histogram/  Method 1 - Nguyễn Quốc Phú
    deep_embedding/   Method 2 - Lê Quang Trung

Each folder exports a subclass of faceret.base.RetrievalMethod named `Method`.
Replacing a method only touches that folder; this file does not change.
"""
from faceret.base import RetrievalMethod

from .color_histogram import Method as ColorHistogramMethod
from .deep_embedding import Method as DeepEmbeddingMethod

METHODS = {cls.name: cls for cls in (ColorHistogramMethod, DeepEmbeddingMethod)}

for _cls in METHODS.values():
    assert issubclass(_cls, RetrievalMethod), f"{_cls} must inherit RetrievalMethod"


def get_method(name: str, **kwargs) -> RetrievalMethod:
    return METHODS[name](**kwargs)
