"""Registry of retrieval methods, one sub-folder per team member.

Each member folder exports a class `Method` (in method.py) with:
    name: str, describe(), embed(face_bgr_112) -> vector, similarity(q, X) -> scores
Adding/replacing a method only touches that member's own folder.
"""
from .partner_embedding import Method as PartnerMethod
from .phu_color_hist import Method as PhuMethod

METHODS = {cls.name: cls for cls in (PhuMethod, PartnerMethod)}


def get_method(name: str, **kwargs):
    return METHODS[name](**kwargs)
