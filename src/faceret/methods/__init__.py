from .color_hist import ColorHistogram
from .sface import SFaceEmbedding

METHODS = {
    "color_hist": ColorHistogram,
    "sface": SFaceEmbedding,
}


def get_method(name: str, **kwargs):
    return METHODS[name](**kwargs)
