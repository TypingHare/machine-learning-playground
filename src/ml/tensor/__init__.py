from .matrix import (
    Matrix,
    matrix_multiply,
    shape_of,
    transpose,
    vector_to_matrix,
)
from .tensor import Tensor
from .vector import Vector, dot_product

__all__ = [
    'Vector',
    'dot_product',
    'Matrix',
    'shape_of',
    'vector_to_matrix',
    'transpose',
    'matrix_multiply',
    'Tensor',
]
