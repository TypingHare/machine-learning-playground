# This module defines a type alias for vectors and functions for vector
# operations.

# Vector represents a 1D array of floats.
Vector = list[float]


def dot_product(v1: list[float], v2: list[float]) -> float:
    """Returns the dot product (or scalar product) of two vectors.

    Parameters
    ----------
    v1 : list[float]
        The first (left) vector.
    v2 : list[float]
        The second (right) vector.

    Returns
    -------
    float
        The dot product of the two vectors.
    """

    return sum(x * y for x, y in zip(v1, v2))
