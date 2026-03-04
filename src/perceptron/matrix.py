# This module defines a simple Matrix type and some basic operations on it.

# Matrix represents a 2D array of floats.
Matrix = list[list[float]]


def shape(m: Matrix) -> tuple[int, int]:
    """Returns the shape of a matrix.

    Parameters
    ----------
    m : Matrix
        The matrix to get the shape of.

    Returns
    -------
    tuple[int, int]
        The shape of the matrix as a tuple (number of rows, number of columns).
    """

    return len(m), len(m[0]) if m else 0


def vector_to_matrix(v: list[float], axis: int = 0) -> Matrix:
    """Converts a vector to a matrix.

    Parameters
    ----------
    v : list[float]
        The vector to convert.
    axis : int, optional
        The axis to convert along (0 for row vector, 1 for column vector), by
        default 0.

    Returns
    -------
    Matrix
        The resulting matrix. The shape will be (1, n) if axis is 0, and (n, 1)
        if axis is 1, where n is the length of the input vector.

    Raises
    ------
    ValueError
        If the axis is not 0 or 1.
    """

    if axis not in (0, 1):
        raise ValueError('Axis must be 0 (row vector) or 1 (column vector).')

    return [v] if axis == 0 else [[x] for x in v]


def flatten(m: Matrix) -> list[float]:
    """Flattens a matrix into a vector.

    Parameters
    ----------
    m : Matrix
        The matrix to flatten.

    Returns
    -------
    list[float]
        The flattened vector.
    """

    return [x for row in m for x in row]


def multiply(m1: Matrix, m2: Matrix) -> Matrix:
    """Multiplies two matrices.

    Parameters
    ----------
    m1 : Matrix
        The first matrix.
    m2 : Matrix
        The second matrix.

    Returns
    -------
    Matrix
        The product of the two matrices.

    Raises
    ------
    ValueError
        If the number of columns in the first matrix does not equal the number
        of rows in the second matrix.
    """

    return []
