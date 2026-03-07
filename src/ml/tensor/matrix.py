# This module defines a simple Matrix type and some basic operations on it.

from .vector import Vector, dot_product

# Matrix represents a 2D array of floats.
Matrix = list[list[float]]


def shape_of(matrix: Matrix) -> tuple[int, int]:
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

    return len(matrix), len(matrix[0])


def vector_to_matrix(v: Vector, axis: int = 0) -> Matrix:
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


def transpose(matrix: Matrix) -> Matrix:
    """Transposes a matrix.

    Parameters
    ----------
    matrix : Matrix
        The matrix to transpose.

    Returns
    -------
    Matrix
        The transposed matrix.
    """

    m, n = shape_of(matrix)
    matrix_t: Matrix = [[] for _ in range(n)]
    for i in range(m):
        for j in range(n):
            matrix_t[j].append(matrix[i][j])

    return matrix_t


def matrix_add(matrix_1: Matrix, matrix_2: Matrix) -> Matrix:
    m1, n1 = shape_of(matrix_1)
    if (m1, n1) != shape_of(matrix_2):
        raise ValueError('Shapes of two matrices are not identical')

    ans: Matrix = [[] for _ in range(m1)]
    for i in range(m1):
        for j in range(n1):
            ans[i].append(matrix_1[i][j] + matrix_2[i][j])

    return ans


def matrix_multiply(matrix_1: Matrix, matrix_2: Matrix) -> Matrix:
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

    m1, n1 = shape_of(matrix_1)
    m2, n2 = shape_of(matrix_2)
    if n1 != m2:
        raise ValueError(
            f"matrix dimension doesn't matrix ({m1} x {n1}) x ({m2} x {n2})"
        )

    m2t: Matrix = transpose(matrix_2)
    ans: Matrix = [[] for _ in range(m1)]
    for i, m1_row in enumerate(matrix_1):
        for m2t_row in m2t:
            ans[i].append(dot_product(m1_row, m2t_row))

    return ans
