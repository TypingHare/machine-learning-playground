from re import error
from typing import TypeVar, cast

from .matrix import Matrix, matrix_add, matrix_multiply
from .vector import Vector, dot_product

TensorType = float | Vector | Matrix

T = TypeVar('T')


class UnsolvableDimensionError(error):
    def __init__(
        self,
        operation: str,
        leftShape: tuple[int, ...],
        rightShape: tuple[int, ...],
    ):
        super().__init__(
            f'Cannot perform {operation} on tensors with shapes {leftShape} '
            f'and {rightShape}'
        )


class Tensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        data: TensorType | None = None,
    ):
        """Initializes a tensor instance.

        Parameters
        ----------
        shape : tuple[int, ...]
            The shape of the tensor.
        """

        self.shape: tuple[int, ...] = shape
        self.dimension: int = len(shape)

        if data is None:
            if self.dimension == 0:
                self.data = 0.0
            elif self.dimension == 1:
                self.data = [0.0] * self.shape[0]
            elif self.dimension == 2:
                self.data = [
                    [0.0] * self.shape[1] for _ in range(self.shape[0])
                ]
        else:
            self.data: TensorType = data

    def as0d(self) -> float:
        return cast(float, self.data)

    def as1d(self) -> Vector:
        return cast(Vector, self.data)

    def as2d(self) -> Matrix:
        return cast(Matrix, self.data)

    def __repr__(self) -> str:
        if self.dimension == 0:
            return str(self.as0d())
        elif self.dimension == 1:
            return str(self.as1d())
        elif self.dimension == 2:
            return str(self.as2d())
        else:
            raise ValueError(f'Unsupported dimension: {self.dimension}')

    def __add__(self, other: 'Tensor') -> 'Tensor':
        if self.dimension == 0:
            if other.dimension == 0:
                return Tensor(self.shape, self.as0d() + other.as0d())

            raise UnsolvableDimensionError('addition', self.shape, other.shape)
        elif self.dimension == 1:
            if other.dimension == 0:
                # Broadcasting scalar addition
                val: float = other.as0d()
                return Tensor(self.shape, [e + val for e in self.as1d()])

            if other.dimension == 1:
                vector: Vector = []
                for e1, e2 in zip(self.as1d(), other.as1d()):
                    vector.append(e1 + e2)

                return Tensor(self.shape, vector)

            raise UnsolvableDimensionError('addition', self.shape, other.shape)
        elif self.dimension == 2:
            if other.dimension == 0:
                # Broadcasting scalar addition
                val: float = other.as0d()
                matrix: Matrix = []
                for row in self.as2d():
                    matrix.append([e + val for e in row])

                return Tensor(self.shape, matrix)
            elif other.dimension == 1:
                # Broadcasting vector addition (row-wise)
                vector: Vector = other.as1d()
                matrix: Matrix = []
                for row in self.as2d():
                    matrix.append([e + v for e, v in zip(row, vector)])

                return Tensor(self.shape, matrix)
            elif other.dimension == 2:
                if self.shape == other.shape:
                    return Tensor(
                        self.shape, matrix_add(self.as2d(), self.as2d())
                    )
                elif other.shape[0] == 1:
                    # Broadcasting addition (row-wise)
                    vector: Vector = other.as2d()[0]
                    matrix: Matrix = []
                    for row in self.as2d():
                        matrix.append([e + v for e, v in zip(row, vector)])

                    return Tensor(self.shape, matrix)
                elif other.shape[1] == 1:
                    # Broadcasting addition (column-wise)
                    vector: Vector = [row[0] for row in other.as2d()]
                    matrix: Matrix = []
                    for row, v in zip(self.as2d(), vector):
                        matrix.append([e + v for e in row])

                    return Tensor(self.shape, matrix)

            raise UnsolvableDimensionError('addition', self.shape, other.shape)
        else:
            raise ValueError(f'Unsupported dimension: {self.dimension}')

    def __mul__(self, other: 'Tensor') -> 'Tensor':
        if self.dimension == 0:
            return Tensor(self.shape, self.as0d() * other.as0d())
        elif self.dimension == 1:
            return Tensor(self.shape, dot_product(self.as1d(), other.as1d()))
        elif self.dimension == 2:
            return Tensor(
                self.shape, matrix_multiply(self.as2d(), other.as2d())
            )
        else:
            raise ValueError(f'Unsupported dimension: {self.dimension}')
