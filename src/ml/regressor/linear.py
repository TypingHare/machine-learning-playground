from typing import override

from ml.model import Model
from ml.tensor import Matrix, Tensor, Vector, dot_product


def forward(w: Vector, b: float, x: Vector) -> float:
    """The forward process of linear regression.

    This function returns of result of

        y = wx + b

    Parameters
    ----------
    w : Vector
        The weight vector.
    b : float
        The bias.
    x : Vector
        The input vector.

    Returns
    -------
    float
        The result of (wx + b).
    """

    return dot_product(w, x) + b


def closed_form_solution(X: Matrix) -> tuple[Vector, float]:
    """Produces of closed form solution of linear regression.

    The closed form solution of linear regression with MSE is

        w' = (X^TX)^(-1)X^Ty

    Parameters
    ----------
    X : Matrix
        A vector of inputs.

    Returns
    -------
    tuple[Vector, float]
        A 2-tuple containing a resulting weight vector and bias.
    """

    _ = X
    return [], 0.0


class Linear(Model):
    def __init__(self, shape: tuple[int, int]) -> None:
        super().__init__(
            'Linear',
            {
                'w': Tensor(shape),
                'b': Tensor((shape[1],)),
            },
        )

    @override
    def forward(self, x: Tensor) -> Tensor:
        """Linear forward.
        x = (m, d), w = (d, k), b = (1, k)
        """
        if 'w' not in self.parameters or 'b' not in self.parameters:
            pass

        w = self.parameters['w']
        b = self.parameters['b']

        return x * w + b

    @override
    def init_parameters(self) -> None:
        pass
