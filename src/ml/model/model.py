from abc import ABC
from typing import Any

from ml.tensor import Tensor


class Model(ABC):
    def __init__(self, name: str, parameters: dict[str, Tensor]) -> None:
        self.name: str = name
        self.parameters: dict[str, Tensor] = parameters
        self.submodels: list[Model] = []
        self.buffer: dict[str, Any] = {}
        self.training: bool = True

    def add_submodel(self, model: 'Model') -> None:
        self.submodels.append(model)

    def forward(self, x: Tensor) -> Tensor:
        if len(self.submodels) == 0:
            raise ValueError('No submodels found')

        self.buffer['x'] = x
        for submodel in self.submodels:
            x = submodel.forward(x)

        self.buffer['y'] = x
        return x

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False
        for submodel in self.submodels:
            submodel.eval()

    def init_parameters(self) -> None:
        pass
