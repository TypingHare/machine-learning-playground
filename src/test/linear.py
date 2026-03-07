from ml.regressor.linear import Linear
from ml.tensor import Tensor

if __name__ == '__main__':
    linear = Linear((3, 2))
    linear.parameters['w'].data = [[1.0, 3.0], [2.0, 0.0], [3.0, 4.0]]
    linear.parameters['b'].data = [0.5, 1.5]

    y = linear.forward(Tensor((1, 3), [[3.0, 4.0, 5.0]]))

    print(y.data)
