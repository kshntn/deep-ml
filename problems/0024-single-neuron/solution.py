import math
import numpy

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Your code here
    w_sum=numpy.dot(features,weights)+bias
    probabilities=1/(1+numpy.exp(-w_sum))
    mse=numpy.square(numpy.subtract(labels, probabilities)).mean()
    return probabilities, mse