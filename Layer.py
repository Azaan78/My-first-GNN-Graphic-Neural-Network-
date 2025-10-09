#Imports
from Neuron import neuron, w1, bias

#Weights
w2 = [-0.5, 0.7, 0.2, 0.9]
w3 = [1.0, -0.4, 0.6, -0.8]
w4 = [0.2, 1.3, -0.9, 0.5]
weights = [w1,w2,w3,w4]

#bias
b2 = 0.1
b3 = -0.2
b4 = 0.5
biases = [bias,b2,b3,b4]

def layer(Inp, weights, biases):
    output=[]
    for list,bias in weights,biases:
        out=neuron(Inp,list,bias)
        output.append(out)

