#Imports
from Neuron import Neuron, w1, b1, Inp

#Weights
'''Requires multiple different weights for the same outputs, each list weight responds to a differen neuron'''
w2 = [-0.5, 0.7, 0.2, 0.9]
w3 = [1.0, -0.4, 0.6, -0.8]
w4 = [0.2, 1.3, -0.9, 0.5]
#List of all weight lists
weights1 = [w1,w2,w3,w4]

#bias
'''Requires multiple different biases for the same outputs, each bias responds to a differen neuron'''
b2 = 0.1
b3 = -0.2
b4 = 0.5
#list of all biases
biases1 = [b1,b2,b3,b4]

#Layer section
def Layer(Inp, weights, biases):
    output=[]
    #Loops through the list of weight lists and list of biases, then at each pass runs a neuron and appends to a list
    for weight,bias in zip (weights, biases):
        out = Neuron(Inp,weight,bias)
        output.append(out)
    return output
