#Imports
import math

#Variables and constants
'''Inputs and their weight'''
Inp = [0.6, 0.2, 1.3, 2.4]
w1 = [0.8, 0.3, -1, 1.1]
b1 = 0.35
#Value its meant to be
True_value = 10
#Learning rate
Lr = 0.15

#Math functions
'''Used to ensure that values being passed in the hidden layer are 0 or higher, no negative numbers (less than zero)'''
def Relu(x):
    return max(0, x)

'''Triggers in the output layer of the neural network, it then takes the final values and runs the 'sigmoid' function
which is responsible for calculating the probability of the network ai thinking it is correct (AI confidemce from 0-1)'''
def Sigmoid(z):
    return 1 / (1 + (math.exp(-z) ) )

#Neuron section
def Neuron(Inp, w1, b1):
    #Calculate sum + bias of inputs and weights
    z = sum(x * y for x,y in zip (Inp, w1)) + b1
    #Runs and returns sigmoid of sum value
    return z
