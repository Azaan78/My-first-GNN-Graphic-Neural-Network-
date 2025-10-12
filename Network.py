#Imports
from Neuron import Sigmoid, Relu, Inp
from Layer import Layer, weights, biases

#Forward propegation
'''This is my first attempt at forward propegation, I have now decided to replace this
function with a new attempt using the activation variable instead of a count based loop'''
def Forward_Propegation(Inp, weights, biases):
    current_input = Inp
    #Looping three times for hidden layers, excluding input and ouput layers
    count = 3
    while count != 0:
        #Saves a list of first layers results
        Out_list=Layer(current_input, weights, biases)
        print(Out_list)
        #Loops through list of items from first layer and runs Relu function (loops one less time so final loop doesnt use Relu)
        length = len(Out_list)-1
        for item in range(0, length):
            Out_list[item] = Relu(Out_list[item])
        #Overwrites the current input with the outputs of the last layer and count decreses by 1
        current_input = Out_list
        count -= count
        #Running final time without Relu function
        Out_list=Layer(current_input, weights, biases)
    #Once three layers of the network have passed, loop through the output list and run sigmoid
    Out_layer = []
    for Val in Out_list:
        z = Sigmoid(Val)
        Out_layer.append(z)
    return Out_layer

#Backward progegation
def Back_Propegation():
    loss = 0.5 * ()
    return loss