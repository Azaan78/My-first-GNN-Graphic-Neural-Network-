#Imports
from Neuron import Sigmoid, Relu, Inp
from Layer import Layer, weights1, biases1

#variable
activation = ['relu','relu','relu','sigmoid']
layer1 = [weights1, biases1]

#Layer 2 variables
w5 = [0.5, -0.3, 0.8, 0.1]
w6 = [0.9, 0.2, -0.5, 1.0]
w7 = [0.7, -0.6, 0.3, -0.2]
w8 = [0.4, 0.5, -0.8, 0.9]
weights2 = [w5, w6, w7, w8]
biases2 = [0.2, -0.4, 0.1, 0.3]
layer2 = [weights2, biases2]

#Layer 3 variables
w9 = [0.3, -0.7, 0.5, 0.9]
w10 = [-0.2, 0.4, -0.6, 0.8]
w11 = [0.9, -0.1, 0.2, -0.5]
w12 = [0.1, 0.6, -0.8, 0.3]
weights3 = [w9, w10, w11, w12]
biases3 = [0.15, -0.25, 0.05, 0.4]
layer3 = [weights3, biases3]

#Layer 4 variables
w13 = [0.2, 0.8, -0.9, 0.5]
w14 = [-0.7, 0.3, 0.4, -0.6]
w15 =  [0.9, -0.2, 0.1, 0.7]
w16 =  [0.6, 0.5, -0.3, 0.2]  
weights4 = [w13,w14,w15,w16]
biases4 = [-0.1, 0.25, 0.35, -0.3]
layer4= [weights4, biases4]


hidden_layers = [layer1, layer2, layer3, layer4]

#Forward propegation
'''This is my second attempt at forward propegation, I am now using a list called activation
this is now zipped in the layer function (which I have adapted) so with each pass we know which
activation is required (input layer is none, hidden layers are relu and output is sigmoid)'''

def Forward_Propegation(Inp, hidden_layers, activation):
    #Initialises current input tracker
    current_input = Inp
    #Loops for each layer
    for (weights, bias), act in zip(hidden_layers, activation):
        #Runs weight and bias through a layer of neurons
        z = Layer(current_input, weights, bias)
        #Runs if hidden layer
        if act == 'relu':
            #Passes the list from current_input through a Relu function to ensure values are larger than 0
            current_input = [Relu(x) for x in z]
        #Runs if output layer
        elif act == 'sigmoid':
            #Final layer passed through sigmoid and returns a list of sigmoid values
            out = []
            for item in z:
                x = Sigmoid(item)
                out.append(x)
            return out
        #For validation
        elif act == 'none':
            print('No activation mentioned')
            current_input = z

prediction = (Forward_Propegation(Inp, hidden_layers, activation))

#Back propagation

'''Here I am have pause back propagation as cannot do so if there is no goal, I have now shifted to a inspired quantum GNN '''
#def Backward_Propegation():
    