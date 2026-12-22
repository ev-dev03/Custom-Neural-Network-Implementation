# Custom Neural Network Layer Implementation Exercise
## Overview
This project was a self-directed programming exercise to explore the internal mechanics of neural networks and improve understanding of deep learning systems.
The program allows a user to create and implement a linear neural network, with custom layer size and model depth.
The system uses a node-based approach, developing arrays of nodes and recording the connections between each node from layer to layer.
In hindsight, a branch-based approach may be more appropriate, as the node visualization model introduces unnecessary complexity in this case.
The project also includes a number of functions commonly used alongside dense layers, such as the ReLU activation function and a dropout function.

## Included Functionality
### Main File
As the system is briefly inspired by the Pytorch library, the functionalities of the system are designed to replicate a typical import. Thus, included
in the file is a class labelled 'functions', designed to be imported separately and used to call the commonly used functions as mentioned.
The files 'generate network.py' and 'test_forward.py' are the files used to actuate the system.
### Generation File
The generation file accepts a series of numerical inputs
from the user, detailing the number of nodes in each corresponding layer. After the network is successfully constructed, it can be saved as a .json file.
### Forward File
The forward file loads an existing network, then accepts a number of inputs corresponding to the size of the input layer. This input is then passed forward
through the network, providing debug prints as the data progresses through the layers, eventually resulting in a series of values corresponding to the output
size.
