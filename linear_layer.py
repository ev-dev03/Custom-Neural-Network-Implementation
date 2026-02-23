import random

class Node(): #node class
    def __init__(self):
        self.val = 0
        self.forward_nodes = []
        self.forward_weights = []
        self.sum_bias = 0

    def rand_self_init(self): #initiate random values for self
        self.val = random.random()
        self.sum_bias = random.random()

    def rand_connect_init(self): #initiate random values for forward nodes
        for i in range(len(self.forward_nodes)):
            self.forward_weights.append(random.random())

    def self_load(self, val, sum_bias): #load saved node values
        self.val = val
        self.sum_bias = sum_bias

    def connect_load(self,forward_weights): #load saved forward weights
        self.forward_weights = forward_weights

    
class Layer(): #layer class
    def __init__(self):
        self.nodes = []
        self.next_layer = None #possibly redundant, included for safety


def gen_layer(num_nodes):
    node_list = []
    for i in range(num_nodes): #generate given number of nodes
        new_node = Node()
        new_node.rand_self_init()
        node_list.append(new_node)
    layer = Layer() #generate layer object and bind list of nodes
    layer.nodes = node_list
    return layer


def link_layer(layer1, layer2):
    layer1.next_layer = layer2
    for node in layer1.nodes: #for every nodes in the first layer, point to the list of nodes in the second layer
        node.forward_nodes = layer2.nodes