import random
import functions as f


class Node(): #node class
    def __init__(self):
        self.val = 0
        self.forward_nodes = []
        self.forward_weights = []
        self.backward_nodes = []
        self.sum_bias = 0
        

class InputNode(Node):
    def __init__(self):
        super().__init__()
        self.backward_nodes = None
        self.sum_bias = None

    def rand_init(self): #initiate random values for forward weights
        for i in range(len(self.forward_nodes)):    
            self.forward_weights.append(random.uniform(-1,1))

    def self_load(self, forward_weights, sum_bias): #load saved node values and forward weights
        self.forward_weights = forward_weights

    def forward(self):
        for i in range(len(self.forward_nodes)):
            self.forward_nodes[i].val_list.append(self.val*self.forward_weights[i]) #EWWWW
            

class HiddenNode(Node):
    def __init__(self):
        super().__init__()
        self.val_list = []

    def rand_init(self): #initiate random values
        self.sum_bias = random.uniform(-1,1)
        for i in range(len(self.forward_nodes)):    
            self.forward_weights.append(random.uniform(-1,1))
        
    def self_load(self, forward_weights, sum_bias): #load saved node values and forward weights
        self.forward_weights = forward_weights
        self.sum_bias = sum_bias

    def calc_sum(self): #do i take an average of sums? acivation function then normalisation?
        total = 0
        for i in self.val_list:
            total += i
        self.val = total

    def forward(self):
        for i in range(len(self.forward_nodes)):
            self.forward_nodes[i].val_list.append(self.val*self.forward_weights[i]) #EWWWW

class OutputNode(Node):
    def __init__(self):
        super().__init__()
        self.forward_nodes = None
        self.forward_weights = None

    def rand_init(self): #initiate random values
        self.sum_bias = random.uniform(-1,1)

    def self_load(self, forward_weights, sum_bias): #load saved sum bias
        self.sum_bias = sum_bias

    def calc_sum(self):
        pass

    
class Layer(): #layer class
    def __init__(self):
        self.nodes = []
        self.next_layer = None #possibly redundant, included for safety
        self.prev_layer = None

    def rand_init(self):
        for node in self.nodes:
            node.rand_init()

    def calc_sum(self):
        for node in self.nodes:
            node.calc_sum()

    def forward(self):
        for node in self.nodes:
            node.forward()

    def DEBUG_PRINT_NODE_VALS(self):
        node_vals = []
        for node in self.nodes:
            node_vals.append(node.val)
        return node_vals
    
    def DEBUG_PRINT_NODE_LINK_FWRD_VALS(self):
        node_vals = []
        for node_w_list in self.nodes:
            val_list = []
            if node_w_list.forward_nodes != None:
                for node in node_w_list.forward_nodes:
                    val_list.append(node.val)
            else:
                val_list.append(None)
            node_vals.append(val_list)
        return(node_vals)

    def DEBUG_PRINT_NODE_LINK_BKWD_VALS(self):
        node_vals = []
        for node_w_list in self.nodes:
            val_list = []
            if node_w_list.backward_nodes != None:
                for node in node_w_list.backward_nodes:
                    val_list.append(node.val)
            else:
                val_list.append(None)
            node_vals.append(val_list)
        return(node_vals)
    
class InputLayer(Layer):
    def __init__(self):
        super().__init__()

    def assign_ipt(self, input_list:list):
        for i in range(len(self.nodes)):
            self.nodes[i] = input_list[i]
    

def gen_ipt_layer(num_nodes:int):
    node_list = []
    for i in range(num_nodes): #generate given number of nodes
        new_node = InputNode()
        node_list.append(new_node)
    layer = InputLayer() #generate layer object and bind list of nodes
    layer.nodes = node_list
    return layer

def gen_hidden_layer(num_nodes:int):
    node_list = []
    for i in range(num_nodes): #generate given number of nodes
        new_node = HiddenNode()
        node_list.append(new_node)
    layer = Layer() #generate layer object and bind list of nodes
    layer.nodes = node_list
    return layer

#this system relies on the nodes staying the same order, which seems yucky but node order theoretically shouldn't change
#but if it does, it's fucked because it utilses pointing to indexes rather than directly to nodes
def link_layer(layer1, layer2):
    layer1.next_layer = layer2
    layer2.prev_layer = layer1
    for node in layer1.nodes: #for every nodes in the first layer, point to the list of nodes in the second layer
        node.forward_nodes = layer2.nodes
    for node in layer2.nodes: #link second layer nodes to first to give reference for backprop
        node.backward_nodes = layer1.nodes