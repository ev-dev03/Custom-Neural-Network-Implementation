import random, math, os, json

#------------------------------------------------------------------------------------------

class functions(): #static functions
    @staticmethod
    def relu(layer): #relu is stupid
        for node in layer.nodes:
            if node.val <= 0:
                node.val = 0
        else:
            pass
        return layer
        
    @staticmethod
    def dropout(layer, factor:float) -> list: #for each item in layer, factor/1 chance of becoming 0
        for node in layer.nodes:
            if random.random()<factor:
                node.val = 0
        return layer

    @staticmethod
    def normalise(layer):
        values = []
        for node in layer.nodes:
            values.append(node.val)
        mean = (sum(values))/(len(values))
        x = 0
        for item in values:
            x += (item-mean)**2
        variance = x/(len(values))
        for node in layer.nodes:
            old_value = node.val
            node.val = (old_value-mean)/(math.sqrt(variance + (1e-5)))
        return layer
    
    @staticmethod
    def save(layers, savename):
        try:
            os.makedirs("saves",exist_ok = True)
            f = open(("saves/"+savename+".json"),"x")

            data = []
            for layer in layers:
                layer_data = {}
                forward_weights = []
                sum_bias = []
                for node in layer.nodes:
                    forward_weights.append(node.forward_weights)
                    sum_bias.append(node.sum_bias)
                layer_data.update({"fwd_weights":forward_weights, "sum_bias":sum_bias})
                data.append(layer_data)

            json.dump(data,f,indent=4)
            print("Successfully saved network at \"saves/"+savename+".json\"")
        except Exception as e:
                if e is FileExistsError:
                    print("That save name already exists.")
                else:
                    print(e)

    @staticmethod
    def load(savename):
        try:
            if savename.endswith(".json") == False:
                savename = (savename+".json")
            savepath = "saves/"+savename
            with open(os.path.join(savepath),"r") as f:
                print("File found! Attempting to load model...")
                data = json.load(f)
                print(data)
                layers = []
                first = True
                for layer_data in data:
                    print("Generating layer...")
                    node_count = len(layer_data.get("sum_bias"))
                    if first == True:
                        layer = gen_ipt_layer(int(node_count))
                        first = False
                    else:
                        layer = gen_hidden_layer(int(node_count))
                    layers.append(layer)

                    if len(layers) > 1:
                        print("Linking to previous layer...")
                        link_layer(layers[-2],layer)
                        print("Layer linked!")
                for i in range(len(layers)):
                    forward_weights = data[i].get("fwd_weights")
                    sum_bias = data[i].get("sum_bias")
                    layers[i].self_load(forward_weights,sum_bias)
                    print("Successfully loaded weights and biases for a layer...")
            print("Successfully loaded model!")
            return layers




        except Exception as e:
            if e is FileNotFoundError:
                print("File not found.")
            else:
                print(e)
            

#------------------------------------------------------------------------------------------

class Node(): #node class
    def __init__(self):
        self.val = 0
        self.forward_nodes = []
        self.forward_weights = []
        self.backward_nodes = []
        self.sum_bias = 0

    def forward(self):
        for i in range(len(self.forward_nodes)):
            print("self val, self weight",self.val, self.forward_weights[i])
            self.forward_nodes[i].val_list.append(self.val*self.forward_weights[i]) #EWWWW
        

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

    def forward(self):
        pass

    
class Layer(): #layer class
    def __init__(self):
        self.nodes = []
        self.next_layer = None #possibly redundant, included for safety
        self.prev_layer = None

    def rand_init(self):
        for node in self.nodes:
            node.rand_init()

    def self_load(self,forward_weights,sum_bias):
        for i in range(len(self.nodes)):
            self.nodes[i].self_load(forward_weights[i],sum_bias[i])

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
    
    def DEBUG_PRINT_NODE_VAL_LISTS(self):
        node_vals = []
        for node in self.nodes:
            node_vals.append(node.val_list)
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
    
    def DEBUG_PRINT_NODE_FWRD_WEIGHTS(self):
        node_vals = []
        for node_w_list in self.nodes:
            val_list = []
            if node_w_list.forward_weights != None:
                for weight in node_w_list.forward_weights:
                    val_list.append(round(weight,8))
            else:
                val_list.append(None)
            node_vals.append(val_list)
        return(node_vals)
    
    def DEBUG_PRINT_NODE_SUM_BIAS(self):
        node_vals = []
        for node_w_bias in self.nodes:
            val_list = []
            if node_w_bias.sum_bias != None:
                val_list.append(node_w_bias.sum_bias)
            else:
                val_list.append(None)
            node_vals.append(val_list)
        return(node_vals)
    
    def DEBUG_PRINT_NODE_FWRD_NODES(self):
        node_vals = []
        for node_w_list in self.nodes:
            val_list = []
            if node_w_list.forward_nodes != None:
                for node in node_w_list.forward_nodes:
                    val_list.append(node)
            else:
                val_list.append(None)
            node_vals.append(val_list)
        return(node_vals)


    
class InputLayer(Layer):
    def __init__(self):
        super().__init__()

    def assign_ipt(self, input_list:list):
        for i in range(len(self.nodes)):
            self.nodes[i].val = float(input_list[i])
    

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