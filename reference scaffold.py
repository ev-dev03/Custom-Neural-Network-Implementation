import random

class Layer():
    def __init__(self):
        self.nodes = []
        self.bias = 0

    def join_layer(self, next_layer):
        for node in self.nodes:
            node.output_nodes = next_layer.nodes

    def init_node_biases(self):
        for node in self.nodes:
            node.init_biases()

    def calc_node_sums(self):
        for node in self.nodes:
            node.calc_sum()

    def feedforward(self):
        for node in self.nodes():
            node.feedforward()


class Node():
    def __init__(self):
        self.current_vals = [] 
        self.sum_bias = 0
        self.sum_val = 0
        self.output_nodes = []
        self.output_biases = []

    def init_biases(self):
        for i in range(len(self.output_nodes)):
            self.output_biases.append(random.random())
        self.sum_bias = random.random()

    def calc_sum(self):
        running_sum = 0
        for val in self.current_vals:
            running_sum += val
        running_sum += self.sum_bias
        running_sum = running_sum/len(self.current_vals)
        self.sum_val = running_sum

    def feedforward(self):
        for i in range(len(self.output_nodes)):
            self.output_nodes[i].current_vals = self.sum_val*self.output_biases[i]

        
def main():
    layernums = []
    layer = None
    count = 1
    while layer != "":
        layer = input(f"Number of nodes for layer {count}: ")
        count += 1
        if layer != "":
            layernums.append(int(layer))
    print(layernums)
    layers = []
    for item in layernums:
        new_layer = []
        for i in range(item):
            new_layer.append(Node())
        layers.append(new_layer)  

    print(layers)

    

if __name__ == "__main__":
    main()