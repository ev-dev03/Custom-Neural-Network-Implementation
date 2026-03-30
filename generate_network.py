import linear_layer as lnlr
import functions as f
import json
import os

layers = []
node_count = 0

# put input layer here
node_count = input("Input number of input nodes: ")
layer = lnlr.gen_ipt_layer(int(node_count))
print(f"Node values: {layer.DEBUG_PRINT_NODE_VALS()}")
layers.append(layer)
while node_count != '':
    
    node_count = input(f"Input number of nodes for hidden layer {len(layers)}: ")
    if node_count != '':
        layer = lnlr.gen_hidden_layer(int(node_count))
        print(f"Node values: {layer.DEBUG_PRINT_NODE_VALS()}")
        layers.append(layer)

        if len(layers) > 1:
            print("Attempting to  to previous layer...")
            lnlr.link_layer(layers[-2],layer)
            print("Successfully linked!")

#randomly initiate all variables
print("Randomly initiating all variables...")
for layer in layers:
    layer.rand_init()



for i in range(len(layers)):
    print(f"Layer {i+1} forward node vals:")
    listlist = layers[i].DEBUG_PRINT_NODE_LINK_FWRD_VALS()
    for node_list in listlist:
        print(node_list)
    print(f"Layer {i+1} backward node vals:")
    listlist = layers[i].DEBUG_PRINT_NODE_LINK_BKWD_VALS()
    for node_list in listlist:
        print(node_list)

savename = input("Input Network Save Name: ")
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
        print(e)