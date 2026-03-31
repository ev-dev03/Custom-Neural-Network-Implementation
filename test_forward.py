import linear_layer
from linear_layer import functions as f
#load function here

savename = input("Input save name to load from: ")
layers = f.load(savename)

for i in range(len(layers)):
    print(f"Layer {i+1} forward node vals:")
    listlist = layers[i].DEBUG_PRINT_NODE_LINK_FWRD_VALS()
    for node_list in listlist:
        print(node_list)
    print(f"Layer {i+1} backward node vals:")
    listlist = layers[i].DEBUG_PRINT_NODE_LINK_BKWD_VALS()
    for node_list in listlist:
        print(node_list)
    print(f"Layer {i+1} forward pass weights:")
    listlist = layers[i].DEBUG_PRINT_NODE_FWRD_WEIGHTS()
    for node_list in listlist:
        print(node_list)
    print(f"Layer {i+1} node sum biases:")
    listlist = layers[i].DEBUG_PRINT_NODE_SUM_BIAS()
    for node_list in listlist:
        print(node_list)

for i in range(len(layers)-1):
    print("Are these equal?")
    print(layers[i].DEBUG_PRINT_NODE_FWRD_NODES())
    print(layers[i+1].nodes)

input = input("Assign values \'x,y,z\': ")

print("Initiating a forward pass...")
print("Assigning values...")
inputlist = input.split(",")
print("Input values:",inputlist)
layers[0].assign_ipt(inputlist)
print("Inputs Assigned!")
print("Beginning forward passes...")
step = 0
while step < (len(layers) - 1):
    break
#run on indexes layers[step] and layers[step + 1]

#for each forward pass:
for i in range(len(layers) - 1):
#   forward pass all values
    layers[i].forward()
    print("Value forwarding complete! Resulting value lists:")
    print(layers[i+1].DEBUG_PRINT_NODE_VAL_LISTS())
#   calc sums with bias
    layers[i+1].calc_sum()
    print("Sum calculations complete! Resulting values:")
    print(layers[i+1].DEBUG_PRINT_NODE_VALS())
#   normalise outputs
    x = f.normalise(layers[i+1])
    print("Normalisation complete! Resulting values:")
    print(x.DEBUG_PRINT_NODE_VALS())
#   relu function
    x = f.relu(x)
    print("Relu function complete! Resulting values:")
    print(x.DEBUG_PRINT_NODE_VALS())
#   dropout
    x = f.dropout(x,0.25)
    print("Dropout complete!")
    print("Layer complete! Resulting values:")
    print(x.DEBUG_PRINT_NODE_VALS())

#run forward passes in relation to len/range layers?!?!?



#                 \/slightly maybe 67
#ref num 10 52 52 57 94 15 4