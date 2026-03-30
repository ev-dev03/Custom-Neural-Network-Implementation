import random, math

def relu(layer): #relu is stupid
    for node in layer.nodes:
        if node >= 0:
            node.val = 0
    else:
        pass
    return layer
    

def dropout(layer, factor:float) -> list: #for each item in layer, factor/1 chance of becoming 0
    for node in layer.nodes:
        if random.random()<factor:
            node.val = 0
    return layer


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