import random

def relu(layer:list): #relu is stupid
    for node in layer:
        if node >= 0:
            node.val = 0
    else:
        pass
    return layer
    

def dropout(layer:list, factor:float) -> list: #for each item in layer, factor/1 chance of becoming 0
    for node in layer:
        if random.random()<factor:
            node.val = 0
    return layer