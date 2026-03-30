import random
import functions as f

class node():
    def __init__(self):
        self.val = random.uniform(-10,10)
    
class thing():
    def __init__(self):
        self.nodes = []
    
layer = thing()
for i in range(5):
    node_item = node()
    layer.nodes.append(node_item)

result_layer = f.normalise(layer)
for nodes in result_layer.nodes:
    print(nodes.val)