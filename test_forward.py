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
#run on indexes layers[step] and layers[step + 1]

#for each forward pass:
#   forward pass all values
#   calc sums with bias
#   normalise outputs
#   relu function
#   dropout

#run forward passes in relation to len/range layers?!?!?