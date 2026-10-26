#but: créer un réseau de neurones 
#avec deux neurone d'entrée un neurone de sortie 
#et 3 neurones dans une couche cachée

import numpy as np
import matplotlib.pyplot as plt 

#nombre d'epoch
N= 10000

#données tests pour apprendre la fonction XOR
X=np.array([[0,0],[1,0],[0,1],[1,1]]).reshape(4,2,1)
Y=[0,1,1,0]

def sigmoide (x):
    return 1/(1+np.exp(-x))

def cout (a,y):
    return (a-y)**2

#initialisation :
np.random.seed(42)
W1=np.random.randn(3, 2)
B1=np.zeros((3,1))
W2=np.random.randn(1,3)
B2=np.zeros((1,1))


def propagation_avant(x,W1,B1,W2,B2):
    Z1=W1@x+B1
    A1=sigmoide(Z1)
    Z2=W2@A1+B2
    A2=sigmoide(Z2)
    return Z1,A1,Z2,A2

#test
for i in X :
    Z1,A1,Z2,A2=propagation_avant(i,W1,B1,W2,B2)
    print(A2)
print(np.shape(Z1))
print(np.shape(A1))
print(np.shape(Z2))
print(np.shape(A2))

