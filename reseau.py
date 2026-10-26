#but: créer un réseau de neurones 
#avec deux neurone d'entrée un neurone de sortie 
#et 3 neurones dans une couche cachée

import numpy as np

import matplotlib
matplotlib.use("Agg")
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


def propagation(x,W1,B1,W2,B2):
    Z1=W1@x+B1
    A1=sigmoide(Z1)
    Z2=W2@A1+B2
    A2=sigmoide(Z2)
    return A1,A2

#test
for i in X :
    A1,A2=propagation(i,W1,B1,W2,B2)
    print(A2)
#print(np.shape(Z1))
print(np.shape(A1))
#print(np.shape(Z2))
print(np.shape(A2))


def retropropagation (x,y,A1,A2,W2):
    delta2=2*(A2-y)*A2*(1-A2)
    dW2=delta2@A1.T
    dB2=delta2
    delta1=delta2*W2.T*A1*(1-A1)
    dW1=delta1@x.T
    dB1=delta1
    return dW1,dW2,dB1,dB2

#entrainement
evolution_cout=[]
n=0.5
for i in range (1,N+1):
    cout_totale=0
    for j in range (len(X)):
        A1,A2=propagation(X[j],W1,B1,W2,B2)
        dW1,dW2,dB1,dB2=retropropagation(X[j],Y[j],A1,A2,W2)
        W1-=n*dW1
        W2-=n*dW2
        B1-=n*dB1
        B2-=n*dB2
        cout_totale+=cout(A2,Y[j]).item()

    if i%500==0 :
        print(i,cout_totale/4)
        evolution_cout.append(cout_totale/4)

plt.plot([(i+1)*500 for i in range(len(evolution_cout))],evolution_cout)
plt.savefig("cout.png")

for i in range (len(X)):
    _,A2=propagation(X[i],W1,B1,W2,B2)
    print(A2.item())