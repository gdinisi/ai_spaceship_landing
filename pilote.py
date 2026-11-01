import numpy as np
from fusee import Fusee

#constantes du réseau
N_entree=7
N_sortie=2
N_cachee=16
graine=3

def sigmoide (x):
    return 1/(1+np.exp(-x))

def tanh(x):
    return np.tanh(x)
    
def init_poids(rng):
    W1=rng.standard_normal((N_cachee, N_entree))
    B1=np.zeros((N_cachee,1))
    W2=rng.standard_normal((N_sortie,N_cachee))
    B2=np.zeros((N_sortie,1))
    return W1,B1,W2,B2


def propagation(x,W1,B1,W2,B2):
    x=x.reshape(N_entree,1)
    Z1=W1@x+B1
    A1=tanh(Z1)
    Z2=W2@A1+B2
    A2=sigmoide(Z2)
    return float(A2[0][0]),float(A2[1][0])

if __name__ =="__main__":
    rng=np.random.default_rng(graine)
    W1,B1,W2,B2=init_poids(rng)
    x=Fusee(rng).etat()
    #x=np.zeros((N_entree,1))
    print(propagation(x,W1,B1,W2,B2))
