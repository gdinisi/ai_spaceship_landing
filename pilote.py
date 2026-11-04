import numpy as np
from fusee import Fusee

#constantes du réseau
N_entree=10
N_sortie=2
N_cachee=16
graine=3
P=N_cachee*N_entree+N_cachee+N_sortie*N_cachee+N_sortie
ECHELLE_X=200
ECHELLE_Y=2000
ECHELLE_VX=20
ECHELLE_VY=150
ECHELLE_THETA=np.radians(10)
ECHELLE_OMEGA=0.3
ECHELLE_MARGE=300

def sigmoide (x):
    return 1/(1+np.exp(-x))

def tanh(x):
    return np.tanh(x)
    
def init_poids(rng):
    W1=rng.standard_normal((N_cachee, N_entree))/np.sqrt(N_entree)
    B1=np.zeros((N_cachee,1))
    W2=rng.standard_normal((N_sortie,N_cachee))/np.sqrt(N_cachee)
    B2=np.zeros((N_sortie,1))
    return W1,B1,W2,B2


def propagation(x,W1,B1,W2,B2):
    x=x.reshape(N_entree,1)
    Z1=W1@x+B1
    A1=tanh(Z1)
    Z2=W2@A1+B2
    A2=sigmoide(Z2)
    return float(A2[0][0]),float(A2[1][0])

def aplatir (W1,B1,W2,B2):
    a=W1.ravel()
    b=B1.ravel()
    c=W2.ravel()
    d=B2.ravel()
    genome=np.concatenate([a,b,c,d])
    assert np.shape(genome)==(P,)
    return genome


def reconstruire (genome):
    assert np.shape(genome)==(P,)
    debut=0
    W1=genome[debut:debut+N_cachee*N_entree].reshape((N_cachee,N_entree))
    debut+=N_cachee*N_entree
    B1=genome[debut:debut+N_cachee].reshape((N_cachee,1))
    debut+=N_cachee
    W2=genome[debut:debut+N_sortie*N_cachee].reshape((N_sortie,N_cachee))
    debut+=N_sortie*N_cachee
    B2=genome[debut:debut+N_sortie].reshape((N_sortie,1))
    debut+=N_sortie
    assert debut==P

    return W1,B1,W2,B2

def marge_freinage(fusee, y_base):
    M = fusee.m_seche + fusee.m_c
    a_max = fusee.F_max / M - fusee.g
    if fusee.vy < 0:
        d_arret = fusee.vy**2 / (2 * a_max)
    else:
        d_arret = 0.0
    return y_base - d_arret

def normaliser(fusee):
    y_base=fusee.y-0.5*fusee.L*np.cos(fusee.theta)
    etat=np.array([
        (fusee.x-fusee.x_pad)/ECHELLE_X,
        y_base/ECHELLE_Y,
        fusee.vx/ECHELLE_VX,
        fusee.vy/ECHELLE_VY,
        fusee.theta/ECHELLE_THETA,
        fusee.omega/ECHELLE_OMEGA,
        fusee.m_c/fusee.m_c0,
        (fusee.n_allumages_max-fusee.n_allumages)/fusee.n_allumages_max,
        marge_freinage(fusee, y_base)/ECHELLE_MARGE,
        1.0 if fusee.moteur_allume else 0.0,
    ])
    assert np.shape(etat)==(N_entree,)
    return etat


if __name__ =="__main__":
    rng=np.random.default_rng(graine)
    W1,B1,W2,B2=init_poids(rng)
    x=normaliser(Fusee(rng))
    #x=np.zeros((N_entree,1))
    print(propagation(x,W1,B1,W2,B2))

    genome=rng.standard_normal(P)
    a,b,c,d=reconstruire(genome)
    assert np.shape(a)==(N_cachee, N_entree)
    assert np.shape(b)==(N_cachee,1)
    assert np.shape(c)==(N_sortie,N_cachee)
    assert np.shape(d)==(N_sortie,1)
    sortie=aplatir(a,b,c,d)
    assert np.array_equal(sortie,genome)

    t1,t2=propagation(x,W1,B1,W2,B2)
    gene=aplatir (W1,B1,W2,B2)
    W1bis,B1bis,W2bis,B2bis=reconstruire(gene)
    t1bis,t2bis=propagation(x,W1bis,B1bis,W2bis,B2bis)
    assert t1==t1bis
    assert t2==t2bis

    fusee1=Fusee(rng)
    fusee2=Fusee(rng)
    print(normaliser(fusee1))
    print(normaliser(fusee2))

    fusee1.y=1500
    X=normaliser(fusee1)
    print(propagation(X,W1,B1,W2,B2))
    X=fusee1.etat()
    print(propagation(X,W1,B1,W2,B2))
   
    fusee1.y=1400
    X=normaliser(fusee1)
    print(propagation(X,W1,B1,W2,B2))
    X=fusee1.etat()
    print(propagation(X,W1,B1,W2,B2))

    print("Tous les tests passent")

