from pilote import P
from evaluation import evaluer_detail,evaluer
import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

SIGMA = 0.02
ALPHA = 0.01
N_PAIRES = 50
NOMBRE_DEPARTS = 20
NOMBRE_ITERATIONS = 100
FICHIER_DEPART, FICHIER_SORTIE, FICHIER_COURBE="genome_v3.4.npy","genome_v3.5.npy","evolution3.5.png"

def rangs_centres(couts):
    L=np.argsort(couts)
    N=len(couts)
    i=0
    for ind in L:
        couts[ind]=(i/(N-1))-0.5
        i+=1
    return couts

def iteration_es(theta,rng):
    graines=rng.integers(0,10**9,size=NOMBRE_DEPARTS)
    epsilons=rng.standard_normal((N_PAIRES,P))
    couts_plus=[]
    couts_moins=[]
    theta_plus=theta+SIGMA*epsilons
    theta_moins=theta-SIGMA*epsilons
    for i in range(len(epsilons)):
        couts_plus.append(evaluer(theta_plus[i],graines))
        couts_moins.append(evaluer(theta_moins[i],graines))
    couts=np.array(couts_plus+couts_moins)
    rangs=rangs_centres(couts.copy())
    rangs_plus=np.array(rangs[:N_PAIRES])
    rangs_moins=np.array(rangs[N_PAIRES:])
    g=(1/(2*N_PAIRES*SIGMA))*((rangs_plus-rangs_moins)@epsilons)
    assert np.shape(g)==(P,)
    theta_nouveau=theta-ALPHA*g
    return theta_nouveau,np.min(couts),np.mean(couts)


if __name__=="__main__":
    rng=np.random.default_rng(0)
    graines_test=np.random.default_rng(12345).integers(0,10**9,size=50)
    
    theta=np.load(FICHIER_DEPART)
    record, succes_depart = evaluer_detail(theta,graines_test)
    print(f"démarrage à chaud depuis {FICHIER_DEPART}")
    print(f"pilote de départ : coût {record:.1f} | succès {succes_depart}/{len(graines_test)}")

    meilleurs_couts=[]
    couts_moy=[]
    couts_de_validation=[]
    succes_de_validation=[]
    debut=time.perf_counter()
    for i in range(NOMBRE_ITERATIONS):
        theta, meilleur_cout, cout_moy =iteration_es(theta,rng)
        meilleurs_couts.append(meilleur_cout)
        couts_moy.append(cout_moy)
        cout_val, succes_val = evaluer_detail(theta,graines_test)
        couts_de_validation.append(cout_val)
        succes_de_validation.append(succes_val)
        print(f"it {i+1} | moyen {couts_moy[i]:.1f} | validation {cout_val:.1f} | succès {succes_val}/{len(graines_test)} | meilleur {meilleurs_couts[i]:.1f} | {time.perf_counter()-debut:.1f} s")
        if cout_val<record:
            record=cout_val
            np.save(FICHIER_SORTIE,theta)
            print("**nouveau record**")
        plt.clf()
        plt.plot(np.arange(1,1+len(couts_moy)),couts_moy,label="Coût moyen des perturbations")
        plt.plot(np.arange(1,1+len(meilleurs_couts)),meilleurs_couts,label="Meilleur perturbation")
        plt.plot(np.arange(1,1+len(couts_de_validation)),couts_de_validation,label="Coût de validation")
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.xlabel("Numéro de l'itération")
        plt.ylabel("Coût")
        plt.legend()
        plt.savefig(FICHIER_COURBE)