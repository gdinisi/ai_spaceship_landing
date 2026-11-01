from fusee import Fusee
import numpy as np
from pilote import reconstruire, normaliser, propagation, P, init_poids, aplatir
import time

graine=42
DT=0.02
ECHELLE_ALTITUDE=50
MALUS=20
BONUS=10
POIDS_X=1
POIDS_Y=1
POIDS_VX=1
POIDS_VY=1
POIDS_THETA=1
POIDS_OMEGA=1



def voler(genome,fusee):
    W1,B1,W2,B2=reconstruire(genome)
    while not fusee.fini:
        etat=normaliser(fusee)
        t1,t2=propagation(etat,W1,B1,W2,B2)
        fusee.step(t1,t2,DT)
    return fusee

def cout (fusee):
    score=0
    y_base=fusee.y-0.5*fusee.L*np.cos(fusee.theta)
    score+=POIDS_X*abs(fusee.x-fusee.x_pad)/fusee.tol_x
    score+=POIDS_VX*abs(fusee.vx)/fusee.tol_vx
    score+=POIDS_VY*abs(fusee.vy)/fusee.tol_vy
    score+=POIDS_THETA*abs(fusee.theta)/fusee.tol_theta
    score+=POIDS_OMEGA*abs(fusee.omega)/fusee.tol_omega
    score+=POIDS_Y*max(0.0,y_base)/ECHELLE_ALTITUDE
    if fusee.resultat=="succes":
        score-=BONUS
    if fusee.resultat=="sortie":
        score+=MALUS
    if fusee.resultat=="bascule":
        score+=MALUS
    if fusee.resultat=='temps':
        score+=0.5*MALUS
    return score

def fusee_test(x, y_base, vx, vy, theta, omega, resultat):
    fusee = Fusee(rng)
    fusee.x = fusee.x_pad + x
    fusee.y = y_base + 0.5 * fusee.L * np.cos(theta)
    fusee.vx = vx
    fusee.vy = vy
    fusee.theta = theta
    fusee.omega = omega
    fusee.resultat = resultat
    fusee.fini = True
    return fusee
    

if __name__ == "__main__":
    rng=np.random.default_rng(graine)
    fusee=Fusee(rng)
    genome=np.zeros(P)
    t_init=time.perf_counter()
    fusee=voler(genome,fusee)
    t_tot=time.perf_counter()-t_init
    print(f"temps de calcul : {t_tot}")
    print(f"resultat : {fusee.resultat}")
    print(f"temps de vol : {fusee.t}")
    print(f"etat final de la fusee : {fusee.etat()}")
    print(f"cout : {cout(fusee)}")

    for _ in range(5):
        fusee=Fusee(rng)
        W1,B1,W2,B2=init_poids(rng)
        genome=aplatir(W1,B1,W2,B2)
        #genome=np.zeros(P)
        t_init=time.perf_counter()
        fusee=voler(genome,fusee)
        t_tot=time.perf_counter()-t_init
        print(f"temps de calcul : {t_tot}")
        print(f"resultat : {fusee.resultat}")
        print(f"temps de vol : {fusee.t}")
        print(f"etat final de la fusee : {fusee.etat()}")
        print(f"cout : {cout(fusee)}")
    
    print(f"succès parfait : {cout(fusee_test(0, 0, 0, 0, 0, 0, 'succes'))}")
    print(f"succès limite : {cout(fusee_test(19.9, 0, 1.99, -4.99, np.radians(4.9), 0.099, 'succes'))}")
    print(f"crash 10 m/s : {cout(fusee_test(0, 0, 0, -10, 0, 0, 'crash'))}")
    print(f"crash 80 m/s : {cout(fusee_test(0, 0, 0, -80, 0, 0, 'crash'))}")
    print(f"bascule 1000 m : {cout(fusee_test(0, 1000, 0, 0, np.pi/2, 0.02, 'bascule'))}")
    print(f"bascule 5 m à 80 m/s : {cout(fusee_test(0, 5, 0, -80, np.pi/2, 0.02, 'bascule'))}")