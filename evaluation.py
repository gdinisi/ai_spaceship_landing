from fusee import Fusee
import numpy as np
from pilote import reconstruire, normaliser, propagation, P, init_poids, aplatir
import time

graine=42
DT=0.02
ECHELLE_ALTITUDE=50
MALUS=20
BONUS=18
POIDS_X=3
POIDS_Y=1
POIDS_VX=1
POIDS_VY=1
POIDS_THETA=1
POIDS_OMEGA=1
POIDS_CARBURANT=6
FRACTION_CIBLE=0.5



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
    score+=POIDS_X*max(0.0,abs(fusee.x-fusee.x_pad)-fusee.tol_x)/fusee.tol_x
    score+=POIDS_VX*abs(fusee.vx)/(FRACTION_CIBLE*fusee.tol_vx)
    score+=POIDS_VY*abs(fusee.vy)/(FRACTION_CIBLE*fusee.tol_vy)
    score+=POIDS_THETA*abs(fusee.theta)/(FRACTION_CIBLE*fusee.tol_theta)
    score+=POIDS_OMEGA*abs(fusee.omega)/(FRACTION_CIBLE*fusee.tol_omega)
    score+=POIDS_Y*max(0.0,y_base)/ECHELLE_ALTITUDE
    score+=POIDS_CARBURANT*(fusee.m_c0-fusee.m_c)/fusee.m_c0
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
    fusee = Fusee(np.random.default_rng(0))
    fusee.x = fusee.x_pad + x
    fusee.y = y_base + 0.5 * fusee.L * np.cos(theta)
    fusee.vx = vx
    fusee.vy = vy
    fusee.theta = theta
    fusee.omega = omega
    fusee.resultat = resultat
    fusee.fini = True
    return fusee

def evaluer_detail(genome,graines):
    couts=[]
    n_succes=0
    for g in graines :
        rng_depart=np.random.default_rng(g)
        fusee=Fusee(rng_depart)
        fusee=voler(genome,fusee)
        couts.append(cout(fusee))
        if fusee.resultat=="succes":
            n_succes+=1
    return float(np.mean(couts)), n_succes

def evaluer(genome,graines):
    return evaluer_detail(genome,graines)[0]

    

if __name__ == "__main__":
    #test du genome nul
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

    #test de 5 genomes aléatoires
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
    
    #test des valeurs des couts en fonction des cas limites
    print(f"succès parfait : {cout(fusee_test(0, 0, 0, 0, 0, 0, 'succes'))}")
    print(f"succès limite : {cout(fusee_test(19.9, 0, 1.99, -4.99, np.radians(4.9), 0.099, 'succes'))}")
    print(f"crash 10 m/s : {cout(fusee_test(0, 0, 0, -10, 0, 0, 'crash'))}")
    print(f"crash 80 m/s : {cout(fusee_test(0, 0, 0, -80, 0, 0, 'crash'))}")
    print(f"bascule 1000 m : {cout(fusee_test(0, 1000, 0, 0, np.pi/2, 0.02, 'bascule'))}")
    print(f"bascule 5 m à 80 m/s : {cout(fusee_test(0, 5, 0, -80, np.pi/2, 0.02, 'bascule'))}")

    #test qui compare deux générateurs créés avec la même graine
    fusee1=Fusee(np.random.default_rng(100))
    fusee2=Fusee(np.random.default_rng(100))
    graines=[0,1,2,3,4]
    assert np.array_equal(fusee1.etat(),fusee2.etat())

    #test de 
    W1,B1,W2,B2=init_poids(rng)
    genome=aplatir(W1,B1,W2,B2)
    assert evaluer(genome,graines)==evaluer(genome,graines)

    #comparation de deux listes de graines différentes
    print(f"cout avec la premiere liste de graine : {evaluer(genome,[0,1,2,3,4])}")
    print(f"cout avec la deuxième liste de graine : {evaluer(genome,[6,7,8,9,10])}")

    
    debut=time.perf_counter()
    graines=[0,1,2,3,4]
    couts=[]
    for i in range (10):
        W1,B1,W2,B2=init_poids(rng)
        genome=aplatir(W1,B1,W2,B2)
        couts.append(evaluer(genome,graines))
    fin=time.perf_counter()-debut
    print(f"liste de couts : {couts}")
    print(f"temps totale : {fin}")
    print(f"temps par genome : {fin/10}")
    print(f"temps estimer pour une génération de 100 individus : {10*fin}")
    print(f"cout min = {np.min(couts)}")
    print(f"cout max = {np.max(couts)}")
    print(f"cout moy = {np.mean(couts)}")

    succes_plein=fusee_test(0, 0, 0, 0, 0, 0, 'succes')
    succes_vide=fusee_test(0, 0, 0, 0, 0, 0, 'succes')
    succes_vide.m_c=0.0
    assert cout(succes_plein) < cout(succes_vide)
    assert cout(fusee_test(19.9, 0, 1.99, -4.99, np.radians(4.9), 0.099, 'succes')) < 0



