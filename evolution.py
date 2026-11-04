import numpy as np
from pilote import init_poids,P,aplatir
from evaluation import evaluer,evaluer_detail
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

TAILLE_POPULATION=100
NOMBRE_PARENTS=10
SIGMA=0.02
NOMBRE_GENERATIONS=150
NOMBRE_DEPARTS=10

FICHIER_DEPART = "nouveau_genome_v2.npy"
FICHIER_SORTIE = "nouveau_genome_v3.npy"
FICHIER_COURBE = "nouveau_evolution3.png"

def population_initiale(rng):
    population=[]
    for _ in range (TAILLE_POPULATION):
        W1,B1,W2,B2=init_poids(rng)
        genome=aplatir(W1,B1,W2,B2)
        population.append(genome)
    population=np.array(population)
    assert np.shape(population)==(TAILLE_POPULATION,P)
    return population

def population_depuis_genome(genome, rng):
    assert np.shape(genome) == (P,)
    population = [genome.copy()]
    for _ in range(TAILLE_POPULATION - 1):
        population.append(genome + SIGMA * rng.standard_normal(P))
    population = np.array(population)
    assert np.shape(population) == (TAILLE_POPULATION, P)
    return population

def generation_suivante(population,rng):
    graines=rng.integers(0,10**9,size=NOMBRE_DEPARTS)
    couts=[]
    for i in range (len(population)):
        couts.append(evaluer(population[i],graines))
    indices=np.argsort(couts)
    parents=[]
    nouvelle_population=[population[indices[0]]]
    for i in range (NOMBRE_PARENTS):
        parents.append(population[indices[i]])
    for i in range (TAILLE_POPULATION-1):
        parent=parents[rng.integers(0,NOMBRE_PARENTS)]
        enfant=parent+SIGMA*rng.standard_normal(P)
        nouvelle_population.append(enfant)
    assert len(nouvelle_population)==TAILLE_POPULATION
    return np.array(nouvelle_population),np.min(couts),np.mean(couts)

if __name__=="__main__":
    rng=np.random.default_rng(0)
    graines_test=np.random.default_rng(12345).integers(0,10**9,size=20)

    record=np.inf
    if FICHIER_DEPART is None:
        population=population_initiale(rng)
    else:
        population=population_depuis_genome(np.load(FICHIER_DEPART),rng)
        record, succes_depart = evaluer_detail(population[0],graines_test)
        print(f"démarrage à chaud depuis {FICHIER_DEPART}")
        print(f"pilote de départ : coût {record:.1f} | succès {succes_depart}/{len(graines_test)}")

    meilleurs_couts=[]
    couts_moy=[]
    couts_de_validation=[]
    succes_de_validation=[]
    debut=time.perf_counter()
    for i in range(NOMBRE_GENERATIONS):
        population, meilleur_cout, cout_moy =generation_suivante(population,rng)
        meilleurs_couts.append(meilleur_cout)
        couts_moy.append(cout_moy)
        cout_val, succes_val = evaluer_detail(population[0],graines_test)
        couts_de_validation.append(cout_val)
        succes_de_validation.append(succes_val)
        print(f"gen {i+1} | moyen {couts_moy[i]:.1f} | validation {cout_val:.1f} | succès {succes_val}/{len(graines_test)} | meilleur {meilleurs_couts[i]:.1f} | {time.perf_counter()-debut:.1f} s")
        if cout_val<record:
            record=cout_val
            np.save(FICHIER_SORTIE,population[0])
            print("**nouveau record**")
        plt.clf()
        plt.plot(np.arange(1,1+len(couts_moy)),couts_moy,label="Coût moyen de la population")
        plt.plot(np.arange(1,1+len(meilleurs_couts)),meilleurs_couts,label="Meilleur coût")
        plt.plot(np.arange(1,1+len(couts_de_validation)),couts_de_validation,label="Coût de validation")
        plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
        plt.xlabel("Numéro de la génération")
        plt.ylabel("Coût")
        plt.legend()
        plt.savefig(FICHIER_COURBE)