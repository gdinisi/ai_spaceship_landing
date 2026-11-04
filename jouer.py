from pathlib import Path
 
import numpy as np
import pygame
 
from fusee import Fusee
from affichage import Affichage, ControleTemps
from evaluation import DT
from pilote import reconstruire, normaliser, propagation
 
FICHIER_GENOME = Path(__file__).parent / "nouveau_genome_v2.npy"
 
vitesse_gaz=0.007 #variation par image
vitesse_tuyere=0.02 #variation par image
 
def commande_clavier(touches,t1,t2):
    #touches = pygame.key.get_pressed()
 
    if touches[pygame.K_z]:
        t1+=vitesse_gaz
        if t1>1:
            t1=1
    if touches[pygame.K_s]:
        t1-=vitesse_gaz
        if t1<0:
            t1=0
    if touches[pygame.K_q]:
        t2-=vitesse_tuyere
        if t2<0:
            t2=0
    if touches[pygame.K_d]:
        t2+=vitesse_tuyere
        if t2>1:
            t2=1
    if not touches[pygame.K_q] and not touches[pygame.K_d]:
        if abs(t2-0.5)<vitesse_tuyere:
            t2=0.5
        elif t2<0.5:
            t2+=vitesse_tuyere
        else:
            t2-=vitesse_tuyere
        
    return t1,t2
 
def charger_pilote(chemin):
    """Charge un génome sauvegardé et renvoie ses poids, ou None si le fichier manque."""
    if not chemin.exists():
        print(f"Aucun génome trouvé ({chemin.name}) : pilote auto indisponible.")
        return None
    genome = np.load(chemin)
    return reconstruire(genome)
 
def commande_reseau(fusee, poids):
    """Commandes t1, t2 calculées par le réseau à partir de l'état de la fusée."""
    W1, B1, W2, B2 = poids
    return propagation(normaliser(fusee), W1, B1, W2, B2)
 
def afficher_mode(auto):
    if auto:
        pygame.display.set_caption("Pilote AUTO  -  I : reprendre la main")
    else:
        pygame.display.set_caption("Pilote MANUEL  -  I : pilote auto")
 
def main():
    rng = np.random.default_rng()
    fusee = Fusee(rng)
    aff = Affichage(x_pad=fusee.x_pad)
    temps = ControleTemps(dt=DT, fps=aff.FPS)
    t1 = 0.0
    t2=0.5
 
    poids = charger_pilote(FICHIER_GENOME)
    auto = poids is not None
    afficher_mode(auto)
 
    while aff.ouverte:
        for event in pygame.event.get():
            aff.gerer_evenement(event)
            temps.gerer_evenement(event)
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                fusee.reset()
                t1=0.0
                t2=0.5
                aff.reinitialiser()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_i and poids is not None:
                auto = not auto
                afficher_mode(auto)
 
        if not auto:
            t1, t2 = commande_clavier(pygame.key.get_pressed(),t1,t2)
 
        for _ in range (temps.pas_a_faire()):
            if auto:
                t1, t2 = commande_reseau(fusee, poids)
            fusee.step(t1,t2,DT)
            if fusee.fini:
                break
 
        aff.dessiner(fusee.etat(), fusee.F / fusee.F_max, t2, temps, fusee.resultat or "en cours",
                     phi_max=fusee.phi_max,
                     allumages=(fusee.n_allumages, fusee.n_allumages_max))
 
    pygame.quit()
 
if __name__ == "__main__":
    main()