import numpy as np
import pygame

from fusee import Fusee
from affichage import Affichage, ControleTemps
from evaluation import DT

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

def main():
    rng = np.random.default_rng()
    fusee = Fusee(rng)
    aff = Affichage(x_pad=fusee.x_pad)
    temps = ControleTemps(dt=DT, fps=aff.FPS)
    t1 = 0.0
    t2=0.5

    while aff.ouverte:
        for event in pygame.event.get():
            aff.gerer_evenement(event)
            temps.gerer_evenement(event)
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                fusee.reset()
                t1=0.0
                t2=0.5
                aff.reinitialiser()
        t1, t2 = commande_clavier(pygame.key.get_pressed(),t1,t2)

        for _ in range (temps.pas_a_faire()):
            fusee.step(t1,t2,DT)
            if fusee.fini:
                break

        aff.dessiner(fusee.etat(), t1, t2, temps, fusee.resultat or "en cours")

    pygame.quit()

if __name__ == "__main__":
    main()