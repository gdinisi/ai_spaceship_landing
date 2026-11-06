import numpy as np
from fusee import Fusee
from evaluation import voler

FICHIER_GENOME = "genome_v3.4.npy"
N_DEPARTS = 200

genome = np.load(FICHIER_GENOME)
graines = np.random.default_rng(2026).integers(0, 10**9, size=N_DEPARTS)

succes = 0
resultats = {}
depassements = {"x": 0, "vx": 0, "vy": 0, "theta": 0, "omega": 0}
justesse = 0
departs_reussis = []
departs_rates = []

for g in graines:
    fusee = Fusee(np.random.default_rng(g))
    depart = [abs(fusee.x - fusee.x_pad), fusee.y, abs(fusee.vx), -fusee.vy,
              abs(np.degrees(fusee.theta)), abs(fusee.omega)]
    fusee = voler(genome, fusee)

    resultats[fusee.resultat] = resultats.get(fusee.resultat, 0) + 1
    if fusee.resultat == "succes":
        departs_reussis.append(depart)
    else:
        departs_rates.append(depart)

    if fusee.resultat == "crash":
        ecarts = {
            "x": abs(fusee.x - fusee.x_pad) / fusee.tol_x,
            "vx": abs(fusee.vx) / fusee.tol_vx,
            "vy": abs(fusee.vy) / fusee.tol_vy,
            "theta": abs(fusee.theta) / fusee.tol_theta,
            "omega": abs(fusee.omega) / fusee.tol_omega,
        }
        for critere, ecart in ecarts.items():
            if ecart >= 1:
                depassements[critere] += 1
        if max(ecarts.values()) < 1.3:
            justesse += 1

print(f"succès : {resultats.get('succes', 0)}/{N_DEPARTS}")
print(f"résultats : {resultats}")
print(f"crashs, critères dépassés : {depassements}")
print(f"crashs de justesse (dépassement < 30 %) : {justesse}/{resultats.get('crash', 0)}")

noms = ["|x0| (m)", "y0 (m)", "|vx0| (m/s)", "chute (m/s)", "|theta0| (°)", "|omega0| (rad/s)"]
moy_ok = np.mean(departs_reussis, axis=0)
moy_rate = np.mean(departs_rates, axis=0)
print("\nconditions de départ moyennes :   réussis   ratés")
for nom, a, b in zip(noms, moy_ok, moy_rate):
    print(f"  {nom:18s} {a:10.3g} {b:8.3g}")