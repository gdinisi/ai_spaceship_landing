import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fusee import Fusee
import numpy as np

dt=0.02
T=[]
Y=[]
X=[]

rng = np.random.default_rng(42)
f = Fusee(rng)
f.Cd=0.0
y0=f.y
vy0=f.vy


while not f.fini :
    f.step(0,0.5,dt)
    T.append(f.t)
    Y.append(f.y)
    X.append(f.x)

T=np.array(T)
Y=np.array(Y)
Yth=y0+vy0*T-f.g*0.5*T**2

plt.subplot(2, 1, 1)
plt.plot(T, Y, label="simulé")
plt.plot(T, Yth, "--", label="exact")
plt.ylabel("y (m)")
plt.legend()

plt.subplot(2, 1, 2)
plt.plot(T, Y - Yth)
plt.xlabel("t (s)")
plt.ylabel("erreur (m)")

plt.savefig("chute.png")

print(f.resultat)