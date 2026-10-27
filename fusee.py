import numpy as np

class Fusee:
    g = 9.81
    g0 = 9.81
    m_seche = 22000.0      # kg
    m_c0 = 4000.0          # kg de carburant au départ
    L = 42.0               # m
    F_max = 850000.0       # N
    phi_max = np.radians(10)
    Isp = 280.0            # s
    rho0 = 1.225           # kg/m3
    H = 8500.0             # m
    Cd = 1.0
    S = 11.0               # m2
    x_pad = 0.0

    def __init__(self, rng):
        self.rng = rng
        self.reset()

    def reset(self):
        self.x=self.rng.uniform(-200,200)
        self.y=self.rng.iniform(1000,2000)
        self.vx=self.rng.uniform(-20,20)
        self.vy=self.rng.uniform(-150,-50)
        self.theta=self.rng.uniform(np.radians(-10),np.radians(10))
        self.omega=self.rng.uniform(-0.05,0.05)
        self.m_c = self.m_c0
        self.t = 0.0
        self.fini = False
        self.resultat = None   # "succes", "crash", "sortie", "temps"

    def step(self, t1, t2, dt):
        #Avance la simulation de dt avec les sorties du réseau t1, t2 ∈ [0,1]
        if max(self.m_c,0)==0:
            self.F=0
        else :
            self.F=t1*self.F_max
            self.phi=t2*self.phi_max
        self.ax=(1/(self.m_c + self.m_seche))*(-self.F*np.sin(self.theta + self.phi)-0.5*self.rho0*np.exp(-self.y/self.H)*self.Cd*self.S*np.sqrt(self.vx + self.vy)*self.vx)
        self.ay=(1/(self.m_c + self.m_seche))*(-(self.m_c + self.m_seche)*self.g + self.F*np.cos(self.theta + self.phi)-0.5*self.rho0*np.exp(-self.y/self.H)*self.Cd*self.S*np.sqrt(self.vx + self.vy)*self.vy)
        self.vx=self.ax*dt
        self.vy=self.ay*dt
        self.x=self.vx*dt
        self.y=self.vy*dt
        self.m_c=(-self.F/(self.go*self.Isp))*dt
        self.t+=dt
        self.verifier_fin()
    

    def verifier_fin(self):
        """Met à jour self.fini et self.resultat."""
        pass  # TODO

    def etat(self):
        """Renvoie le vecteur d'état sous forme de tableau numpy."""
        return np.array([self.x, self.y, self.vx, self.vy,
                         self.theta, self.omega, self.m_c])