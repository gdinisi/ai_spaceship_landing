import numpy as np

class Fusee:
    g = 9.81
    g0 = 9.81
    m_seche = 22000.0      # kg
    m_c0 = 4000.0          # kg de carburant au départ
    L = 42.0               # m
    F_max = 850000.0       # N
    phi_max = np.radians(5)
    Isp = 280.0            # s
    rho0 = 1.225           # kg/m3
    H = 8500.0             # m
    Cd = 1.0
    S = 11.0               # m2
    x_pad= 0.0
    tol_x=20.0
    tol_vx=2.0
    tol_vy=5.0             # m/s
    tol_theta=np.radians(5)
    tol_omega=0.1          # rad/s
    t_max=60.0             #s
    x_lim=1000.0
    y_lim=3000.0
    theta_lim=np.pi/2
    t1_min = 0.4
    n_allumages_max = 3



    def __init__(self, rng):
        self.rng = rng
        self.reset()

    def reset(self):
        self.x=self.rng.uniform(-200,200)
        self.y=self.rng.uniform(1000,2000)
        self.vx=self.rng.uniform(-20,20)
        self.vy=self.rng.uniform(-150,-50)
        self.theta=self.rng.uniform(np.radians(-10),np.radians(10))
        self.omega=self.rng.uniform(-0.05,0.05)
        self.m_c = self.m_c0
        self.F = 0.0
        self.phi = 0.0
        self.n_allumages = 0
        self.moteur_allume = False
        self.t = 0.0
        self.fini = False
        self.resultat = None

    def step(self, t1, t2, dt):
        if self.fini:
            return
        #Avance la simulation de dt avec les sorties du réseau t1, t2 ∈ [0,1]
        demande = self.m_c > 0 and t1 >= self.t1_min
        if demande and not self.moteur_allume:
            if self.n_allumages < self.n_allumages_max:
                self.n_allumages += 1
                self.moteur_allume = True
        elif not demande:
            self.moteur_allume = False

        if self.moteur_allume:
            self.F = t1 * self.F_max
        else:
            self.F = 0.0
        self.phi=(2*t2-1)*self.phi_max
        D=0.5*self.rho0*np.exp(-self.y/self.H)*self.Cd*self.S*np.sqrt(self.vx**2 + self.vy**2)
        M=self.m_c + self.m_seche
        ax=(1/M)*(-self.F*np.sin(self.theta + self.phi) - D*self.vx)
        ay=(1/M)*(-M*self.g + self.F*np.cos(self.theta + self.phi) - D*self.vy)
        atheta=-6*self.F*np.sin(self.phi)/(M*self.L)
        self.omega+=atheta*dt
        self.theta+=self.omega*dt
        self.vx+=ax*dt
        self.vy+=ay*dt
        self.x+=self.vx*dt
        self.y+=self.vy*dt
        self.m_c+=(-self.F/(self.g0*self.Isp))*dt
        self.m_c=max(0.0,self.m_c)
        self.t+=dt
        self.verifier_fin()
    

    def verifier_fin(self):

        """Met à jour self.fini et self.resultat."""
        if abs(self.theta)>self.theta_lim:
            self.fini=True
            self.resultat="bascule"
            return

        if abs(self.x-self.x_pad)>self.x_lim:
            self.fini=True
            self.resultat="sortie"
            return

        if abs(self.y)>self.y_lim:
            self.fini=True
            self.resultat="sortie"
            return

        y_base=self.y-0.5*self.L*np.cos(self.theta)
        if y_base<=0:
            if (
                abs(self.vy)<self.tol_vy 
                and abs(self.vx)<self.tol_vx 
                and abs(self.theta)<self.tol_theta
                and abs(self.omega)<self.tol_omega 
                and abs(self.x-self.x_pad)<self.tol_x
             ):

                self.fini=True
                self.resultat="succes"
                return
            else :
                self.fini=True
                self.resultat="crash"
                return
        
        if self.t>self.t_max:
            self.fini=True
            self.resultat="temps"
            return

        

    def etat(self):
        #Renvoie le vecteur d'état sous forme de tableau numpy
        return np.array([self.x, self.y, self.vx, self.vy,
                         self.theta, self.omega, self.m_c])