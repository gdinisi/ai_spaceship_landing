"""
affichage.py — rendu graphique de la fusée avec pygame.
 
Ce fichier ne fait AUCUNE physique : il lit l'état de la fusée et le dessine.
Tout ce qui est décoratif (flamme, fumée, poussière, explosion, nuages) vit ici
et n'a aucun effet sur la simulation.
 
Contenu :
    ControleTemps  -> combien de pas de physique faire à chaque image (+ / − / pause)
    Affichage      -> fenêtre, caméra qui suit, décor, fusée, particules, HUD, minicarte
 
Utilisation type (la boucle complète) :
 
    aff = Affichage(x_pad=0.0)
    temps = ControleTemps(dt=0.02, fps=aff.FPS)
    while aff.ouverte:
        for event in pygame.event.get():
            aff.gerer_evenement(event)        # croix, zoom molette, T, V
            temps.gerer_evenement(event)      # + / − / P
        for _ in range(temps.pas_a_faire()):
            ... un pas de physique ...
            if fin: break
        aff.dessiner(etat, t1, t2, temps, statut, phi_max=..., allumages=(n, n_max))
 
    etat      = (x, y, vx, vy, theta, omega, m_c)   (unités SI, angles en rad)
    t1, t2    = commandes dans [0, 1]
    statut    = "en cours", ou le résultat de verifier_fin ("succes", "crash",
                "bascule", "sortie", "temps"…) : seul le début du mot compte.
    phi_max   = débattement maximal de la tuyère (rad), à prendre dans Fusee.phi_max
    allumages = (allumages utilisés, allumages maximum), ou None pour ne pas l'afficher
 
Touches gérées ici : + / −  (ou pavé numérique) vitesse du temps,  P pause,
T trace de la trajectoire,  V vecteur vitesse,  molette zoom,  0 zoom auto.
Lancer ce fichier directement montre une démo scriptée (sans physique).
"""
import math
import os
 
import numpy as np
import pygame
 
DOSSIER_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
 
# Géométrie de la fusée (doit correspondre à fusee.py et aux sprites)
L_FUSEE = 42.0
PPM_SPRITE = 20.0            # px/m natifs des PNG
D_PIVOT_TUYERE = 17.6        # m sous le centre de masse
L_TUYERE = 3.0               # m
R_SORTIE_TUYERE = 1.3        # m
ALT_PIEDS = 250.0            # sous cette altitude (base), les pieds sont déployés
 
# Seuils de succès (pour colorer le HUD)
SEUILS = dict(vy=5.0, vx=2.0, theta=math.radians(5), omega=0.1, dx=20.0)
 
# Limites du monde (pour les repères)
X_LIM, Y_PLAFOND = 1000.0, 3000.0
 
# Couleurs
BLANC = (235, 238, 245)
GRIS = (150, 156, 170)
VERT = (90, 230, 130)
ROUGE = (255, 95, 85)
ORANGE = (255, 170, 60)
JAUNE = (255, 220, 90)
 
 
# ════════════════════════════════════════════════════════════════════════════
#  Contrôle du temps
# ════════════════════════════════════════════════════════════════════════════
class ControleTemps:
    """Décide combien de pas de physique faire à chaque image.
 
    La physique garde toujours son dt : seul le NOMBRE de pas par image change.
    À ×1 et 50 fps avec dt = 0,02 s, on fait exactement 1 pas par image.
    Au ralenti (×0,5), on fait 1 pas une image sur deux.
    """
    VITESSES = [0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32]
 
    def __init__(self, dt=0.02, fps=50):
        self.dt = dt
        self.fps = fps
        self.i = self.VITESSES.index(1)
        self.pause = False
        self._reste = 0.0          # fraction de pas accumulée
        self.pas_derniere_image = 0
 
    @property
    def vitesse(self):
        return self.VITESSES[self.i]
 
    def plus_vite(self):
        self.i = min(self.i + 1, len(self.VITESSES) - 1)
 
    def moins_vite(self):
        self.i = max(self.i - 1, 0)
 
    def gerer_evenement(self, event):
        if event.type != pygame.KEYDOWN:
            return
        u = getattr(event, "unicode", "")
        if event.key in (pygame.K_KP_PLUS, pygame.K_PLUS, pygame.K_EQUALS) or u == "+":
            self.plus_vite()
        elif event.key in (pygame.K_KP_MINUS, pygame.K_MINUS) or u == "-":
            self.moins_vite()
        elif event.key == pygame.K_p:
            self.pause = not self.pause
 
    def pas_a_faire(self):
        """Nombre de pas de physique à faire pour cette image."""
        if self.pause:
            self.pas_derniere_image = 0
            return 0
        self._reste += self.vitesse / (self.fps * self.dt)
        n = int(self._reste + 1e-9)
        self._reste -= n
        self.pas_derniere_image = n
        return n
 
    @property
    def dt_image(self):
        """Temps simulé écoulé pendant la dernière image (sert aux particules)."""
        return self.pas_derniere_image * self.dt
 
    def texte(self):
        if self.pause:
            return "PAUSE"
        v = self.vitesse
        return f"x{v:g}" if v >= 1 else f"x1/{round(1 / v)}"
 
 
# ════════════════════════════════════════════════════════════════════════════
#  Outils de génération d'images (numpy -> Surface)
# ════════════════════════════════════════════════════════════════════════════
def _surface_rgba(arr):
    arr = np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    h, w = arr.shape[:2]
    return pygame.image.frombuffer(arr.tobytes(), (w, h), "RGBA").convert_alpha()
 
 
def _surface_rgb(arr):
    arr = np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    h, w = arr.shape[:2]
    return pygame.image.frombuffer(arr.tobytes(), (w, h), "RGB").convert()
 
 
def _disque_doux(rayon, couleur, additif):
    """Petit disque flou. Additif : RGB pré-multiplié sur noir. Sinon : RGBA."""
    n = 2 * rayon + 2
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    d = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / max(rayon, 0.5)
    a = np.clip(1 - d, 0, 1) ** 1.6
    if additif:
        rgb = np.array(couleur, float)[None, None, :] * a[..., None]
        return _surface_rgb(rgb)
    rgba = np.zeros((n, n, 4))
    rgba[..., :3] = couleur[:3]
    rgba[..., 3] = a * (couleur[3] if len(couleur) > 3 else 255)
    return _surface_rgba(rgba)
 
 
def _rampe(t, points):
    """Interpolation de couleur : points = [(t0, (r,g,b)), ...]"""
    ts = [p[0] for p in points]
    return tuple(float(np.interp(t, ts, [p[1][k] for p in points])) for k in range(3))
 
 
# ════════════════════════════════════════════════════════════════════════════
#  Particules (purement décoratives)
# ════════════════════════════════════════════════════════════════════════════
class Particules:
    """Système de particules vectorisé (numpy). Coordonnées MONDE (m)."""
 
    def __init__(self, capacite):
        self.cap = capacite
        self.pos = np.zeros((0, 2))
        self.vit = np.zeros((0, 2))
        self.age = np.zeros(0)
        self.vie = np.zeros(0)
        self.taille = np.zeros(0)      # rayon initial (m)
        self.croissance = np.zeros(0)  # m/s
 
    def ajouter(self, pos, vit, vie, taille, croissance):
        n = len(vie)
        if n == 0:
            return
        self.pos = np.concatenate([self.pos, pos])[-self.cap:]
        self.vit = np.concatenate([self.vit, vit])[-self.cap:]
        self.age = np.concatenate([self.age, np.zeros(n)])[-self.cap:]
        self.vie = np.concatenate([self.vie, vie])[-self.cap:]
        self.taille = np.concatenate([self.taille, taille])[-self.cap:]
        self.croissance = np.concatenate([self.croissance, croissance])[-self.cap:]
 
    def vider(self):
        self.__init__(self.cap)
 
    def avancer(self, dt, frottement, gravite):
        if dt <= 0 or len(self.age) == 0:
            return
        self.age += dt
        vivant = self.age < self.vie
        for nom in ("pos", "vit", "age", "vie", "taille", "croissance"):
            setattr(self, nom, getattr(self, nom)[vivant])
        self.vit *= math.exp(-frottement * dt)
        self.vit[:, 1] += gravite * dt
        self.pos += self.vit * dt
        # Rebond sur le sol : la particule s'étale horizontalement
        sous = self.pos[:, 1] < 0.3
        if np.any(sous):
            self.pos[sous, 1] = 0.3
            vy = np.abs(self.vit[sous, 1])
            sens = np.where(self.vit[sous, 0] >= 0, 1.0, -1.0)
            self.vit[sous, 0] += sens * 0.8 * vy
            self.vit[sous, 1] = 0.05 * vy
 
    @property
    def rapport_age(self):
        return np.clip(self.age / self.vie, 0, 1)
 
    @property
    def rayon(self):
        return self.taille + self.croissance * self.age
 
 
# ════════════════════════════════════════════════════════════════════════════
#  Affichage
# ════════════════════════════════════════════════════════════════════════════
class Affichage:
    FPS = 50
 
    def __init__(self, largeur=1280, hauteur=720, x_pad=0.0, titre="ai_spaceship_landing"):
        try:                                   # Windows : évite le flou dû à la mise à l'échelle 125 %/150 %
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
        pygame.init()
        self.W, self.H = largeur, hauteur
        self.ecran = pygame.display.set_mode((largeur, hauteur))
        pygame.display.set_caption(titre)
        self.horloge = pygame.time.Clock()
        self.ouverte = True
        self.x_pad = x_pad
        self.rng = np.random.default_rng()
 
        # Options d'affichage
        self.montrer_trace = True
        self.montrer_vecteur = False
        self.zoom_manuel = 1.0
 
        # Caméra : (cam_x, cam_y) = point du monde au centre de l'écran, zoom en px/m
        self.cam_x, self.cam_y, self.zoom = 0.0, 1500.0, 1.5
        self._camera_initialisee = False
 
        self._charger_sprites()
        self._preparer_decor()
        self._preparer_polices()
 
        self.fumee = Particules(1500)
        self.feu = Particules(900)
        self.debris = Particules(600)
        self.trace = []
        self.statut_precedent = "en cours"
        self.explosee = False
        self.temps_fin = 0.0
        self.t_sim = 0.0
        self._cache_disques = {}
        self._cache_echelle = {}
 
    # ─────────────────────────────── chargement ───────────────────────────────
    def _charger_sprites(self):
        def charge(nom):
            return pygame.image.load(os.path.join(DOSSIER_ASSETS, nom)).convert_alpha()
 
        self.img_corps = charge("fusee.png")
        self.img_corps_pieds = charge("fusee_pieds.png")
        self.img_tuyere = charge("tuyere.png")
        self.img_flamme = pygame.image.load(os.path.join(DOSSIER_ASSETS, "flamme.png")).convert()
 
    def _preparer_polices(self):
        mono = "consolas,dejavusansmono,menlo,couriernew"
        self.police = pygame.font.SysFont(mono, 16)
        self.police_petite = pygame.font.SysFont(mono, 13)
        self.police_titre = pygame.font.SysFont("segoeui,dejavusans,arial", 40, bold=True)
        self.police_sous_titre = pygame.font.SysFont("segoeui,dejavusans,arial", 20)
        self._cache_textes = {}
 
    def _texte(self, txt, couleur=BLANC, police=None):
        police = police or self.police
        cle = (txt, couleur, id(police))
        s = self._cache_textes.get(cle)
        if s is None:
            if len(self._cache_textes) > 600:
                self._cache_textes.clear()
            s = police.render(txt, True, couleur)
            self._cache_textes[cle] = s
        return s
 
    def _preparer_decor(self):
        W, H = self.W, self.H
        rng = np.random.default_rng(3)
 
        # Ciel : dégradé crépusculaire (bas chaud, haut sombre) et ciel d'altitude
        t = np.linspace(0, 1, H)[:, None]
        bas = np.array([255, 160, 110]) * 0.85
        milieu = np.array([70, 90, 150])
        haut = np.array([14, 20, 48])
        c = np.where(t < 0.55, haut + (milieu - haut) * (t / 0.55),
                     milieu + (bas - milieu) * ((t - 0.55) / 0.45))
        self.ciel_bas = _surface_rgb(np.repeat(c[:, None, :], W, axis=1).reshape(H, W, 3))
        c2 = haut * 0.55 + (milieu * 0.6 - haut * 0.55) * t ** 1.5
        self.ciel_haut = _surface_rgb(np.repeat(c2[:, None, :], W, axis=1).reshape(H, W, 3))
 
        # Étoiles (espace écran, léger défilement)
        self.etoiles = pygame.Surface((W, H), pygame.SRCALPHA)
        for _ in range(260):
            x, y = rng.integers(0, W), rng.integers(0, H)
            b = int(rng.integers(120, 255))
            r = 1 if rng.random() < 0.85 else 2
            pygame.draw.circle(self.etoiles, (b, b, min(255, b + 20), b), (int(x), int(y)), r)
 
        # Montagnes (deux plans de parallaxe), coordonnées "monde" fictives
        def crete(n, amp, rugosite, graine):
            g = np.random.default_rng(graine)
            xs = np.linspace(-6000, 6000, n)
            h = np.zeros(n)
            for k, (f, a) in enumerate([(1, 1), (2.3, 0.5), (5.1, 0.25), (11, 0.12 * rugosite)]):
                ph = g.random() * 2 * np.pi
                h += a * np.sin(xs / 6000 * np.pi * f * 3 + ph)
            h = (h - h.min()) / np.ptp(h)
            return xs, 0.25 * amp + 0.75 * amp * h
 
        self.montagnes = [
            # (xs, hauteurs, parallaxe, couleur)
            (*crete(240, 520, 1.0, 11), 0.15, (58, 64, 98)),
            (*crete(240, 300, 1.6, 12), 0.35, (34, 38, 62)),
        ]
 
        # Nuages : sprites flous placés dans le monde
        self.nuages = []
        for _ in range(45):
            largeur_m = rng.uniform(160, 420)
            hauteur_m = largeur_m * rng.uniform(0.22, 0.35)
            x = rng.uniform(-1500, 1500)
            y = rng.uniform(450, 2900)
            self.nuages.append((x, y, largeur_m, hauteur_m, self._sprite_nuage(rng)))
 
        # Halo de lumière au sol (additif)
        n = 128
        yy, xx = np.mgrid[0:n, 0:n]
        d = np.sqrt(((xx - n / 2) / (n / 2)) ** 2 + ((yy - n / 2) / (n / 2)) ** 2)
        a = np.clip(1 - d, 0, 1) ** 2
        self.halo = _surface_rgb(np.array([255, 150, 60])[None, None, :] * a[..., None])
 
    def _sprite_nuage(self, rng):
        w, h = 240, 80
        img = np.zeros((h, w))
        yy, xx = np.mgrid[0:h, 0:w]
        for _ in range(14):
            cx, cy = rng.uniform(0.15, 0.85) * w, rng.uniform(0.45, 0.7) * h
            r = rng.uniform(0.08, 0.18) * w
            img += np.exp(-(((xx - cx) / r) ** 2 + ((yy - cy) / (r * 0.75)) ** 2))
        img = np.clip((img / img.max() * 1.6 - 0.12) / 0.88, 0, 1)
        bord = np.minimum(np.minimum(xx, w - 1 - xx) / (0.12 * w), np.minimum(yy, h - 1 - yy) / (0.2 * h))
        img *= np.clip(bord, 0, 1)
        img[yy > h * 0.72] *= np.clip(1 - (yy[yy > h * 0.72] - h * 0.72) / (h * 0.18), 0, 1)
        rgba = np.zeros((h, w, 4))
        haut = np.array([255, 215, 200])
        bas = np.array([150, 120, 150])
        tt = (yy / h)[..., None]
        rgba[..., :3] = haut * (1 - tt) + bas * tt
        rgba[..., 3] = img * 150
        return _surface_rgba(rgba)
 
    # ─────────────────────────────── événements ───────────────────────────────
    def gerer_evenement(self, event):
        if event.type == pygame.QUIT:
            self.ouverte = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.ouverte = False
            elif event.key == pygame.K_t:
                self.montrer_trace = not self.montrer_trace
            elif event.key == pygame.K_v:
                self.montrer_vecteur = not self.montrer_vecteur
            elif event.key in (pygame.K_0, pygame.K_KP0):
                self.zoom_manuel = 1.0
        elif event.type == pygame.MOUSEWHEEL:
            self.zoom_manuel = float(np.clip(self.zoom_manuel * 1.12 ** event.y, 0.25, 4.0))
 
    def reinitialiser(self):
        """À appeler quand on relance un épisode."""
        self.fumee.vider()
        self.feu.vider()
        self.debris.vider()
        self.trace = []
        self.explosee = False
        self.statut_precedent = "en cours"
        self._camera_initialisee = False
        self.t_sim = 0.0
 
    # ─────────────────────────────── caméra ───────────────────────────────────
    def monde_vers_ecran(self, x, y):
        return (self.W / 2 + (x - self.cam_x) * self.zoom,
                self.H / 2 - (y - self.cam_y) * self.zoom)
 
    def _monde_vers_ecran_np(self, pts):
        px = self.W / 2 + (pts[:, 0] - self.cam_x) * self.zoom
        py = self.H / 2 - (pts[:, 1] - self.cam_y) * self.zoom
        return px, py
 
    def _mettre_a_jour_camera(self, x, y, vy, y_base, dt_reel):
        # Zoom automatique : on se rapproche à l'approche du sol
        h = max(y_base, 0.0)
        zoom_cible = float(np.interp(h, [0, 120, 500, 1500], [3.4, 2.8, 2.0, 1.6])) * self.zoom_manuel
        # Centre : on regarde un peu "devant" (vers le bas) quand la fusée descend
        avance = np.clip(-vy, 0, 150) / 150 * 0.22 * self.H / zoom_cible
        cy = y - avance
        # Près du sol : le sol reste visible en bas de l'écran
        marge_sol = 0.5 * self.H - 90
        cy = max(cy, marge_sol / zoom_cible)
        cx = x
 
        if not self._camera_initialisee:
            self.cam_x, self.cam_y, self.zoom = cx, cy, zoom_cible
            self._camera_initialisee = True
            return
        k = 1 - math.exp(-6.0 * dt_reel)
        self.zoom += (zoom_cible - self.zoom) * k
        self.cam_x += (cx - self.cam_x) * k
        self.cam_y += (cy - self.cam_y) * k
        # La fusée ne doit jamais sortir de l'écran, même en accéléré
        demi_l = 0.45 * self.W / self.zoom
        demi_h = 0.42 * self.H / self.zoom
        self.cam_x = float(np.clip(self.cam_x, x - demi_l, x + demi_l))
        self.cam_y = float(np.clip(self.cam_y, y - demi_h, y + demi_h))
 
    # ─────────────────────────────── dessin principal ─────────────────────────
    def dessiner(self, etat, t1, t2, temps=None, statut="en cours", phi_max=math.radians(10), allumages=None):
        """Dessine une image complète puis l'affiche (flip + limitation à FPS).
 
        phi_max   : débattement maximal de la tuyère (rad), à prendre dans Fusee.phi_max.
        allumages : (allumages utilisés, allumages maximum) pour les afficher, ou None.
        """
        x, y, vx, vy, th, om, m_c = [float(v) for v in etat]
        phi = phi_max * (2 * t2 - 1)
        y_base = y - (L_FUSEE / 2) * math.cos(th)
        dt_sim = temps.dt_image if temps is not None else 1 / self.FPS
        dt_reel = 1 / self.FPS
        moteur = t1 > 0.001 and m_c > 0 and not self.explosee
 
        statut = str(statut).lower()
        en_cours = statut.startswith("en")
        if en_cours and not self.statut_precedent.startswith("en"):
            self.reinitialiser()
        if not en_cours and self.statut_precedent.startswith("en"):
            self.temps_fin = 0.0
            if statut.startswith(("crash", "bascul")):
                self._exploser(x, y, vx, vy)
        if not en_cours:
            self.temps_fin += dt_reel
            moteur = False
        self.statut_precedent = statut
        if en_cours:
            self.t_sim += dt_sim
 
        # Trace (une position par image)
        if en_cours and (not self.trace or dt_sim > 0):
            self.trace.append((x, y))
            if len(self.trace) > 1500:
                self.trace = self.trace[-1500:]
 
        self._mettre_a_jour_camera(x, y, vy, y_base, dt_reel)
 
        # Particules
        if moteur and dt_sim > 0:
            self._emettre(x, y, vx, vy, th, phi, t1, y_base, dt_sim)
        dt_part = dt_sim if en_cours else dt_reel   # après la fin, l'explosion continue
        self.feu.avancer(dt_part, frottement=2.5, gravite=0.0)
        self.fumee.avancer(dt_part, frottement=1.4, gravite=2.0)
        self.debris.avancer(dt_part, frottement=0.3, gravite=-9.81)
 
        self._dessiner_ciel()
        self._dessiner_montagnes()
        self._dessiner_nuages()
        self._dessiner_sol()
        self._dessiner_reperes()
        if self.montrer_trace:
            self._dessiner_trace()
        self._dessiner_particules_fumee()
        if moteur:
            self._dessiner_halo_sol(x, y_base, t1)
        if not self.explosee:
            self._dessiner_fusee(x, y, th, phi, t1 if moteur else 0.0, y_base)
        self._dessiner_particules_feu()
        if self.montrer_vecteur and not self.explosee:
            self._dessiner_vecteur(x, y, vx, vy)
        self._dessiner_hud(x, y, vx, vy, th, om, m_c, t1, phi, y_base, temps, phi_max, allumages)
        self._dessiner_minicarte(x, y)
        if not en_cours:
            self._dessiner_banniere(statut)
        self._dessiner_aide()
 
        pygame.display.flip()
        self.horloge.tick(self.FPS)
 
    # ─────────────────────────────── décor ────────────────────────────────────
    def _dessiner_ciel(self):
        a = float(np.clip((self.cam_y - 300) / 2200, 0, 1))
        self.ecran.blit(self.ciel_bas, (0, 0))
        if a > 0:
            self.ciel_haut.set_alpha(int(255 * a))
            self.ecran.blit(self.ciel_haut, (0, 0))
        et = float(np.clip((self.cam_y - 200) / 1800, 0.15, 1))
        self.etoiles.set_alpha(int(255 * et))
        dy = int(self.cam_y * 0.02) % self.H
        dx = int(-self.cam_x * 0.02) % self.W
        for ox in (dx - self.W, dx):
            for oy in (dy - self.H, dy):
                self.ecran.blit(self.etoiles, (ox, oy))
 
    def _dessiner_montagnes(self):
        _, py_sol = self.monde_vers_ecran(0, 0)
        if py_sol < -50:
            return
        # Montagnes lointaines : taille presque fixe à l'écran, défilement lent (parallaxe)
        k = 0.5 * (self.zoom / 2.0) ** 0.25
        for xs, hs, par, coul in self.montagnes:
            px = self.W / 2 + (xs - self.cam_x * par) * k
            py = py_sol - hs * k * (0.6 + par)
            vis = (px > -400) & (px < self.W + 400)
            if vis.sum() < 2:
                continue
            pts = list(zip(px[vis], py[vis]))
            pts = [(pts[0][0], self.H + 5)] + pts + [(pts[-1][0], self.H + 5)]
            pygame.draw.polygon(self.ecran, coul, pts)
 
    def _dessiner_nuages(self):
        for x, y, lm, hm, spr in self.nuages:
            px, py = self.monde_vers_ecran(x, y)
            w, h = lm * self.zoom, hm * self.zoom
            if px + w / 2 < 0 or px - w / 2 > self.W or py + h / 2 < 0 or py - h / 2 > self.H:
                continue
            s = self._mise_a_echelle(spr, int(w), int(h))
            self.ecran.blit(s, (px - w / 2, py - h / 2))
 
    def _mise_a_echelle(self, spr, w, h):
        w, h = max(w, 2), max(h, 2)
        cle = (id(spr), w // 4, h // 4)
        s = self._cache_echelle.get(cle)
        if s is None:
            if len(self._cache_echelle) > 400:
                self._cache_echelle.clear()
            s = pygame.transform.smoothscale(spr, (w, h))
            self._cache_echelle[cle] = s
        return s
 
    def _dessiner_reperes(self):
        # Graduations d'altitude (bord gauche)
        y_haut = self.cam_y + (self.H / 2) / self.zoom
        y_bas = self.cam_y - (self.H / 2) / self.zoom
        pas = 50 if self.zoom > 0.9 else 100
        y0 = max(0, int(y_bas // pas) * pas)
        xg = 92
        for yy in range(y0, int(y_haut) + pas, pas):
            _, py = self.monde_vers_ecran(0, yy)
            if not -10 < py < self.H + 10:
                continue
            majeur = yy % 100 == 0
            pygame.draw.line(self.ecran, (255, 255, 255), (xg - (14 if majeur else 7), py), (xg, py), 1)
            if majeur:
                s = self._texte(f"{yy:4d} m", GRIS, self.police_petite)
                self.ecran.blit(s, (xg - 18 - s.get_width(), py - s.get_height() / 2))
        pygame.draw.line(self.ecran, (255, 255, 255), (xg, 0), (xg, self.H), 1)
 
        # Limites latérales du domaine et plafond
        for xl in (-X_LIM, X_LIM):
            px, _ = self.monde_vers_ecran(xl, 0)
            if 0 <= px <= self.W:
                for yy in range(0, self.H, 24):
                    pygame.draw.line(self.ecran, (255, 90, 80), (px, yy), (px, yy + 12), 2)
        _, py = self.monde_vers_ecran(0, Y_PLAFOND)
        if 0 <= py <= self.H:
            for xx in range(0, self.W, 24):
                pygame.draw.line(self.ecran, (255, 90, 80), (xx, py), (xx + 12, py), 2)
 
    def _dessiner_sol(self):
        _, py = self.monde_vers_ecran(0, 0)
        if py > self.H:
            return
        top = int(py)
        # Terrain
        pygame.draw.rect(self.ecran, (40, 38, 44), (0, top, self.W, self.H - top + 1))
        pygame.draw.rect(self.ecran, (70, 64, 66), (0, top, self.W, max(2, int(0.8 * self.zoom))))
        # Bandes de texture qui défilent avec x
        pas = 40.0
        x_g = self.cam_x - self.W / 2 / self.zoom
        k0 = int(math.floor(x_g / pas))
        for k in range(k0, k0 + int(self.W / (pas * self.zoom)) + 3):
            px, _ = self.monde_vers_ecran(k * pas, 0)
            pygame.draw.line(self.ecran, (52, 50, 56), (px, top + 6), (px - 25, self.H), 1)
 
        # Aire d'atterrissage : dalle béton de ± 20 m, dessus à y = 0
        z = self.zoom
        g, _ = self.monde_vers_ecran(self.x_pad - 20, 0)
        d, _ = self.monde_vers_ecran(self.x_pad + 20, 0)
        ep = max(4, int(2.0 * z))
        pygame.draw.rect(self.ecran, (150, 150, 155), (g, top, d - g, ep))
        pygame.draw.rect(self.ecran, (95, 95, 102), (g, top + ep, d - g, max(3, int(1.2 * z))))
        # Bandes jaunes et noires sur la tranche
        n = 10
        for k in range(n):
            if k % 2 == 0:
                x0 = g + (d - g) * k / n
                pygame.draw.rect(self.ecran, (240, 190, 40), (x0, top, (d - g) / n, max(2, ep // 2)))
        # Feux de bord clignotants
        allume = (pygame.time.get_ticks() // 500) % 2 == 0
        for xb in (g, d):
            c = (255, 70, 60) if allume else (120, 40, 40)
            pygame.draw.circle(self.ecran, c, (int(xb), top - 2), max(2, int(0.5 * z)))
        # Marque centrale
        pc, _ = self.monde_vers_ecran(self.x_pad, 0)
        pygame.draw.line(self.ecran, (255, 255, 255), (pc, top - max(3, int(1.2 * z))), (pc, top), 2)
 
    def _dessiner_trace(self):
        if len(self.trace) < 2:
            return
        pts = np.array(self.trace[::2] + [self.trace[-1]])
        px, py = self._monde_vers_ecran_np(pts)
        pygame.draw.lines(self.ecran, (120, 200, 255), False, list(zip(px, py)), 1)
 
    def _dessiner_halo_sol(self, x, y_base, t1):
        h = max(y_base, 0)
        if h > 120:
            return
        intensite = t1 * (1 - h / 120)
        w = (40 + 0.5 * h) * self.zoom * (0.6 + 0.4 * intensite)
        px, py = self.monde_vers_ecran(x, 0)
        s = self._mise_a_echelle(self.halo, int(w * 2), int(w * 0.7))
        s = s.copy()
        s.fill((int(255 * intensite),) * 3, special_flags=pygame.BLEND_RGB_MULT)
        self.ecran.blit(s, (px - w, py - w * 0.35), special_flags=pygame.BLEND_RGB_ADD)
 
    # ─────────────────────────────── fusée ────────────────────────────────────
    @staticmethod
    def _points_tuyere(x, y, th, phi):
        ax, ay = -math.sin(th), math.cos(th)                        # axe de la fusée (vers le haut)
        pivot = (x - D_PIVOT_TUYERE * ax, y - D_PIVOT_TUYERE * ay)
        bx, by = -math.sin(th + phi), math.cos(th + phi)            # sens de la poussée
        sortie = (pivot[0] - L_TUYERE * bx, pivot[1] - L_TUYERE * by)
        return pivot, sortie, (-bx, -by)                           # (-b) = sens du jet
 
    def _sprite_a_echelle(self, img):
        """Redimensionne un sprite à l'échelle actuelle (avec cache)."""
        f = self.zoom / PPM_SPRITE
        w = max(2, int(round(img.get_width() * f)))
        h = max(2, int(round(img.get_height() * f)))
        cle = (id(img), w, h)
        s = self._cache_echelle.get(cle)
        if s is None:
            if len(self._cache_echelle) > 400:
                self._cache_echelle.clear()
            s = pygame.transform.smoothscale(img, (w, h))
            self._cache_echelle[cle] = s
        return s
 
    def _blit_tourne(self, img, centre_monde, angle_rad, flags=0):
        # θ en sens trigo, monde affiché avec y vers le haut -> même sens à l'écran,
        # et rotozoom tourne dans le sens antihoraire pour un angle positif.
        tourne = pygame.transform.rotozoom(img, math.degrees(angle_rad), 1.0)
        px, py = self.monde_vers_ecran(*centre_monde)
        self.ecran.blit(tourne, tourne.get_rect(center=(px, py)), special_flags=flags)
 
    def _dessiner_fusee(self, x, y, th, phi, t1, y_base):
        pivot, sortie, _ = self._points_tuyere(x, y, th, phi)
 
        # 1. Flamme (derrière la tuyère), additive
        if t1 > 0:
            lg = (10 + 30 * t1) * (1 + 0.07 * self.rng.standard_normal())       # m
            lg = min(lg, max(4.0, y_base + 6))                                    # écrasée au sol
            larg = 2 * R_SORTIE_TUYERE * 1.35 * (0.8 + 0.2 * t1)
            img = pygame.transform.smoothscale(
                self.img_flamme, (max(2, int(larg * self.zoom)), max(2, int(2 * lg * self.zoom))))
            self._blit_tourne(img, sortie, th + phi, pygame.BLEND_RGB_ADD)
 
        # 2. Tuyère (orientée θ + φ, pivot au centre de l'image)
        self._blit_tourne(self._sprite_a_echelle(self.img_tuyere), pivot, th + phi)
 
        # 3. Corps (centre de l'image = centre de masse)
        corps = self.img_corps_pieds if y_base < ALT_PIEDS else self.img_corps
        self._blit_tourne(self._sprite_a_echelle(corps), (x, y), th)
 
        # 4. Lueur au niveau de la tuyère
        if t1 > 0:
            r = max(3, int(2.2 * self.zoom * (0.6 + 0.6 * t1)))
            g = self._disque((255, 200, 120), r, True)
            px, py = self.monde_vers_ecran(*sortie)
            self.ecran.blit(g, (px - g.get_width() / 2, py - g.get_height() / 2),
                            special_flags=pygame.BLEND_RGB_ADD)
 
    def _dessiner_vecteur(self, x, y, vx, vy):
        px, py = self.monde_vers_ecran(x, y)
        k = 1.2   # px par m/s
        qx, qy = px + vx * k, py - vy * k
        pygame.draw.line(self.ecran, JAUNE, (px, py), (qx, qy), 2)
        a = math.atan2(qy - py, qx - px)
        for da in (2.6, -2.6):
            pygame.draw.line(self.ecran, JAUNE, (qx, qy), (qx + 9 * math.cos(a + da), qy + 9 * math.sin(a + da)), 2)
 
    # ─────────────────────────────── particules ───────────────────────────────
    def _emettre(self, x, y, vx, vy, th, phi, t1, y_base, dt):
        _, sortie, (jx, jy) = self._points_tuyere(x, y, th, phi)
        rng = self.rng
        v_fusee = np.array([vx, vy])
 
        def nuage(n, vitesse, dispersion, vie, taille, croissance):
            n = int(n) + (1 if rng.random() < (n - int(n)) else 0)
            if n <= 0:
                return None
            ang = rng.normal(0, dispersion, n)
            ca, sa = np.cos(ang), np.sin(ang)
            dirx, diry = jx * ca - jy * sa, jx * sa + jy * ca
            v = vitesse * rng.uniform(0.7, 1.3, n)
            vit = np.stack([dirx * v, diry * v], 1) + v_fusee
            pos = np.array(sortie) + rng.normal(0, 0.4, (n, 2))
            # répartir les naissances sur la durée de l'image (sinon : "paquets")
            pos += (vit - v_fusee) * rng.uniform(0, dt, n)[:, None]
            return (pos, vit, rng.uniform(*vie, n), rng.uniform(*taille, n), np.full(n, croissance))
 
        n_feu = min(40, 220 * t1 * dt)
        p = nuage(n_feu, 120 + 80 * t1, 0.08, (0.12, 0.28), (1.0, 1.8), 5.0)
        if p:
            self.feu.ajouter(*p)
        n_fumee = min(30, 90 * t1 * dt)
        p = nuage(n_fumee, 160 + 80 * t1, 0.15, (2.5, 5.0), (2.5, 4.5), 4.5)
        if p:
            self.fumee.ajouter(*p)
        # Poussière soulevée quand le jet touche le sol
        if y_base < 60:
            n = min(25, 60 * t1 * dt * (1 - y_base / 60))
            n = int(n) + (1 if rng.random() < n - int(n) else 0)
            if n > 0:
                sens = rng.choice([-1.0, 1.0], n)
                pos = np.stack([x + rng.normal(0, 3, n), np.full(n, 0.5)], 1)
                vit = np.stack([sens * rng.uniform(25, 70, n), rng.uniform(1, 8, n)], 1)
                self.fumee.ajouter(pos, vit, rng.uniform(2, 4, n), rng.uniform(1.5, 3, n), np.full(n, 3.0))
 
    def _exploser(self, x, y, vx, vy):
        self.explosee = True
        rng = self.rng
        n = 140
        ang = rng.uniform(0, 2 * np.pi, n)
        v = rng.uniform(5, 60, n)
        vit = np.stack([np.cos(ang) * v + 0.3 * vx, np.abs(np.sin(ang)) * v * 0.9], 1)
        pos = np.array([x, max(y, 4)]) + rng.normal(0, 6, (n, 2))
        self.feu.ajouter(pos, vit, rng.uniform(0.6, 1.6, n), rng.uniform(3, 7, n), np.full(n, 6.0))
        n2 = 160
        ang = rng.uniform(0, 2 * np.pi, n2)
        v = rng.uniform(3, 25, n2)
        vit = np.stack([np.cos(ang) * v, np.abs(np.sin(ang)) * v + 4], 1)
        pos = np.array([x, max(y, 4)]) + rng.normal(0, 8, (n2, 2))
        self.fumee.ajouter(pos, vit, rng.uniform(4, 9, n2), rng.uniform(5, 10, n2), np.full(n2, 4.0))
        n3 = 70
        ang = rng.uniform(0.15, np.pi - 0.15, n3)
        v = rng.uniform(20, 70, n3)
        vit = np.stack([np.cos(ang) * v, np.sin(ang) * v], 1)
        self.debris.ajouter(np.tile([x, max(y, 3)], (n3, 1)), vit, rng.uniform(2, 4, n3),
                            rng.uniform(0.4, 0.9, n3), np.zeros(n3))
 
    def _disque(self, couleur, rayon, additif):
        cle = (couleur, rayon, additif)
        s = self._cache_disques.get(cle)
        if s is None:
            s = _disque_doux(rayon, couleur, additif)
            self._cache_disques[cle] = s
        return s
 
    def _blits_particules(self, sys, couleur_de, alpha_de, additif):
        if len(sys.age) == 0:
            return
        px, py = self._monde_vers_ecran_np(sys.pos)
        r = np.clip(sys.rayon * self.zoom, 1, 60).astype(int)
        ra = sys.rapport_age
        vis = (px > -r) & (px < self.W + r) & (py > -r) & (py < self.H + r)
        seq = []
        for i in np.nonzero(vis)[0]:
            k = int(ra[i] * 7.999)                              # 8 étapes de couleur
            surf = self._disque(couleur_de(k), int(r[i]), additif)
            if not additif:
                surf = self._alpha_variante(surf, alpha_de(k))
            seq.append((surf, (px[i] - r[i] - 1, py[i] - r[i] - 1)))
        if additif:
            for s, p in seq:
                self.ecran.blit(s, p, special_flags=pygame.BLEND_RGB_ADD)
        else:
            self.ecran.blits(seq, doreturn=False)
 
    def _alpha_variante(self, surf, alpha):
        cle = (id(surf), alpha)
        s = self._cache_disques.get(cle)
        if s is None:
            s = surf.copy()
            s.fill((255, 255, 255, alpha), special_flags=pygame.BLEND_RGBA_MULT)
            self._cache_disques[cle] = s
        return s
 
    _RAMPE_FEU = [(0, (190, 180, 150)), (0.2, (190, 140, 70)), (0.45, (170, 80, 25)),
                  (0.75, (100, 30, 8)), (1.0, (25, 6, 3))]
    _RAMPE_FUMEE = [(0, (200, 170, 150)), (0.3, (150, 140, 140)), (1.0, (110, 110, 120))]
 
    def _dessiner_particules_feu(self):
        def coul(k):
            return tuple(int(c) for c in _rampe(k / 7, self._RAMPE_FEU))
        self._blits_particules(self.feu, coul, None, True)
        # Débris : petits points incandescents
        if len(self.debris.age):
            px, py = self._monde_vers_ecran_np(self.debris.pos)
            for i in range(len(px)):
                c = _rampe(self.debris.rapport_age[i], [(0, (255, 230, 150)), (1, (120, 40, 20))])
                pygame.draw.circle(self.ecran, c, (int(px[i]), int(py[i])), max(1, int(0.5 * self.zoom)))
 
    def _dessiner_particules_fumee(self):
        def coul(k):
            return tuple(int(c) for c in _rampe(k / 7, self._RAMPE_FUMEE))
 
        def alpha(k):
            return int(170 * (1 - k / 8) ** 1.3)
        self._blits_particules(self.fumee, coul, alpha, False)
 
    # ─────────────────────────────── HUD ──────────────────────────────────────
    def _panneau(self, rect, alpha=150):
        s = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(s, (10, 14, 28, alpha), s.get_rect(), border_radius=10)
        pygame.draw.rect(s, (255, 255, 255, 40), s.get_rect(), 1, border_radius=10)
        self.ecran.blit(s, rect.topleft)
 
    def _dessiner_hud(self, x, y, vx, vy, th, om, m_c, t1, phi, y_base, temps, phi_max, allumages=None):
        r = pygame.Rect(self.W - 312, 12, 300, 278 + (22 if allumages is not None else 0))
        self._panneau(r)
        X0, Y0, dy = r.x + 14, r.y + 12, 22
 
        def ligne(i, nom, valeur, ok=None):
            c = BLANC if ok is None else (VERT if ok else ROUGE)
            self.ecran.blit(self._texte(nom, GRIS), (X0, Y0 + i * dy))
            s = self._texte(valeur, c)
            self.ecran.blit(s, (r.right - 14 - s.get_width(), Y0 + i * dy))
 
        dx = x - self.x_pad
        ligne(0, "temps", f"{self.t_sim:6.1f} s")
        ligne(1, "altitude (base)", f"{y_base:7.1f} m")
        ligne(2, "x - x_pad", f"{dx:+7.1f} m", abs(dx) < SEUILS["dx"])
        ligne(3, "vx", f"{vx:+7.2f} m/s", abs(vx) < SEUILS["vx"])
        ligne(4, "vy", f"{vy:+7.2f} m/s", abs(vy) < SEUILS["vy"])
        ligne(5, "theta", f"{math.degrees(th):+7.2f} deg", abs(th) < SEUILS["theta"])
        ligne(6, "omega", f"{om:+7.3f} rad/s", abs(om) < SEUILS["omega"])
 
        def barre(i, nom, frac_g, frac_d, couleur, valeur):
            yb = Y0 + i * dy + 8
            self.ecran.blit(self._texte(nom, GRIS), (X0, yb))
            bar = pygame.Rect(X0 + 100, yb + 4, 86, 11)
            pygame.draw.rect(self.ecran, (50, 55, 75), bar, border_radius=4)
            x0 = bar.x + int(bar.w * frac_g)
            x1 = bar.x + int(bar.w * frac_d)
            if x1 > x0:
                pygame.draw.rect(self.ecran, couleur, (x0, bar.y, x1 - x0, bar.h), border_radius=3)
            s = self._texte(valeur, BLANC)
            self.ecran.blit(s, (r.right - 14 - s.get_width(), yb))
            return bar
 
        barre(7, "poussee t1", 0, float(np.clip(t1, 0, 1)), ORANGE, f"{t1:4.2f}")
        f = 0.5 + 0.5 * float(np.clip(phi / phi_max, -1, 1))          # 0,5 = tuyère dans l'axe
        bar = barre(8, "tuyere phi", min(f, 0.5), max(f, 0.5), (120, 190, 255), f"{math.degrees(phi):+5.1f} deg")
        pygame.draw.line(self.ecran, BLANC, (bar.centerx, bar.y - 2), (bar.centerx, bar.bottom + 1), 1)
        frac = float(np.clip(m_c / 4000.0, 0, 1))
        c = VERT if frac > 0.25 else (ORANGE if frac > 0.1 else ROUGE)
        barre(9, "carburant", 0, frac, c, f"{m_c:5.0f} kg")
        if allumages is not None:
            n, n_max = allumages
            restants = n_max - n
            frac_a = restants / n_max if n_max else 0.0
            c_a = VERT if restants >= 2 else (ORANGE if restants == 1 else ROUGE)
            barre(10, "allumages", 0, frac_a, c_a, f"{restants}/{n_max}")
            yb = Y0 + 11 * dy + 18
        else:
            yb = Y0 + 10 * dy + 18
 
        # Vitesse du temps
        txt = temps.texte() if temps is not None else "x1"
        c = JAUNE if (temps is not None and (temps.pause or temps.vitesse != 1)) else BLANC
        self.ecran.blit(self._texte("vitesse du temps", GRIS), (X0, yb))
        s = self._texte(txt, c)
        self.ecran.blit(s, (r.right - 14 - s.get_width(), yb))
 
    def _dessiner_minicarte(self, x, y):
        w, h = 150, 225                     # 2000 m x 3000 m
        r = pygame.Rect(self.W - w - 12, self.H - h - 40, w, h)
        self._panneau(r, 130)
 
        def conv(xm, ym):
            return (r.x + (xm + X_LIM) / (2 * X_LIM) * w, r.bottom - ym / Y_PLAFOND * h)
 
        pygame.draw.line(self.ecran, (110, 100, 100), conv(-X_LIM, 0), conv(X_LIM, 0), 2)
        g, _ = conv(self.x_pad - 20, 0)
        d, _ = conv(self.x_pad + 20, 0)
        pygame.draw.line(self.ecran, (240, 190, 40), (g - 1, r.bottom - 1), (d + 1, r.bottom - 1), 3)
        if len(self.trace) > 1:
            pts = [conv(*p) for p in self.trace[::6]] + [conv(*self.trace[-1])]
            pygame.draw.lines(self.ecran, (120, 200, 255), False, pts, 1)
        px, py = conv(x, y)
        pygame.draw.circle(self.ecran, BLANC, (int(px), int(py)), 3)
        self.ecran.blit(self._texte("vue d'ensemble", GRIS, self.police_petite), (r.x + 8, r.y + 6))
 
    def _dessiner_banniere(self, statut):
        if statut.startswith("succ"):
            titre, sous, c = "ATTERRISSAGE RÉUSSI", "Posé dans les tolérances.", VERT
        elif statut.startswith("crash"):
            titre, sous, c = "CRASH", "Contact hors tolérances.", ROUGE
        elif statut.startswith("bascul"):
            titre, sous, c = "BASCULE", "|theta| > 90 deg", ROUGE
        elif statut.startswith("sort"):
            titre, sous, c = "SORTIE DU DOMAINE", "", ORANGE
        elif statut.startswith("temps"):
            titre, sous, c = "TEMPS ÉCOULÉ", "t > 60 s", ORANGE
        else:
            titre, sous, c = statut.upper(), "", ORANGE
        a = min(1.0, self.temps_fin / 0.4)
        s1 = self._texte(titre, c, self.police_titre)
        s2 = self._texte(sous, BLANC, self.police_sous_titre)
        s3 = self._texte("R : relancer", GRIS, self.police)
        hauteur = s1.get_height() + s2.get_height() + s3.get_height() + 40
        largeur = max(s1.get_width(), s2.get_width()) + 80
        rect = pygame.Rect(0, 0, largeur, hauteur)
        rect.center = (self.W // 2 - 80, int(self.H * 0.28))
        self._panneau(rect, int(190 * a))
        yy = rect.y + 14
        for s in (s1, s2, s3):
            s.set_alpha(int(255 * a))
            self.ecran.blit(s, (rect.centerx - s.get_width() // 2, yy))
            yy += s.get_height() + 6
 
    def _dessiner_aide(self):
        s = self._texte("+/- vitesse du temps   P pause   T trace   V vecteur   molette zoom   0 zoom auto",
                        BLANC, self.police_petite)
        r = pygame.Rect(6, self.H - s.get_height() - 14, s.get_width() + 16, s.get_height() + 8)
        self._panneau(r, 140)
        self.ecran.blit(s, (r.x + 8, r.y + 4))
 
 
# ════════════════════════════════════════════════════════════════════════════
#  Démo : trajectoire SCRIPTÉE (ce n'est pas la physique de fusee.py !)
#  Elle sert seulement à vérifier le rendu, la caméra et le contrôle du temps.
# ════════════════════════════════════════════════════════════════════════════
def _demo():
    aff = Affichage(x_pad=0.0)
    temps = ControleTemps(dt=0.02, fps=aff.FPS)
    rng = np.random.default_rng()
    dt = temps.dt
 
    def nouvel_episode():
        return dict(x=rng.uniform(-200, 200), y=rng.uniform(1000, 2000), vx=rng.uniform(-20, 20),
                    vy=rng.uniform(-150, -50), th=math.radians(rng.uniform(-10, 10)), om=0.0,
                    m_c=4000.0, t=0.0, rate=rng.random() < 0.3, statut="en cours", t1=0.0, t2=0.5)
 
    s = nouvel_episode()
    while aff.ouverte:
        for event in pygame.event.get():
            aff.gerer_evenement(event)
            temps.gerer_evenement(event)
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                s = nouvel_episode()
 
        for _ in range(temps.pas_a_faire()):
            if s["statut"] != "en cours":
                break
            yb = s["y"] - 21 * math.cos(s["th"])
            # profil de vitesse "idéal" + petit pilote automatique scripté
            vy_cible = -math.sqrt(2 * 4.0 * max(yb, 0)) - (12.0 if s["rate"] else 1.5)
            ay = 6.0 * (vy_cible - s["vy"])
            s["t1"] = float(np.clip((ay + 9.81) / 30.0, 0, 1)) if yb < 1400 else 0.0
            ay = 30.0 * s["t1"] - 9.81
            ax = -1.2 * s["vx"] - 0.08 * s["x"]
            s["vx"] += ax * dt
            s["vy"] += ay * dt
            s["x"] += s["vx"] * dt
            s["y"] += s["vy"] * dt
            th_cible = float(np.clip(-ax / 30, -0.12, 0.12))
            s["t2"] = float(np.clip(0.5 - 2.0 * (th_cible - s["th"]) + 1.0 * s["om"], 0, 1))
            s["om"] += (-(s["t2"] - 0.5) * 0.6 * s["t1"]) * dt * 5 + 0.04 * math.sin(s["t"] * 3) * dt
            s["th"] += s["om"] * dt
            s["m_c"] = max(0.0, s["m_c"] - 850e3 * s["t1"] / (280 * 9.81) * dt)
            s["t"] += dt
            yb = s["y"] - 21 * math.cos(s["th"])
            if yb <= 0:
                ok = abs(s["vy"]) < 5 and abs(s["vx"]) < 2 and abs(s["th"]) < math.radians(5) and abs(s["x"]) < 20
                s["statut"] = "succes" if ok else "crash"
                s["y"] = 21 * math.cos(s["th"])
 
        etat = (s["x"], s["y"], s["vx"], s["vy"], s["th"], s["om"], s["m_c"])
        aff.dessiner(etat, s["t1"], s["t2"], temps, s["statut"])
    pygame.quit()
 
 
if __name__ == "__main__":
    _demo()