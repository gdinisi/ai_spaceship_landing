"""
Génère les sprites de la fusée (fusee.png, fusee_pieds.png, tuyere.png, flamme.png).

Ce script n'est pas nécessaire pour lancer la simulation : les PNG sont déjà
fournis. Il sert seulement pour changer les couleurs ou le design.
Il demande Pillow :  pip install pillow

Conventions (importantes pour affichage.py) :
- Échelle native : 20 px par mètre.
- fusee*.png : 360 x 840 px = 18 m x 42 m. Le CENTRE de l'image est le centre
  de masse de la fusée (au milieu des 42 m). Le bas de l'image (pieds) est la
  base, c'est-à-dire le point de contact y_base = y - (L/2)cos θ.
- tuyere.png : le CENTRE de l'image est le point de pivot (cardan) de la tuyère ;
  la tuyère est dessinée dans la moitié basse. Le pivot est à 17,6 m sous le
  centre de masse.
- flamme.png : même principe, le centre de l'image est la sortie de tuyère.
  L'image est « pré-multipliée » sur fond noir, pour un mélange additif.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ICI = os.path.dirname(os.path.abspath(__file__))
PPM = 20          # px / m dans l'image finale
S = 4             # sur-échantillonnage (anti-crénelage)
P = PPM * S       # px / m pendant le dessin

L = 42.0          # longueur de la fusée (m)
R = 1.85          # rayon du corps (m)
LARG_IMG = 18.0   # largeur de l'image (m)

# Repères verticaux, en mètres depuis le HAUT de la fusée
INTERETAGE = 5.5
JUPE_DEBUT = 37.0
JUPE_FIN = 39.0
PIVOT_TUYERE = 38.6           # cardan de la tuyère
CHARNIERE_PIEDS = 37.6

# Couleurs
BLANC = np.array([236, 236, 232], float)
INTER = np.array([44, 46, 52], float)
JUPE = np.array([38, 38, 42], float)
SUIE = np.array([52, 44, 38], float)
ORANGE = (244, 118, 32)
MARINE = (28, 38, 78)
CARBONE = (30, 31, 36)
ACIER = (128, 134, 146)


def lisser(v, k):
    noyau = np.ones(k) / k
    return np.convolve(np.pad(v, k, mode="wrap"), noyau, mode="same")[k:-k]


def corps(pieds_deployes, rng):
    W, H = int(LARG_IMG * P), int(L * P)
    img = np.zeros((H, W, 4), float)

    xs = (np.arange(W) - W / 2) / P            # m, horizontal
    ys = np.arange(H) / P                      # m depuis le haut

    # Demi-largeur du corps selon la hauteur (jupe légèrement évasée)
    r = np.full(H, R)
    m = (ys > JUPE_DEBUT) & (ys <= JUPE_FIN)
    r[m] = R * (1 + 0.07 * (ys[m] - JUPE_DEBUT) / (JUPE_FIN - JUPE_DEBUT))
    r[ys > JUPE_FIN] = 0

    X, Y = np.meshgrid(xs, ys)
    RR = r[:, None]
    dedans = np.abs(X) < RR
    u = np.where(dedans, X / np.maximum(RR, 1e-6), 0)

    # Ombrage cylindrique (lumière en haut à gauche) + reflet spéculaire
    nz = np.sqrt(np.clip(1 - u ** 2, 0, 1))
    lx, lz = -0.5, 0.866
    diff = np.clip(u * lx + nz * lz, 0, 1)
    spec = np.clip(u * (lx) + nz * (lz + 1) / 1.6, 0, 1) ** 40
    ombre = 0.22 + 0.68 * diff

    # Couleur de base selon la hauteur
    base = np.where((Y < INTERETAGE)[..., None], INTER, BLANC)
    base = np.where((Y > JUPE_DEBUT)[..., None], JUPE, base)
    base = np.where((Y < 0.3)[..., None], np.array([90, 92, 98], float), base)

    # Suie : de plus en plus noire vers le bas, en traînées verticales
    trainees = lisser(rng.random(W), 9 * S) * 0.6 + lisser(rng.random(W), 40 * S) * 0.8
    trainees = (trainees - trainees.min()) / (np.ptp(trainees) + 1e-9)
    bord_suie = 15 + 7 * lisser(rng.random(W), 60 * S)          # limite irrégulière
    t = np.clip((Y - bord_suie[None, :]) / (JUPE_DEBUT - 17), 0, 1)
    suie = (t ** 0.9) * (0.35 + 0.65 * trainees[None, :]) * 0.97
    suie *= (Y > INTERETAGE)
    base = base * (1 - suie[..., None]) + SUIE * suie[..., None]

    # Bandes, joints et nom : peints AVANT l'ombrage pour suivre le cylindre
    def bande(y0, y1, c, a=1.0):
        mm = ((Y >= y0) & (Y < y1))[..., None]
        return np.where(mm, base * (1 - a) + np.array(c, float) * a, base)
    base = bande(6.6, 7.3, ORANGE)
    base = bande(7.5, 7.65, MARINE)
    for yj in (12, 17, 22, 27, 32):
        base = bande(yj, yj + 0.07, (0, 0, 0), 0.18)
    base = bande(INTERETAGE - 0.08, INTERETAGE, (0, 0, 0), 0.45)
    base = bande(JUPE_DEBUT - 0.1, JUPE_DEBUT, (0, 0, 0), 0.5)
    gaine = ((X > 1.0) & (X < 1.28) & (Y > INTERETAGE) & (Y < JUPE_DEBUT))[..., None]
    base = np.where(gaine, base * 0.78, base)

    try:
        police = ImageFont.truetype("DejaVuSans-Bold.ttf", int(1.25 * P))
    except OSError:
        police = ImageFont.load_default()
    texte = "NEURO-1"
    boite = police.getbbox(texte)
    tw, th = boite[2] - boite[0], boite[3] - boite[1]
    t_img = Image.new("L", (tw + 20, th + 20), 0)
    ImageDraw.Draw(t_img).text((10 - boite[0], 10 - boite[1]), texte, font=police, fill=255)
    t_img = t_img.rotate(90, expand=True)
    masque_txt = Image.new("L", (W, H), 0)
    masque_txt.paste(t_img, (int(W / 2 - 0.5 * P - t_img.width / 2), int(10.5 * P)))
    a_txt = (np.array(masque_txt, float) / 255 * 0.9 * (1 - suie))[..., None]
    base = base * (1 - a_txt) + np.array(MARINE, float) * a_txt

    couleur = base * ombre[..., None] + 255 * 0.18 * spec[..., None] * (1 - suie[..., None])
    img[..., :3] = couleur
    img[..., 3] = dedans * 255

    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGBA")
    calque = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(calque)

    def px(xm, ym):
        return (W / 2 + xm * P, ym * P)

    def rect(x0, y0, x1, y1, c):
        d.rectangle([px(x0, y0), px(x1, y1)], fill=c)

    # Grilles aérodynamiques (grid fins) en haut, treillis découpé au cadre
    for sgn in (-1, 1):
        xa, xb = sorted((sgn * R, sgn * (R + 1.75)))
        y0, y1 = 1.1, 2.9
        ail = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        da = ImageDraw.Draw(ail)
        for k in np.arange(-6, 8):
            xx = xa + k * 0.42
            da.line([px(xx, y0), px(xx + (y1 - y0), y1)], fill=ACIER + (255,), width=int(0.07 * P))
            da.line([px(xx + (y1 - y0), y0), px(xx, y1)], fill=ACIER + (255,), width=int(0.07 * P))
        m_ail = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m_ail).rectangle([px(xa, y0), px(xb, y1)], fill=255)
        ail.putalpha(Image.fromarray(np.minimum(np.array(ail)[..., 3], np.array(m_ail)), "L"))
        calque.alpha_composite(ail)
        d.rectangle([px(xa, y0), px(xb, y1)], outline=ACIER + (255,), width=int(0.16 * P))
        xv0, xv1 = sorted((sgn * (R - 0.05), sgn * (R + 0.3)))
        rect(xv0, 1.6, xv1, 2.4, (60, 62, 70, 255))

    # Pieds
    if not pieds_deployes:
        for sgn in (-1, 1):
            xa, xb = sorted((sgn * (R - 0.35), sgn * (R + 0.28)))
            d.rounded_rectangle([px(xa, 27.6), px(xb, CHARNIERE_PIEDS)], radius=int(0.2 * P),
                                fill=CARBONE + (255,))
            xh = sgn * (R + 0.18)
            d.line([px(xh, 27.9), px(xh, CHARNIERE_PIEDS - 0.3)], fill=(80, 82, 92, 255),
                   width=int(0.06 * P))
            xa2, xb2 = sorted((sgn * (R - 0.45), sgn * (R + 0.38)))
            rect(xa2, 27.5, xb2, 27.85, (70, 72, 80, 255))
    else:
        for sgn in (-1, 1):
            hx, hy = sgn * (R + 0.05), CHARNIERE_PIEDS
            fx, fy = sgn * 7.3, L - 0.3
            # jambe effilée
            dx, dy = fx - hx, fy - hy
            n = np.hypot(dx, dy)
            nx, ny = -dy / n, dx / n
            w0, w1 = 0.34, 0.22
            poly = [px(hx + nx * w0, hy + ny * w0), px(fx + nx * w1, fy + ny * w1),
                    px(fx - nx * w1, fy - ny * w1), px(hx - nx * w0, hy - ny * w0)]
            d.polygon(poly, fill=CARBONE + (255,))
            d.line([px(hx + nx * w0 * 0.5, hy + ny * w0 * 0.5), px(fx + nx * w1 * 0.5, fy + ny * w1 * 0.5)],
                   fill=(85, 88, 98, 255), width=int(0.06 * P))
            # vérin télescopique
            mx, my = hx + 0.45 * dx, hy + 0.45 * dy
            d.line([px(sgn * R * 0.98, 32.6), px(mx, my)], fill=(150, 155, 165, 255), width=int(0.2 * P))
            d.line([px(sgn * R * 0.98, 32.6), px((sgn * R + mx) / 2, (32.6 + my) / 2)],
                   fill=(95, 98, 108, 255), width=int(0.3 * P))
            # patin
            d.polygon([px(fx - 0.75, L), px(fx + 0.75, L), px(fx + 0.45, L - 0.32), px(fx - 0.45, L - 0.32)],
                      fill=(70, 72, 80, 255))
            d.ellipse([px(hx - 0.22, hy - 0.22), px(hx + 0.22, hy + 0.22)], fill=(110, 114, 124, 255))

    pil.alpha_composite(calque)

    return pil.resize((int(LARG_IMG * PPM), int(L * PPM)), Image.LANCZOS)


def tuyere():
    long_t, w_col, w_sortie = 3.0, 0.45, 1.3      # m
    Wm, Hm = 3.2, 2 * 3.2
    W, H = int(Wm * P), int(Hm * P)
    img = np.zeros((H, W, 4), float)
    xs = (np.arange(W) - W / 2) / P
    ys = np.arange(H) / P - Hm / 2                  # 0 = pivot
    X, Y = np.meshgrid(xs, ys)
    t = np.clip(Y / long_t, 0, 1)
    demi = w_col + (w_sortie - w_col) * t ** 0.55
    dedans = (Y >= 0) & (Y <= long_t) & (np.abs(X) <= demi)
    u = np.where(dedans, X / demi, 0)
    nz = np.sqrt(np.clip(1 - u ** 2, 0, 1))
    diff = np.clip(-0.5 * u + 0.866 * nz, 0, 1)
    spec = np.clip(-0.5 * u + 1.2 * nz, 0, 1) ** 30
    haut = np.array([58, 58, 64], float)
    bas = np.array([92, 78, 68], float)          # extension plus claire, un peu cuivrée
    base = haut[None, None] * (1 - t[..., None]) + bas[None, None] * t[..., None]
    tubes = 1 - 0.12 * (np.sin(Y * 2 * np.pi / 0.11) > 0.6)
    couleur = base * (0.3 + 0.7 * diff)[..., None] * tubes[..., None] + 45 * spec[..., None]
    img[..., :3] = couleur
    img[..., 3] = dedans * 255
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGBA")
    d = ImageDraw.Draw(pil)
    c = W / 2
    # lèvre de sortie et col
    d.rectangle([c - w_sortie * P, (Hm / 2 + long_t - 0.1) * P, c + w_sortie * P, (Hm / 2 + long_t) * P],
                fill=(118, 110, 102, 255))
    d.rectangle([c - 0.62 * P, (Hm / 2 - 0.25) * P, c + 0.62 * P, (Hm / 2 + 0.3) * P],
                fill=(48, 49, 55, 255))
    return pil.resize((int(Wm * PPM), int(Hm * PPM)), Image.LANCZOS)


def flamme():
    """Image additive (RGB sur noir). Centre = sortie de tuyère, flamme vers le bas."""
    W, H = 96, 640
    xs = (np.arange(W) - W / 2) / (W / 2)           # -1..1
    ys = np.arange(H) / (H / 2) - 1                 # -1..1, 0 = sortie
    X, Y = np.meshgrid(xs, ys)
    t = np.clip(Y, 0, 1)
    demi = (0.55 + 0.35 * np.sin(np.pi * np.clip(t * 1.6, 0, 1))) * (1 - t) ** 0.8 + 1e-3
    I = np.exp(-(X / (0.6 * demi)) ** 2) * (1 - t) ** 1.1
    diamants = np.exp(-(((t % 0.16) - 0.08) / 0.025) ** 2) * np.exp(-(X / 0.18) ** 2) * (t < 0.65) * (1 - t)
    I = np.clip(I + 0.35 * diamants, 0, 1) * (Y >= 0)
    rampe_x = [0, 0.25, 0.5, 0.75, 0.92, 1.0]
    rampe = np.array([[0, 0, 0], [150, 40, 8], [255, 120, 30], [255, 200, 90], [255, 245, 200],
                      [230, 240, 255]], float)
    rgb = np.stack([np.interp(I, rampe_x, rampe[:, k]) for k in range(3)], -1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    corps(False, rng).save(os.path.join(ICI, "fusee.png"))
    rng = np.random.default_rng(7)
    corps(True, rng).save(os.path.join(ICI, "fusee_pieds.png"))
    tuyere().save(os.path.join(ICI, "tuyere.png"))
    flamme().save(os.path.join(ICI, "flamme.png"))
    print("Sprites générés dans", ICI)
