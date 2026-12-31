"""Genera las capturas de docs/ sin cámara.

Uso:
    python tools/shots.py
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402

import autos_cabeza as juego_mod  # noqa: E402

DOCS = ROOT / "docs"


def miniatura():
    """Imagen sintética de la cámara para las capturas."""
    alto, ancho = 240, 320
    img = np.zeros((alto, ancho, 3), dtype=np.uint8)
    for y in range(alto):
        t = y / max(alto - 1, 1)
        img[y, :, :] = (70 + int(45 * t), 95 + int(55 * t), 120 + int(35 * t))
    cv2.ellipse(img, (160, 125), (58, 78), 0, 0, 360, (195, 165, 145), -1)
    cv2.circle(img, (140, 108), 6, (45, 45, 45), -1)
    cv2.circle(img, (180, 108), 6, (45, 45, 45), -1)
    cv2.ellipse(img, (160, 150), (20, 8), 0, 0, 180, (80, 60, 60), 3)
    cv2.line(img, (132, 104), (148, 108), (45, 45, 45), 4)
    cv2.line(img, (172, 108), (188, 104), (45, 45, 45), 4)
    return img


def guardar(nombre, juego):
    DOCS.mkdir(parents=True, exist_ok=True)
    pygame.image.save(juego.screen, str(DOCS / nombre))
    print(f"{nombre} listo")


class TrackerFalso:
    def __init__(self, thumb):
        self.thumb = thumb
        self.error = ""

    def get(self):
        return True, 1.8, self.thumb, True


def main():
    juego = juego_mod.Juego()
    thumb = miniatura()
    pygame.display.set_caption("Autos con la cabeza")

    juego.nombre = "Ana"
    juego.draw_menu()
    guardar("01-menu.png", juego)

    juego.tracker = TrackerFalso(thumb)
    juego.modo_key = juego.opt(5)
    juego.state = "cal"
    juego.cal_step = 1
    juego.cal_rec = True
    juego.cal_t0 = time.time() - 2.4
    juego.cal_msg = ""
    juego.draw_cal()
    guardar("02-calibracion.png", juego)

    juego.reset_play()
    juego.state = "play"
    juego.cd = 0.0
    juego.t = 42.0
    juego.dist = 96.0
    juego.lane = 2
    juego.cam_x = juego_mod.LANE_W
    juego.n = 0.35
    juego.armed = True
    juego.esquivados = 14
    juego.choques = 1
    juego.thumb = thumb
    juego.face_ok = True
    juego.cars = [
        {"lane": 0, "z": 9.0, "color": juego_mod.CAR_COLORS[0]},
        {"lane": 1, "z": 16.0, "color": juego_mod.CAR_COLORS[2]},
        {"lane": 2, "z": 27.0, "color": juego_mod.CAR_COLORS[3]},
    ]
    juego.draw_play()
    guardar("03-juego.png", juego)

    juego.state = "fin"
    juego.esquivados = 34
    juego.choques = 2
    juego.t = 180.0
    juego.carpeta = ""
    juego.draw_fin()
    guardar("04-final.png", juego)

    pygame.quit()
    print("Capturas listas en docs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
