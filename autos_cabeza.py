# -*- coding: utf-8 -*-
"""
AUTOS CON LA CABEZA
-------------------
Juego de rehabilitación: sos un auto en primera persona en una ruta de 3 carriles.
Para esquivar los autos que vienen adelante hacés un gesto con la cabeza o el
torso. El control se hace con MediaPipe (Face Mesh + Pose).

Tres formatos de control, cada uno con su propia calibración:
  1) Inclinación lateral de cabeza (roll: oreja hacia el hombro)
  2) Rotación de cabeza (yaw: el gesto de decir "no")
  3) Inclinación lateral de torso completo (línea de hombros, con la cámara
     encuadrando de los hombros para arriba)

El control es por pasos: un gesto hacia un lado mueve el auto un carril y el
auto SE QUEDA ahí. No hace falta mantener la postura: la persona se endereza y
el auto sigue en el carril nuevo. Para volver a moverlo tiene que volver al
centro (zona neutra) y hacer otro gesto; así no se mueve sin querer.

Dependencias:  pip install opencv-python mediapipe pygame numpy

Diseño pensado para baja dificultad:
  - 3 carriles, un solo auto a la vez en pantalla (separación configurable)
  - velocidad lenta y configurable
  - calibración por paciente y por formato: el umbral se calcula como % de SU
    rango de movimiento en el formato elegido
  - un gesto = un cambio de carril, con re-armado al volver al centro
  - sin "game over": un choque solo cuenta y da un respiro
  - si no ve la cara (o los hombros), el juego se pausa solo
  - guarda por paciente: senal.csv (valor por frame), eventos.csv y resumen.json
"""
import os
import re
import csv
import json
import math
import sys
import time
import random
import threading
import urllib.request
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp
import pygame

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------
# Constantes de pantalla / perspectiva
# ----------------------------------------------------------------------------
W, H = 1000, 700
HORIZON = 250
CAM_H = 1.0                      # altura de la cámara (ojos del conductor)
Z_NEAR = 2.2                     # profundidad que cae justo en el borde inferior
FOCAL = (H - HORIZON) * Z_NEAR / CAM_H
Z_MIN, Z_FAR = 1.2, 45.0
LANE_W = 0.9
ROAD_HALF = 1.5 * LANE_W + 0.15
Z_PLAYER = 3.0                   # profundidad donde se evalúa el choque
CAR_W = 0.6
PLAYER_W = 0.5
HIT_DIST = (CAR_W + PLAYER_W) / 2 * 0.85   # algo permisivo

SKY = (135, 190, 235)
HAZE = (170, 205, 235)
GRASS_A = (70, 150, 70)
GRASS_B = (60, 135, 60)
ROAD = (85, 85, 92)
CAR_COLORS = [(200, 40, 40), (40, 90, 200), (230, 190, 30),
              (60, 160, 80), (150, 60, 160), (225, 225, 225)]

MODEL_DIR = os.path.join(BASE_DIR, "models")
SESIONES_DIR = os.path.join(BASE_DIR, "sesiones")

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = os.path.join(MODEL_DIR, "face_landmarker.task")

POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
POSE_MODEL_PATH = os.path.join(MODEL_DIR, "pose_landmarker_lite.task")

CAL_SECS = 5.0                   # duración de cada paso de calibración
FACE_LOST_S = 0.6                # tras este tiempo sin señal, se pausa

# Tres formatos de control. Cada uno mide una señal distinta y se calibra por
# separado: neutro + extremo izquierdo + extremo derecho de ESA señal.
MODO_KEYS = ["roll", "yaw", "torso"]
MODO_NOMBRES = {
    "roll": "Inclinación de cabeza",
    "yaw": "Rotación de cabeza (no)",
    "torso": "Inclinación de torso",
}
MODO_AYUDA = {
    "roll": "Inclinate la cabeza hacia los costados para esquivar los autos",
    "yaw": "Girá la cabeza como diciendo \"no\" para esquivar los autos",
    "torso": "Incliná el torso (con los hombros visibles) para esquivar los autos",
}
MIN_RANGE_DEG = {"roll": 3.0, "yaw": 3.5, "torso": 2.5}

YAW_SCALE = 45.0                 # escala del proxy de rotación (grados aprox.)
EMA_SIG = 0.35                   # suavizado de la señal (más = más rápido)


def lerp_color(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _descargar_modelo(url, destino):
    """Descarga un modelo de MediaPipe la primera vez y lo deja en models/."""
    if os.path.exists(destino):
        return
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    print(f"Descargando modelo de MediaPipe en {destino} …")
    parcial = destino + ".part"
    try:
        urllib.request.urlretrieve(url, parcial)
        os.replace(parcial, destino)
    finally:
        if os.path.exists(parcial):
            try:
                os.remove(parcial)
            except OSError:
                pass


def crear_detector():
    """Devuelve una función rgb -> lista de landmarks (o None).

    Usa la API clásica (mp.solutions) si existe; si no (versiones nuevas de
    MediaPipe), usa la API Tasks FaceLandmarker, que necesita el modelo
    face_landmarker.task (se descarga solo la primera vez).
    """
    if hasattr(mp, "solutions"):
        mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

        def detectar(rgb):
            res = mesh.process(rgb)
            return res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
        return detectar

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    _descargar_modelo(MODEL_URL, MODEL_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE, num_faces=1)
    lmk = vision.FaceLandmarker.create_from_options(opts)

    def detectar(rgb):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = lmk.detect(img)
        return res.face_landmarks[0] if res.face_landmarks else None
    return detectar


def crear_detector_pose():
    """Devuelve una función rgb -> (hombro_der, hombro_izq) o None.

    Se usa solo en el modo "torso": la inclinación se mide con la línea de los
    hombros (landmarks 11 = izquierdo y 12 = derecho de MediaPipe Pose).
    """
    if hasattr(mp, "solutions"):
        pose = mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=0,
            min_detection_confidence=0.5, min_tracking_confidence=0.5)

        def detectar(rgb):
            res = pose.process(rgb)
            if not res.pose_landmarks:
                return None
            L = res.pose_landmarks.landmark
            return L[12], L[11]
        return detectar

    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    _descargar_modelo(POSE_MODEL_URL, POSE_MODEL_PATH)
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
        running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=0.5, min_pose_presence_confidence=0.5)
    lmk = vision.PoseLandmarker.create_from_options(opts)

    def detectar(rgb):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = lmk.detect(img)
        if not res.pose_landmarks:
            return None
        L = res.pose_landmarks[0]
        return L[12], L[11]
    return detectar


def angulo_hombros(p_der, p_izq):
    """Inclinación de la línea de hombros en grados (-90..90).

    Normaliza la dirección para que un paciente derecho no caiga cerca de
    ±180 y provoque saltos raros durante la calibración.
    """
    dx = p_izq.x - p_der.x
    dy = p_izq.y - p_der.y
    if dx < 0:
        dx, dy = -dx, -dy
    if abs(dx) < 1e-6:
        return None
    return math.degrees(math.atan2(dy, dx))


def yaw_aprox(lm):
    """Proxy de rotación de cabeza: posición de la nariz respecto del centro
    de los ojos, escalada a grados aproximados."""
    centro = 0.5 * (lm[33].x + lm[263].x)
    ojo = abs(lm[263].x - lm[33].x) + 1e-6
    return YAW_SCALE * (lm[1].x - centro) / ojo


# ----------------------------------------------------------------------------
# Seguimiento de la cabeza / torso (hilo aparte para que el juego fluya aunque
# la cámara sea lenta)
# ----------------------------------------------------------------------------
class FaceTracker:
    """Mide la señal del formato de control elegido.

    - roll:  ángulo de la línea de los ojos (inclinación lateral de cabeza)
    - yaw:   nariz respecto del centro de los ojos (rotación / decir "no")
    - torso: ángulo de la línea de los hombros (MediaPipe Pose)

    El signo NO importa: la calibración detecta qué signo corresponde a
    izquierda y a derecha para este paciente y este formato.
    """

    def __init__(self, cam_index=0, modo="roll"):
        self.cam_index = cam_index
        self.modo = modo
        self.lock = threading.Lock()
        self.signal = 0.0
        self.roll = 0.0
        self.yaw = 0.0
        self.torso = None
        self.t_face = 0.0
        self.t_sig = 0.0
        self.t_frame = 0.0
        self.thumb = None
        self.error = ""
        self.running = False
        self._ema = None
        self.cap = None
        self.ok = False

        # Probamos varios backends y nos quedamos con el que realmente entrega imagen
        backends = [None]
        if os.name == "nt":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, None]
        for be in backends:
            cap = cv2.VideoCapture(cam_index) if be is None else cv2.VideoCapture(cam_index, be)
            if not cap.isOpened():
                cap.release()
                continue
            got = False
            for _ in range(30):                       # algunas cámaras tardan en arrancar
                ret, fr = cap.read()
                if ret and fr is not None and fr.size > 0:
                    got = True
                    break
                time.sleep(0.05)
            if got:
                self.cap, self.ok = cap, True
                break
            cap.release()

        if self.ok:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.running = True
            self.th = threading.Thread(target=self._loop, daemon=True)
            self.th.start()

    def _loop(self):
        cara = hombros = None
        if self.modo == "torso":
            try:
                hombros = crear_detector_pose()
            except Exception as e:
                self.error = f"No arrancó el detector de hombros: {e}"
                print(self.error)
                print("Si falló la descarga, bajá el modelo de", POSE_MODEL_URL,
                      "y ponelo en", POSE_MODEL_PATH)
        else:
            try:
                cara = crear_detector()
            except Exception as e:
                self.error = f"No arrancó el detector de cara: {e}"
                print(self.error)
                print("Si falló la descarga, bajá el modelo de", MODEL_URL, "y ponelo en", MODEL_PATH)
        while self.running:
            try:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                roll = yaw = None
                torso = None

                if cara is not None:
                    lm = cara(rgb)
                    if lm is not None:
                        p1 = (lm[33].x * w, lm[33].y * h)
                        p2 = (lm[263].x * w, lm[263].y * h)
                        roll = -math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
                        yaw = yaw_aprox(lm)
                        a, b = (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1]))
                        cv2.line(frame, a, b, (0, 255, 0), 3)
                        cv2.circle(frame, a, 5, (0, 200, 255), -1)
                        cv2.circle(frame, b, 5, (0, 200, 255), -1)

                if hombros is not None:
                    sh = hombros(rgb)
                    if sh is not None:
                        pd, pi = sh
                        vd = getattr(pd, "visibility", 1.0)
                        vi = getattr(pi, "visibility", 1.0)
                        if vd >= 0.4 and vi >= 0.4:
                            torso = angulo_hombros(pd, pi)
                            if torso is not None:
                                a = (int(pd.x * w), int(pd.y * h))
                                b = (int(pi.x * w), int(pi.y * h))
                                cv2.line(frame, a, b, (0, 255, 0), 3)
                                cv2.circle(frame, a, 5, (0, 200, 255), -1)
                                cv2.circle(frame, b, 5, (0, 200, 255), -1)

                vis = cv2.flip(frame, 1)                      # vista "espejo"
                vis = cv2.cvtColor(cv2.resize(vis, (320, 240)), cv2.COLOR_BGR2RGB)
                raw = {"roll": roll, "yaw": yaw, "torso": torso}[self.modo]
                with self.lock:
                    self.thumb = vis
                    self.t_frame = time.time()
                    if roll is not None:
                        self.roll = roll
                    if yaw is not None:
                        self.yaw = yaw
                    self.torso = torso
                    if raw is not None:
                        self._ema = raw if self._ema is None else self._ema + EMA_SIG * (raw - self._ema)
                        self.signal = self._ema
                        self.t_sig = time.time()
                        if self.modo == "torso":
                            self.t_face = self.t_sig
            except Exception as e:
                self.error = f"Error en el seguimiento: {e}"
                print(self.error)
                time.sleep(0.2)

    def get(self):
        """(señal_ok, señal_suavizada, miniatura, cara_ok)"""
        with self.lock:
            ahora = time.time()
            sig_ok = (ahora - self.t_sig) < FACE_LOST_S
            face_ok = (ahora - self.t_face) < FACE_LOST_S
            return sig_ok, self.signal, self.thumb, face_ok

    def stop(self):
        self.running = False
        time.sleep(0.1)
        if self.cap is not None:
            self.cap.release()


# ----------------------------------------------------------------------------
# Dibujo de la ruta en primera persona (perspectiva real)
# ----------------------------------------------------------------------------
def proj(X, Y, z, camx):
    return (W / 2 + FOCAL * (X - camx) / z, HORIZON + FOCAL * (CAM_H - Y) / z)


def ground_quad(surf, color, xl, xr, z0, z1, camx):
    z0, z1 = max(z0, Z_MIN), min(z1, Z_FAR)
    if z1 <= z0:
        return
    pts = [proj(xl, 0, z0, camx), proj(xr, 0, z0, camx),
           proj(xr, 0, z1, camx), proj(xl, 0, z1, camx)]
    pygame.draw.polygon(surf, color, pts)


def draw_world(surf, dist, camx):
    surf.fill(SKY)
    pygame.draw.rect(surf, HAZE, (0, HORIZON - 50, W, 50))
    pygame.draw.rect(surf, GRASS_A, (0, HORIZON, W, H - HORIZON))

    # franjas de pasto (dan sensación de velocidad)
    period = 12.0
    scroll = dist % period
    k = -1
    while k * period - scroll < Z_FAR:
        z0 = k * period - scroll
        ground_quad(surf, GRASS_B, -30, 30, z0, z0 + period / 2, camx)
        k += 1

    # calzada y bordes
    ground_quad(surf, ROAD, -ROAD_HALF, ROAD_HALF, Z_MIN, Z_FAR, camx)
    for s in (-1, 1):
        ground_quad(surf, (235, 235, 235), s * (ROAD_HALF - 0.12) - 0.03,
                    s * (ROAD_HALF - 0.12) + 0.03, Z_MIN, Z_FAR, camx)

    # líneas de carril discontinuas
    period = 4.0
    scroll = dist % period
    k = -1
    while k * period - scroll < Z_FAR:
        z0 = k * period - scroll
        for xc in (-LANE_W / 2, LANE_W / 2):
            ground_quad(surf, (240, 240, 240), xc - 0.03, xc + 0.03, z0, z0 + 2.0, camx)
        k += 1


def draw_posts(surf, dist, camx):
    period = 6.0
    scroll = dist % period
    zs = []
    z = period - scroll
    while z < Z_FAR:
        zs.append(z)
        z += period
    for z in sorted(zs, reverse=True):
        if z < Z_MIN + 0.3:
            continue
        f = clamp((z - 12) / (Z_FAR - 12), 0, 0.85)
        col = lerp_color((230, 230, 230), HAZE, f)
        for s in (-1, 1):
            x0, y0 = proj(s * (ROAD_HALF + 0.5) - 0.04, 0.6, z, camx)
            x1, y1 = proj(s * (ROAD_HALF + 0.5) + 0.04, 0.0, z, camx)
            pygame.draw.rect(surf, col, (int(x0), int(y0), max(1, int(x1 - x0)), max(1, int(y1 - y0))))


def draw_car(surf, X, z, body, camx):
    dark = tuple(int(c * 0.7) for c in body)
    f = clamp((z - 12) / (Z_FAR - 12), 0, 0.85)

    def r(xl, xr, yb, yt, c):
        x0, y0 = proj(X + xl, yt, z, camx)
        x1, y1 = proj(X + xr, yb, z, camx)
        pygame.draw.rect(surf, lerp_color(c, HAZE, f),
                         (int(x0), int(y0), max(1, int(x1 - x0)), max(1, int(y1 - y0))))

    r(-0.33, 0.33, -0.01, 0.03, (45, 45, 50))                        # sombra
    r(-0.30, -0.19, 0.0, 0.14, (20, 20, 20))                         # ruedas
    r(0.19, 0.30, 0.0, 0.14, (20, 20, 20))
    r(-0.30, 0.30, 0.10, 0.32, body)                                 # carrocería
    r(-0.22, 0.22, 0.32, 0.50, dark)                                 # cabina
    r(-0.17, 0.17, 0.35, 0.47, (40, 50, 70))                         # luneta
    r(-0.28, -0.15, 0.20, 0.27, (235, 30, 30))                       # luces
    r(0.15, 0.28, 0.20, 0.27, (235, 30, 30))
    r(-0.07, 0.07, 0.13, 0.19, (235, 235, 235))                      # patente


def draw_cockpit(surf):
    pygame.draw.rect(surf, (28, 28, 32), (0, 0, W, 26))                          # techo
    pygame.draw.polygon(surf, (28, 28, 32), [(0, 0), (70, 0), (0, 330)])         # pilares
    pygame.draw.polygon(surf, (28, 28, 32), [(W, 0), (W - 70, 0), (W, 330)])
    pygame.draw.rect(surf, (45, 45, 50), (W // 2 - 70, 26, 140, 34), border_radius=8)   # espejo
    pygame.draw.polygon(surf, (30, 30, 36),
                        [(0, H), (0, H - 60), (W * 0.25, H - 95), (W * 0.75, H - 95), (W, H - 60), (W, H)])
    pygame.draw.rect(surf, (16, 16, 19), (0, H - 42, W, 42))
    pygame.draw.ellipse(surf, (10, 10, 10), (W // 2 - 170, H - 62, 340, 150), 14)       # volante


# ----------------------------------------------------------------------------
# Juego
# ----------------------------------------------------------------------------
class Juego:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Autos con la cabeza")
        self.clock = pygame.time.Clock()
        self.f_xl = pygame.font.SysFont("arial", 60, bold=True)
        self.f_l = pygame.font.SysFont("arial", 38, bold=True)
        self.f_m = pygame.font.SysFont("arial", 28)
        self.f_s = pygame.font.SysFont("arial", 20)

        self.tracker = None
        self.state = "menu"
        self.msg = ""
        self.nombre = ""
        self.sel = 0
        self.modo_key = "roll"
        # [etiqueta, valores, índice, formato]
        self.opts = [
            ["Velocidad", [3, 4, 5, 6.5, 8], 1, lambda v: f"{v} (1 = muy lenta)" if v == 3 else str(v)],
            ["Separación entre autos", [4.5, 3.5, 2.8, 2.2], 1, lambda v: f"{v} s"],
            ["Duración", [1, 2, 3, 5, 8], 2, lambda v: f"{v} min"],
            ["Sensibilidad (% del rango)", [30, 40, 50, 60, 70], 1, lambda v: f"{v} %"],
            ["Cámara", [0, 1, 2, 3], 0, lambda v: f"#{v}"],
            ["Control", MODO_KEYS, 0, lambda v: MODO_NOMBRES[v]],
        ]
        # calibración (se rehace para el formato de control elegido)
        self.neutral = 0.0
        self.left_sign, self.left_mag = -1, 6.0
        self.right_sign, self.right_mag = 1, 6.0
        self.cal_step = 0
        self.cal_rec = False
        self.cal_samples = []
        self.cal_t0 = 0.0
        self.cal_msg = ""

    # ------------------------------------------------------------------ util
    def opt(self, i):
        o = self.opts[i]
        return o[1][o[2]]

    def txt(self, text, font, color, center=None, topleft=None):
        s = font.render(text, True, color)
        r = s.get_rect()
        if center:
            r.center = center
        if topleft:
            r.topleft = topleft
        self.screen.blit(s, r)

    def txt_multiline(self, text, font, color, center, max_w, lh=None):
        """Texto centrado con salto de línea automático."""
        palabras = text.split()
        lineas, act = [], ""
        for p in palabras:
            prueba = (act + " " + p).strip()
            if font.size(prueba)[0] <= max_w or not act:
                act = prueba
            else:
                lineas.append(act)
                act = p
        if act:
            lineas.append(act)
        lh = lh or (font.get_height() + 2)
        y0 = center[1] - (len(lineas) - 1) * lh / 2
        for i, ln in enumerate(lineas):
            self.txt(ln, font, color, center=(center[0], int(y0 + i * lh)))

    def blit_thumb(self, thumb, pos, size):
        if thumb is None:
            return
        surf = pygame.image.frombuffer(thumb.tobytes(), (thumb.shape[1], thumb.shape[0]), "RGB")
        surf = pygame.transform.smoothscale(surf, size)
        self.screen.blit(surf, pos)
        pygame.draw.rect(self.screen, (255, 255, 255), (*pos, *size), 2)

    def norm(self, a):
        """Inclinación normalizada: -1 = máximo izquierda del paciente, +1 = máximo derecha."""
        d = a - self.neutral
        if d * self.right_sign >= 0:
            return (d * self.right_sign) / self.right_mag
        return -(d * self.left_sign) / self.left_mag

    # ------------------------------------------------------------------ menú
    def menu_events(self, ev):
        if ev.type != pygame.KEYDOWN:
            return
        if ev.key == pygame.K_ESCAPE:
            raise SystemExit
        if ev.key == pygame.K_UP:
            self.sel = (self.sel - 1) % (len(self.opts) + 1)
        elif ev.key == pygame.K_DOWN:
            self.sel = (self.sel + 1) % (len(self.opts) + 1)
        elif ev.key in (pygame.K_LEFT, pygame.K_RIGHT) and self.sel > 0:
            o = self.opts[self.sel - 1]
            o[2] = (o[2] + (1 if ev.key == pygame.K_RIGHT else -1)) % len(o[1])
        elif ev.key == pygame.K_RETURN:
            self.iniciar_calibracion()
        elif self.sel == 0:
            if ev.key == pygame.K_BACKSPACE:
                self.nombre = self.nombre[:-1]
            elif ev.unicode and ev.unicode.isprintable() and len(self.nombre) < 30:
                self.nombre += ev.unicode

    def draw_menu(self):
        self.screen.fill((20, 30, 45))
        self.txt("AUTOS CON LA CABEZA", self.f_xl, (255, 255, 255), center=(W // 2, 70))
        self.txt(MODO_AYUDA[self.opt(5)], self.f_m, (190, 210, 230), center=(W // 2, 128))
        y = 165
        filas = [("Paciente", self.nombre + ("|" if self.sel == 0 and int(time.time() * 2) % 2 == 0 else ""))]
        filas += [(o[0], o[3](o[1][o[2]])) for o in self.opts]
        for i, (lab, val) in enumerate(filas):
            activo = (i == self.sel)
            if activo:
                pygame.draw.rect(self.screen, (40, 70, 110), (120, y - 6, W - 240, 46), border_radius=10)
            self.txt(lab, self.f_m, (255, 255, 255), topleft=(150, y))
            v = f"<  {val}  >" if (activo and i > 0) else val
            self.txt(v, self.f_m, (255, 220, 120) if activo else (200, 200, 200), topleft=(520, y))
            y += 55
        self.txt("Cada formato de control tiene su propia calibración al empezar",
                 self.f_s, (150, 170, 195), center=(W // 2, 555))
        self.txt("↑ ↓ elegir     ← → cambiar     ENTER: calibrar y jugar     ESC: salir",
                 self.f_s, (170, 190, 210), center=(W // 2, H - 55))
        if self.msg:
            self.txt(self.msg, self.f_m, (255, 120, 120), center=(W // 2, H - 100))

    # ----------------------------------------------------------- calibración
    def iniciar_calibracion(self):
        cam = self.opt(4)
        self.modo_key = self.opt(5)
        if (self.tracker is None or self.tracker.cam_index != cam
                or self.tracker.modo != self.modo_key):
            if self.tracker:
                self.tracker.stop()
            self.tracker = FaceTracker(cam, self.modo_key)
        if not self.tracker.ok:
            self.msg = f"No se pudo abrir la cámara #{cam}"
            self.tracker = None
            return
        self.msg = ""
        self.cal_step, self.cal_rec, self.cal_msg = 0, False, ""
        self.state = "cal"

    def cal_events(self, ev):
        if ev.type != pygame.KEYDOWN:
            return
        if ev.key == pygame.K_ESCAPE:
            self.state = "menu"
        elif ev.key == pygame.K_SPACE and not self.cal_rec and self.state == "cal":
            self.cal_rec, self.cal_samples, self.cal_t0, self.cal_msg = True, [], time.time(), ""
        elif self.state == "cal_ok":
            if ev.key == pygame.K_RETURN:
                self.reset_play()
            elif ev.key == pygame.K_c:
                self.cal_step, self.cal_rec, self.cal_msg = 0, False, ""
                self.state = "cal"

    def cal_pasos_texto(self):
        if self.modo_key == "yaw":
            izq = "girá la cabeza hacia tu IZQUIERDA (como diciendo \"no\")"
            der = "girá la cabeza hacia tu DERECHA (como diciendo \"no\")"
        elif self.modo_key == "torso":
            izq = "incliná todo el torso hacia tu IZQUIERDA (con los hombros visibles)"
            der = "incliná todo el torso hacia tu DERECHA (con los hombros visibles)"
        else:
            izq = "incliná la cabeza hacia tu IZQUIERDA (oreja hacia el hombro)"
            der = "incliná la cabeza hacia tu DERECHA (oreja hacia el hombro)"
        return [
            "Paso 1 de 3: mirá al frente, con la cabeza y los hombros derechos y relajados",
            f"Paso 2 de 3: {izq} hasta donde te resulte cómodo y mantené",
            f"Paso 3 de 3: {der} hasta donde te resulte cómodo y mantené",
        ]

    def cal_finish_step(self):
        self.cal_rec = False
        s = np.array(self.cal_samples)
        if len(s) < 15:
            self.cal_msg = "No te vi bien. Repetí el paso (ESPACIO)."
            return
        if self.cal_step == 0:
            self.neutral = float(np.median(s))
            self.cal_step = 1
            return
        d = s - self.neutral
        if float(np.max(np.abs(d))) < 1e-6:
            self.cal_msg = "No hubo movimiento. Repetí el paso (ESPACIO)."
            return
        sign = 1 if np.median(d) >= 0 else -1
        mag = max(float(np.percentile(d * sign, 90)), MIN_RANGE_DEG[self.modo_key])
        if self.cal_step == 1:
            self.left_sign, self.left_mag = sign, mag
            self.cal_step = 2
        else:
            self.right_sign, self.right_mag = sign, mag
            if self.right_sign == self.left_sign:
                self.cal_msg = "Los dos lados dieron igual. Repetimos desde el gesto a la izquierda."
                self.cal_step = 1
            else:
                self.state = "cal_ok"

    def draw_cal(self):
        sig_ok, sig, thumb, _ = self.tracker.get()
        self.screen.fill((20, 30, 45))
        self.txt("CALIBRACIÓN", self.f_l, (255, 255, 255), center=(W // 2, 36))
        self.txt(f"Control: {MODO_NOMBRES[self.modo_key]}", self.f_s, (190, 220, 245), center=(W // 2, 70))
        textos = self.cal_pasos_texto()
        if self.state == "cal":
            self.txt_multiline(textos[self.cal_step], self.f_s, (255, 230, 150), (W // 2, 105), 900)
            self.blit_thumb(thumb, (W // 2 - 240, 122), (480, 360))
            if thumb is None:
                self.txt("Esperando imagen de la cámara…", self.f_m, (255, 230, 150), center=(W // 2, 300))
            if self.tracker.error:
                self.txt(self.tracker.error[:90], self.f_s, (255, 150, 150), center=(W // 2, 496))
            if self.cal_rec:
                if sig_ok:
                    self.cal_samples.append(sig)
                el = time.time() - self.cal_t0
                pygame.draw.rect(self.screen, (60, 60, 70), (W // 2 - 240, 515, 480, 22), border_radius=11)
                pygame.draw.rect(self.screen, (90, 200, 120),
                                 (W // 2 - 240, 515, int(480 * clamp(el / CAL_SECS, 0, 1)), 22), border_radius=11)
                self.txt("Grabando… mantené la posición", self.f_m, (255, 255, 255), center=(W // 2, 555))
                if el >= CAL_SECS:
                    self.cal_finish_step()
            else:
                self.txt("Cuando estés listo, apretá ESPACIO", self.f_m, (255, 255, 255), center=(W // 2, 535))
            col = (120, 255, 120) if sig_ok else (255, 120, 120)
            falta = "No veo los hombros" if self.modo_key == "torso" else "No veo la cara"
            self.txt(f"Señal: {sig:+.1f}" if sig_ok else falta, self.f_m, col, center=(W // 2, 605))
            if self.modo_key == "torso" and self.state == "cal":
                self.txt("Acomodá la cámara para que entren tus hombros",
                         self.f_s, (170, 190, 210), center=(W // 2, 672))
            if self.cal_msg:
                self.txt(self.cal_msg, self.f_s, (255, 150, 150), center=(W // 2, 645))
        else:
            self.txt("¡Calibración lista!", self.f_xl, (120, 255, 150), center=(W // 2, 205))
            self.txt(f"Control: {MODO_NOMBRES[self.modo_key]}", self.f_m, (190, 220, 245), center=(W // 2, 265))
            self.txt(f"Rango izquierda: {self.left_mag:.1f}     Rango derecha: {self.right_mag:.1f}",
                     self.f_m, (255, 255, 255), center=(W // 2, 315))
            self.txt_multiline("Un gesto mueve el auto un carril y se queda ahí. "
                               "Para otro cambio, volvé al centro y repetí el gesto.",
                               self.f_s, (255, 230, 150), (W // 2, 380), 800)
            self.txt("ENTER: jugar        C: recalibrar        ESC: menú", self.f_m, (255, 230, 150), center=(W // 2, 455))

    # ----------------------------------------------------------------- juego
    def reset_play(self):
        self.state = "play"
        self.modo_key = self.opt(5)
        self.cd = 3.0                       # cuenta regresiva
        self.t = 0.0
        self.dist = 0.0
        self.cars = []
        self.spawn_t = 2.0
        self.cam_x = 0.0
        self.lane = 1
        self.n = 0.0
        self.armed = False                  # se arma al quedarse en el centro
        self.steer_cool = 0.0
        self.neutral_t = 0.0                # tiempo sostenido en la zona neutra
        self.esquivados = 0
        self.choques = 0
        self.flash = 0.0
        self.log = []
        self.eventos = []
        self.speed = self.opt(0)
        self.spawn_every = self.opt(1)
        self.duracion = self.opt(2) * 60
        self.sens = self.opt(3) / 100.0
        self.inicio = datetime.now()

    def update_steer(self, n, dt):
        """Un gesto = un carril, sin tener que mantener la postura.

        Al cruzar el umbral se hace UN cambio de carril y se desarma. Para
        volver a mover el auto hay que regresar a la zona neutra (|n| <= 60%
        del umbral) y quedarse ahí un instante; así, enderezarse no devuelve
        el auto al carril anterior y un rebote al volver al centro no dispara
        un cambio involuntario.
        """
        T = self.sens
        centro = T * 0.6
        if self.steer_cool > 0:
            self.steer_cool -= dt
        if not self.armed:
            if abs(n) <= centro:
                self.neutral_t += dt
                if self.neutral_t >= 0.3:
                    self.armed = True
                    self.neutral_t = 0.0
            else:
                self.neutral_t = 0.0
            return
        if self.steer_cool > 0:
            return
        if n >= T and self.lane < 2:
            self.lane += 1
            self.armed, self.steer_cool, self.neutral_t = False, 0.25, 0.0
            self.eventos.append((round(self.t, 2), "cambio_carril", self.lane))
        elif n <= -T and self.lane > 0:
            self.lane -= 1
            self.armed, self.steer_cool, self.neutral_t = False, 0.25, 0.0
            self.eventos.append((round(self.t, 2), "cambio_carril", self.lane))

    def play_update(self, dt):
        sig_ok, sig, thumb, _ = self.tracker.get()
        self.face_ok, self.thumb = sig_ok, thumb
        if self.flash > 0:
            self.flash = max(0.0, self.flash - dt)
        if not sig_ok:
            return
        self.n = self.norm(sig)
        if self.cd <= 0:                    # durante la cuenta regresiva no se mueve
            self.update_steer(self.n, dt)
        target = (self.lane - 1) * LANE_W
        self.cam_x += (target - self.cam_x) * min(1.0, dt * 5.0)

        if self.cd > 0:
            self.cd -= dt
            self.dist += self.speed * dt
            return

        self.t += dt
        self.dist += self.speed * dt
        self.spawn_t -= dt
        if self.spawn_t <= 0:
            lane = random.choice([0, 1, 2])
            self.cars.append({"lane": lane, "z": Z_FAR, "color": random.choice(CAR_COLORS)})
            self.eventos.append((round(self.t, 2), "aparece_auto", lane))
            self.spawn_t = self.spawn_every

        vivos = []
        for c in self.cars:
            prev = c["z"]
            c["z"] -= self.speed * dt
            if prev > Z_PLAYER >= c["z"]:
                if abs((c["lane"] - 1) * LANE_W - self.cam_x) < HIT_DIST:
                    self.choques += 1
                    self.flash = 0.5
                    self.eventos.append((round(self.t, 2), "choque", c["lane"]))
                    continue                                   # el auto desaparece
                self.esquivados += 1
                self.eventos.append((round(self.t, 2), "esquivado", c["lane"]))
            if c["z"] > Z_MIN + 0.2:
                vivos.append(c)
        self.cars = vivos

        self.log.append((round(self.t, 3), round(sig, 2), round(self.n, 3), self.lane, round(self.cam_x, 3)))
        if self.t >= self.duracion:
            self.terminar("completa")

    def draw_barra(self):
        bw = 440
        x0, y = W // 2 - bw // 2, H - 150
        k = (bw / 2) / 1.3
        cx = W // 2
        T = self.sens
        centro = T * 0.6
        pygame.draw.rect(self.screen, (25, 25, 30), (x0 - 6, y - 8, bw + 12, 36), border_radius=10)
        pygame.draw.rect(self.screen, (235, 180, 60), (x0, y, bw, 20), border_radius=6)
        pygame.draw.rect(self.screen, (90, 190, 110), (int(cx - T * k), y, int(2 * T * k), 20))
        for s in (-1, 1):                                  # zona neutra (re-armado)
            xx = int(cx + s * centro * k)
            pygame.draw.line(self.screen, (255, 235, 160), (xx, y - 4), (xx, y + 24), 2)
        mx = cx + clamp(self.n, -1.3, 1.3) * k
        pygame.draw.circle(self.screen, (255, 255, 255), (int(mx), y + 10), 13)
        pygame.draw.circle(self.screen, (30, 30, 30), (int(mx), y + 10), 13, 3)
        self.txt("IZQ", self.f_s, (255, 255, 255), center=(x0 - 38, y + 10))
        self.txt("DER", self.f_s, (255, 255, 255), center=(x0 + bw + 38, y + 10))
        if self.cd > 0:
            self.txt("Preparate…", self.f_s, (220, 220, 220), center=(cx, y - 26))
        elif self.armed:
            self.txt("Gesto listo: cambiá de carril", self.f_s, (140, 255, 160), center=(cx, y - 26))
        else:
            self.txt("Volvé al centro para el próximo cambio", self.f_s, (255, 225, 140), center=(cx, y - 26))

    def draw_play(self):
        draw_world(self.screen, self.dist, self.cam_x)
        draw_posts(self.screen, self.dist, self.cam_x)
        for c in sorted(self.cars, key=lambda c: -c["z"]):
            draw_car(self.screen, (c["lane"] - 1) * LANE_W, c["z"], c["color"], self.cam_x)
        draw_cockpit(self.screen)
        self.draw_barra()

        # HUD
        restante = max(0, int(self.duracion - self.t))
        panel = pygame.Surface((300, 150), pygame.SRCALPHA)
        panel.fill((0, 0, 0, 140))
        self.screen.blit(panel, (80, 40))
        self.txt(f"Esquivados: {self.esquivados}", self.f_m, (140, 255, 160), topleft=(95, 48))
        self.txt(f"Choques: {self.choques}", self.f_m, (255, 170, 150), topleft=(95, 82))
        self.txt(f"Tiempo: {restante // 60}:{restante % 60:02d}", self.f_m, (255, 255, 255), topleft=(95, 116))
        self.txt(f"Control: {MODO_NOMBRES[self.modo_key]}", self.f_s, (190, 220, 245), topleft=(95, 152))
        self.blit_thumb(self.thumb, (W - 80 - 200, 40), (200, 150))

        if self.flash > 0:
            ov = pygame.Surface((W, H), pygame.SRCALPHA)
            ov.fill((255, 0, 0, int(120 * self.flash / 0.5)))
            self.screen.blit(ov, (0, 0))
            self.txt("¡Ups!", self.f_xl, (255, 255, 255), center=(W // 2, 300))

        if not self.face_ok:
            ov = pygame.Surface((W, H), pygame.SRCALPHA)
            ov.fill((0, 0, 0, 170))
            self.screen.blit(ov, (0, 0))
            if self.modo_key == "torso":
                self.txt("No veo los hombros", self.f_xl, (255, 255, 255), center=(W // 2, 300))
                self.txt("Acomodá la cámara para que entren tus hombros",
                         self.f_m, (255, 230, 150), center=(W // 2, 370))
            else:
                self.txt("No te veo la cara", self.f_xl, (255, 255, 255), center=(W // 2, 300))
                self.txt("Mirá a la cámara para seguir", self.f_m, (255, 230, 150), center=(W // 2, 370))
        elif self.cd > 0:
            n = int(math.ceil(self.cd))
            self.txt(str(n), self.f_xl, (255, 255, 255), center=(W // 2, 300))

    def play_events(self, ev):
        if ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
            self.terminar("interrumpida")

    # ---------------------------------------------------------------- cierre
    def terminar(self, motivo):
        carpeta = ""
        try:
            nombre = re.sub(r"[^\w-]+", "_", self.nombre.strip()) or "sin_nombre"
            carpeta = os.path.join(SESIONES_DIR,
                                   f"{nombre}_{self.inicio:%Y%m%d_%H%M%S}")
            os.makedirs(carpeta, exist_ok=True)
            with open(os.path.join(carpeta, "senal.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["t_s", "senal", "movimiento_norm", "carril(0=izq,1=centro,2=der)", "cam_x"])
                w.writerows(self.log)
            with open(os.path.join(carpeta, "eventos.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["t_s", "evento", "carril_auto"])
                w.writerows(self.eventos)
            resumen = {
                "paciente": self.nombre, "inicio": self.inicio.isoformat(timespec="seconds"),
                "motivo_fin": motivo, "tiempo_jugado_s": round(self.t, 1),
                "esquivados": self.esquivados, "choques": self.choques,
                "config": {"velocidad": self.speed, "separacion_s": self.spawn_every,
                           "duracion_s": self.duracion, "sensibilidad": self.sens,
                           "modo_control": self.modo_key,
                           "modo_control_nombre": MODO_NOMBRES[self.modo_key]},
                "calibracion": {"modo": self.modo_key, "neutro": round(self.neutral, 2),
                                "rango_izq": round(self.left_mag, 2), "signo_izq": self.left_sign,
                                "rango_der": round(self.right_mag, 2), "signo_der": self.right_sign},
            }
            with open(os.path.join(carpeta, "resumen.json"), "w", encoding="utf-8") as f:
                json.dump(resumen, f, ensure_ascii=False, indent=2)
        except Exception as e:                                  # no frenar el juego por un error de disco
            print("No se pudo guardar la sesión:", e)
        self.carpeta = carpeta
        self.state = "fin"

    def draw_fin(self):
        self.screen.fill((20, 30, 45))
        self.txt("¡Muy bien!", self.f_xl, (120, 255, 150), center=(W // 2, 150))
        self.txt(f"Autos esquivados: {self.esquivados}", self.f_l, (255, 255, 255), center=(W // 2, 255))
        self.txt(f"Choques: {self.choques}", self.f_l, (255, 255, 255), center=(W // 2, 310))
        self.txt(f"Tiempo jugado: {int(self.t) // 60}:{int(self.t) % 60:02d}", self.f_l, (255, 255, 255), center=(W // 2, 365))
        self.txt(f"Control: {MODO_NOMBRES[self.modo_key]}", self.f_m, (190, 220, 245), center=(W // 2, 420))
        if self.carpeta:
            self.txt("Sesión guardada en: " + self.carpeta, self.f_s, (170, 190, 210), center=(W // 2, 490))
        self.txt("ENTER: volver al menú        ESC: salir", self.f_m, (255, 230, 150), center=(W // 2, 580))

    # ------------------------------------------------------------------ main
    def run(self):
        try:
            while True:
                dt = min(self.clock.tick(30) / 1000.0, 0.1)
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        raise SystemExit
                    if self.state == "menu":
                        self.menu_events(ev)
                    elif self.state in ("cal", "cal_ok"):
                        self.cal_events(ev)
                    elif self.state == "play":
                        self.play_events(ev)
                    elif self.state == "fin" and ev.type == pygame.KEYDOWN:
                        if ev.key == pygame.K_RETURN:
                            self.state = "menu"
                        elif ev.key == pygame.K_ESCAPE:
                            raise SystemExit

                if self.state == "menu":
                    self.draw_menu()
                elif self.state in ("cal", "cal_ok"):
                    self.draw_cal()
                elif self.state == "play":
                    self.play_update(dt)
                    if self.state == "play":
                        self.draw_play()
                    else:
                        self.draw_fin()
                elif self.state == "fin":
                    self.draw_fin()
                pygame.display.flip()
        except SystemExit:
            pass
        finally:
            if self.tracker:
                self.tracker.stop()
            pygame.quit()


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    Juego().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
