"""Prueba de humo sin cámara: lógica de gestos, calibración y render.

Uso:
    python tools/smoke.py
"""

import json
import os
import shutil
import sys
import tempfile
import types
from datetime import datetime
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import autos_cabeza as juego_mod  # noqa: E402


fallos = 0


def chequear(nombre, condicion, detalle=""):
    global fallos
    if condicion:
        print(f"  [ok]    {nombre}")
    else:
        fallos += 1
        print(f"  [falla] {nombre}" + (f"  ({detalle})" if detalle else ""))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("Prueba de humo de Autos con la cabeza")

    # --- geometría de las señales -------------------------------------------
    p_der = types.SimpleNamespace(x=0.40, y=0.50, visibility=1.0)
    p_izq = types.SimpleNamespace(x=0.60, y=0.55, visibility=1.0)
    ang = juego_mod.angulo_hombros(p_der, p_izq)
    chequear("el ángulo de hombros no salta cerca de ±180",
             ang is not None and abs(ang) < 90, f"angulo={ang}")

    lm = [types.SimpleNamespace(x=0.5, y=0.5) for _ in range(264)]
    lm[33] = types.SimpleNamespace(x=0.45, y=0.5)
    lm[263] = types.SimpleNamespace(x=0.55, y=0.5)
    lm[1] = types.SimpleNamespace(x=0.50, y=0.5)
    chequear("la rotación de cabeza da cero mirando al frente",
             abs(juego_mod.yaw_aprox(lm)) < 1e-6)
    lm[1] = types.SimpleNamespace(x=0.60, y=0.5)
    chequear("la rotación de cabeza tiene signo al girar",
             juego_mod.yaw_aprox(lm) > 0)

    # --- normalización de la calibración ------------------------------------
    j = object.__new__(juego_mod.Juego)
    j.neutral = 10.0
    j.left_sign, j.left_mag = -1, 10.0
    j.right_sign, j.right_mag = 1, 20.0
    chequear("normaliza el lado derecho con su propio rango",
             abs(j.norm(15.0) - 0.25) < 1e-6, j.norm(15.0))
    chequear("normaliza el lado izquierdo con su propio rango",
             abs(j.norm(5.0) + 0.5) < 1e-6, j.norm(5.0))

    # --- un gesto = un cambio de carril, con re-armado ----------------------
    j = object.__new__(juego_mod.Juego)
    j.sens = 0.5
    j.steer_cool = 0.0
    j.armed = True
    j.neutral_t = 0.0
    j.lane = 1
    j.t = 0.0
    j.eventos = []
    j.update_steer(0.7, 0.1)
    chequear("un gesto a la derecha mueve un carril",
             j.lane == 2 and not j.armed and len(j.eventos) == 1,
             f"lane={j.lane}, armed={j.armed}")
    j.update_steer(0.7, 0.1)
    chequear("mantener el gesto no cambia de carril otra vez",
             j.lane == 2 and len(j.eventos) == 1, f"lane={j.lane}")
    for _ in range(4):
        j.update_steer(0.0, 0.1)
    chequear("volver al centro rearma el gesto", j.armed)
    j.update_steer(-0.7, 0.1)
    chequear("un gesto a la izquierda vuelve al carril anterior",
             j.lane == 1 and len(j.eventos) == 2 and not j.armed,
             f"lane={j.lane}")

    # --- render de las pantallas principales --------------------------------
    j = juego_mod.Juego()
    j.nombre = "Ana"
    j.draw_menu()
    chequear("dibuja el menú", j.screen.get_size() == (juego_mod.W, juego_mod.H))

    j.reset_play()
    j.cd = 0.0
    j.t = 40.0
    j.dist = 90.0
    j.lane = 2
    j.cam_x = juego_mod.LANE_W
    j.n = 0.35
    j.armed = True
    j.esquivados = 12
    j.choques = 1
    j.thumb = np.zeros((240, 320, 3), dtype=np.uint8)
    j.face_ok = True
    j.cars = [
        {"lane": 0, "z": 10.0, "color": juego_mod.CAR_COLORS[0]},
        {"lane": 1, "z": 18.0, "color": juego_mod.CAR_COLORS[1]},
    ]
    j.draw_play()
    chequear("dibuja la ruta y los autos",
             j.screen.get_size() == (juego_mod.W, juego_mod.H))

    j.state = "fin"
    j.carpeta = ""
    j.draw_fin()
    chequear("dibuja la pantalla final",
             j.screen.get_size() == (juego_mod.W, juego_mod.H))

    # --- guardado de la sesión ----------------------------------------------
    anterior = juego_mod.SESIONES_DIR
    temporal = tempfile.mkdtemp(prefix="autos_prueba_")
    try:
        juego_mod.SESIONES_DIR = temporal
        j = object.__new__(juego_mod.Juego)
        j.nombre = "Paciente de Prueba"
        j.inicio = datetime(2026, 1, 2, 3, 4, 5)
        j.log = [(0.0, 0.0, 0.0, 1, 0.0), (0.5, 4.2, 0.3, 2, 0.9)]
        j.eventos = [(0.5, "cambio_carril", 2)]
        j.t = 12.5
        j.esquivados = 4
        j.choques = 1
        j.speed = 4
        j.spawn_every = 3.5
        j.duracion = 60
        j.sens = 0.5
        j.modo_key = "roll"
        j.neutral = 0.0
        j.left_mag, j.left_sign = 6.0, -1
        j.right_mag, j.right_sign = 8.0, 1
        j.terminar("prueba")
        carpeta = Path(temporal) / "Paciente_de_Prueba_20260102_030405"
        resumen = json.loads((carpeta / "resumen.json").read_text(encoding="utf-8"))
        chequear("guarda la sesión del paciente",
                 (carpeta / "senal.csv").exists()
                 and (carpeta / "eventos.csv").exists()
                 and resumen["paciente"] == "Paciente de Prueba"
                 and resumen["esquivados"] == 4,
                 str(carpeta))
    finally:
        juego_mod.SESIONES_DIR = anterior
        shutil.rmtree(temporal, ignore_errors=True)

    juego_mod.pygame.quit()
    print()
    if fallos == 0:
        print("Todo bien: 0 fallas.")
        return 0
    print(f"Terminó con {fallos} falla(s).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
