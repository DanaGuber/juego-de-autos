# 🚗 Autos con la cabeza

Juego de rehabilitación en **primera persona**: manejás un auto por una ruta de
tres carriles y esquivás los autos que vienen adelante haciendo un gesto con la
cabeza o el torso. El control usa la webcam y **MediaPipe** (Face Mesh y Pose).

![Autos con la cabeza](docs/03-juego.png)

Más capturas: [menú](docs/01-menu.png) ·
[calibración](docs/02-calibracion.png) · [final](docs/04-final.png).

El auto se mueve **de a un carril por gesto** y se queda ahí. No hace falta
mantener la postura: la persona se endereza y el auto sigue en el carril nuevo.
Para volver a moverlo tiene que regresar al centro y hacer otro gesto, así no se
mueve sin querer.

## Formatos de control

Cada formato tiene su propia calibración al empezar la partida:

| Formato | Gesto |
| --- | --- |
| **Inclinación de cabeza** | Oreja hacia el hombro (roll) |
| **Rotación de cabeza** | Girar la cabeza como diciendo “no” (yaw) |
| **Inclinación de torso** | Inclinar todo el torso, con los hombros visibles |

El juego mide el movimiento real de cada paciente y calcula el umbral como un
porcentaje de **su** rango cómodo. No hay que forzar posturas ni sostener el
gesto.

## Requisitos

- Windows, macOS o Linux con webcam.
- Python 3.10 o superior (probado con 3.10.9).
- ~350 MB de disco para dependencias y modelos.
- No hace falta tarjeta gráfica dedicada.

Si tu versión de MediaPipe usa la API **Tasks**, los modelos se descargan solos
la primera vez que se abre la cámara:

```text
models/face_landmarker.task
models/pose_landmarker_lite.task
```

Si preferís bajarlos a mano:

```text
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task
```

## Instalación

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
```

En macOS/Linux, el intérprete es `.venv/bin/python`.

## Jugar

```powershell
.\.venv\Scripts\python main.py
```

También podés usar `.\run.ps1` o hacer doble clic en `Jugar Autos.bat`: crean
el entorno la primera vez y arrancan el juego.

## Cómo se juega

### Menú

| Tecla | Acción |
| --- | --- |
| `↑` / `↓` | Elegir una opción |
| `←` / `→` | Cambiar el valor de la opción |
| `Enter` | Calibrar y empezar |
| `Esc` | Salir |

En la primera fila se escribe el **nombre del paciente** (hasta 30 caracteres).
Ese nombre se usa para la carpeta de la sesión.

Opciones configurables:

- Velocidad de la ruta.
- Separación entre autos.
- Duración de la partida (1 a 8 minutos).
- Sensibilidad del gesto (30 % a 70 % del rango calibrado).
- Cámara (índice `#0`, `#1`, …).
- Formato de control (cabeza, rotación o torso).

### Calibración

Son tres pasos de 5 segundos cada uno:

1. Mirar al frente, con la cabeza y los hombros derechos.
2. Inclinarse hacia un lado hasta donde resulte cómodo y mantener.
3. Inclinarse hacia el otro lado y mantener.

Se aprieta `Espacio` para grabar cada paso. Al terminar se muestra el rango
medido y se puede empezar a jugar con `Enter` o recalibrar con `C`.

### Partida

| Acción | Cómo |
| --- | --- |
| Cambiar de carril | Un gesto hacia la izquierda o la derecha |
| Preparar otro cambio | Volver al centro y quedarse un instante |
| Esquivar | Pasar al costado del auto que viene adelante |
| Chocar | El auto desaparece, suena un aviso visual y se suma un choque |

- No hay “game over”: un choque solo cuenta y da un respiro.
- Si no se ve la cara (o los hombros en modo torso), el juego se pausa solo.
- Al terminar el tiempo se muestra el resumen y se puede volver al menú.

### Durante la partida

| Tecla | Acción |
| --- | --- |
| `Esc` | Terminar la sesión y volver al resumen |

## Datos de la sesión

Al terminar se guarda una carpeta por paciente:

```text
sesiones/<paciente>_<AAAAMMDD_HHMMSS>/
  senal.csv     señal por cuadro: tiempo, señal, movimiento normalizado, carril
  eventos.csv   cambios de carril, autos que aparecen, esquivas y choques
  resumen.json  paciente, configuración, calibración y resultados
```

La carpeta `sesiones/` está ignorada por git para no subir datos personales.

## Estructura

```text
autos/
  main.py                punto de entrada
  autos_cabeza.py        juego completo: detección, menú, calibración y ruta
  requirements.txt       dependencias de Python
  run.ps1                arranque con entorno virtual en Windows
  Jugar Autos.bat        doble clic para jugar en Windows
  models/                modelos de MediaPipe (se descargan solos)
  docs/                  capturas para el README
  tools/
    smoke.py             pruebas sin cámara
    shots.py             regenera las capturas de docs/
```

## Pruebas

```powershell
.\.venv\Scripts\python tools\smoke.py
```

La prueba de humo no abre la cámara: verifica el ángulo de hombros, la rotación
de cabeza, la normalización de la calibración, el cambio de carril con
re-armado y el render del menú, la ruta y la pantalla final.

Para regenerar las capturas:

```powershell
.\.venv\Scripts\python tools\shots.py
```

## Problemas frecuentes

**No abre la cámara.** Probá otro índice en la opción `Cámara` o cerrá otras
aplicaciones que estén usando la webcam (Zoom, Teams, navegador).

**No detecta la cara o los hombros.** Mejorá la iluminación, poné la cámara a
la altura de los ojos y, en modo torso, alejate hasta que entren los hombros.

**La calibración falla.** El movimiento tiene que ser claro pero cómodo. Si el
rango es muy chico, el juego avisa y pide repetir el paso.

**Error al instalar MediaPipe.** Verificá que estés usando Python de 64 bits,
3.10 a 3.12. En Windows, instalá las Microsoft Visual C++ Redistributable si
falta alguna DLL.

**El modelo no descarga.** Revisá la conexión o bajalo a mano desde los enlaces
de arriba y guardalo en `models/`.

## Licencia

MIT. Ver [LICENSE](LICENSE).
