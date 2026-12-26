# Tennis Serve Biomechanics Analyzer

Aplicación local en Python + Streamlit para analizar la biomecánica de un saque de tenis a partir de vídeos cortos grabados con móvil, utilizando **MediaPipe Pose Landmarker (`heavy`)**, suavizado temporal **Savitzky-Golay**, gráficos de cadena cinética con **Plotly** y recomendaciones de ejercicios adaptadas al ángulo de cámara.

---

## Características principales

- **Detección moderna de postura:** Usa `mediapipe.tasks.vision.PoseLandmarker` en modo `VIDEO` (modelo `heavy` o `full`, descargado automáticamente en el primer uso).
- **Corrección geométrica y de señal:**
  - Calcula ángulos 2D en **coordenadas reales de píxel** (evitando la distorsión por relación de aspecto 16:9 / 9:16) y ángulos 3D con `pose_world_landmarks`.
  - Filtra landmarks de baja visibilidad (`visibility < 0.5`), interpola huecos breves y suaviza con filtro **Savitzky-Golay** adaptado a los FPS reales del vídeo.
- **Chequeo automático de calidad de grabación:** Evalúa FPS, resolución, estabilidad de la cámara (detección de movimiento a pulso) y visibilidad de las articulaciones en las fases clave.
- **Detección de fases anclada al impacto + ajuste manual fino:**
  - Detecta automáticamente **Impacto**, **Posición de Trofeo** (búsqueda acotada hacia atrás desde el impacto) y **Racket Drop** (aproximación por muñeca/codo).
  - Permite ajustar cada fase con sliders `±frames` viendo la imagen en tiempo real para obtener precisión exacta incluso sin detectar la pelota.
- **Diagnóstico consciente del ángulo de cámara:** Ajusta la fiabilidad y las recomendaciones según grabes desde vista **Lateral (lado dominante)**, **Trasera** u **Oblicua (35°–45°)**.
- **Vídeo anotado compatible con navegador (H.264):** Exporta el vídeo con esqueleto, estela de muñeca y métricas en vivo usando `libx264` (`yuv420p`) para reproducción directa en Streamlit.
- **Gráficas de cadena cinética:** Curvas sincronizadas de flexión de rodillas, extensión de codo y elevación de muñeca marcando las 3 fases clave.

---

## Guía rápida de grabación (clave para buenos resultados)

| Parámetro | Recomendación | Motivo |
| :--- | :--- | :--- |
| **Ángulo principal** | **Lateral desde el lado del brazo ejecutor** (a la derecha para diestros, en la línea de fondo) | Mide bien flexión de rodillas, inclinación de hombros, empuje y salto sin autoclusión del brazo. |
| **Ángulo complementario** | **Trasero** (detrás de la línea de fondo, alineado con el saque) | Ideal para medir extensión del codo y alineación brazo-tronco al impacto sin escorzo. |
| **FPS** | **120 fps** (mínimo 60 fps) | A 30 fps la fase de aceleración dura solo ~3 frames y el impacto suele perderse entre fotogramas. |
| **Iluminación** | **Exterior con luz diurna** preferiblemente | Mantiene alta la velocidad de obturación y evita *motion blur* en la muñeca al golpear. |
| **Resolución y encuadre** | **1080p**, cuerpo ocupando **50%–70%** de la altura | 4K no mejora la precisión de MediaPipe y ralentiza el proceso. Deja margen arriba para el salto. |
| **Soporte** | **Trípode o móvil fijo** | Si la cámara se mueve a pulso, se falsean las alturas de salto e impacto. |

> **Nota sobre límites físicos:** MediaPipe Pose detecta 33 articulaciones corporales, pero **no detecta la raqueta ni la pelota**. Por ello la app combina detección automática con ajuste fino visual de fotogramas y deja preparado un exportador JSON para añadir una capa multimodal (VLM) en Fase 2.

---

## Estructura del proyecto

```text
tennis-serve-analyzer/
├── app.py                  # Interfaz Streamlit: carga, ajuste fino, vídeo anotado, Plotly y diagnóstico
├── video_io.py             # Lectura de vídeo, rotación, chequeo de calidad/estabilidad y exportación H.264
├── pose_detector.py        # Wrapper MediaPipe PoseLandmarker (descarga automática de modelo + overlay)
├── signal_processing.py    # Limpieza por visibilidad, interpolación y suavizado Savitzky-Golay
├── biomechanics.py         # Cálculo de ángulos 2D/3D, normalización y detección de fases clave
├── feedback_engine.py      # Diagnóstico filtrado por vista de cámara, ejercicios y prompt Fase 2
├── requirements.txt        # Dependencias Python
└── README.md
```

---

## Instalación y ejecución local

1. **Instalar Python 3.10 o superior** (puedes descargarlo desde [python.org](https://www.python.org/downloads/) marcando *"Add python.exe to PATH"*).
2. **Clonar o abrir la carpeta del proyecto** y crear un entorno virtual:

```bash
python -m venv .venv
```

En **Windows (PowerShell)**:
```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En **macOS / Linux**:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

3. **Lanzar la aplicación:**

```bash
streamlit run app.py
```

En el primer análisis se descargará automáticamente el modelo `pose_landmarker_heavy.task` (~30 MB) dentro de la carpeta `models/`.

---

## Convención de métricas biomecánicas

- **Ángulos articulares internos (`0°–180°`):** `180°` equivale a una extremidad completamente estirada (rodilla o codo extendido).
- **Inclinación de hombros en Trofeo:** Ángulo de la línea entre ambos hombros respecto a la horizontal; positivo cuando el hombro del lanzamiento está más alto que el hombro ejecutor.
- **Salto / empuje vertical y avance:** Normalizados respecto a la estatura aparente del jugador en píxeles (en reposo), para que las métricas sean comparables aunque cambie ligeramente la distancia a la cámara.

---

## Hoja de ruta (Fase 2)

- [ ] Integración opcional con **Gemini API** (multimodal) enviando únicamente los 3 keyframes + métricas JSON para analizar agarre (*grip*), orientación de la raqueta y colocación del lanzamiento (*toss*).
- [ ] Comparación lado a lado entre dos sesiones guardadas (Antes vs. Después).
- [ ] Detección opcional de pelota para medir consistencia del lanzamiento.
