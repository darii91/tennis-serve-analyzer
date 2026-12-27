# Tennis Serve Biomechanics Analyzer

Aplicación en Python + Streamlit (lista para **ordenador y móvil** vía Streamlit Community Cloud) para analizar la biomecánica de un saque de tenis a partir de vídeos cortos grabados con móvil, utilizando **MediaPipe Pose Landmarker**, suavizado temporal **Savitzky-Golay**, gráficos de cadena cinética con **Plotly** y recomendaciones de ejercicios adaptadas al ángulo de cámara.

---

## Usar en el móvil (gratis desde este repositorio de GitHub)

GitHub Pages solo sirve páginas estáticas (no ejecuta Python), así que la forma más directa y gratuita de tener esta app en tu móvil desde cualquier pista es conectarla a **Streamlit Community Cloud**:

1. Entra en [share.streamlit.io](https://share.streamlit.io) e inicia sesión con tu cuenta de **GitHub**.
2. Pulsa **"Create app"** → **"Deploy a public app from GitHub"**.
3. Selecciona:
   - **Repository:** `darii91/tennis-serve-analyzer`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Pulsa **Deploy**. En ~2 minutos tendrás tu enlace HTTPS permanente (`https://....streamlit.app`).
5. **Añadir como app a tu pantalla de inicio:**
   - **iPhone (Safari):** botón Compartir → *"Añadir a pantalla de inicio"*.
   - **Android (Chrome):** menú `⋮` → *"Añadir a pantalla de inicio"* / *"Instalar aplicación"*.

> La app procesa los vídeos en *streaming* fotograma a fotograma (bajo consumo de memoria) y está configurada con `packages.txt` y `.streamlit/config.toml` para funcionar directamente en la nube sin errores de OpenCV ni límites de subida bajos.

---

## Características principales

- **Detección moderna de postura:** Usa `mediapipe.tasks.vision.PoseLandmarker` en modo `VIDEO` (modelo `full` rápido para móvil/nube o `heavy` de máxima precisión, descargado automáticamente).
- **Bajo consumo de memoria:** Procesa el vídeo en *streaming* sin cargar todos los fotogramas descomprimidos en RAM.
- **Corrección geométrica y de señal:**
  - Calcula ángulos 2D en **coordenadas reales de píxel** (evitando la distorsión por relación de aspecto 16:9 / 9:16) y ángulos 3D con `pose_world_landmarks`.
  - Filtra landmarks de baja visibilidad (`visibility < 0.5`), interpola huecos breves y suaviza con filtro **Savitzky-Golay** adaptado a los FPS reales del vídeo.
- **Chequeo automático de calidad de grabación:** Evalúa FPS, resolución, estabilidad de la cámara (detección de movimiento a pulso) y visibilidad de las articulaciones en las fases clave.
- **Detección de fases anclada al impacto + ajuste manual fino:**
  - Detecta automáticamente **Impacto**, **Posición de Trofeo** y **Racket Drop** con sliders `±frames` para afinar viendo la imagen.
- **Diagnóstico consciente del ángulo de cámara:** Ajusta la fiabilidad y las recomendaciones según grabes desde vista **Lateral (lado dominante)**, **Trasera** u **Oblicua (35°–45°)**.
- **Vídeo anotado compatible con navegador y móvil (H.264):** Exporta en `libx264` (`yuv420p`) para reproducción directa en iOS/Android/escritorio.

---

## Guía rápida de grabación

| Parámetro | Recomendación | Motivo |
| :--- | :--- | :--- |
| **Ángulo principal** | **Lateral desde el lado del brazo ejecutor** (a la derecha para diestros, en la línea de fondo) | Mide bien flexión de rodillas, inclinación de hombros, empuje y salto sin autoclusión del brazo. |
| **Ángulo complementario** | **Trasero** (detrás de la línea de fondo, alineado con el saque) | Ideal para medir extensión del codo y alineación brazo-tronco al impacto sin escorzo. |
| **FPS** | **120 fps** (mínimo 60 fps) | A 30 fps la fase de aceleración dura solo ~3 frames y el impacto suele perderse entre fotogramas. |
| **Iluminación** | **Exterior con luz diurna** preferiblemente | Mantiene alta la velocidad de obturación y evita *motion blur* en la muñeca al golpear. |
| **Resolución y encuadre** | **1080p**, cuerpo ocupando **50%–70%** de la altura | 4K no mejora la precisión de MediaPipe y ralentiza el proceso. Deja margen arriba para el salto. |
| **Soporte** | **Trípode o móvil fijo** | Si la cámara se mueve a pulso, se falsean las alturas de salto e impacto. |

---

## Estructura del proyecto

```text
tennis-serve-analyzer/
├── app.py                     # Interfaz Streamlit optimizada para móvil y escritorio
├── video_io.py                # Streaming de vídeo, chequeo de calidad/estabilidad y exportación H.264
├── pose_detector.py           # Wrapper MediaPipe PoseLandmarker + overlay
├── signal_processing.py       # Limpieza por visibilidad, interpolación y suavizado Savitzky-Golay
├── biomechanics.py            # Cálculo de ángulos 2D/3D, normalización y detección de fases clave
├── feedback_engine.py         # Diagnóstico filtrado por vista de cámara, ejercicios y prompt Fase 2
├── packages.txt               # Dependencias de sistema Linux para Streamlit Community Cloud
├── .streamlit/config.toml     # Configuración de servidor, límite 200 MB y tema
├── requirements.txt           # Dependencias Python (opencv-python-headless)
└── README.md
```

---

## Ejecución local

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\streamlit.exe run app.py
```
