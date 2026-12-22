# 📐 GGNN-FOD — Physics-Informed Graph Neural Network for Geodetic First-Order Design

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tomastosello03-hub/GGNN-FOD/blob/main/GGNN_FOD_Colab.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

**[🇺🇸 English](#english) | [🇪🇸 Español](#español)**

<p align="center">
  <img src="assets/ggnn_inference_demo.gif" alt="GGNN-FOD Live Dimetric Inference Demo" width="100%">
  <br>
  <em>Live dimetric inference flow: network r<sup>(t)</sup> → 30D feature matrix X → hidden activation rasters H<sub>1</sub>, H<sub>2</sub> → masked displacement output |Δx, Δy| → updated geometry &amp; live tr(N<sup>+</sup>) reduction.</em>
  <br>
  <a href="assets/GGNN_Inferencia_Dimetrica.webm">🎬 Download full-resolution video (.webm)</a>
</p>

---

<a name="english"></a>
## 🇺🇸 English

### Overview

**GGNN-FOD** is an interactive **Physics-Informed Geodetic Graph Neural Network (GGNN)** designed to solve the **First-Order Design (FOD)** problem in 2D geodetic/trilateration networks. Given an initial station configuration and observation topology, the model repositions movable stations in **sub-millisecond inference time** to minimize the global **Moore-Penrose covariance trace** $\mathrm{tr}(N^+)$ (A-optimality criterion) while respecting per-station mobility radii and fixed control points.

This repository packages the **interactive Google Colab inference environment** (no training or dataset-generation code required):

1. **Cell 1 — GGNN Network Optimizer Studio**: Interactive canvas to draw, edit, randomize, or load preset 2D networks, configure per-station mobility (`%` or meters relative to shortest link $d_{\min}$), pin fixed control stations, run the unrolled GGNN optimizer, and inspect error ellipses and $\mathrm{tr}(N^+)$ convergence.
2. **Cell 2 — Live Dimetric Inference Visualizer**: Auto-synchronized animated view of the GNN forward pass—showing the input matrix $X \in \mathbb{R}^{n \times 30}$, hidden layer activation rasters ($H_1$, $H_2$), masked displacement output $|\Delta x, \Delta y|$ in fixed grayscale, live $\mathrm{tr}(N^+)$ curve, live per-station $X$ table, and `.webm` video export.

---

### Quick Start (Google Colab — No Google Drive Needed)

1. Click the **Open in Colab** badge at the top of this README (or upload `GGNN_FOD_Colab.ipynb` to Google Colab).
2. Run **Cell 1** (`📐 Cell 1: GGNN Network Optimizer Studio`).
   - The pretrained weights (`models/modelo_gnn_multigrafo_general.pt`, ~86 KB) are downloaded automatically from GitHub—no Google Drive mounting is required.
   - *(If you fork this repository under another GitHub account, update `GITHUB_REPO` in Cell 1. If the file cannot be downloaded, Cell 1 also supports local paths or a manual upload fallback.)*
3. Build or generate a network in the canvas and click **`⚡ Optimize Geometry (GNN)`**.
4. Run **Cell 2** (`🎬 Cell 2: Live Dimetric Inference Visualizer`)—it automatically detects the optimized network from Cell 1 and streams the animated inference flow.

---

### Recommended Operating Range & Topological Constraints

| Parameter | Recommended / Trained Range | Technical Limits & Notes |
| :--- | :--- | :--- |
| **Number of stations ($n$)** | **4 to 10 stations** *(optimal)* | Trained exclusively on $n \in \{4, 5, 6, 7, 8, 9, 10\}$. Minimum valid network is $n \ge 3$. Because GNN weights are shared per node, $n > 10$ can run as **extrapolation**, but optimal performance is validated for **4–10 stations**. |
| **Observation links ($m$)** | **$m \ge 2n - 3$ with redundancy $r \ge 2$** | Must satisfy **2D generic rigidity** ($\mathrm{rank}(N) = 2n - 3$, datum defect $= 3$). Training topologies enforced minimum nodal degree $\ge 3$. |
| **Mobility ratio ($\rho_i$)** | **$0\%$ to $50\%$ of $d_{\min,i}$** | $0\%$ = fixed control station (`FIX`). Movable stations were trained with $\rho_i \in [10\%, 50\%]$ of their shortest connected link $d_{\min,i}$. Values $> 50\%$ are clamped to $0.50$ in feature column 5. |
| **Unrolled passes ($K$)** | **3 passes** *(default)* | Trained with $K = 3$ and step damping $\gamma = 0.7$. UI allows exploring $K \in [1, 10]$. |
| **Coordinate scale** | **Scale-invariant** | The interactive canvas spans $1000 \times 1000\text{ m}$, and all geometric features and losses are normalized by network radius $R_0$ and local link length $d_{\min,i}$. |

---

### How the Input Data ($X \in \mathbb{R}^{n \times 30}$) is Generated

At every unrolled pass $t$, the network geometry $r^{(t)} \in \mathbb{R}^{n \times 2}$, binary symmetric adjacency matrix $A \in \{0,1\}^{n \times n}$, and per-station mobility vector $\rho \in [0, 0.50]^n$ are transformed into a **30-dimensional feature vector per station** composed of **15 base descriptors** and **15 neighborhood contrast descriptors**.

#### 1. Normalized Graph Propagation Matrix ($\hat{A}$)
From the undirected adjacency matrix $A$ (where $A_{ij} = 1$ if a distance observation connects stations $i$ and $j$), self-loops are reinforced with weight $2$:

$$\tilde{A} = A + 2I, \qquad \hat{A} = \tilde{D}^{-1/2}\,\tilde{A}\,\tilde{D}^{-1/2}, \qquad \tilde{D}_{ii} = \sum_{j=1}^{n} \tilde{A}_{ij}$$

#### 2. Geodetic Normal Matrix ($N$) & Moore-Penrose Pseudoinverse ($N^+$)
For every connected pair $(i, j)$, the unit direction vector is $u_{ij} = \frac{r_j - r_i}{\|r_j - r_i\|}$. Assembling the linearized trilateration design matrix $A_{\text{geo}} \in \mathbb{R}^{m \times 2n}$ yields the $2n \times 2n$ normal matrix:

$$N = A_{\text{geo}}^T A_{\text{geo}}, \qquad Q_x = N^+ \quad (\text{Moore-Penrose pseudoinverse, } \text{rcond} = 10^{-6})$$

From $Q_x$, the global A-optimality objective is $\mathrm{tr}(N^+) = \sum_{k=1}^{2n} (Q_x)_{kk}$ and each station's positional uncertainty is $\sigma_i = \sqrt{(Q_x)_{2i,2i} + (Q_x)_{2i+1,2i+1}}$.

#### 3. Base Features — Columns 1 to 15 ($X_{\text{base}} \in \mathbb{R}^{n \times 15}$)

Let $\bar{r} = \frac{1}{n}\sum_i r_i$ be the network centroid, $\Delta r_i = r_i - \bar{r}$, and $R_0 = \max_i \|\Delta r_i\|$ the characteristic global radius.

| Cols | Block | Feature Name(s) | Definition |
| :---: | :--- | :--- | :--- |
| **1–3** | **A. Global Frame** | `x_norm`, `y_norm`, `rho_norm` | Normalized coordinates relative to the centroid: $\Delta x_i / R_0$, $\Delta y_i / R_0$, and $\|\Delta r_i\| / R_0$. |
| **4** | **A. Topology** | `deg_rel` | Relative node degree: $\deg(i) / n$. |
| **5** | **A. Mobility Gate** | `mob_pct` | Continuous mobility ratio $\rho_i \in [0, 0.50]$ ($0.0$ for fixed stations; clamped at $0.50$). |
| **6–7** | **B. Hirvonen Covariance** | `Hirv_sum`, `Hirv_avg` | Sum and mean over connected neighbors of the spatial Hirvonen kernel $C_{ij} = \frac{1}{1 + d_{ij}^2 / d_0^2}$ with $d_0 = 0.35\,R_0$. |
| **8–11** | **C. Neighborhood Dispersion Ellipse** | `eccentr`, `anisotr`, `v_min_x`, `v_min_y` | Eigendecomposition ($\lambda_1 \ge \lambda_2$) of the local covariance matrix $\Sigma_i$ over node $i$ and its neighbors: eccentricity $\sqrt{1 - \lambda_2/\lambda_1}$, anisotropy $\frac{\lambda_1-\lambda_2}{\lambda_1+\lambda_2}$, and the minor eigenvector oriented outward relative to $\Delta r_i$. |
| **12** | **D. Local Spacing** | `d_min_nb` | Shortest connected observation length normalized by global radius: $d_{\min,i} / R_0$. |
| **13–15** | **E. Physics-Informed ($N^+$)** | `sigma_rel`, `grad_x`, `grad_y` | Exact geodetic sensitivity via automatic differentiation of $N^+$: relative positional uncertainty $\sigma_i / \bar{\sigma}$ and unit steepest-descent vector $-\nabla_{r_i}\mathrm{tr}(N^+) / \|\nabla_{r_i}\mathrm{tr}(N^+)\|$. |

#### 4. Laplacian Neighborhood Contrast — Columns 16 to 30
To give every station explicit awareness of how its local geometry and sensitivity contrast with its immediate neighbors, the 15 base features are passed through the graph Laplacian contrast operator:

$$X_{\text{contrast}} = (I - \hat{A})\,X_{\text{base}} \in \mathbb{R}^{n \times 15}$$

The final node input matrix fed into the GGNN is the horizontal concatenation:

$$X = \big[\,X_{\text{base}} \;\|\; (I - \hat{A})\,X_{\text{base}}\,\big] \in \mathbb{R}^{n \times 30}$$

---

### Model Architecture & Physical Constraints

The pretrained checkpoint (`models/modelo_gnn_multigrafo_general.pt`, **86 KB**) implements a 3-layer residual graph neural network unrolled over $K = 3$ iterations:

$$H_1 = \mathrm{SiLU}(\hat{A} X W_1 + b_1) \in \mathbb{R}^{n \times 128}$$
$$H_2 = \mathrm{SiLU}(\hat{A} H_1 W_2 + b_2) + H_1 \in \mathbb{R}^{n \times 128}$$
$$H_{\text{out}} = \tanh(\hat{A} H_2 W_3) \in [-1, 1]^{n \times 2}$$

At each pass $t = 0, \dots, K-1$ with damping factor $\gamma^t$ ($\gamma = 0.7$):
- **Mobility gating**: $\Delta r_i^{(t)} = \gamma^t\,\rho_i\,d_{\min,i}(r^{(t)})\,H_{\text{out},i}$ — fixed stations ($\rho_i = 0$) strictly receive $\Delta r_i = 0$.
- **Free-datum centering**: when all stations are movable, the mean shift is subtracted so the network does not drift rigidly.
- **Azimuth-preserving radial clamping**: both the per-step shift ($\le \gamma^t \rho_i d_{\min,i}(r^{(t)})$) and the cumulative displacement from initial coordinates ($\le \rho_i d_{\min,i}(r^{(0)})$) are radially clamped without altering the predicted direction.

---

### Training Summary & Generalization Benchmarks

The model was trained for 100 epochs (physics-informed trajectory loss on $\log(\mathrm{tr}(N^+)/\mathrm{tr}(N_0^+))$ + anti-collision + monotonicity penalty) on **84,000 base free networks** ($n = 4\dots 10$: 28,000 circulant + 56,000 random rigid topologies with $\deg \ge 3$, half uniform/collinear and half multi-scale/anisotropic/fan/core-outlier), tripled across three mobility profiles (100% free, partial fixed anchors, heterogeneous `0%–50%` radii) for **252,000 total networks** (90% train / 10% test).

Evaluation on **25,200 unseen test networks** ($n = 4\dots 10$):

| Evaluation Subset | Unseen Networks | Success Rate ($\mathrm{tr} < \mathrm{tr}_0$) | Median $\mathrm{tr}(N^+)$ (Before → After) | Inference Speed |
| :--- | :---: | :---: | :---: | :---: |
| **Free Networks (0 fixed)** | 8,400 | **98.9%** | `18.02 → 8.23` | ~0.12–0.74 ms/net |
| **With Fixed / Mixed Mobility** | 16,800 | **97.3%** | `18.02 → 10.69` | ~0.12–0.74 ms/net |
| **Global Test Set** | **25,200** | **97.8%** | **`18.02 → 9.78`** | **< 1 ms/net** |

---

### Repository Structure

```text
GGNN-FOD/
├── GGNN_FOD_Colab.ipynb                  # Self-contained Google Colab notebook (Cell 1: Editor, Cell 2: Visualizer)
├── models/
│   └── modelo_gnn_multigrafo_general.pt  # Pretrained 30→128→128(Res)→2 PyTorch checkpoint (~86 KB)
├── assets/
│   ├── ggnn_inference_demo.gif           # Autoplay dimetric inference demo for GitHub README (~2.5 MB)
│   └── GGNN_Inferencia_Dimetrica.webm    # Full-resolution demo video (1480×595)
├── requirements.txt                      # Minimal Python dependencies
├── LICENSE                               # MIT License
└── README.md                             # Bilingual documentation (EN / ES)
```

---

### License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---
---

<a name="español"></a>
## 🇪🇸 Español

### Descripción General

**GGNN-FOD** es una **Red Neuronal de Grafos Geodésica informada por la física (*Physics-Informed GGNN*)** orientada al problema de **Diseño de Primer Orden (FOD)** en redes geodésicas/trilateración 2D. A partir de una configuración inicial de estaciones y su topología de observaciones, el modelo reubica las estaciones móviles en **menos de un milisegundo** para minimizar la **traza de la matriz de covarianza de Moore-Penrose** $\mathrm{tr}(N^+)$ (criterio de optimalidad A), respetando radios de movilidad individuales y puntos fijos de control.

Este repositorio incluye únicamente el **entorno interactivo de inferencia listo para Google Colab** (sin las celdas de generación de base de datos ni entrenamiento):

1. **Celda 1 — GGNN Network Optimizer Studio**: Lienzo interactivo para dibujar, editar, generar redes aleatorias o cargar plantillas 2D, configurar la movilidad por estación (en `%` o metros respecto a la visual más corta $d_{\min}$), fijar estaciones de control (`FIX`), ejecutar el optimizador GGNN y analizar las elipses de error y el descenso de $\mathrm{tr}(N^+)$.
2. **Celda 2 — Live Dimetric Inference Visualizer**: Visualización dimétrica animada y auto-sincronizada con la Celda 1 que muestra el flujo completo de inferencia: matriz de entrada $X \in \mathbb{R}^{n \times 30}$, rásters de activación de las capas ocultas ($H_1$, $H_2$), salida de desplazamientos $|\Delta x, \Delta y|$ con máscara en **escala de grises fija**, curva en vivo de $\mathrm{tr}(N^+)$, tabla dinámica de la matriz $X$ y exportación de video `.webm`.

---

### Inicio Rápido (Google Colab — Sin Google Drive)

1. Hacé clic en el botón **Open in Colab** al principio de este README (o subí `GGNN_FOD_Colab.ipynb` directamente a Google Colab).
2. Ejecutá la **Celda 1** (`📐 Cell 1: GGNN Network Optimizer Studio`).
   - Los pesos entrenados (`models/modelo_gnn_multigrafo_general.pt`, ~86 KB) se descargan automáticamente desde GitHub, sin necesidad de montar Google Drive.
   - *(Si hacés un fork en otra cuenta de GitHub, actualizá `GITHUB_REPO` en la Celda 1. Si el archivo no pudiera descargarse, la celda también busca copias locales o permite subir el `.pt` manualmente.)*
3. Armá, cargá una plantilla o generá una red aleatoria y presioná **`⚡ Optimize Geometry (GNN)`**.
4. Ejecutá la **Celda 2** (`🎬 Cell 2: Live Dimetric Inference Visualizer`): se sincroniza automáticamente con el resultado de la Celda 1 y reproduce la animación paso a paso.

---

### Rango Recomendado de Uso y Restricciones Topológicas

| Parámetro | Rango Recomendado / Entrenado | Límites Técnicos y Notas |
| :--- | :--- | :--- |
| **Cantidad de estaciones ($n$)** | **4 a 10 estaciones** *(recomendado)* | Entrenado exclusivamente para $n \in \{4, 5, 6, 7, 8, 9, 10\}$. El mínimo topológico es $n \ge 3$. Como los pesos de la GNN se comparten por nodo, puede ejecutarse con $n > 10$ como **extrapolación**, pero el desempeño validado corresponde a **4–10 estaciones**. |
| **Visuales / observaciones ($m$)** | **$m \ge 2n - 3$ con redundancia $r \ge 2$** | La red debe ser **rígida en 2D** ($\mathrm{rango}(N) = 2n - 3$, defecto de datum $= 3$). Las topologías de entrenamiento tienen grado mínimo $\ge 3$ en todos los nodos. |
| **Movilidad por estación ($\rho_i$)** | **$0\%$ a $50\%$ de $d_{\min,i}$** | $0\%$ = estación fija (`FIX`). El modelo fue entrenado con $\rho_i \in [10\%, 50\%]$ de la visual más corta conectada a cada estación $d_{\min,i}$. Valores $> 50\%$ se acotan a $0.50$ en la columna 5 de entrada. |
| **Pasadas desenrolladas ($K$)** | **3 pasadas** *(por defecto)* | Entrenado con $K = 3$ y amortiguación $\gamma = 0.7$. La interfaz permite probar $K \in [1, 10]$. |
| **Escala de coordenadas** | **Invariante a escala** | El lienzo trabaja en $1000 \times 1000\text{ m}$, pero todas las variables de entrada y la función de pérdida están normalizadas por el radio global $R_0$ y las distancias locales $d_{\min,i}$. |

---

### Cómo se Generan los Datos de Entrada ($X \in \mathbb{R}^{n \times 30}$)

En cada pasada $t$, a partir de las coordenadas actuales $r^{(t)} \in \mathbb{R}^{n \times 2}$, la matriz de adyacencia simétrica $A \in \{0,1\}^{n \times n}$ y el vector de movilidad $\rho \in [0, 0.50]^n$, se construye una **matriz de 30 variables explícitas por estación**: **15 descriptores base** más **15 descriptores de contraste vecinal**.

#### 1. Matriz de Propagación Normalizada ($\hat{A}$)
A partir de la matriz de adyacencia $A$ ($A_{ij} = 1$ si existe una visual entre las estaciones $i$ y $j$), se agregan autolazos reforzados con peso $2$ y se aplica normalización simétrica:

$$\tilde{A} = A + 2I, \qquad \hat{A} = \tilde{D}^{-1/2}\,\tilde{A}\,\tilde{D}^{-1/2}, \qquad \tilde{D}_{ii} = \sum_{j=1}^{n} \tilde{A}_{ij}$$

#### 2. Matriz Normal Geodésica ($N$) y Pseudoinversa de Moore-Penrose ($N^+$)
Para cada vínculo $(i, j)$ se calcula el versor director $u_{ij} = \frac{r_j - r_i}{\|r_j - r_i\|}$. Al ensamblar la matriz de diseño de trilateración $A_{\text{geo}} \in \mathbb{R}^{m \times 2n}$ se obtiene:

$$N = A_{\text{geo}}^T A_{\text{geo}}, \qquad Q_x = N^+ \quad (\text{pseudoinversa de Moore-Penrose, } \text{rcond} = 10^{-6})$$

De $Q_x$ se extraen la traza global $\mathrm{tr}(N^+) = \sum_{k=1}^{2n} (Q_x)_{kk}$ y la incertidumbre posicional de cada estación $\sigma_i = \sqrt{(Q_x)_{2i,2i} + (Q_x)_{2i+1,2i+1}}$.

#### 3. Las 15 Variables Base — Columnas 1 a 15 ($X_{\text{base}} \in \mathbb{R}^{n \times 15}$)

Sea $\bar{r} = \frac{1}{n}\sum_i r_i$ el centroide de la red, $\Delta r_i = r_i - \bar{r}$ y $R_0 = \max_i \|\Delta r_i\|$ el radio característico global.

| Cols | Bloque | Nombres en la UI | Definición |
| :---: | :--- | :--- | :--- |
| **1–3** | **A. Marco Global** | `x_norm`, `y_norm`, `rho_norm` | Posición normalizada respecto al centroide: $\Delta x_i / R_0$, $\Delta y_i / R_0$ y $\|\Delta r_i\| / R_0$. |
| **4** | **A. Topología** | `deg_rel` | Grado relativo de conectividad: $\deg(i) / n$. |
| **5** | **A. Movilidad** | `mob_pct` | Fracción continua de movilidad $\rho_i \in [0, 0.50]$ ($0.0$ en estaciones fijas; acotada en $0.50$). |
| **6–7** | **B. Covarianza de Hirvonen** | `Hirv_sum`, `Hirv_avg` | Suma y promedio sobre vecinos conectados del núcleo espacial de Hirvonen $C_{ij} = \frac{1}{1 + d_{ij}^2 / d_0^2}$ con $d_0 = 0.35\,R_0$. |
| **8–11** | **C. Elipse de Dispersión Local** | `eccentr`, `anisotr`, `v_min_x`, `v_min_y` | Descomposición espectral ($\lambda_1 \ge \lambda_2$) de la matriz de dispersión $\Sigma_i$ de la vecindad de $i$: excentricidad $\sqrt{1 - \lambda_2/\lambda_1}$, anisotropía $\frac{\lambda_1-\lambda_2}{\lambda_1+\lambda_2}$ y versor del eje menor orientado hacia afuera respecto a $\Delta r_i$. |
| **12** | **D. Espaciamiento Local** | `d_min_nb` | Distancia mínima normalizada a los vecinos conectados: $d_{\min,i} / R_0$. |
| **13–15** | **E. Sensibilidad de $N^+$ (*Physics-Informed*)** | `sigma_rel`, `grad_x`, `grad_y` | Sensibilidad geodésica exacta por diferenciación automática de $N^+$: incertidumbre relativa $\sigma_i / \bar{\sigma}$ y versor de máximo descenso $-\nabla_{r_i}\mathrm{tr}(N^+) / \|\nabla_{r_i}\mathrm{tr}(N^+)\|$. |

#### 4. Contraste Vecinal Laplaciano — Columnas 16 a 30
Para que cada estación perciba explícitamente cómo difiere su geometría y sensibilidad respecto a su vecindario inmediato, se aplica el operador de contraste laplaciano sobre las 15 variables base:

$$X_{\text{contraste}} = (I - \hat{A})\,X_{\text{base}} \in \mathbb{R}^{n \times 15}$$

Finalmente, la matriz de entrada de la GGNN se arma concatenando ambos bloques:

$$X = \big[\,X_{\text{base}} \;\|\; (I - \hat{A})\,X_{\text{base}}\,\big] \in \mathbb{R}^{n \times 30}$$

Esta matriz se recalcula dinámicamente en cada pasada $t = 0, 1, \dots, K-1$ a medida que las estaciones se desplazan.

---

### Arquitectura del Modelo y Restricciones Físicas

El archivo de pesos (`models/modelo_gnn_multigrafo_general.pt`, **86 KB**) implementa una GNN residual de 3 capas desenrollada en $K = 3$ pasadas:

$$H_1 = \mathrm{SiLU}(\hat{A} X W_1 + b_1) \in \mathbb{R}^{n \times 128}$$
$$H_2 = \mathrm{SiLU}(\hat{A} H_1 W_2 + b_2) + H_1 \in \mathbb{R}^{n \times 128}$$
$$H_{\text{out}} = \tanh(\hat{A} H_2 W_3) \in [-1, 1]^{n \times 2}$$

En cada pasada $t$ con amortiguación $\gamma^t$ ($\gamma = 0.7$):
- **Compuerta de movilidad**: $\Delta r_i^{(t)} = \gamma^t\,\rho_i\,d_{\min,i}(r^{(t)})\,H_{\text{out},i}$ — las estaciones fijas ($\rho_i = 0$) tienen desplazamiento exactamente nulo.
- **Centrado de datum libre**: si todas las estaciones son móviles, se resta el desplazamiento medio para evitar traslaciones rígidas.
- **Acotación radial que preserva el acimut**: tanto el paso individual como el desplazamiento acumulado respecto a $r^{(0)}$ se acotan radialmente al radio permitido $\rho_i d_{\min,i}$ sin distorsionar la dirección predicha.

---

### Resumen de Entrenamiento y Resultados de Generalización

El modelo fue entrenado durante 100 épocas sobre **84.000 redes libres base** ($n = 4\dots 10$: 28.000 topologías circulantes fijas + 56.000 aleatorias rígidas con grado $\ge 3$, combinando geometrías uniformes, colineales, multi-escala, alargadas, en abanico y núcleos con estaciones lejanas), triplicadas en tres regímenes de movilidad (100% libres, anclaje parcial con puntos fijos y radios heterogéneos `0%–50%`) totalizando **252.000 redes** (90% entrenamiento / 10% prueba).

Evaluación sobre **25.200 redes inéditas de prueba** ($n = 4\dots 10$):

| Subconjunto de Prueba | Redes Inéditas | Tasa de Éxito ($\mathrm{tr} < \mathrm{tr}_0$) | Mediana $\mathrm{tr}(N^+)$ (Antes → Después) | Tiempo de Inferencia |
| :--- | :---: | :---: | :---: | :---: |
| **Redes Libres (0 fijos)** | 8.400 | **98.9%** | `18.02 → 8.23` | ~0.12–0.74 ms/red |
| **Con Fijos / Movilidad Mixta** | 16.800 | **97.3%** | `18.02 → 10.69` | ~0.12–0.74 ms/red |
| **Global (Test)** | **25.200** | **97.8%** | **`18.02 → 9.78`** | **< 1 ms/red** |

---

### Estructura del Repositorio

```text
GGNN-FOD/
├── GGNN_FOD_Colab.ipynb                  # Notebook autocontenido para Google Colab (Celda 1: Editor, Celda 2: Animación)
├── models/
│   └── modelo_gnn_multigrafo_general.pt  # Pesos PyTorch entrenados 30→128→128(Res)→2 (~86 KB)
├── assets/
│   ├── ggnn_inference_demo.gif           # Animación dimétrica optimizada para reproducción automática en GitHub (~2.5 MB)
│   └── GGNN_Inferencia_Dimetrica.webm    # Video original en resolución completa (1480×595)
├── requirements.txt                      # Dependencias mínimas de Python
├── LICENSE                               # Licencia MIT
└── README.md                             # Documentación bilingüe (EN / ES)
```

---

### Licencia

Este proyecto se distribuye bajo la **Licencia MIT** — consultá [LICENSE](LICENSE) para más detalles.
