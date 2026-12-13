# Especificación de Diagramas de Arquitectura para la Tesis

> **Propósito:** Esta guía define la estructura visual, conceptual y metodológica definitiva para los diagramas de arquitectura de la tesis. Siguiendo estrictamente las referencias de artículos de primer nivel (*Nature Medicine*, *IEEE Transactions on Medical Imaging*, *Elsevier BSPC*), los diagramas se estructuran en **tres bloques funcionales desacoplados**, evitando modelos monolíticos de "caja negra":
> 
> 1. **Bloque 1 (Segmentación Semisupervisada Teacher 026):** Arquitectura Profesor-Estudiante (EMA Teacher) con guía semántica multiescala (superpíxeles SLIC / tokens densos DermLIP), remoción morfológica de vello ($S_2'$) y filtrado de incertidumbre perilesional ($x \to M$).
> 2. **Bloque 2 (Transformación y Acople Espacial Tonal V10):** El puente modular donde la máscara anatómica $M$ particiona la imagen en piel sana y lesión, guiando la modulación en luminancia ($L^*$) con factor de amortiguamiento lesional ($m=0.8609$) para preservar el contraste de absorción de melanina sin quemar sombras ($x, M \to \tilde{x}$).
> 3. **Bloque 3 (Clasificador Multiclase SSL V7):** Clasificación diagnóstica sobre las representaciones latentes del Vision Transformer (DINOv2 ViT-B/14) preentrenado autosupervisadamente sobre el pool de ISIC 2019, con cabeza lineal calibrada por temperatura ($\tilde{x} \to P(y \mid \tilde{x})$).
> 4. **Pipeline Integrado (Macro-Diagrama End-to-End):** Conexión secuencial horizontal de los tres bloques.
> 
> **Regla de oro editorial y visual:**
> - **CERO ecuaciones dentro de las cajas de los diagramas:** Los bloques contienen únicamente nombres funcionales, variables de entrada/salida, dimensiones de tensores y operadores estándar. Todo el desarrollo matemático, pérdidas y deducciones físicas se explican con máximo rigor en el texto complementario.
> - **CERO emojis informales:** No se usan emojis informales (sin fuegos, sin copos de nieve, sin figuras caricaturescas). El estado de los módulos se codifica mediante la convención formal de revistas científicas: insignia textual `[Trainable]` con borde de trazo continuo para capas con gradiente activo, e insignia `[Frozen]` con borde de trazo discontinuo (dashed) para capas congeladas o actualizadas por EMA.

---

## 1. Catálogo de Referencias Visuales Canónicas

Los diagramas replican la estructura y composición gráfica de las publicaciones científicas de referencia:

| Figura 3: Profesor EMA y Prior Multiescala SLIC | Figura 2: Pipeline de Incertidumbre y Refinamiento |
|:---:|:---:|
| ![MedSigLIP SLIC Teacher](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_arch_slic_medsiglip_teacher.jpg) | ![USL-Net Full Pipeline](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_arch_usl_net_full_pipeline.jpg) |
| *Estructura de 3 contenedores: (A) Prior multiescala SLIC, (B) Profesor EMA, (C) Fusión adaptativa con barra de confianza y carril superior de Estudiante.* | *Estructura en 3 carriles horizontales: Extracción contrastiva inicial, Refinamiento iterativo con pérdida de incertidumbre, e Inferencia binaria final.* |

| Figura 3: Módulo de Incertidumbre Tri-Umbral | Figura 4: Estructura Convolucional CCAM |
|:---:|:---:|
| ![Uncertainty Module](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_arch_usl_uncertainty_module.png) | ![CCAM Structure](C:/Users/mpaul/.gemini/antigravity/brain/1580e03d-ac50-4f3c-ae85-a13b89cdf691/ref_arch_ccam_structure.png) |
| *Apertura del CAM en 3 ramas: Fondo (Low), Incertidumbre (Middle) y Lesión (High con Centralidad) convergiendo en la pseudo-etiqueta tri-tono.* | *Láminas de tensor 3D en perspectiva $\to$ Conv $1\times 1$ $\to$ Upsample $224\times 224$ $\to$ Inversión $\to$ Mapa térmico CAM.* |

---

## 2. Bloque 1: Arquitectura de Segmentación Semisupervisada (Teacher 026)

### Anatomía Visual del Diagrama

El diagrama se organiza en un lienzo estructurado con **tres contenedores coloreados con bordes redondeados**, coronados por el carril del modelo Estudiante:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  Carril Superior: Red Estudiante (Borde continuo - [Trainable])                        │
│  [ x_s1, x_s2 ] ──> [ Encoder ResNet-34 ] ──> [ Dropout ] ──> [ Decoder ] ──> [ p_s ]  │
└──────────────────────────────────────────▲─────────────────────────────────────────────┘
                                           │  Pérdida de Consistencia L_cons
┌──────────────────────────────────────────┴─────────────────────────────────────────────┐
│  Contenedor A: Prior Semántico Multiescala SLIC (Verde suave)                          │
│  [ Imagen x^w ] ──┬──> [ SLIC Coarse ] ──> [ - - Encoder DermLIP [Frozen] - - ] ──┐    │
│                   │                                                               │    │
│                   └──> [ SLIC Fine   ] ──> [ - - Encoder DermLIP [Frozen] - - ] ──┼──> [ Log-Fusion ] ──> [ Softmax ] ──> Tensor q(x)
└───────────────────────────────────────────────────────────────────────────────────┼────┘
                                                                                    │
┌───────────────────────────────────────────────────────────────────────────────────┼────┐
│  Contenedor B: Predicción del Profesor EMA (Azul sereno)                          │    │
│  [ Imagen x^w ] ──> [ - - EMA Teacher [Frozen] - - ] ──> [ Softmax ] ──> Tensor p(x)   │
└───────────────────────────────────────────────────────────────────────────────────┼────┘
                                                                                    │
┌───────────────────────────────────────────────────────────────────────────────────▼────┐
│  Contenedor C: Fusión Píxel-Adaptativa por Incertidumbre (Púrpura suave)               │
│  [ Barra de Confianza del Profesor conf(x) ] ──> [ Ponderador Adaptativo alpha(x) ]   │
│  Entradas: Tensor q(x) + Tensor p(x) ──> [ Operador Fusión ] ──> [ Softmax ] ──> p̃(x) │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Componentes Gráficos Específicos:
1. **Entrada de Datos Reales:**
   - Stack de imágenes dermoscópicas no etiquetadas débilmente aumentadas ($x^w$) del pool dermatológico (ISIC 2019 / ISIC 2020).
   - Recuadros con superpíxeles reales superpuestos: **Coarse SLIC** (segmentos grandes) y **Fine SLIC** (segmentos pequeños y detallados).
2. **Convención de Estado de Pesos:**
   - **Módulos Congelados (`[Frozen]`):** Recuadros delimitados con **borde discontinuo (*dashed border*)**, indicando que no reciben retropropagación de gradientes durante la fase activa (Encoder DermLIP congelado y Profesor EMA).
   - **Módulos Entrenables (`[Trainable]`):** Recuadros delimitados con **borde continuo (*solid border*)**, indicando parámetros con gradientes activos (Encoder y Decoder del Estudiante).
3. **Tensores en Perspectiva Isométrica 3D (*Feature Cubes*):**
   - $S_{\text{coarse}}$, $S_{\text{fine}}$, $q(x)$ y $p(x)$ se representan como prismas isométricos sombreados con textura de cuadrícula en la cara frontal ($C \times H \times W$, con $C=2$ para lesión/fondo).
4. **Barra Deslizante de Incertidumbre (*Confidence Slider* - Contenedor C):**
   - Barra horizontal con gradiente de color: desde púrpura oscuro (*High Uncertainty / High $\alpha(x)$*) hasta azul claro (*Low Uncertainty / Low $\alpha(x)$*).
   - Operador de intersección ($\cap$) para ilustrar la fusión píxel a píxel entre la predicción del profesor $p(x)$ y el prior geométrico $q(x)$.
5. **Submódulo Morfológico de Pelos y Tri-Umbral de Incertidumbre (Salida hacia Máscara $M$):**
   - Filtro morfológico Black-hat + Telea ($S_2'$) previo a la entrada.
   - Partición tri-umbral (idéntica a la Figura 3 de USL-Net): ramas *Low*, *Middle* y *High*, conectando la salida de *High* a través de una caja redondeada de *Connectivity & Centrality* para producir el *Foreground* limpio, fusionándose con *Middle* en un operador de *Merge* para delimitar el anillo de *Uncertainty*.
   - Salida final: Máscara binaria anatómica de alta resolución **$M \in \{0, 1\}$**.

---

### Formulación Matemática en Texto (Bloque 1)

1. **Prior Multiescala en Espacio Logarítmico (Contenedor A):**
   A partir de los superpíxeles gruesos y finos procesados por el encoder médico congelado $\phi$ (PanDerm ViT-base) y la cabeza de proyección $h$, las afinidades semánticas $S_{\text{fine}}$ y $S_{\text{coarse}}$ se combinan en espacio logarítmico:
   $$z(u, v) = \beta \log S_{\text{fine}}(u, v) + (1 - \beta) \log S_{\text{coarse}}(u, v)$$
   $$q(u, v) = \text{Softmax}(z(u, v))$$
   donde $\beta \in [0, 1]$ equilibra la fidelidad de borde fino con la coherencia semántica global.

2. **Actualización por Media Móvil Exponencial (EMA Teacher - Contenedor B):**
   Los parámetros del profesor $\theta_t'$ en el paso de entrenamiento $t$ no reciben gradientes directos, sino que se actualizan suavemente a partir de los pesos del estudiante $\theta_t$:
   $$\theta_t' = \gamma \theta_{t-1}' + (1 - \gamma) \theta_t$$
   donde $\gamma = 0.999$ es el factor de decaimiento temporal.

3. **Ponderación Adaptativa por Confianza del Profesor (Contenedor C):**
   La certeza local del profesor se evalúa como la probabilidad máxima sobre las clases: $\text{conf}(u, v) = \max_c p_c(u, v)$. El ponderador $\alpha(u, v)$ transfiere el control al prior multiescala en zonas de alta ambigüedad o borde:
   $$\alpha(u, v) = \alpha_{\max} \cdot \min\left(1, \, \max\left(0, \, \frac{\tau - \text{conf}(u, v)}{\tau}\right)\right)$$
   $$\tilde{p}(u, v) = \text{Softmax}\left( (1 - \alpha(u, v)) \log p(u, v) + \alpha(u, v) \log q(u, v) \right)$$
   donde $\tau$ es el umbral de certeza y $\tilde{p}(u, v)$ representa la pseudo-etiqueta calibrada final.

4. **Pérdida Semisupervisada Total del Estudiante:**
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sup}}(x_{\text{labeled}}, y_{\text{true}}) + \lambda_u \, \mathbb{I}(\mathcal{H}(p) < \kappa) \, \mathcal{L}_{\text{cons}}(p_s, \tilde{p})$$
   donde $\mathcal{H}(p)$ es la entropía de Shannon, $\kappa = \ln(2)$ es el filtro de compuerta de entropía para descartar predicciones ruidosas, y $\mathcal{L}_{\text{cons}}$ es la divergencia de Kullback-Leibler o Cross-Entropy entre el estudiante y la pseudo-etiqueta calibrada.

---

## 3. Bloque 2: Transformación Tonal Acoplada Espacialmente (El Puente)

### Anatomía Visual del Diagrama

Muestra cómo la máscara $M$ obtenida por Teacher 026 se convierte en el operador director de la modulación física:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  Entradas Duales:                                                                      │
│  [ Imagen Real x ] ──> [ Conversión Color RGB a CIELAB ] ──> Tensores [ L*, a*, b* ]   │
│                                                                      │                 │
│  [ Máscara Real M ] (Proveniente de Teacher 026)                     │                 │
│       │                                                              │                 │
│       ├───> [ Partición Espacial de Dominios ] ──────────────────────┼─────────────────┤
│       │     • Dominio Piel Sana:  Dominio_skin   (M = 0)             │                 │
│       │     • Dominio Lesión:     Dominio_lesion (M = 1)             │                 │
│       ▼                                                              ▼                 │
│  ┌──────────────────────────────────────────────────────────────────────────┐          │
│  │  Módulo de Modulación de Luminancia Guiada por Máscara                   │          │
│  │  Entradas: Canal L*, Máscara M, Desplazamiento Delta L*                  │          │
│  │  Parámetros de Control: Factor de Acople m, Margen Seguro C1M            │          │
│  │  Salida: Canal de Luminancia Modulado L*_trans                           │          │
│  └──────────────────────────────────────────────────────────────────────────┘          │
│                                      │                                                 │
│                                      ▼                                                 │
│  [ Reensamble de Tensores: L*_trans, a*, b* ] ──> [ CIELAB a RGB ] ──> [ Imagen x̃ ]    │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Componentes Gráficos Específicos:
1. **Entradas Enlazadas:**
   - Fotografía dermoscópica real en espacio RGB.
   - Máscara binaria anatómica real $M$ con conector destacado en tono capuchino vino (`#854442`), proveniente de la salida de Teacher 026.
2. **Esquema de Partición de Dominios:**
   - Superposición visual que resalta en tono arena la piel sana circundante ($\Omega_{\text{skin}}$) y en contorno definido el cuerpo de la lesión ($\Omega_{\text{lesion}}$).
3. **Módulo Operacional Central:**
   - Contenedor con borde continuo cálido indicando el procesamiento exclusivo sobre el canal $L^*$ (Luminancia), preservando estrictamente las coordenadas cromáticas $a^*$ y $b^*$.
4. **Salida Acoplada:**
   - Imagen transformada $\tilde{x}$ donde el fondo cutáneo ha sido estandarizado a fototipos claros u oscuros, mientras que el contraste de absorción de melanina intrínseco de la lesión se conserva idéntico al caso original.

---

### Formulación Matemática en Texto (Bloque 2)

1. **Partición Espacial Disjunta:**
   El dominio de la imagen $\Omega \subset \mathbb{R}^2$ queda particionado analíticamente por la máscara binaria $M \in \{0, 1\}$:
   $$\Omega_{\text{skin}} = \{ (u, v) \in \Omega \mid M(u, v) = 0 \}, \qquad \Omega_{\text{lesion}} = \{ (u, v) \in \Omega \mid M(u, v) = 1 \}$$

2. **Dosis en el Eje de Luminancia ($L^*$) e Invariancia de Absorción:**
   A partir de la definición de Ángulo Individual de Tipología ($\text{ITA}$):
   $$\text{ITA} = \arctan\left(\frac{L^* - 50}{b^*}\right) \cdot \frac{180}{\pi}$$
   En fototipos oscuros (FST V–VI, donde $L^* \approx 50$), la derivada $\frac{\partial \text{ITA}}{\partial b^*}$ se anula. Para transferir dosis angular efectiva sin perturbar el contraste cromático de melanina ($\Delta b^* = b^*_{\text{skin}} - b^*_{\text{lesion}}$), la energía se entrega exclusivamente en el canal de Luminancia $L^*$:
   $$L^*_{\text{trans}}(u, v) = L^*(u, v) + \Delta L^* \cdot \left[ (1 - M(u, v)) + m \cdot M(u, v) \right]$$

3. **Deducción del Factor de Acople Amortiguado ($m = 0.8609$):**
   Si la lesión no se modulara ($m = 0$), el cambio drástico de luminancia en la piel sana generaría un falso gradiente de borde en el encoder. Con $m = 0.8609$, el salto relativo perilesional satisface:
   $$\frac{\Delta L^*_{\text{trans}}}{\Delta L^*} = 1 - m = 0.1391$$
   garantizando la relación señal-ruido del contorno tumoral requerida por los filtros de atención del clasificador.

4. **Margen Seguro de No Saturación (C1M):**
   Para evitar valores fuera de rango ($L^* < 0$ o sobre-exposición $L^* > 100$) en pieles hiper-pigmentadas, se introduce una función de atenuación suave:
   $$w_{\text{safe}}(L^*) = \frac{1}{1 + \exp\left(-\frac{L^* - 28}{4}\right)}$$
   $$\Delta L^*_{\text{eff}} = \Delta L^* \cdot w_{\text{safe}}(L^*(u, v))$$

---

## 4. Bloque 3: Arquitectura de Clasificación Multiclase SSL (V7 / ViT-B/14)

### Anatomía Visual del Diagrama

Sigue la convención formal de los *Vision Transformers* en literatura médica:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│  [ Imagen Acoplada x̃ ] ──> [ Muestreo en Parches 16x16 (14x14 px) ]                    │
│                                      │                                                 │
│                                      ▼                                                 │
│  [ Proyección Lineal ] + [ Positional Embeddings ] + [ Token CLS ] ──> Tensor z_0      │
│                                      │                                                 │
│                                      ▼                                                 │
│  ┌ - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - ┐         │
│  │  Vision Transformer Encoder (DINOv2 ViT-B/14 [Frozen])                     │         │
│  │  Stack de 12 Bloques: [ Multi-Head Attention ] + [ LayerNorm ] + [ MLP ]  │         │
│  │  Preentrenado autosupervisadamente sobre ISIC 2019 SSL (~25.000 imágenes) │         │
│  └ - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - ┘         │
│                                      │                                                 │
│                                      ▼                                                 │
│  [ Vector Latente z_CLS ∈ ℝ^768 ]                                                      │
│                                      │                                                 │
│                                      ▼                                                 │
│  ┌──────────────────────────────────────────────────────────────────────────┐          │
│  │  Cabeza Lineal de Clasificación Calibrada (Borde continuo - [Trainable]) │          │
│  │  Módulo de Proyección Lineal a 7 Clases HAM10000                         │          │
│  │  Módulo de Escalamiento por Temperatura (T = 1.42) + Softmax             │          │
│  └──────────────────────────────────────────────────────────────────────────┘          │
│                                      │                                                 │
│                                      ▼                                                 │
│  [ Distribución de Probabilidad Calibrada P(y | x̃) sobre las 7 Clases Clínicas ]       │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

#### Componentes Gráficos Específicos:
1. **Partición en Parches:**
   - La imagen de entrada $\tilde{x}$ se ilustra seccionada por una cuadrícula sutil de $16 \times 16$ celdas.
   - Flecha indicando la extracción y aplanamiento de parches de $14 \times 14 \times 3$ píxeles.
2. **Backbone Congelado (`[Frozen]`):**
   - Conjunto de láminas o prismas apilados en perspectiva isométrica con **borde discontinuo (*dashed border*)** e insignia `[Frozen]`, señalando que el backbone no entrena parámetros durante esta etapa sino que provee descriptores invariantes transferidos del preentrenamiento SSL.
3. **Token $[\text{CLS}]$ Destacado:**
   - Vector destacado en color vino (`#854442`) que emerge de la capa 12 para alimentar exclusivamente la cabeza de clasificación.
4. **Cabeza Entrenable (`[Trainable]`):**
   - Recuadro con **borde continuo**, indicando que la cabeza lineal y el parámetro de temperatura $T$ son optimizados sobre el conjunto de ajuste fino y validación.
5. **Histograma de Salida:**
   - Gráfico de barras horizontal con las 7 patologías de HAM10000 (`MEL, NV, BCC, AKIEC, BKL, DF, VASC`), destacando la clase predicha con barra sólida y las restantes con trazo suave.

---

### Formulación Matemática en Texto (Bloque 3)

1. **Tokenización Espacial:**
   Para una resolución de $H = W = 224$ con tamaño de parche $P = 14$, el número de parches es $N = \frac{HW}{P^2} = 256$. La secuencia de entrada al Transformer incorpora el token de clasificación aprendible $\mathbf{z}_{[\text{CLS}]}$:
   $$\mathbf{z}_0 = \left[ \mathbf{z}_{[\text{CLS}]}; \, \mathbf{x}_p^1 \mathbf{E}; \, \mathbf{x}_p^2 \mathbf{E}; \, \dots; \, \mathbf{x}_p^N \mathbf{E} \right] + \mathbf{E}_{\text{pos}}$$
   donde $\mathbf{E} \in \mathbb{R}^{(P^2 C) \times D}$ es la matriz de proyección y $\mathbf{E}_{\text{pos}} \in \mathbb{R}^{(N+1) \times D}$ son las incrustaciones de posición con dimensión latente $D = 768$.

2. **Auto-Atención Multi-Cabeza ($\text{MSA}$) en ViT-B/14 ($L=12$ bloques):**
   En cada capa $\ell \in \{1, \dots, 12\}$, la auto-atención evalúa las dependencias espaciales de largo alcance sobre la lesión:
   $$\mathbf{Q} = \mathbf{z}_{\ell-1} \mathbf{W}_Q, \quad \mathbf{K} = \mathbf{z}_{\ell-1} \mathbf{W}_K, \quad \mathbf{V} = \mathbf{z}_{\ell-1} \mathbf{W}_V$$
   $$\text{Attention}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \text{Softmax}\left(\frac{\mathbf{Q} \mathbf{K}^\top}{\sqrt{d_k}}\right) \mathbf{V}$$

3. **Calibración Post-Hoc por Escalamiento de Temperatura:**
   Las redes profundas tienden a presentar sobre-confianza en sus predicciones. La cabeza lineal genera logits $\mathbf{s} \in \mathbb{R}^7$, los cuales se suavizan mediante el parámetro escalar $T > 0$ ajustado sobre el conjunto de validación para minimizar el error de calibración esperado ($\text{ECE}$):
   $$P(y = c \mid \tilde{x}) = \frac{\exp(s_c / T)}{\sum_{j=1}^7 \exp(s_j / T)}, \qquad c \in \{\text{MEL, NV, BCC, AKIEC, BKL, DF, VASC}\}$$
   Con $T = 1.42$, el ECE del modelo se reduce a **$1.9\,\%$**, garantizando que la probabilidad asignada refleje con fidelidad matemática el riesgo clínico observado.

---

## 5. Pipeline Completo Integrado por Bloques (End-to-End)

El macro-diagrama panorámico articula los tres bloques de izquierda a derecha en un único flujo metodológico secuencial:

```
    ┌───────────────────────────┐         ┌───────────────────────────┐         ┌───────────────────────────┐
    │         BLOQUE 1          │         │         BLOQUE 2          │         │         BLOQUE 3          │
    │     Segmentación SSL      │         │   Transformación Tonal    │         │     Clasificador SSL      │
    │       (Teacher 026)       │         │      (Acople L*, m)       │         │        (ViT-B/14)         │
    └─────────────┬─────────────┘         └─────────────┬─────────────┘         └─────────────┬─────────────┘
                  │                                     │                                     │
Imagen x ─────────┼────────────────────────────────────>│                                     │
                  │ Máscara M                           │ Imagen Acoplada x̃                   │
                  └────────────────────────────────────>│────────────────────────────────────>│──> P(y | x̃)
```

1. **Paso 1 (Aislamiento Anatómico):** La imagen original $x$ entra al Bloque 1. Teacher 026 ejecuta el filtrado de pelo y la segmentación semisupervisada guiada por superpíxeles y EMA, entregando la máscara binaria anatómica $M$.
2. **Paso 2 (Invariancia al Fototipo):** El Bloque 2 toma conjuntamente la imagen $x$ y la máscara $M$. Realiza la partición de dominios y modula la piel periférica en $L^*$ amortiguando la lesión con $m = 0.8609$, entregando la imagen normalizada $\tilde{x}$.
3. **Paso 3 (Diagnóstico Oncológico Equitativo):** La imagen $\tilde{x}$ entra al Bloque 3. El encoder ViT-B/14 extrae los descriptores latentes de melanoma libres de sesgo tonal o artefactos pilosos, y la cabeza lineal calibrada emite las probabilidades diagnósticas sobre las 7 patologías.

---

## 6. Especificación de Estilo para el Diseño en Vectorial (Figma / Illustrator / Inkscape)

Para armar las figuras en tu herramienta de diseño vectorial con máxima fidelidad:

### 1. Paleta de Colores Hexadecimales:
* **Fondo General del Lienzo:** `#FFFFFF` (Blanco puro).
* **Contenedor Prior Multiescala (Bloque 1 - Caja A):** Relleno `#EAF5EC`, Borde `#9BC4A5` (Verde salvia suave).
* **Contenedor EMA Teacher (Bloque 1 - Caja B):** Relleno `#EBF2F7`, Borde `#8FA8BF` (Azul sereno).
* **Contenedor Fusión Adaptativa (Bloque 1 - Caja C):** Relleno `#F5EFF7`, Borde `#B89EBC` (Púrpura suave).
* **Contenedor Transformación Tonal (Bloque 2):** Relleno `#FFF9F5`, Borde `#BE9B7B` (Cappuccino tan).
* **Contenedor Clasificador ViT (Bloque 3):** Relleno `#FAF5F0`, Borde `#A35C5A` (Vino tinto cálido).
* **Texto Primario y Títulos:** `#302B27` (Café muy oscuro, nunca negro puro `#000000`).
* **Conectores y Flechas:** `#65564B` con grosor de línea de `1.5 pt` y cabezas de flecha redondeadas.

### 2. Parámetros Geométricos y Convenciones de Trazo:
* **Módulos Entrenables (`[Trainable]`):** Trazo continuo (*solid stroke*), grosor `1.2 pt`.
* **Módulos Congelados (`[Frozen]`):** Trazo discontinuo (*dashed stroke*, p. ej., guión `4 px`, espacio `3 px`), grosor `1.0 pt`.
* **Radio de Curvatura de Esquinas (*Corner Radius*):** `12 px` para contenedores macro; `6 px` para cajas internas.
* **Perspectiva Isométrica de Tensores 3D:**
  * Ángulo de proyección: $30^\circ$.
  * Profundidad de cara superior y lateral: `15 px`.
  * Sombreado: cara frontal tono base, cara superior $+15\,\%$ luminosidad, cara lateral $-15\,\%$ luminosidad.

### 3. Tipografía:
* **Familia:** *Times New Roman* (o *Nimbus Roman*).
* **Tamaños:**
  * Títulos de bloque: `12 pt`, Negrita.
  * Nombres de módulos: `10 pt`, Negrita.
  * Etiquetas de variables ($x$, $M$, $\tilde{x}$, $q(x)$, $p(x)$): `10 pt`, Cursiva matemática.
  * Dimensiones de tensores o anotaciones secundarias ($224\times 224$): `8.5 pt`, Regular.
