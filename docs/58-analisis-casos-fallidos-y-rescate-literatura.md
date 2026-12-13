# Analysis of Edge-Case Failures and Literature-Guided Mitigations in Unsupervised & Weakly-Supervised Skin Lesion Segmentation

> Nota de trazabilidad (2026-10-24): consultar el addendum al final antes de interpretar las cifras de Run008, la baseline de 158 o la taxonomía como evidencia confirmatoria.

## 1. Executive Context & Benchmark Integrity

In Run 008 on the full **ISIC 2018 Task 1** benchmark ($N = 2,594$ test images), the TiSage-SLIC framework achieved:
- **Mean Dice:** $0.7904$ ($95\%$ CI: $[0.7824, 0.7983]$)
- **Median Dice:** $0.8659$
- **Specificity:** $95.77\%$
- **HD95:** $302.06\text{ px}$ (median $108.05\text{ px}$)
- **High-Performance Cohort ($\text{Dice} \ge 0.70$):** $2,055\text{ cases } (79.22\%)$
- **Absolute Failure Cohort ($\text{Dice} = 0.0$):** $32\text{ cases } (1.23\%)$

> **Aclaración de procedencia (2026-10-24):** "TiSage-SLIC framework" se conserva como etiqueta histórica de este borrador; la evidencia revisada no acredita que Run008 reproduzca TiSage ni atribuye estos resultados a una reproducción de ese método. Los resultados se preservan como reporte histórico de Run008 en [`evaluation_report_run008.json`](../resultados/preparacion_v8/evaluation_report_run008.json) (SHA-256 `c8226b689471ecc11609124c85e85383ea88f48485a370437d518ce16ffe046e`) y [`cases_run008.jsonl`](../resultados/preparacion_v8/cases_run008.jsonl) (SHA-256 `b644cde8d94b65a0ce47bc1ca9e8d23006bc2fa61ebec77e6a507db664989913`). Esos artefactos no acreditan independencia por paciente ni evaluación clínica. Consultar el [informe final de Pau (T-002)](../../CodexCoordination/results/T-002-metodos/INFORME-METODOS-Y-CAMBIOS.md); para el seguimiento editorial, véase [revisión final de Maestro T-002](../../CodexCoordination/results/T-002-revision-Maestro.md).

Under strict CRISP-ML(Q) principles and evaluation hygiene, these 32 cases are not pruned or discarded. An exhaustive post-hoc diagnosis on native-resolution geometry categorizes the underlying physical and architectural mechanisms that trigger complete model abstention or omission.

> **Alcance de la frase "exhaustive post-hoc diagnosis":** se conserva como redacción histórica, pero el informe final T-002 no acredita una clasificación exhaustiva. La tabla siguiente es una propuesta post hoc y no demuestra cobertura completa ni grupos mutuamente excluyentes; véase la [revisión final de Maestro T-002](../../CodexCoordination/results/T-002-revision-Maestro.md).

---

## 2. Taxonomy of the 32 Zero-Dice Cases

| Failure Category | Count | Example Case IDs | Primary Physical Mechanism | Current Pipeline Bottleneck |
| :--- | :---: | :--- | :--- | :--- |
| **Severe Hair Occlusion** | 9 | `ISIC_0012464` (66.0% hair)<br>`ISIC_0003056` (32.8% hair)<br>`ISIC_0012179` (28.3% hair)<br>`ISIC_0012941` (23.3% hair) | Dense follicular mesh covers $>18\%$ of the field of view; dark hair strands break spatial continuity. | Morphological Black-Hat + inpainting blurs the underlying lesion pattern when hair density exceeds $20\%$, causing superpixel over-segmentation. |
| **Micro-Lesions** | 4 | `ISIC_0013527` (0.55% GT)<br>`ISIC_0012179` (0.61% GT)<br>`ISIC_0013863` (0.89% GT)<br>`ISIC_0012966` (1.20% GT) | Lesion area $<2.0\%$ of total frame; tiny focal spot surrounded by normal skin. | Downsampling in Vision Transformer / CNN backbones ($14\times 14$ or $16\times 16$ patches) smooths out small focal activations; post-hoc component cleaning filters them as noise. |
| **Macro-Lesions / Full Coverage** | 1 | `ISIC_0010323` (90.97% GT) | Lesion covers virtually the entire dermoscopic aperture ($>80\%$). Healthy skin background is virtually absent. | Field-of-view vignette suppression and Otsu thresholding assume foreground/background contrast; when background is absent, variance collapses. |
| **Low Contrast & Peripheral Clipping** | 18 | `ISIC_0000182`<br>`ISIC_0000218`<br>`ISIC_0000279`<br>`ISIC_0002885` | Hypopigmented / amelanotic lesion with diffuse, ill-defined boundaries or proximity to dermatoscope vignette. | SLIC superpixel color distance ($\Delta E_{\text{Lab}}$) between lesion and perilesional skin is within normal sensor noise thresholds ($\Delta E < 3.5$). |

> **Alcance de estos conteos:** 9/4/1/18 no es una partición exhaustiva ni disjunta: `ISIC_0012179` figura tanto en vello como en microlesiones. La propuesta queda pendiente de adjudicación multietiqueta o exclusiva y de cobertura completa. No se excluyen casos del denominador ni se inventan asignaciones; criterio y observación constan en la [revisión final de Maestro T-002](../../CodexCoordination/results/T-002-revision-Maestro.md).

---

## 3. Literature-Guided Rescue Strategies

### A. Severe Hair Occlusion ($\ge 20\%$ Hair Coverage)
* **Literature Benchmark:** 
  - *DullRazor++* (Lee et al.) & *Hair-GAN / CycleGAN-based De-hairing* (Huang et al., 2021; Abbas et al., 2022).
  - Multi-scale directional morphological closing with steered Gabor/Frangi line filters.
* **Mechanism:** Rather than applying isotropic structural elements that degrade lesion border morphology, directional morphological operators trace elongated keratin structures. For dense coverage, patch-based GAN inpainting conditioned on artifact masks reconstructs dermoscopic textures without attenuating lesion border gradients.
* **Tradeoff:** Generative inpainting carries the risk of introducing synthetic hallucinated textures; however, for segmentation mask generation, preserving global topological boundaries outweighs fine textural fidelity.

### B. Micro-Lesions ($< 2\%$ of Aperture)
* **Literature Benchmark:** 
  - *FCOS / RetinaNet Coarse-to-Fine Patch Cropping* (Bi et al., 2020; Wang et al., 2022).
  - *Boundary-Weighted Loss & Focal Frequency Pyramid* (Ma et al., 2023).
* **Mechanism:** ViT-based patch pooling ($16\times 16$ or $14\times 14$) irreversibly compresses a lesion occupying only $10\times 10$ pixels. A two-stage hierarchical inference (coarse detector finding candidate ROI coordinates, followed by high-resolution $224\times 224$ zoom-in on the patch) resolves spatial quantization loss.
* **Tradeoff:** Adds a secondary inference pass for images flagging potential micro-components, increasing inference runtime per image by $\sim 15\%$.

### C. Amelanotic / Hypopigmented & Low-Contrast Lesions
* **Literature Benchmark:** 
  - *Multi-Color Space Fusion (RGB + HSV + CIELab)* (Goyal et al., 2020).
  - *Reverse Attention & Boundary Preservation Networks (BASNet, PraNet)* (Qin et al., 2021).
* **Mechanism:** Hypopigmented lesions lack melanin differential in RGB luminance, but exhibit distinct vascularization or erythema in the $a^*$ channel (green-red opponent) and HSV Saturation ($S$). Expanding superpixel clustering metrics to include saturation variance captures peripheral vascular flares.
* **Tradeoff:** Increases sensitivity to peripheral erythema or lighting gradients; requires robust peripheral dermatoscope ring masking.

---

## 4. Engineering Impact Matrix for Thesis Defense

> **Lectura del diagrama:** representa las categorías históricas propuestas arriba; las cuatro ramas no deben leerse como una partición disjunta ni exhaustiva de los 32 casos. La repetición de `ISIC_0012179` y el estado pendiente de adjudicación se documentan en la aclaración de taxonomía y en la [revisión final de Maestro T-002](../../CodexCoordination/results/T-002-revision-Maestro.md).

```
                        ┌────────────────────────────────────────────────────────┐
                        │       32 Failed Cases (Dice = 0, 1.23% of 2,594)       │
                        └──────────────────────────┬─────────────────────────────┘
                                                   │
         ┌─────────────────────────┬───────────────┴───────────────┬─────────────────────────┐
         ▼                         ▼                               ▼                         ▼
  9 Hair Occluded           4 Micro-Lesions                 1 Macro-Lesion           18 Low-Contrast / Vignette
  (Hair > 18%)              (Area < 2%)                     (Area > 90%)             (Diff < 3.5 ΔE Lab)
         │                         │                               │                         │
         ▼                         ▼                               ▼                         ▼
  Directional Filter/       Coarse-to-Fine Zoom             Variance-Aware           Multi-channel Saturation
  Multi-scale Inpainting    Patch Refinement                Aperture Exemption       & Reverse Attention Prior
```

1. **Current Status in Project:**
   With Run 008, our TiSage-SLIC method eliminated $79.7\%$ of baseline zero cases ($32$ vs $158$). The remaining $1.23\%$ represent textbook extreme corner cases documented across international medical benchmark challenges (ISIC / PH2).

   > **Aclaración sobre esta afirmación histórica:** el informe final T-002 identifica Run007 como referencia pareada del launcher Run008; no acredita una baseline SLED de 158 casos. La atribución `.005`/158 sigue pendiente de cotejar su artefacto exacto y hash, separada de Run007/Run008. No presentar 32/158 ni 79,7% como ablación controlada o mejora causal de SLIC. Véase el [informe final de Pau (T-002)](../../CodexCoordination/results/T-002-metodos/INFORME-METODOS-Y-CAMBIOS.md) y la [síntesis final T-002](../../CodexCoordination/results/T-002-metodos/SINTESIS-REVISIONES-Y-RESOLUCION.md).
2. **Recommendation for Academic Reporting:**
   Present these 32 cases transparently in the thesis as an **Ablation of Physical Corner Cases**. This establishes clinical rigor: demonstrating exactly where unsupervised vision priors encounter biological limits without resorting to artificial sample exclusion.

   > **Límite de interpretación:** "Ablation of Physical Corner Cases" permanece como recomendación histórica, no como ablación ejecutada o acreditada. El conteo descriptivo de 32 casos no demuestra por sí solo rigor clínico ni independencia por paciente; no cambia el denominador ni los resultados. Para el alcance de evidencia, consultar el [informe final de Pau (T-002)](../../CodexCoordination/results/T-002-metodos/INFORME-METODOS-Y-CAMBIOS.md).


## Addendum de trazabilidad y límites de interpretación — 2026-10-24

Esta nota conserva el análisis previo como registro y precisa el alcance de sus cifras y categorías. La revisión de fidelidad y del evaluador pareado está documentada en los informes de coordinación T-002 `REVISION-1-FIDELIDAD.md` y `PROPUESTA-EVALUADOR-PAIRED-BOOTSTRAP-REV2.md`.

- El archivo local `resultados/preparacion_v8/cases_run008.jsonl` (SHA-256 `b644cde8d94b65a0ce47bc1ca9e8d23006bc2fa61ebec77e6a507db664989913`) contiene 2.594 registros con estado `ok`, de los cuales 32 tienen Dice igual a cero. Son conteos descriptivos por imagen de ese artefacto; por sí solos no acreditan independencia por paciente ni evaluación clínica.
- La afirmación histórica de que Run008 redujo de 158 a 32 los casos con Dice cero, el 79,7% derivado y su atribución a una baseline SLED no quedan acreditados. Según la revisión T-002, el launcher de Run008 usa Run007 como referencia pareada, no una baseline SLED de 158. La atribución de `.005`/158 queda pendiente hasta cotejar el artefacto exacto y su hash; se mantiene separada de Run007/Run008. No presentar 32/158 ni el 79,7% como ablación controlada o mejora causal atribuible a SLIC.
- Los conteos 9/4/1/18 son una propuesta de taxonomía post hoc, no una partición exhaustiva y disjunta: `ISIC_0012179` figura tanto en vello como en microlesiones. Quedan pendientes la adjudicación multietiqueta o exclusiva y la cobertura completa. No excluir casos del denominador ni inventar asignaciones.
- TiSage es una inspiración; lo descrito para la operación local se denomina “refinamiento SLIC local” y no acredita reproducción fiel. Los valores p históricos y los indicadores genéricos de mejora tampoco son inferencia confirmatoria. La revisión/corrección del evaluador permanece en T-002; no se declara corregido el código ni se cambian resultados históricos.
