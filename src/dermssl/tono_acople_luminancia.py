#!/usr/bin/env python3
"""Operador tonal corregido al eje dominado por LUMINANCIA. BLOQUE 2 (v3-lum).

POR QUE EXISTE, con la cifra que lo motiva
==========================================
`tono_acople_corregido.py` implementa la geometria de Corbin & Marques:
`dL* = -0,24*db*`, `da* = 0`, `db* = 0,50*ita_delta`. El 94,6 % de su energia
esta en `b*`. Medido sobre los 656 casos de DDI
(`causa-fisica-ddi-20261109.json`), esa geometria entrega, a dosis nominal de
25 grados:

    FST I-II    15,0 grados de ITA
    FST III-IV  10,4
    FST V-VI     3,6        <- el grupo que la intervencion debia beneficiar

La causa es analitica, no empirica. Con `ITA = arctan((L*-50)/b*)`:

    d(ITA)/d(b*) = -(L*-50) / ((L*-50)^2 + b*^2)

El numerador se anula cuando `L* -> 50`, y la banda FST V-VI de DDI tiene ITA
natural -4,02 grados, o sea `L* ~ 50`. **Mover `b*` no mueve el fototipo de la
piel oscura.** El tratamiento se aplicaba a la piel clara y no llegaba a la
oscura; de ahi que la brecha se ampliara en vez de cerrarse.

QUE CAMBIA, Y ES UN SOLO FACTOR
===============================
Solo la DIRECCION del desplazamiento en Lab. Todo lo demas es identico y se
importa de `tono_acople_corregido`, no se reimplementa: el gate de
elegibilidad (que sigue delegado al modulo congelado `tone_augment_lab`), la
mascara del teacher 026, el acople espacial `w(x) = alpha + (1-alpha)*m` con
`ACOPLE_MEDIDO`, el sorteo de dosis por hash, la mezcla en sRGB, la
serializacion a 8 bits y toda la telemetria.

    corregido (b*)   dL* = -0,24*db*,  da* = 0,  db* = 0,50*ita_delta
    luminancia       dL* = -0,40*ita_delta,  da* = 0,  db* = 0

ESCALA LINEAL ANCLADA, NO DESPEJE POR `b*` INDIVIDUAL
=====================================================
Se podria despejar `dL*` para entregar un `dITA` exacto por imagen invirtiendo
el arctan. **No se hace**, y es deliberado: en imagenes con `b* <= 0` o
cercano a cero el despeje explota. No es hipotetico: `ISIC_3111635` tiene
`b*_piel = -6,78` y un ITA de -80,09 grados, fuera del dominio donde el ITA
significa algo, y `PAT_1065_275_136` cruza `b*` por cero bajo el operador
viejo (10,22 -> -1,55), con el ITA saltando de +51,53 a -84,33.

En cambio se usa una escala LINEAL en `L*`, constante y la misma para todas
las imagenes: `L_PER_ITA_DEGREE_LUM = 0,40`, o sea `dL*_max = 10,0` a la dosis
tope de 25 grados. Verificado antes de entrenar
(`verificacion-dosis-luminancia-20261109.json`), sobre los mismos 656 casos:

    | banda      | dITA entregado | geometria vieja |
    | FST I-II   | 25,07          | 15,0            |
    | FST III-IV | 21,87          | 10,4            |
    | FST V-VI   | 20,96          |  3,6            |
    | dispersion |  1,20x         |  4,17x          |

Es decir: la dosis pasa de variar 4,17x entre bandas a variar 1,20x. **Esa
uniformidad es el objetivo del cambio**, no el valor absoluto.

PISO DE LUMINOSIDAD `L* >= 28`
==============================
Guarda clinica adicional a la de gamut: oscurecer no puede hundir la piel por
debajo de `L* = 28`, medido sobre el percentil 5 de los pixeles de piel. Se
integra en el mismo `margen_de_dosis`, que ahora corta por el primero de los
dos limites. Verificado en el pool de entrenamiento (n = 220 de
`muestra-fija.json`): ata en el 6,1 % de `source_fit` y el 9,0 % de
`pad_adapt`, con dosis retenida mediana 1,00. No se come la dosis.

CONVENCION DE SIGNO: HEREDADA A PROPOSITO
=========================================
`ita_delta > 0` OSCURECE, igual que en `tono_acople_corregido`. En los dos
modulos el nombre del parametro engaña (un `ita_delta` positivo BAJA el ITA),
y eso esta documentado como defecto de nomenclatura. Se hereda igual porque el
contraste contra `V10_C1M` tiene que aislar UN factor: con la misma convencion,
la misma imagen en el mismo paso recibe la misma MAGNITUD y la misma DIRECCION
(mas clara o mas oscura) en los dos brazos, y lo unico que cambia es el eje.
Invertir el signo aqui habria metido un segundo factor.

NADA DE ESTE ARCHIVO MODIFICA `tone_augment_lab.py` NI
`tono_acople_corregido.py`. Los importa.
"""

import numpy as np

from dermssl.fitzpatrick import srgb_to_lab
from dermssl.tone_augment_lab import (
    DEFAULT_FEATHER_SIGMA,
    MAX_ABS_ITA_DELTA,
    _blend_weight,
    _skin_selector,
    augment_skin_tone,
    lab_to_srgb,
    sample_ita_delta,  # noqa: F401  (re-exportado: el sorteo no cambia)
)
from tono_acople_corregido import (
    ACOPLE_MEDIDO,  # noqa: F401  (re-exportado: el acople no cambia)
    REJILLA_MARGEN,
    TOL_ESCAPE_PCT,
    TOL_GAMUT,
    _metricas_region_lab,
    escape_de_gamut,
    peso_espacial,
)

VERSION_ARTEFACTO = "tono_acople_luminancia_v1_20261109"

# Escala lineal anclada: 25 grados nominales -> 10,0 unidades de L*.
# El signo negativo hereda la convencion del modulo viejo: ita_delta > 0 oscurece.
L_PER_ITA_DEGREE_LUM = 0.40
KL_LUM = -L_PER_ITA_DEGREE_LUM
KA_LUM = 0.0
KB_LUM = 0.0

# Piso clinico de luminosidad y el percentil sobre el que se evalua.
PISO_L = 28.0
PCTL_PISO = 5.0


def lab_objetivo_lum(lab, w, delta_ita, kL=KL_LUM, ka=KA_LUM, kb=KB_LUM):
    """El Lab PEDIDO por la geometria de luminancia. `L*` se recorta a [0,100]."""
    out = lab.copy()
    out[..., 0] = np.clip(lab[..., 0] + kL * delta_ita * w, 0.0, 100.0)
    out[..., 1] = lab[..., 1] + ka * delta_ita * w
    out[..., 2] = lab[..., 2] + kb * delta_ita * w
    return out


def piso_respetado(objetivo, skin):
    """El percentil `PCTL_PISO` de `L*` en la piel sigue por encima del piso."""
    if not skin.any():
        return True
    return float(np.percentile(objetivo[..., 0][skin], PCTL_PISO)) >= PISO_L


def margen_de_dosis_lum(lab, w, skin, signo, rejilla=REJILLA_MARGEN):
    """Mayor dosis en grados que respeta a la vez el gamut y el piso de `L*`.

    Corta por el PRIMERO de los dos limites. Misma estructura que
    `tono_acople_corregido.margen_de_dosis`, con la guarda clinica agregada.
    """
    margen = 0.0
    for grados in rejilla:
        objetivo = lab_objetivo_lum(lab, w, signo * grados)
        err = escape_de_gamut(objetivo)
        if 100.0 * float((err[skin] > TOL_GAMUT).mean()) > TOL_ESCAPE_PCT:
            break
        if not piso_respetado(objetivo, skin):
            break
        margen = grados
    return margen


def augment_skin_tone_acoplado(
    img,
    lesion_mask,
    valid_fov=None,
    *,
    ita_delta,
    m_acople,
    feather_sigma=DEFAULT_FEATHER_SIGMA,
    max_abs_ita_delta=MAX_ABS_ITA_DELTA,
    atenuar_por_margen=False,
    deshabilitar_cortocircuito=False,
):
    """Misma firma y mismo contrato de salida que el operador `b*`-dominante.

    La unica diferencia es la direccion Lab del desplazamiento. El gate de
    elegibilidad lo sigue tomando el modulo congelado, asi que `applied` es
    identico brazo a brazo y el contraste queda pareado.
    """
    if not 0.0 <= m_acople <= 1.0:
        raise ValueError(f"m_acople debe estar en [0,1], llego {m_acople!r}")

    base, registro = augment_skin_tone(
        img, lesion_mask, valid_fov,
        ita_delta=ita_delta, feather_sigma=feather_sigma,
        max_abs_ita_delta=max_abs_ita_delta)
    contrato_lesion = "modificada_con_acople_m" if m_acople > 0.0 else "intacta_m_cero"
    registro = {
        **registro,
        "version_artefacto": VERSION_ARTEFACTO,
        "geometria": "luminancia_dominante",
        "m_acople": float(m_acople),
        "kL": KL_LUM,
        "ka": KA_LUM,
        "kb": KB_LUM,
        "L_per_ita_degree": L_PER_ITA_DEGREE_LUM,
        "piso_L": PISO_L,
        "percentil_piso": PCTL_PISO,
        "acople_corregido": True,
        "atenuar_por_margen": bool(atenuar_por_margen),
        "cortocircuito_deshabilitado": bool(deshabilitar_cortocircuito),
        "contrato_conservacion_lesion": contrato_lesion,
    }

    # La abstencion del modulo congelado manda siempre: asi la elegibilidad es
    # la misma que en V10_C1M y el contraste no mezcla dos factores.
    if not registro.get("applied"):
        registro["recorrido_completo_ejecutado"] = False
        registro["lesion_modificada"] = False
        return base, registro

    # El cortocircuito se evalua sobre la dosis PEDIDA, no sobre `delta_b`:
    # en esta geometria `db* = 0` siempre, asi que usar `delta_b_realized`
    # abortaria en todas las vistas. Es el unico punto donde la logica difiere
    # del modulo `b*`, y difiere porque alli `delta_b` ERA la dosis.
    pedida = float(np.clip(ita_delta, -max_abs_ita_delta, max_abs_ita_delta))
    if not deshabilitar_cortocircuito and pedida == 0.0:
        registro["recorrido_completo_ejecutado"] = False
        registro["lesion_modificada"] = False
        return base, registro

    aplicada = pedida
    lesion_bin = np.asarray(lesion_mask, dtype=bool)
    skin = _skin_selector(lesion_bin, None if valid_fov is None else valid_fov)
    alpha = _blend_weight(skin, lesion_bin, feather_sigma)
    w = peso_espacial(alpha, m_acople)
    lab = srgb_to_lab(img)

    if atenuar_por_margen and aplicada != 0.0:
        signo = 1.0 if aplicada >= 0 else -1.0
        margen = margen_de_dosis_lum(lab, w, skin, signo)
        registro["margen_grados"] = margen
        if margen < abs(aplicada):
            aplicada = signo * margen
            registro["dosis_atenuada"] = True
    registro.setdefault("dosis_atenuada", False)

    # MEZCLA EN sRGB, fiel al modulo viejo.
    objetivo_campo = lab_objetivo_lum(lab, 1.0, aplicada)
    desplazado = np.clip(lab_to_srgb(objetivo_campo), 0.0, 1.0)
    peso = w[..., None]
    salida = peso * desplazado + (1.0 - peso) * img
    if m_acople == 0.0 and not deshabilitar_cortocircuito:
        salida = np.where(lesion_bin[..., None], img, salida)

    vuelta = srgb_to_lab(salida)
    err = escape_de_gamut(objetivo_campo)
    err_pesado = escape_de_gamut(lab_objetivo_lum(lab, w, aplicada))

    ocho_in = np.clip(np.rint(np.asarray(img) * 255.0), 0, 255).astype(np.int16)
    ocho_out = np.clip(np.rint(np.asarray(salida) * 255.0), 0, 255).astype(np.int16)
    dif_8bit = np.abs(ocho_out - ocho_in).max(axis=-1)
    mod_piel_8bit = float((dif_8bit[skin] > 0).mean()) if skin.any() else None
    mod_les_8bit = float((dif_8bit[lesion_bin] > 0).mean()) if lesion_bin.any() else None
    lesion_modificada = bool(
        lesion_bin.any() and float(np.abs(salida[lesion_bin] - img[lesion_bin]).max()) > 1e-7
    )

    at_bound = (desplazado <= 0.0) | (desplazado >= 1.0)
    was_at_bound = (img <= 0.0) | (img >= 1.0)
    gamut_clipped_px = int(np.count_nonzero(skin & (at_bound & ~was_at_bound).any(axis=-1)))
    sat_antes = int(((ocho_in == 0) | (ocho_in == 255)).sum())
    sat_despues = int(((ocho_out == 0) | (ocho_out == 255)).sum())

    reg_piel = _metricas_region_lab(lab, vuelta, skin, "piel")
    reg_les = _metricas_region_lab(lab, vuelta, lesion_bin, "lesion")

    registro.update({
        "recorrido_completo_ejecutado": True,
        "ita_delta_acoplado": aplicada,
        "delta_L_pedido": KL_LUM * aplicada,
        "delta_b_pedido": KB_LUM * aplicada,
        "delta_l_pedido": KL_LUM * aplicada,
        "delta_b_realized": reg_piel["delta_b_piel_mediano_realizado"],
        "delta_l_realized": reg_piel["delta_L_piel_mediano_realizado"],
        **reg_piel,
        **reg_les,
        "lesion_modificada": lesion_modificada,
        "fraccion_px_piel_modificados_8bit": mod_piel_8bit,
        "fraccion_px_lesion_modificados_8bit": mod_les_8bit,
        "max_abs_8bit_vs_entrada": int(dif_8bit.max()),
        "gamut_clipped_pixels": gamut_clipped_px,
        "saturacion_8bit_delta_canales": sat_despues - sat_antes,
        "gamut_pct_pixeles_piel": 100.0 * float((err[skin] > TOL_GAMUT).mean()),
        "gamut_pct_pixeles_imagen": 100.0 * float((err > TOL_GAMUT).mean()),
        "gamut_pct_piel_objetivo_pesado":
            100.0 * float((err_pesado[skin] > TOL_GAMUT).mean()),
        "L_p5_piel_despues": (float(np.percentile(vuelta[..., 0][skin], PCTL_PISO))
                              if skin.any() else None),
        "piso_L_respetado": piso_respetado(vuelta, skin),
        "w_minimo": float(w.min()),
        "w_maximo": float(w.max()),
    })
    return salida, registro
