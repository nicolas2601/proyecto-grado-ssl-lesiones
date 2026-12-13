#!/usr/bin/env python3
"""Transformacion tonal con el acople lesion-piel corregido. BLOQUE 2 (v2).

Artefacto del **bloque de tono** de la arquitectura por bloques. Su salida son
imagenes; su contrato con el bloque siguiente esta en
`CONTRATO-BLOQUE-TONO-20261108.md`. **No** contiene nada del clasificador y
**no** se valida contra macro-F1: se valida contra el plano de pixeles.

CAMBIOS DE V2 (CIERRE QA CPU, 2026-11-08)
=========================================
1. **Declaracion explicita de modificacion de lesion (`contrato_conservacion_lesion`)**:
   Con `m_acople > 0` (`0,8609` en `source_fit`, `0,8352` en `pad_adapt`), los
   pixeles de la lesion SI se desplazan para preservar el contraste lesion-piel.
   Esto cambia el contrato original de "lesion intacta" (`m = 0`) y queda
   registrado por fila (`lesion_modificada`, `fraccion_px_lesion_modificados_8bit`).
2. **Dosis por pixel `D_c` y cambio entre medianas `A_c` separados**:
   Para cada canal `c in {L, a, b}` y region `R in {piel, lesion}` se reportan:
   - `D_{c}_{R}`: media sobre `p in R` de `|c_despues(p) - c_antes(p)|`
   - `A_{c}_{R}`: `|mediana_{p in R} c_despues(p) - mediana_{p in R} c_antes(p)|`
   - cambios firmados medio y mediano, y denominadores exactos `n_px_piel`,
     `n_px_lesion` (nunca cero inventado si una region esta vacia).
3. **Recorrido completo a dosis cero (`deshabilitar_cortocircuito=True`)**:
   Para el control `T0` de integracion, `ita_delta = 0.0` con
   `deshabilitar_cortocircuito=True` NO retorna temprano en `delta_b == 0`:
   ejecuta `sRGB -> Lab -> lab_objetivo -> lab_to_srgb -> mezcla sRGB con w ->
   srgb_to_lab` y registra `recorrido_completo_ejecutado = True`.
4. **Reparametrizacion directa en `delta_b`**:
   Se expone `sample_delta_b` (`U(-12.5, +12.5)`) junto a `sample_ita_delta`
   (`delta_b = 0.50 * ita_delta`, `delta_L = -0.24 * delta_b`), byte-identica.

NADA DE ESTE ARCHIVO MODIFICA `tone_augment_lab.py`. Importa sus piezas puras y
le delega el gate de elegibilidad: la decision de aplicar o abstenerse la toma
el modulo congelado, no este codigo.
"""

import numpy as np

from dermssl.fitzpatrick import srgb_to_lab
from dermssl.tone_augment_lab import (
    B_PER_ITA_DEGREE,
    DEFAULT_FEATHER_SIGMA,
    L_PER_ITA_DEGREE,
    MAX_ABS_ITA_DELTA,
    _blend_weight,
    _skin_selector,
    augment_skin_tone,
    lab_to_srgb,
    sample_ita_delta,
)

VERSION_ARTEFACTO = "tono_acople_corregido_v2_20261108"

# Acople medido en el plano de recorte 224 sobre la muestra congelada
# `d12f2ef85c6f9592`, n = 1.916. Evidencia: salidas/P4-acople-espacial-v2.json,
# clave `pendiente_C1.usada_plano_de_recorte_P1b`.
ACOPLE_MEDIDO = {"source_fit": 0.8609, "pad_adapt": 0.8352}

# Direccion espectral del modulo, derivada y no escrita a mano.
KL_MODULO = -L_PER_ITA_DEGREE / B_PER_ITA_DEGREE      # -0,24
KA_MODULO = 0.0
MAX_ABS_DELTA_B = MAX_ABS_ITA_DELTA * B_PER_ITA_DEGREE  # 12,5

TOL_GAMUT = 0.01          # igual que P4b/P8: tolerancia del viaje de ida y vuelta
TOL_ESCAPE_PCT = 1.0      # umbral de la atenuacion opcional
REJILLA_MARGEN = tuple(float(g) for g in range(1, 36))


def sample_delta_b(seed, step, image_sha256, max_abs_delta_b=MAX_ABS_DELTA_B):
    """Sorteo directo de `delta_b` en CIELAB, identico a `0.50 * sample_ita_delta`."""
    max_abs_ita = float(max_abs_delta_b) / B_PER_ITA_DEGREE
    return B_PER_ITA_DEGREE * sample_ita_delta(
        seed, step, image_sha256, max_abs=max_abs_ita
    )


def peso_espacial(alpha, m):
    """`w = alpha + (1-alpha)*m`. Con m = 0 es exactamente el peso del modulo."""
    return alpha + (1.0 - alpha) * m


def lab_objetivo(lab, w, delta_b, kL=KL_MODULO, ka=KA_MODULO):
    """El Lab PEDIDO. L* se recorta a [0,100]; a*/b* no tienen tope en Lab."""
    out = lab.copy()
    out[..., 0] = np.clip(lab[..., 0] + kL * delta_b * w, 0.0, 100.0)
    out[..., 1] = lab[..., 1] + ka * delta_b * w
    out[..., 2] = lab[..., 2] + delta_b * w
    return out


def escape_de_gamut(objetivo):
    """Fraccion por pixel del Lab pedido que NO sobrevive el viaje a sRGB."""
    srgb = np.clip(lab_to_srgb(objetivo), 0.0, 1.0)
    return np.abs(srgb_to_lab(srgb) - objetivo).max(axis=-1)


def margen_de_dosis(lab, w, skin, signo, rejilla=REJILLA_MARGEN):
    """Mayor dosis en grados cuyo escape en piel queda bajo `TOL_ESCAPE_PCT`."""
    margen = 0.0
    for grados in rejilla:
        err = escape_de_gamut(lab_objetivo(lab, w, signo * grados * B_PER_ITA_DEGREE))
        if 100.0 * float((err[skin] > TOL_GAMUT).mean()) > TOL_ESCAPE_PCT:
            break
        margen = grados
    return margen


def _metricas_region_lab(lab_antes, lab_despues, mask, prefijo):
    """Calcula D_c (media de |cambio| por pixel), A_c (|cambio de medianas|) y firmados."""
    n_px = int(mask.sum())
    out = {f"n_px_{prefijo}": n_px}
    if n_px == 0:
        for ch in ("L", "a", "b"):
            out[f"D_{ch}_{prefijo}"] = None
            out[f"A_{ch}_{prefijo}"] = None
            out[f"delta_{ch}_{prefijo}_medio_firmado"] = None
            out[f"delta_{ch}_{prefijo}_mediano_realizado"] = None
        return out
    for idx, ch in ((0, "L"), (1, "a"), (2, "b")):
        antes = lab_antes[..., idx][mask]
        despues = lab_despues[..., idx][mask]
        dif = despues - antes
        med_dif = float(np.median(despues) - np.median(antes))
        out[f"D_{ch}_{prefijo}"] = float(np.abs(dif).mean())
        out[f"A_{ch}_{prefijo}"] = abs(med_dif)
        out[f"delta_{ch}_{prefijo}_medio_firmado"] = float(dif.mean())
        out[f"delta_{ch}_{prefijo}_mediano_realizado"] = med_dif
    return out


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
    """Desplaza el tono de la piel Y de la lesion, con el acople medido.

    Devuelve `(imagen, registro)` con la misma forma que
    `tone_augment_lab.augment_skin_tone`, mas los campos propios del acople,
    las dosis por pixel `D_c`, las diferencias entre medianas `A_c`, el estado
    de modificacion de la lesion y la trazabilidad del recorrido completo `T0`.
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
        "m_acople": float(m_acople),
        "kL": KL_MODULO,
        "ka": KA_MODULO,
        "acople_corregido": True,
        "atenuar_por_margen": bool(atenuar_por_margen),
        "cortocircuito_deshabilitado": bool(deshabilitar_cortocircuito),
        "contrato_conservacion_lesion": contrato_lesion,
    }

    # Si el modulo se abstuvo por mascara degenerada o piel insuficiente, su
    # decision manda siempre. Si la dosis era cero, solo retorna temprano
    # cuando `deshabilitar_cortocircuito` es False; en T0 (`True`) recorre todo
    # el camino sRGB -> Lab -> sRGB + mezcla sRGB + medicion en Lab.
    if not registro.get("applied"):
        registro["recorrido_completo_ejecutado"] = False
        registro["lesion_modificada"] = False
        return base, registro

    if not deshabilitar_cortocircuito and registro.get("delta_b_realized", 0.0) == 0.0:
        registro["recorrido_completo_ejecutado"] = False
        registro["lesion_modificada"] = False
        return base, registro

    aplicada = float(np.clip(ita_delta, -max_abs_ita_delta, max_abs_ita_delta))
    lesion_bin = np.asarray(lesion_mask, dtype=bool)
    skin = _skin_selector(lesion_bin, None if valid_fov is None else valid_fov)
    alpha = _blend_weight(skin, lesion_bin, feather_sigma)
    w = peso_espacial(alpha, m_acople)
    lab = srgb_to_lab(img)

    if atenuar_por_margen and aplicada != 0.0:
        signo = 1.0 if aplicada >= 0 else -1.0
        margen = margen_de_dosis(lab, w, skin, signo)
        registro["margen_grados"] = margen
        if margen < abs(aplicada):
            aplicada = signo * margen
            registro["dosis_atenuada"] = True
    registro.setdefault("dosis_atenuada", False)

    delta_b = aplicada * B_PER_ITA_DEGREE

    # MEZCLA EN sRGB, fiel al modulo.
    objetivo_campo = lab_objetivo(lab, 1.0, delta_b)
    desplazado = np.clip(lab_to_srgb(objetivo_campo), 0.0, 1.0)
    peso = w[..., None]
    salida = peso * desplazado + (1.0 - peso) * img
    if m_acople == 0.0 and not deshabilitar_cortocircuito:
        salida = np.where(lesion_bin[..., None], img, salida)

    vuelta = srgb_to_lab(salida)
    err = escape_de_gamut(objetivo_campo)
    err_pesado = escape_de_gamut(lab_objetivo(lab, w, delta_b))

    # Comparacion en 8 bits (lo que realmente recibe el encoder tras serializar)
    ocho_in = np.clip(np.rint(np.asarray(img) * 255.0), 0, 255).astype(np.int16)
    ocho_out = np.clip(np.rint(np.asarray(salida) * 255.0), 0, 255).astype(np.int16)
    dif_8bit = np.abs(ocho_out - ocho_in).max(axis=-1)
    mod_piel_8bit = float((dif_8bit[skin] > 0).mean()) if skin.any() else None
    mod_les_8bit = float((dif_8bit[lesion_bin] > 0).mean()) if lesion_bin.any() else None
    lesion_modificada = bool(
        lesion_bin.any() and float(np.abs(salida[lesion_bin] - img[lesion_bin]).max()) > 1e-7
    )

    # Clipping interno en shifted vs saturacion observada en 8 bits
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
        "delta_b_pedido": delta_b,
        "delta_l_pedido": KL_MODULO * delta_b,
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
        "w_minimo": float(w.min()),
        "w_maximo": float(w.max()),
    })
    return salida, registro
