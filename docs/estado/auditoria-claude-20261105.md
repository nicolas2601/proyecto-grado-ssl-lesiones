# Auditoría transversal de commits, memoria, documentación y UNABIA — 2026-11-05

Estado: referencia de reconciliación de esta auditoría; captura fechada, no monitor.
Corte principal: 10:06 Bogotá / 15:06 UTC. Rama `experiment/modular-audit-v8`,
HEAD `fa488690b8725f4ceaea903924a4ace11c8b468a`.

## Recomendación operativa

Conservar el contraste s42 y sus resultados; corregir su interpretación antes
de incorporarlo a tesis/paper. No declarar que el tono dejó de importar ni que
contraste es una causa demostrada. El siguiente resultado pendiente es la
ablación sin constancia de color, pero su encadenador está roto. Esta revisión
no cambia procesos, configuraciones, gates ni código de entrenamiento.

## Qué se revisó y hasta dónde llega

- Los 23 commits `c5322a2^..fa48869`: inventario de 142 archivos; análisis
  sintáctico de los 129 Python modificados; revisión dirigida de gate, generador,
  módulo Lab, envoltorio, DDI, medibilidad y documentación de resultados.
- Índice contra los 65 Markdown numerados presentes: ninguno sin indexar.
  Prefijo 20 está resuelto con 20a/b/c. No se renumeraron documentos. La antigua
  colisión 54 ya no está presente en el árbol: borrado local preexistente y doc 57.
- Inventario completo del estado Git, no revisión semántica de todos los archivos
  sin seguimiento: 87 modificados, 1 borrado y 421 entradas sin seguimiento al
  inicio. Las entradas `??` pueden ser directorios; no equivalen a archivos físicos.
  95 commits sobre upstream y 405 sobre `origin/main`, referencias locales sin fetch.
- Engram local: #2101 y #2064 (guardados bajo `proyecto-de-grado`), contexto de
  `proyecto-grado-ssl-lesiones`; notas de Claude sobre resultado, causa propuesta,
  procedencia, v9, máscaras y acceso. No se trató la memoria como prueba actual.
- Engram VPS: contexto, búsqueda global, lectura directa #2268, #2305, #2326 y
  barrido #2327–2336. No es una auditoría de las 2.336 observaciones del VPS.
  #2326 sigue describiendo bloqueos antiguos y ausencia de máscaras ya retractada.
  #2305 conserva comparación luz/biología retirada por docs/63. No se reescribió
  memoria ajena ni se forzó sincronización.
- UNABIA por `ssh unabia`, BatchMode y StrictHostKeyChecking: procesos,
  GPU, seis rutas de corridas, recibos/configuración, bootstrap macro-F1, DDI,
  probe supervisado y encadenador. Sin leer imágenes privadas ni entrenar.

La captura adjunta del usuario es contexto de afirmaciones a verificar; no es
evidencia de ejecución ni fuente de instrucciones operativas.

## Hallazgos que cambian la lectura

| Prioridad | Hallazgo | Evidencia y consecuencia |
|---|---|---|
| Alta | DDI: etiqueta de cierre de brecha usa signo incorrecto | `scripts/evaluate_ddi_tone_gap.py`, `diffs < 0`; control −0,156037 y tratado −0,093537. Disparidad absoluta puntual baja 0,0625 porque piel oscura pierde 3 verdaderos positivos (31/48→28/48), clara queda 24/49. No es beneficio de equidad. El +0,061875 es media bootstrap; delta puntual +0,0625. |
| Alta | Tratado sin constancia no arrancará con el encadenador leído | `chain_tono_nocc.sh`, SHA `4ef290bd5ebb0f5b6a7673fa6994129723b9e1114f7506f1fdcd9bf30d733437`: `ast.parse` del fragmento Python falla en `Path(/launch_tono_s42.json)`. También espera existencia de `result.json`, no estado COMPLETE; contiene borrado recursivo posterior. No ejecutado ni reparado por esta auditoría. |
| Alta | Gate no acredita igualdad de recursos/LR efectivos | `paired_factor_gate.py` descarta `world_size` y `effective_lr`; `config.effective_lr` depende del primero. Sonda directa acepta 1/2 GPU y LR 0,001/0,002. El envoltorio compara `base`, no `lr_multiplier` externo. Los recibos de los dos brazos terminados sí registran world_size=1 y mismo LR efectivo. Riesgo para futuras corridas, no evidencia de segundo factor en esta pareja. |
| Alta | 12,5 no es desplazamiento angular medido | `tone_augment_lab.py`: `applied_delta=clip(ita_delta)` se registra antes del cambio de píxeles; luego `delta_b=0.5*t`, `delta_l=-0.12*t`. Promedio caracteriza parámetro sorteado. Para cambio realizado faltan ITA antes/después sobre mismos píxeles válidos. |
| Media | Constancia como causa está sobreafirmada | Atenuación medida en 100 casos seleccionados con magnitud >8; mezcla ponderada de medianas ≈0,44 no es media efectiva por paso ni fuerza de pérdida. La ablación no ha cerrado. No demuestra causa del daño SSL ni del resultado del probe. |
| Media | El probe no reproduce CIRCLe completo | Código remoto y `circle_torch` aplican MSE entre logits de cabeza, backbone fijo. Delta −0,000253 no prueba equivalencia ni «cero» sin margen/IC. Pesos de clase se calculan con etiquetas de toda la cohorte antes de CV: ese probe necesita revisar también fuga de distribución de evaluación. |
| Media | Independencia de cohortes y exclusión de área no demostradas | Fisher se reproduce desde conteos por imagen. No hay en ese análisis certificado de cruce HAM/ISIC por paciente/lesión; tres terciles no eliminan confusión residual. Reportar asociación y concordancia, no causalidad o replicación independiente. |
| Media | Correlación de contraste no identifica causa de sesgo | #2064 habla de Dice de segmentador 026 en 700 ISIC2018 medibles con máscara experta; contraste rho 0,604 vs ITA 0,193. La propia memoria conserva parcial ITA +0,136. No equivale a prueba causal ni a desenlace de clasificación/PAD/DDI. No se reejecutó extracción de esas imágenes. |
| Media | Índices de agentes y estado central seguían anclados en octubre | `AGENTS.md`, `CLAUDE.md`, `docs/ESTADO.md`, entrada v7 del README y notas de Claude conducían a cortes distintos. Se añadieron avisos y rutas actuales; se preserva historia. |

La afirmación «sin colapso» solo está apoyada por la desviación registrada; esa
estadística aislada no descarta todas las formas de degeneración. Hash final y
cobertura iguales no son una prueba de igualdad píxel por píxel de todas las
extracciones. «Único dataset con fototipo» se debe restringir a los evaluados
en esta línea. La prioridad bibliográfica de los aportes no fue acreditada.

## Resultados que sí quedaron respaldados

El JSON remoto `source-fit-revision-20261104/delta_tono.json` coincide con docs/65:
PAD delta macro-F1 −0,0129281944, IC95 [−0,024882627; −0,001472399]; HAM
−0,0112021302, IC95 [−0,031527429; +0,006373869]. Son una semilla de SSL con
tres semillas de CV; el bootstrap no mide variabilidad entre semillas de SSL.

HAM medibilidad: tabla [[85,770],[306,843]], OR 0,3041125541,
p 9,2494076065e−22. ISIC: [[31,193],[84,286]], OR 0,5468788552,
p 0,0099078601, solo 594/1.500 con etiqueta. Recomputación coincide exactamente
con JSON guardado, también al excluir akiec. Esto valida aritmética, no
independencia de observaciones ni generalización causal.

DDI: 656 casos, grupos 208/241/207. El análisis PAD→DDI usa 1.134 fotos para
entrenar lector binario; HAM→DDI falla la guarda heurística de balanced accuracy.
No se verificó agrupación por paciente DDI: identificador único por imagen no
la acredita. El umbral de transferencia 0,60 no es validación clínica.

## Estado del clúster en la captura

| Corrida | Estado verificado |
|---|---|
| `ctrl_tono_0_s42_6000` | COMPLETE, result.json |
| `tono_026_w1_s42_6000` | COMPLETE, gate passed |
| `tono_026_w01_s42_6000` | Último scalar en paso 3.700; sin resultado final |
| `ctrl_nocc_s42_6000` | Último scalar en paso 1.300; sin resultado final |
| `tono_nocc_w1_s42_6000` | Directorio ausente; shell esperando; Python inválido |
| `ssl_overlay_A_s42_6000_v1` | COMPLETE, referencia original |

Control reejecutado y referencia original tienen mismo hash de backbone y
digest de `coverage.counts` en los recibos leídos. Se conservaron valores y hashes
en `evidencia-auditoria-20261105/cluster.json`. GPU consultadas al inicio:
dos RTX PRO 4000 Blackwell; ocupación no equivale a progreso de entrenamiento.

## Orden documental para continuar

1. Leer este informe y el corte fechado de `docs/ESTADO.md`.
2. Identificar familia, configuración, cohorte, rol y corrida exacta.
3. Leer docs/63 (instrumento), docs/64 (medibilidad/dosis nominal) y docs/65
   (contraste s42 corregido). Los contratos y cierres previos son historia
   fechada, no un estado vivo.
4. Consultar JSON/recibo y hash antes de reutilizar una cifra. Los originales no
   se reescriben para que coincidan con la interpretación; agregar derivación
   separada y aviso de corrección donde se citaban.
5. Consultar Engram local con clave `proyecto-grado-ssl-lesiones`; para recuerdos
   heredados buscar también `proyecto-de-grado`. IDs local/VPS no son intercambiables.
   Si búsqueda VPS falla, revisar IDs/contexto; ausencia en búsqueda no prueba inexistencia.
6. Para un estado vivo de ejecución, consultar rutas específicas por SSH; no
   recorrer todo NFS. «Vigente» en índice se interpreta por versión y alcance.

v7 es resultado histórico de clasificación; v8 contiene líneas posteriores;
v9 nombra release según memorias consultadas, no una nueva corrida acreditada
por esta auditoría. No se validó aquí el servicio desplegado ni el release remoto.

## Validación y deudas pendientes

- 68 pruebas pasan en los tres archivos `test_paired_factor_gate.py`,
  `test_tone_augment_lab.py`, `test_pretrain_tone_augment_pairs.py`. Dos avisos:
  opciones timeout/timeout_method desconocidas en pytest local; no se instaló nada.
- 129 archivos Python cambiados pasan `ast.parse`; esto no valida imports,
  ejecución ni fidelidad científica de los 120 archivos rescatados del arnés.
- Reproducción de conteos/Fisher sin escribir en JSON originales; DDI corregido
  derivado aritméticamente del JSON guardado, sin recalcular bootstrap absoluto.
- Pendientes de implementación: corregir nombre/lógica de brecha DDI; blindar
  recursos/LR/multiplicador en gate; reparar encadenador y comprobar estado COMPLETE
  antes de un lanzamiento autorizado; revisar pesos por fold del probe.
- Pendientes científicos: terminar ablación, réplicas SSL, dependencia por
  paciente/lesión, contraste causal y cambio ITA realizado. No se declara novedad
  absoluta ni se cambia entregable de tesis por una inferencia de esta sesión.
- Engram doctor local devuelve error por 21 destinos históricos de sync y
  advertencias de propiedad de sesiones. No se modificaron ni purgaron filas;
  no se intentó sync cloud. Cualquier problema de identidad al guardar se
  reporta; nunca se inventa otra sesión.

No se revisaron semánticamente los 421 elementos sin seguimiento, todos los
experimentos históricos, todo el VPS, ni cada línea de documentación del repo.
La cobertura está explicitada para no convertir una auditoría amplia en una
afirmación imposible de «todo correcto». No se hizo commit, push ni publicación.

## Evidencia reproducible

- [Captura remota con hashes y fuentes de scripts](evidencia-auditoria-20261105/cluster.json).
- [Inventario local inicial y lista de commits](evidencia-auditoria-20261105/inventario-local.json).
- [Derivación aritmética DDI sin alterar fuente](evidencia-auditoria-20261105/ddi-lectura-corregida.json).

Los originales se consultaron en vivo. La corrección documental no certifica
el código pendiente ni sustituye nueva evidencia cuando cambie una corrida.

## Inventario documental adicional

[Inventario de 65 documentos y enlaces locales](evidencia-auditoria-20261105/inventario-documental.json): cabeceras, estados declarados y hashes; no certifica contenido por fecha.
El barrido de todos los Markdown de docs encontró 0 referencias locales explícitas cuyo destino no existe en este checkout. Se conserva lista para reparar desde fuente, sin inventar destinos ni borrar historia. Algunos pueden corresponder a artefactos externos no descargados. Los enlaces nuevos del informe se validan por separado.

## Persistencia de esta reconciliación

Engram local #2102 guardado en `proyecto-grado-ssl-lesiones`. Memoria de Claude recibió nota `project_auditoria-20261105-correcciones.md`, enlace prioritario en MEMORY.md y avisos en las dos notas de resultado/causa. No se alteraron observaciones históricas del VPS.

## Reconciliación posterior: métrica DDI

Actualización de ronda: el script local ahora reporta separadamente el cambio firmado de la brecha y el cambio de su valor absoluto, y denomina estrechamiento a una reducción absoluta. La salida JSON remota capturada con anterioridad conserva el campo antiguo `fraction_narrowing_the_gap=0` y el IC de brecha firmada. No tratar esa salida como si ya contuviera el recálculo correcto. El agente principal verificó seis regresiones, Ruff y la salida real corregida.

Tareas, criterios y deuda de auditoría semántica están en [plan de ronda DDI](ronda-correcciones-20261105.md). Conteo inicial de archivos sueltos se resolvió con `core.longpaths=true`; revisión semántica individual total sigue pendiente. Ver el seguimiento posterior al final de este informe.

## Seguimiento posterior de la ronda DDI

El agente principal resolvió el inventario de nombres largos con `git -c core.longpaths=true`: 2.783 entradas entre modificaciones, no rastreados y un borrado preexistente; no hubo avisos de ruta larga. Esto mejora cobertura del listado, pero no equivale a revisión semántica de cada elemento. Primeros 12 sueltos de raíz revisados: UIAutomation/Vensim parecen ajenos; `test_screen.ps1` está roto; helpers de ejecución/evaluación tienen efectos laterales que requieren cuidado. La revisión semántica restante sigue abierta.

El script de brecha ahora separa cambios firmados y absolutos. Seis pruebas dirigidas y Ruff pasan, según salida del agente principal. El modo CLI permite elegir `--output`, con `ddi_tone_gap.v2.json` como nombre exclusivo por defecto y guardia contra sobrescritura. El resultado DDI se recalculó posteriormente en esta ronda; ver bloque siguiente. En clúster, corte 15:28 UTC: w01, ctrl_nocc y tono_nocc sin `result.json`; `chain.log` sigue esperando dosis. La preparación local de esa cadena sigue pendiente. No se entrenaron encoders.


### Resultado bootstrap absoluto recalculado

El agente principal ejecutó en CPU el análisis desde rasgos cacheados y lector fijo reajustado, sin desplegar y sin sobrescribir JSON remoto. Resultado PAD→DDI: cambio bootstrap pareado de disparidad absoluta media −0,049072, IC95 [−0,130449; +0,062500], 85,5% de remuestreos reducen valor absoluto. El intervalo incluye cero: no se confirma mejoría. El grupo oscuro pierde sensibilidad de 31/48 a 28/48; el claro sigue 24/49. El cambio firmado continúa +0,061875 [0; +0,139535]. Salida local recibida en `evidencia-auditoria-20261105/ddi-v2-round-result.json`; fuente remota declarada `/home/jovyan/work/ddi-20261105/ddi_tone_gap.v2-round-20261105.json`. Contenido cotejado con remoto: igualdad semántica JSON; SHA256 remoto `728b44424545eee9b9291c9cfdbe52b1609d40ddee43b980d6d5366624e0614f`. Sin entrenamiento de encoders; el lector logístico fijo se reajustó sobre rasgos cacheados.
