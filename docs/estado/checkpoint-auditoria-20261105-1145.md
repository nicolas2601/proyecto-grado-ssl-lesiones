# Checkpoint de auditoría — 2026-11-05, 11:45 Bogotá

Sin commit ni push. Objetivo global abierto.

## Trabajo reciente y evidencia

- Preparación real del brazo sin constancia: control y dosis COMPLETE/6000;
  hashes de ambos backbones verificados y gate de configuración passed con los
  cinco campos del tratamiento. JSON sucesor creado; no se ejecutó trainer.
  Evidencia: `evidencia-auditoria-20261105/nocc-preparacion-verificada.json`.
- Revisión íntegra de 24 archivos adicionales de implementación/configuración,
  registrada individualmente en el ledger: RPI, USL, SLED, DDI, fine-tuning,
  checkpoints, evaluación ISIC y configuración local. No se ejecutaron sus
  entrenamientos ni hooks.
- Dos sondas dirigidas confirmaron límites: gate acepta NaN en peso tratado;
  `load_probas` acepta NPZ numérico con SHA esperado incorrecto. Son defectos
  pendientes, no prueba de que las corridas existentes usaran datos incorrectos.
- Correcciones de comentarios/docstrings en `src/dermssl/tone_augment_lab.py`
  y `src/dermssl/pretrain/tone_augment_pairs.py`: retiran causas no demostradas
  y ausencia de máscaras PAD; aclaran dosis nominal. Comparación AST sin
  docstrings acreditó instrucciones y constantes iguales; finales de línea
  conservados. Evidencia: `evidencia-auditoria-20261105/comentarios-tonales-verificacion.json`.
- Último grupo revisado: protocolo de fine-tuning, runner ISIC, checkpoints y
  configuraciones `.mcp.json`, `.engram/config.json`, `.claude/settings*`,
  hook `verificar.sh`, `.gitattributes`, `.gitignore` y archivo vacío `=`.
  Routing local de memoria usa `proyecto-de-grado`, distinto de la clave
  canónica de AGENTS; no se migró ni renombró memoria.

## Cobertura al checkpoint

5337 entradas inventariadas. 200 lecturas íntegras principales, 17 documentales
integradas, 1 archivo vacío, 1 borrado recuperado, 6 identidades de literales,
889 cachés consistentes, 12 cachés obsoletas inspeccionadas y 1 recibo derivado.
4210 entradas aún pendientes. Las revisiones de caché no acreditan validez
científica del fuente. Subagente documental tiene 26 revisiones guardadas;
no todas estaban incorporadas todavía al ledger principal.

## Procesos

Lectura SSH a las 16:44:55 UTC: ningún proceso coincidente con el wrapper tonal,
el preparador o la cadena original; existe el JSON preparado y no el directorio
del tratado. Esto cubre esos procesos, no todos los trabajos del clúster.
Subagente documental terminado; no quedó una tarea delegada en ejecución.

## Siguiente tarea única

Incorporar cinco revisiones documentales pendientes del subagente, cotejando
sus SHA con el árbol actual y conservando sus límites. No repetir pruebas DDI,
preparador ni AST ya verificados. El resto de la auditoría sigue pendiente.

## Resultado de la tarea acotada posterior

Cinco revisiones documentales incorporadas: todos los SHA coinciden con el
árbol actual. Los límites del delegado se conservaron; no se validaron artefactos
subyacentes ni estado vivo por esta integración. Cobertura pasa a 22 revisiones
documentales integradas y 4205 pendientes. Recibo: `evidencia-auditoria-20261105/integracion-cinco-documentos-checkpoint.json`.
