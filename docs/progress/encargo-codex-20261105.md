# Encargo Codex: checkpoint de inicio y Fase 0

Encargo leído íntegro. No se harán commits: prevalece pedido explícito de Pau.
No se toca código no supervisado ni src/dermssl/pretrain por este encargo.

Prioridad1: existe sucesor local seguro prepare_nocc_chain.sh + prepare_tone_nocc_config.py,
10 regresiones pasaron anteriormente y bash-n. Se reutiliza evidencia previa, no se reejecutó.
Falta entregar diff explícito respecto del chain original y validar criterio completo del encargo;
no desplegar ni ejecutar. La configuración preparada no autoriza entrenamiento.

Fase0: cubos.json clasifica cada entrada del ledger existente exactamente una vez.
A es regla automática, B_candidate es sólo candidato por ubicación, C requiere juicio.
Ninguno se marca acreditado por ubicación ni revisado semánticamente por regla.
Comprobaciones: unicidad de rutas y suma de conteos iguales al total del ledger.
No equivale a Fase2: faltan hashes de recibos/cotejo remoto y listado de divergentes.

Sigue: hacer clasificación reproducible con script versionable y actualizar inventario;
reglas .gitignore con excepciones motivadas sin ocultar código semisupervisado vigente;
cruce real de procedencia; consolidar ESTADO/CIFRAS. Nada borrado ni transferido.

## Checkpoint: clasificador reproducible y primer tramo Fase1

Creado scripts/classify_repository_audit.py; ejecución reproduce5337entradas:
A3761,B_candidate362,C1214. Ruff pasa; comprobaciones de unicidad y suma pasan.
.gitignore conserva reglas previas y añade sólo .playwright-mcp/, .ruff_cache/,
scratch_* raíz, ZIP raíz y TARsnapshot antiguo. Nada borrado ni movido.
Lista motivada: evidencia-auditoria-20261105/excepciones-cubo-a.md.
Verificación: fuentes src/scripts/tests, JSON resultados y excepciones figuras/golden
no ignoradas; artefactos históricos cubiertos ya no aparecen entre untracked.

Fase1 parcial: ZIPs anidados y otros derivados necesitan reglas/excepciones precisas.
Fase2 no iniciada: B_candidate no es acreditación por hash. Prioridad1 reutiliza
preparador seguro probado; diff explícito de cadena original todavía pendiente.
No se lanzaron procesos remotos ni entrenamiento, no commit/push. No nuevos bloqueos.
Continuar: cerrar cobertura de reglas para A sin ocultar artefactos únicos y luego
cruzar procedencia real; consolidaciónESTADO/CIFRAS pendiente.

## Checkpoint: cierre de reglas Fase1 sobre snapshot

26 paquetes anidados de preflight CCAM/SLED excluidos con regla acotada aZIP;
fuentes/configs/JSON no ignorados. Excepción motivada ISIC_linkage_request.zip
permanece visible. Verificación contra el snapshot: es la única entrada A aún
visible entre no rastreados y tiene motivo explícito. Reglas no implican juicio
semántico ni acreditación de los miembros. Nada borrado, movido o transferido.
Comandos: git ls-files --others --exclude-standard -z con core.longpaths=true;
git check-ignore --no-index confirma fuentes/recibos/excepción visibles.
Evidencia: paquetes-anidados-reglas.json y cubo-a-cierre.json.

Fase1 cerrada para el snapshot clasificado, no para cualquier archivo futuro.
Próxima prioridad: Fase2, cotejo de procedencia real por ruta/hash en recibos,
separando acreditado, huérfano y divergente. No inferir acreditación por nombre,
extensión o carpeta. ESTADO/CIFRAS y diff explícito del chain siguen pendientes.
No procesos iniciados; no se consultó estado remoto durante este bloque local.
Sin bloqueos técnicos nuevos; sin commit/push/entrenamiento.

## Checkpoint Fase2: primer cruce local

Creado audit_receipt_provenance.py: sólo liga ruta explícita aSHA256; no usa
basenames remotos para acreditar fuentes locales ni usa inventario/ledgercomo prueba.
Cruce de1576candidatosno-A:10acreditadosenrecibosconsultados,1564sinvínculoeneseconjunto,
2ilegibles. Cero divergentes encontrados por este primer alcance; no significa
que no existan en otros recibos. Los hashes históricos distintos se conservan.
Salida proveniencia-local.json; Ruff y5casosdecontrato pasan; conteos cubren filas.

Fase2 sigue abierta: faltan recibos operativos adicionales y cotejo remoto
explícito. No confundir huerfano con descartable ni acreditado con corrección
científica/desplieguevigente. Ilegibles se enumeran en salida, no omitidos.
Ningúnproceso remoto iniciado ni consultadoenestebloque. Sinborrados/commitpush.
Continuar desde este checkpoint con referencias remotas sin mapear y fuentes
semisupervisadas; no repetir pruebas DDI/preparador yaaprobadas.

## Checkpoint Fase2: corrección de alcance y cruce remoto

El primer conteo de10acreditados incluía5documentos ligados sólo a fichas de
revisión. Se corrigió el extractor para excluir esas fichas: su hash demuestra
qué se revisó, no procedencia operativa. Conteo local actualizado:5coincidencias,
1569sinvínculoenrecibosconsultados,1documentoborrado,1directorio/repositorioanidado.
El documento ausente es docs54preexistente borrado; su sucesor57yaestádocumentado.

SSHleyó18rutas exactas previamente registradas:18hashescoinciden. No se mapeó
ninguna por basename al repo local. Recibo proveniencia-remota.json conserva
fecha,fuente,hashesperado/actual. Esto no acredita nuevastransferencias ni gates
runtime/recursos ni validezcientífica. Ruff ychecksconteos/exclusiónfichas/18hashesPASS.

No entrenamiento,transferencias,borrados,commitpush ni procesoremotopersistente
iniciado. Fase2continúa: falta ampliar recibos semisupervisados yresolverhuérfanos
confuentesreales; no se declaran descartables. ESTADO/CIFRAS pendientes.

## Checkpoint: procedencia ampliada y apertura de juicio

186recibos/manifiestos operativos añadidos. Se corrigió el ámbito de rutas de
package_manifest: cada miembro pertenece a su paquete, no al archivo homónimo
del root. Cruce1576noA:159coincidencias,4divergencias,1411sinvínculo,1borrado,
1repositorioanidado. No se abrieron capturas/cachés delA.

Divergencias en divergencias.json:4identificadas; baselineUSLconfig recuperado porSHA
ydiffguardado. Otras3sinbaselineexacto son deuda explícita; no se inventó delta.
SSHrecuperó identidad026/031 yhashes de fuentes actuales: árbolsemisupervisado
posterior existe, ningúnZIPenraízdermlip_slic_v8; no prueba ausencia en todoUNABIA.
Fuentestrain_dermlip_semi.py ytrainer coinciden actualmentelocal/remoto; sus
recibosdeoctubre anteriores no describen necesariamente estas versiones.

Cambioexterno observado: PID1837470 está entrenando tratado nocc con configuración
revisada. No lo inició ni modificó esta ronda. No relanzar ni detener.

Fase3: se reutilizaron sólo fichas de contenido anteriores cuyo hash vigentecoincide;
restantesenfichas-cubo-c.json siguen sin decisión. ElCuboCnoesdecenas:1214entradas;
laexpectativa delencargo no se cumplió yno se falseará cierreporreducirconteo.
Fase4 delegada como propuesta, revisiónprincipal detectó hashesproxy yestadohistórico;
se corrigieron instrucciones antesdeaplicar. No publicar tablas sin fuenteexacta.
Sincommitpush,borrados,transferencias de paquetes ni nuevosentrenamientos.

## Checkpoint de fases: clasificación corregida y consolidación

Prioridad1: diff explícito chain-tono-nocc.diff entregado;ASTmóduloexternopasa,
bash-npasa,cero borrados ysintrainer. Regresión negativa de recibos parciales ya
pasó en10tests, no se repitió. No desplegado/ejecutado por este encargo.

Fase2:400payloadsPH2 comprobados contraSHAexplícitosdelmanifest,400coinciden.
Suidentidad yconservación se resuelven porprocedenciaB; no lectura clínica.
Splitlocalhistórico no sepromueve alcuradoactual. Clasificador admite override
explícito delrecibo, reproducecobertura: A3761,B400,Bcandidate362,C814.
Fase3:176juiciosreutilizados+23lecturasnuevas;400resueltospormanifest;615pendientes.
No se declara fasecerrada. Baselines de3divergenciashistóricas no recuperados
ni en copiaslocales ni en historiaGit: deuda, no delta inventado.

Fase4:ESTADO.md reescrito como único cortevivo,CIFRAS.md creado conF1–F9,
hashescompletos,campos/dueños yretiradas. Históricoanteriorpreservadobyteexacto.
Índicedocsnumeradoscompleto;enlaceslocales/registro/hash/diffcheck/RuffPASS.
Se revisó propuesta documental delegada y se corrigieron cifrasproxy yestadoobsoleto
antesdeaplicar. No hay cierre global porque falta juicioindividual615entradas.

Procesos:trainernoccPID1837470 activoenconsulta18:48UTC, último scalarpaso900;
lo inició otra sesión. No relanzar ni alterar. No nuevosentrenamientos,commitpush,
borrados otransferenciasdepaquetes en esta ronda.
Continuar:leer estecheckpoint;completarC yresolverbaselinehistóricosiaparecefuente.

## Checkpoint final del bloque: cuatro fases, sin cierre ficticio

Fase0/1 reproducibles sobre snapshotconexcepciones. Fase2cruceampliado ejecutado,
159coincidencias+400payloadPH2verificados,4divergenciashistóricas;faltan3baselines
paradeltatextual,registradoscomodeuda. 18referenciasremotascotejadasporSHA,
fuentessemisupervisadasactualesrecuperadasporrecibo;últimoZIPnocertificado.

Fase3avanzócon23lecturasindividuales+5documentalesdelegadas,verificadasporprincipal.
176fichaspreviasreusadas y400payloadresueltosporprocedencia;610lecturaspendientes.
No se pedirá confirmación para continuar lectura reversible; no se declara cerrado.
Fase4ESTADOúnicocortevivo/CIFRASF1-F9/retiradas eíndiceactualizados;avisos en4contratos
históricos evitan retomarloscomoestrategiaactual. Históricoanteriorpreservado.
Comprobaciones dehashes/enlaces/conteos/índice/lint/diffcheckpasan;nodatoscientíficos
cambiados. Evidencia consolidacion-documental-verificacion.json yrevision-delegada-cubo-c.json.

Últimogrupo:fichasCauxiliares/pruebassintéticas y5docsdecontraste/estimador/wrapper.
Dóndecontinuar:610pendientes en fichas-cubo-c.json y3baselineausentes en divergencias.json.
ProcesoexternoPID1837470noccactivoen18:48UTC,paso900últimoscalar. Ningúnproceso nuevo
iniciado por esteencargo. Noejecutar/reiniciar/transferirpaquetes ni tocarcódigononsupervised.
Sincommitpush,borrados. Objetivo global todavía abierto porFase3/deudadeFase2.
