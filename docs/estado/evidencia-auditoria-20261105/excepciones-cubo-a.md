# Cubo A: exclusiones y excepciones

Nada se elimina ni se mueve. Ignorar significa no proponer versionado, no validar contenido.

| Regla | Motivo | Excepción |
|---|---|---|
| /.playwright-mcp/ | Capturas/sesiones antiguas, no fuente científica | Ninguna en ese árbol; resultados importantes deben existir como recibos en resultados/docs |
| /.ruff_cache/ y cachés Python existentes | Derivados regenerables | Ninguna |
| /scratch_* | Exploratorios sueltos, incluidas máscaras y CSV; no entrega vigente | Ninguna en raíz; no afecta scripts/ ni resultados/ |
| /*.zip | Paquetes locales de transferencia históricos | Ninguna en raíz; no afecta ZIPs anidados, que requieren clasificar su procedencia |
| /v8-validation-f1dc0d2.tar | Snapshot antiguo, no lanzamiento actual | Ninguna |

Excepciones de entregables que se conservan de .gitignore: PNG de docs, assets/figuras,
resultados/banco_completo y resultados/figuras; NPZ de fuentes de figuras; golden JPGs del demo;
CSV en docs; logs de épocas del banco. Cada uno aporta documentación reproducible,
figuras o regresión del artefacto publicado. No se ignoran fuentes de segmentación
semisupervisada, fuentes no supervisadas, pruebas, configuraciones ni JSON de resultados.

Cubo A aún contiene ZIPs anidados: no se excluyen globalmente sin comprobar si son
artefactos de entrega. Fase1 todavía no se declara completa por aplicar estas reglas.

## Paquetes anidados: decisión de regla

Los26ZIPdelpreflightCCAM/SLED20261023 quedan locales mediante regla limitada
al subárbol y extensiónZIP. No se toca ni ignora código no supervisado, manifiestos,
configuraciones o recibos de ese árbol. No se borran ni se transfieren.

Excepción explícita: resultados/preparacion_v8/patient_independence_audit_20261031/solicitud_isic/ISIC_linkage_request.zip
permanece visible: es entregable de solicitud de vinculación para independencia
por paciente pendiente, no paquete de despliegue. Se conserva sin divulgar IDs.
Inventario y motivos: paquetes-anidados-reglas.json. Ningún miembro queda
semánticamente aprobado por pertenecer a un paquete histórico.
