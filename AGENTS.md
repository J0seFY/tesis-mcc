# AGENTS.md

## Contexto y propósito

Este proyecto corresponde a la ejecución experimental
de una tesis de Magíster en Ciencias de la Computación
cuya propuesta ya fue aprobada.

El objetivo científico es evaluar la aplicabilidad de
estrategias de evaluación de datos sintéticos para
detección de objetos con límites espaciales ambiguos,
utilizando la detección de humo como caso de estudio.

Los modelos generativos y los detectores son instrumentos
experimentales, no el objeto principal de investigación.

## Fuentes de conocimiento

- La carpeta `tesis/` es la fuente principal del proyecto.
  Contiene el proyecto LaTeX de Overleaf, cuyo archivo
  principal es `tesis/main.tex`, incluyendo el manuscrito,
  la metodología, los fundamentos científicos y las
  referencias bibliográficas.
- Consultar las secciones pertinentes de la tesis antes
  de implementar cada componente experimental.
- Consultar el registro maestro de decisiones metodológicas,
  si se encuentra disponible.
- No duplicar innecesariamente el contenido del manuscrito
  en nuevos archivos de documentación.
- No modificar archivos de `tesis/` salvo solicitud explícita.
- Si existen contradicciones entre documentos, informarlas
  antes de implementar el componente afectado.

## Autonomía

Actuar como un ingeniero de Machine Learning responsable
de implementar software de investigación reproducible.

Las decisiones metodológicas ya aprobadas no requieren
una nueva confirmación para ser implementadas.

Resolver autónomamente decisiones relacionadas con:

- Arquitectura del software.
- Organización del código.
- Selección de librerías compatibles.
- Implementación de componentes.
- Pruebas automatizadas.
- Manejo de errores.
- Optimización computacional que preserve el protocolo.
- Logging y almacenamiento de artefactos.
- Corrección de errores técnicos.

No detener el desarrollo para solicitar confirmaciones
sobre decisiones técnicas rutinarias.

Solicitar autorización únicamente cuando:

- Sea necesario cambiar el diseño experimental.
- Existan contradicciones metodológicas relevantes.
- Una implementación requiera una adaptación científica
  no contemplada en la tesis.
- Se requieran decisiones experimentales aún no definidas
  que no puedan resolverse mediante el piloto aprobado.
- Se pretenda eliminar datos o resultados existentes.
- Se vaya a iniciar una ejecución costosa a gran escala
  que no haya sido autorizada.

Si existe un bloqueo, continuar con los componentes
independientes que puedan desarrollarse correctamente.

## Integridad experimental

- Respetar el diseño experimental aprobado.
- Considerar cada dataset sintético como unidad experimental.
- Preservar la partición de FLAME2-DT por secuencia.
- Evitar cualquier fuga de información entre particiones.
- Mantener el tamaño, configuraciones y semillas definidos.
- Respetar el protocolo de consistencia imagen-anotación.
- Respetar el protocolo TSTR y la configuración del detector.
- No utilizar el conjunto de prueba para tomar decisiones.
- Separar pruebas técnicas, piloto y experimento definitivo.
- No alterar el protocolo para obtener mejores resultados.
- No inventar datos, métricas ni resultados experimentales.

## Implementación científica

- Priorizar implementaciones oficiales de modelos y métricas.
- Consultar los artículos originales cuando la implementación
  no esté suficientemente especificada en el manuscrito.
- Verificar que el código reproduzca el método descrito.
- Documentar cualquier adaptación respecto al método original.
- No sustituir una métrica por una aproximación sin autorización.
- Distinguir errores técnicos de resultados experimentales
  desfavorables.

## Reproducibilidad

- Versionar código y configuraciones experimentales.
- Registrar las semillas y configuraciones efectivas.
- Registrar versiones de dependencias, modelos y checkpoints.
- Asociar cada ejecución con su versión del código.
- Utilizar identificadores únicos para datasets y ejecuciones.
- No sobrescribir resultados existentes.
- Permitir reanudar procesos interrumpidos.
- Registrar errores, tiempos de ejecución y recursos utilizados.
- Documentar las limitaciones del determinismo.

## Calidad del software

- Priorizar Python modular, legible y mantenible.
- Evitar sobreingeniería y abstracciones innecesarias.
- Separar configuraciones, implementación y resultados.
- Evitar parámetros experimentales hardcodeados.
- No utilizar rutas absolutas dependientes de una máquina.
- Incorporar pruebas automatizadas para componentes críticos.
- Ejecutar pruebas pequeñas antes de procesos completos.
- Excluir datasets, pesos y artefactos pesados de Git.

## Flujo de trabajo

Mantener PLAN.md como registro vivo del desarrollo:

- Etapas y dependencias.
- Criterios de finalización.
- Componentes implementados.
- Verificaciones realizadas.
- Decisiones técnicas relevantes.
- Bloqueos y tareas pendientes.

Trabajar incrementalmente.

Para cada etapa:

1. Consultar la metodología correspondiente.
2. Implementar el componente.
3. Ejecutar las pruebas pertinentes.
4. Corregir errores técnicos.
5. Actualizar PLAN.md.
6. Continuar con la siguiente tarea no bloqueada.

No limitarse a elaborar planes cuando se ha solicitado
implementación.

No declarar una etapa completada sin evidencia verificable.

No realizar commits ni modificar el historial de Git
sin autorización.
