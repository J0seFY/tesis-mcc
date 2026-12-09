# Ejecución experimental

## Estado de reanudación

FLAME2_dt recibido. Se verificaron los 1280 pares de RGB+RGB_labels.zip (SHA-256 a3f77b38ef05bff2f3ba0cd1e49226aa5f7795e91ed0abbfee259aaa8264c48b) contra los archivos extraídos de images y labels. La carpeta RGB adicional se excluye del inventario para evitar duplicación. Los scripts del mosaico identifican 0 como humo y 1 como fuego.

Inventario real: data/flame2-inventory.csv, rutas relativas a FLAME2_dt. Las cinco secuencias contienen respectivamente 291, 291, 259, 191 y 248 fotogramas. Se verificaron 1280 hashes de imagen distintos y metadatos RGB 640×512. El exportador experimental/export_flame2.py prepara imágenes y etiquetas YOLO en un destino nuevo. Comando: python3 -m experimental.export_flame2 FLAME2_dt data/flame2-v1. La prueba técnica existente pasó.

Preparación real completada. Con autorización del usuario se omitieron tres filas de humo de área cero en entrenamiento y se registró la fila de fuego degenerada en validación. configs/flame2_exclusions.json fija el contenido y número de fila exactos. El exportador generó data/flame2-v1 con el inventario, etiquetas YOLO, imágenes, YAML, hash del ZIP y registro exclusions.json. La comparación independiente contra los originales confirmó igualdad byte a byte de las 1280 imágenes e igualdad numérica de todas las cajas de humo de área positiva. Entrenamiento: 841 imágenes, 253 negativas, 1629 cajas. Validación: 191, 56 y 255. Prueba: 248, 18 y 609. La suite unittest pasó. Para reproducir, ejecutar el comando anterior con un directorio de salida nuevo.

Dominios CycleGAN preparados en data/cyclegan-domains-v1. Reproducción en macOS con Swift y Python: python3 -m experimental.domains data/flame2-v1 data/cyclegan-domains-v1 (destino nuevo). Se decodifica cada imagen en sRGB de 8 bits y se calcula la desviación estándar poblacional sobre luminancia relativa lineal, con pesos 0.2126/0.7152/0.0722. Convención técnica ante la ausencia de una fórmula RGB en el manuscrito. Cuantiles lineales inclusivos por secuencia; la igualdad con Q33 se asigna a L y con Q67 a M. domains.csv registra hashes y puntuaciones; thresholds.json conserva umbrales. L=278, M=285, H=278. Se contrastaron todas las asignaciones con statistics.quantiles y se resolvieron los 1682 enlaces contra las imágenes originales de entrenamiento. Dos pruebas unitarias pasaron. configs/cyclegan.json recoge las seis configuraciones aprobadas.

Próxima etapa: integrar y fijar la revisión del entrenador oficial, probar carga de ambos dominios y generación a resolución original con una prueba técnica pequeña. El piloto sigue pendiente.

## Etapas dependientes

| Etapa | Dependencia | Criterio de cierre |
|---|---|---|
| Preparación real | Entrega oficial e inventario verificado | Manifiesto completo conciliado con la tabla de tesis/main.tex, sección de partición |
| Generadores y control imagen–anotación | Entrenamiento real preparado | CycleGAN y difusión con ControlNet preservan resolución, coordenadas y correspondencia uno a uno. Implementar y verificar el protocolo de consistencia del manuscrito |
| Piloto | Generadores y controles | Una semilla por cada una de las 14 configuraciones. Registrar fallos, consistencia, recursos y parámetros operativos fijados antes del definitivo. Excluir métricas de desempeño de la selección |
| Generación definitiva | Piloto cerrado y autorización para ejecución a escala | 42 conjuntos de 841 imágenes, tres semillas por configuración, trazabilidad y consistencia verificadas |
| Métricas y TSTR | Conjuntos validados | Métricas del manuscrito por conjunto y 42 entrenamientos YOLO11n desde cero, solo humo, 100 épocas, entrada 640, semilla fija. Fijar lote, optimizador, workers y precisión en prueba técnica. Validar en 6 y reservar 7 para evaluación final |
| Análisis | Métricas y desempeño por conjunto | Aplicar protocolo estadístico del manuscrito preservando agrupamiento por configuración y familia |

Antes del piloto implementar registro de versiones, semillas, identificadores, tiempos, recursos, errores y reanudación por ejecución. Los valores operativos pendientes deben quedar congelados antes de la fase definitiva.

### Integración técnica de CycleGAN

experimental/cyclegan_probe.py prepara una comprobación acotada para el checkout oficial (junyanz/pytorch-CycleGAN-and-pix2pix). Comando con un entorno que incluya sus dependencias: python -m experimental.cyclegan_probe RUTA_CHECKOUT data/cyclegan-domains-v1 runs/technical-cg2. Destino nuevo por ejecución. Lee configs/cyclegan.json, usa TrainOptions, create_dataset y create_model oficiales, limita el cargador a un par, aplica un paso de optimización y comprueba una pasada de G_A sin recorte ni flip a 640×512. Semilla técnica 0 en CPU. El script registra el commit efectivo y solo crea verified.json después de verificar la salida. La semilla técnica no define las semillas del experimento.

Se probaron los argumentos de las seis condiciones y pasaron las tres pruebas locales. La ejecución neuronal sigue pendiente: falta PyTorch y un checkout local del entrenador. La consulta git ls-remote al repositorio oficial falló por resolución DNS desde la terminal. Pendiente fijar el SHA probado y registrar dependencias después de ejecutar la comprobación con el entorno ML disponible. El piloto y los entrenamientos definitivos no se han iniciado.

### Control de consistencia: muestreo y decisión

Implementados experimental/consistency.py y configs/consistency.json conforme a tesis/main.tex, sección de consistencia imagen–anotación. Para generar la clave privada de muestreo de un conjunto: python3 -m experimental.consistency sample data/flame2-v1/inventory.csv ID_CONJUNTO SEMILLA salida.json. Usa asignación proporcional por restos mayores por secuencia y por presencia/ausencia de humo, con orden pseudoaleatorio derivado de SHA-256 del conjunto, semilla, ronda e imagen. Reserva la segunda ronda sin reemplazo; mostrarla al evaluador solo cuando corresponda. La clave incluye procedencia y debe permanecer fuera del material ciego.

Para evaluar: python3 -m experimental.consistency score salida.json revisiones.csv. Columnas: case_id,initial,initial_at,review_at,final. Categorías iniciales: válida, dudosa, inválida. Un caso dudoso exige dos fechas ISO con zona horaria, separadas por al menos 14 días, y clasificación resuelta. Ante una duda persistente, queda pendiente de resolución metodológica. Se calcula Wilson bilateral al 95 % sobre 100 o 200 casos, según la regla aprobada.

Prueba técnica con el inventario real, ID ficticio y semilla 0: 200 imágenes distintas, solo secuencias 3–5, 31 negativas por ronda, selección idéntica al repetir. Cinco pruebas automatizadas pasaron, incluidas asignación proporcional y las cuatro decisiones Wilson. Sin dictámenes humanos ni resultados de consistencia reales. Pendiente verificar correspondencia de imágenes sintéticas y preparar material ciego antes de auditar. La terminal sigue sin resolver github.com y Python 3.12 tampoco incluye torch; la ejecución neuronal de CycleGAN continúa pendiente.

### Preparación para otro equipo

El usuario reservó toda ejecución experimental para el equipo de destino. En este equipo solo se efectuaron pruebas de software, revisión y empaquetado. Ejecutores añadidos: matriz piloto/definitivo, generación por unidad mediante CycleGAN oficial o ControlNet, verificación de correspondencias, FID/MS-SSIM/LPIPS, TSTR y análisis estratificado con 9999 réplicas. remote/README.md describe entradas, dependencias y selección del checkpoint. Paquete portable generado con python3 remote/package.py runs/transfer-v1.tar.gz; incluye datos preparados y dominios con enlaces relativos. No contiene pesos ni resultados. La derivación de semillas por imagen usa SHA-256. LPIPS usa AlexNet; FID utiliza 2048 dimensiones. El bootstrap usa IC percentiles y prueba centrada. Son elecciones de implementación que deben quedar registradas en el protocolo efectivo.

Estado de verificación: pruebas unitarias ligeras y compilación estática únicamente para los nuevos ejecutores. Compatibilidad del checkout, librerías, checkpoints, reanudación y GPU por verificar en destino antes del piloto. Los requisitos de remote/requirements.txt no constituyen todavía un entorno congelado. Pendientes los adaptadores de métricas orientadas, material ciego del evaluador y validación integral. Para SDQM consultar https://github.com/ayushzenith/SDQM; para SADGE https://arxiv.org/abs/2605.22467; para OLIP el artículo CVPR 2025 de Liang et al. Fijar artefactos específicos, salida y agregación de las puntuaciones por conjunto sin ajustar sobre prueba ni sobre mAP observado. No ejecutar el experimento definitivo hasta cerrar el piloto.

Material ciego implementado después de la primera compilación del paquete: experimental/review_material.py entrega pares con/sin cajas y planilla con identificadores opacos. Segunda ronda condicionada al dictamen de ampliación. El paquete actualizado es runs/transfer-v2.tar.gz. Pendiente prueba con salidas sintéticas en destino.

### Métricas orientadas a tarea

Paquete actual: runs/transfer-v3.tar.gz. experimental/task_metrics.py implementa SADGE alineado con calibración externa fija del artículo v1 citado, predicción SDQM con artefactos externos e índice de objetos OLIP. remote/README.md detalla comandos, fuentes y discrepancias. Ocho pruebas de software pasaron. Pendiente ejecutar pruebas de integración solo en destino. No se obtuvieron resultados experimentales.

Bloqueos concretos: para SDQM faltan el bosque y esquema de variables de los autores y la conciliación de la dirección del ajuste V-Info en el código oficial frente al manuscrito. Para OLIP no se verificó un checkpoint distribuido por los autores y el protocolo no fija la agregación por conjunto. Estos puntos impiden declarar ejecutables las seis métricas de extremo a extremo. No recalibrar sobre mAP de FLAME2.
