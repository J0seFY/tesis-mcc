# Preparación del equipo de ejecución

Descomprimir el paquete en un directorio nuevo de Linux con soporte de enlaces simbólicos. Desde su raíz, comprobar integridad con `sha256sum -c SHA256SUMS`. Incluye FLAME2 preparado y los dominios de CycleGAN con enlaces relativos. Mantener juntos ambos directorios data/. Los manifiestos originales vinculan cada imagen con su secuencia. El equipo de destino requiere almacenamiento adicional para checkpoints y 56 conjuntos si se conservan también los del piloto.

## Entorno

Usar un entorno Python 3.12 aislado; instalar torch y torchvision compatibles entre sí y con el controlador CUDA del destino. Instalar los requisitos del checkout oficial de CycleGAN desde github.com/junyanz/pytorch-CycleGAN-and-pix2pix usando un commit completo, además de `python -m pip install -r remote/requirements.txt`. Comprobar `python -m pip check`. El archivo de requisitos enumera dependencias directas; las versiones compatibles y la revisión oficial deben verificarse en el destino. Guardar pip freeze, versión de Python, nvidia-smi, SHA del checkout y hash del paquete junto con la campaña. Mantener el entorno ya validado para todas las unidades. El exportador original usa sips de macOS; los datos transferidos ya están exportados.

## Preparación sin entrenamientos

Desde la raíz, en el destino, definir las variables de shell de semillas con los valores fijados para la campaña. PILOT es la semilla del piloto y S1, S2, S3 son las tres semillas definitivas. Crear runs y generar una sola vez la matriz.

~~~sh
mkdir -p runs
python -m experimental.campaign --pilot-seed "$PILOT" --seeds "$S1" "$S2" "$S3" runs/campaign.json
python remote/stage_models.py runs/revisions.json
python -m pip freeze > runs/environment.txt
~~~

La descarga de snapshots completos puede requerir espacio considerable. Una repetición usa los SHA registrados. Los modelos de métricas pueden requerir sus pesos propios. Verificar cachés en el destino antes de una ejecución sin red. Reservar las decisiones de lote, optimizador, workers y precisión mixta de YOLO para la prueba técnica del destino.

## Ejecución por unidad en el destino

Los comandos siguientes son entradas individuales; ejecutar solo la etapa que corresponda. CHECKOUT y REV son el directorio y SHA oficial de CycleGAN. ID debe corresponder a la familia del generador elegido en campaign.json. Cada salida debe ser nueva. Las unidades completas pueden reutilizarse tras una interrupción de la campaña. Una unidad parcial debe conservarse para diagnóstico y repetirse en un destino nuevo; actualmente no hay recuperación automática dentro de la unidad.

~~~sh
python -m experimental.cyclegan_probe "$CHECKOUT" data/cyclegan-domains-v1 runs/technical-cg
python -m experimental.cyclegan_run data/flame2-v1 data/cyclegan-domains-v1 runs/campaign.json "$CHECKOUT" "runs/$ID" "$REV" "$ID"
python -m experimental.controlnet data/flame2-v1 runs/campaign.json runs/revisions.json "runs/$ID" "$ID"
python -m experimental.evaluate validate data/flame2-v1 "runs/$ID" "runs/$ID/geometry"
python -m experimental.consistency sample data/flame2-v1/inventory.csv "$ID" "$AUDIT_SEED" "runs/$ID/audit.json"
python -m experimental.consistency score "runs/$ID/audit.json" "runs/$ID/reviews.csv"
python -m experimental.evaluate metrics data/flame2-v1 "runs/$ID" "runs/$ID/metrics"
python -m experimental.evaluate tstr data/flame2-v1 "runs/$ID" "runs/$ID/tstr" --detector runs/detector.json
~~~

El piloto usa 14 unidades. Fijar los parámetros tras la prueba técnica y el piloto. Reservar métricas y evaluación TSTR para la etapa definitiva. El JSON del detector contiene batch, optimizer, workers, amp y seed. La selección conserva el primer máximo de mAP50–95 en validación. La evaluación sobre prueba se realiza al final. La validación automática comprueba pares, dimensiones y etiquetas; la auditoría humana verifica presencia y localización del humo.

## Análisis

experimental.analyze recibe campaign.json, un CSV con dataset_id, consistency, fid, ms_ssim, lpips, sdqm, sadge, olip, map50_95 y map50, un JSON con directions (+1 o -1 por métrica) y exclude_states, y el destino JSON; además requiere --seed. Fijar orientaciones y estados de exclusión antes de evaluar resultados. Usa IC percentiles y prueba bilateral bootstrap centrada. El análisis espera las medidas orientadas a tarea en el CSV: sus adaptadores siguen pendientes. La comparación de correlaciones define deltas como métrica tradicional menos métrica orientada. La auditoría y sus decisiones humanas forman parte del flujo.

Para entregar el material ciego, ejecutar `python -m experimental.review_material runs/$ID/audit.json runs/$ID runs/revision-anonima`. Entregar solo el directorio de revisión con nombre neutro. Contiene imágenes sin procedencia visible, una copia con cajas dibujadas y la planilla del evaluador. Usar los rótulos válida, dudosa e inválida; para los dudosos consignar ambos instantes con zona horaria y la segunda clasificación. Para una ampliación, invocar con destino nuevo, --round 2 y --prior apuntando al CSV de las primeras 100 decisiones. Consolidar las dos planillas con una única cabecera para el cálculo final.

## Métricas orientadas a tarea

El adaptador SADGE usa el registro oficial del paquete sadge de https://github.com/SADGE-metric/sadge-reproduction. Instalar en un entorno separado con sus submódulos y pesos autorizados DINOv3 y MASt3R. Fijar el commit y registrar las revisiones de los pesos junto con el entorno. Ejecutar desde la raíz del paquete:

~~~sh
python -m experimental.task_metrics sadge data/flame2-v1 "runs/$ID" "runs/$ID/sadge"
python -m experimental.task_metrics olip-index data/flame2-v1 "runs/$ID" "runs/$ID/olip-input"
~~~

SADGE registra las dos componentes por pareja y aplica a sus medias la calibración fija del apéndice A de https://arxiv.org/html/2605.22467v1. El manuscrito cita esa versión por título. El repositorio también describe una calibración posterior distinta. Verificar en destino la versión de los extractores y el acceso a pesos antes del piloto.

Para SDQM el entorno de los autores requiere su bifurcación de Ultralytics; mantenerlo separado del detector TSTR. El ejecutor de regresión recibe una fila CSV de submétricas de sdqm.py, el Random Forest entrenado, la lista JSON ordenada de columnas del entrenamiento y, si se entrenó con escalador separado, --scaler. Solo cargar artefactos de procedencia verificada. Comando: python -m experimental.task_metrics sdqm-predict submetrics.csv forest.joblib features.json salida --scaler scaler.joblib. El JSON final registra hashes y puntuación. Siguen pendientes el artefacto entrenado y la conciliación de V-Info: el código consultado llama create_temp_yolo_dir(real_file_names, synthetic_file_names), cuyo primer argumento se denomina train_file_names, mientras el manuscrito indica ajuste parcial sobre los sintéticos. Verificar el procedimiento con los autores antes de usar SDQM en la campaña. Fuente: https://github.com/ayushzenith/SDQM/blob/main/sdqm.py.

Para OLIP, objects.csv identifica cada caja heredada por fotograma y línea, con ruta a imagen completa y categoría smoke. Las imágenes negativas siguen en el conjunto; aportan cero objetos a este índice. La inferencia requiere implementación y pesos específicos de OLIP. Falta fijar cómo se agrega su evaluación conjunta por objeto a una cifra por conjunto (ponderar por objeto o por imagen cambia el estimando). Fuente: https://openaccess.thecvf.com/content/CVPR2025/html/Liang_Be_More_Specific_Evaluating_Object-centric_Realism_in_Synthetic_Images_CVPR_2025_paper.html.
