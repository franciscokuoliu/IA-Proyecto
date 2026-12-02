# Calibración del umbral de confianza

- Fecha: 2026-12-02T17:36:47-06:00
- Datos: `C:\Users\MSI GL65\Documents\SCHOOL\IA\IA-Proyecto\IA-Proyecto-Etapa2\splits\val_select_ids.csv` (10000 ejemplos de `val_select`)
- Checkpoint: DistilBERT, semilla 1337
- Regla: máxima cobertura con error de ruteo observado dentro del límite.
- Límite de error de ruteo: 1.00%
- Umbral seleccionado: `0.3377100527`
- Cobertura: 10000/10000 (100.00%)
- Error de ruteo: 64/10000 (0.64%)
- Error de etiqueta: 77/10000 (0.77%)
- Accuracy selectiva: 99.23%
- Macro-F1 selectivo: 0.9900

El límite es empírico sobre `val_select`; no es una garantía del riesgo en producción. Este split comparte el dominio del corpus y no incluye reseñas neutrales. Por tanto, el umbral no soluciona por sí solo las predicciones neutrales o mixtas de alta confianza observadas en los escenarios de despliegue.

La selección ajusta un umbral de abstención; no realiza temperature scaling ni convierte las probabilidades del modelo en probabilidades calibradas.

La curva completa está en `curve.json`; las predicciones por id están en `val_select_predictions.csv`. La configuración `config/tool.yaml` se actualizó con este umbral y la ruta de este reporte.
