# Calibración del umbral de confianza

- Fecha: 2026-12-02T18:03:34-06:00
- Datos: `/Users/dwu/Documents/GitHub/IA-Proyecto/IA-Proyecto-Etapa2/splits/val_select_ids.csv` (10000 ejemplos de `val_select`)
- Checkpoint: DistilBERT, semilla 1337
- Regla: máxima cobertura con error de ruteo observado dentro del límite.
- Límite de error de ruteo: 0.30%
- Umbral seleccionado: `0.9585348368`
- Cobertura: 9906/10000 (99.06%)
- Error de ruteo: 29/9906 (0.29%)
- Error de etiqueta: 32/9906 (0.32%)
- Accuracy selectiva: 99.68%
- Macro-F1 selectivo: 0.9952

El límite es empírico sobre `val_select`; no es una garantía del riesgo en producción. Este split comparte el dominio del corpus y no incluye reseñas neutrales. Por tanto, el umbral no soluciona por sí solo las predicciones neutrales o mixtas de alta confianza observadas en los escenarios de despliegue.

La selección ajusta un umbral de abstención; no realiza temperature scaling ni convierte las probabilidades del modelo en probabilidades calibradas.

La curva completa está en `curve.json`; las predicciones por id están en `val_select_predictions.csv`. La configuración `config/tool.yaml` se actualizó con este umbral y la ruta de este reporte.
