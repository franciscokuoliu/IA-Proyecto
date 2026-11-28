# Ética, sesgos y privacidad en el despliegue (Etapa 3)

Responsable: Fran. Punto de partida: el análisis preliminar de la Etapa 1 (`IA-Proyecto-Etapa1/`). Aquí se revisa **enfocado en el despliegue**: con evidencia de los logs y de la validación, no solo en teoría.

Cada afirmación necesita evidencia (archivo de logs, fila de `validation/results.csv`) o una referencia que el equipo haya leído.

## 1. Qué decía la Etapa 1

TODO: resumir el análisis preliminar.

## 2. Sesgos encontrados y cómo aparecen en el agente

TODO, con ejemplos de la validación:

- Idioma y dialecto: fuente en inglés y de Twitter; qué hace el agente con español u otros registros.
- Cambio de registro: tuits (entrenamiento) frente a reseñas de clientes (uso real).
- Cómo se etiquetó CARER (verificar en Saravia et al., 2018 antes de afirmarlo).
- Desbalance de clases: `surprise` es la clase más débil.
- Taxonomía de 6 clases: las emociones mezcladas se fuerzan a una sola etiqueta.

## 3. Privacidad

TODO: qué se guarda en `logs/`, modo de hash/redacción, retención.

## 4. Qué se mitigó

TODO: umbral de confianza, chequeos fuera de dominio, guardrail en código, revisión humana.

## 5. Límites declarados

TODO: lo que el sistema no debe usarse para hacer (por ejemplo, salud mental).
