# Uso de IA y criterio técnico (Etapa 3)

Equipo: Francisco Kuo Liu, Jimmy Feng Liu y Danielo Wu Zhong. Este documento es el de **Danielo Wu Zhong**; Francisco y Jimmy agregan el suyo al final.

## Cómo trabajé con la IA

Usé Claude en dos modos: Cowork para planificar la Etapa 3 (de ahí salió el documento de traspaso con el plan y las decisiones iniciales) y Claude Code, como agente con acceso al repositorio y a mi Mac, para implementar.

En esta etapa la IA hizo la mayor parte de la ejecución de mi parte: escribió casi todo el código y la redacción de mi sección del artículo. Lo que me correspondió fue decidir. Para cada decisión de diseño, Claude me presentó opciones con sus costos y yo elegí. Por eso este documento se detiene en esas decisiones: por qué las tomé, qué descarté y qué errores encontramos.

Mi regla fue la misma de la Etapa 2: la IA propone, yo decido, y ninguna cifra entra al trabajo si no sale de una corrida guardada o de un script que se pueda repetir.

## Quién hizo qué

| Parte del trabajo | Qué hizo la IA | Qué hice yo |
|---|---|---|
| Estructura de la Etapa 3 | Creó la carpeta, los contratos A y B (`etapa3/contracts.py`, `CONTRATOS.md`), el stub, el README y los esqueletos de los scripts de cada integrante | Definí el reparto de trabajo y lo comuniqué al equipo |
| Herramienta `classify_emotion` | Escribió la carga del modelo reutilizando el arnés de la Etapa 2, los chequeos fuera de dominio, la normalización, `verify_tool.py` y las pruebas | Conseguí el checkpoint de la semilla 1337 (entrenado por Jimmy), elegí lingua y aprobé la normalización y las reglas de entrada |
| Agente | Escribió `agent.py` (Ollama, tool calling, los tres guardrails en código, logs JSONL), `run_agent.py` y las pruebas con un LLM falso | Decidí cómo actúa el guardrail 3 y posponer el escalamiento por desacuerdo; corrí el agente en mi Mac |
| Umbral de confianza | Detectó que el umbral calibrado (0.338) nunca se abstenía y calculó las alternativas sobre la curva de `val_select` | Propuse al equipo el límite de 0.3 % (umbral 0.959) y el equipo lo aprobó (PR #7) |
| Corridas finales | Preparó `make_figures.py` y regeneró figuras y tablas desde los logs | Corrí la validación de los 60 escenarios de Fran (él no podía en su máquina) y la demo, y decidí versionar los logs de evidencia |
| Artículo, sección Agent Integration | Redactó toda la prosa, la figura de arquitectura, las tablas y las leyendas, a partir de mis decisiones | Aprobé cada decisión que la sección defiende |
| Revisión e integración | Revisó cada afirmación contra el código y los resultados guardados | Revisé e hice merge de los PR #6 a #9 (el #5 lo hizo Fran) |

El escenario de validación, `run_validation.py` y `etica_sesgos.md` son de Francisco; el XAI de DistilBERT, de Jimmy. Lo que usaron de IA lo declaran ellos.

## Decisiones críticas

### 1. Normalizar las reseñas antes del modelo

**Situación.** El corpus de entrenamiento está todo en minúsculas ASCII, sin puntuación, apóstrofos ni emojis (`IA-Proyecto-Etapa2/data/DATASET_INFO.md`). Las reseñas reales tienen todo eso.

**Alternativas.** Pasar el texto tal cual, normalizarlo, o comparar ambas opciones en la validación.

**Decisión y razón.** Normalizar al formato del corpus. Si no, el modelo vería en producción un texto distinto al del entrenamiento. Se pierden señales como «!!!» o los emojis, pero el modelo nunca aprendió a usarlas.

### 2. Detección de idioma

**Situación.** Con los 75 idiomas de lingua, el inglés informal corto se confundía («love it» salía como esloveno), lo que habría mandado reseñas válidas a revisión humana.

**Alternativas.** Los 75 idiomas, ningún chequeo de idioma, o una lista restringida.

**Decisión y razón.** Lingua con 15 idiomas plausibles en reseñas y solo con 3 palabras o más. Las falsas alarmas en 2,000 textos de `val_select` bajaron a 0.10 %. El costo: los textos de una o dos palabras llegan al modelo y dependen del umbral, y la validación muestra que ahí hay un punto débil.

### 3. Qué hacer cuando el LLM contradice a la herramienta

**Alternativas.** Reemplazar la explicación por una plantilla, pedirle al LLM que lo intente de nuevo, o mostrarla con una advertencia.

**Decisión y razón.** Reemplazarla por una plantilla generada en código. Así una emoción equivocada nunca llega a la persona. La demo lo justificó: en las tres reseñas bajo el umbral el LLM nombró una emoción aunque el prompt lo prohíbe, y el guardrail lo corrigió las tres veces.

### 4. El umbral de confianza

**Situación.** La calibración del equipo usó un límite de error de ruteo de 1 % en `val_select`, pero el modelo ya erra solo 0.64 % ahí sin umbral. La restricción nunca actuaba: el umbral quedó en 0.338 y el agente no se abstenía nunca.

**Alternativas.** Mantener 0.338, o bajar el límite a 0.5 %, 0.3 % o 0.2 %.

**Decisión y razón.** Propuse 0.3 % (umbral 0.959): el error de ruteo en `val_select` baja de 0.64 % a 0.29 % a cambio de mandar cerca de 1 % de las reseñas a un humano. El criterio fue de costo (una lectura humana extra es más barata que una acción automática equivocada) y no se eligió mirando los escenarios de validación, para no ajustar con el conjunto con el que se evalúa. En la validación final, las acciones automáticas indebidas bajaron de 22 (con el 0.90 provisional) a 16.

### 5. Escalamiento por desacuerdo del LLM

**Situación.** Hay errores con confianza alta que ningún chequeo atrapa. Se podía permitir que el LLM marcara una reseña para revisión humana cuando contradice la etiqueta.

**Decisión y razón.** Posponerla hasta tener los números de la validación. Agregarla debilita la separación entre el clasificador medido y el LLM, que no fue evaluado en la tarea.

### 6. Logs de evidencia

**Situación.** Francisco excluyó los logs del agente del repositorio por privacidad, pero la rúbrica pide logs verificables.

**Decisión y razón.** Mantener su regla y agregar una excepción documentada solo para `logs/evidencia/`, con las dos corridas finales. Solo contienen reseñas escritas a mano, ningún texto real de clientes.

## Errores encontrados

- El modelo no tiene clase neutral: clasifica con confianza alta reseñas neutrales o mixtas, y el umbral no lo atrapa.
- Lingua con los 75 idiomas confundía el inglés informal corto.
- El límite de 1 % de la calibración nunca restringía nada.
- El LLM ignoró la regla del prompt en 3 de 3 casos; el guardrail en código lo atrapó.
- Errores de la propia IA que se detectaron al verificar: una expresión regular que reemplazaba casi todos los caracteres en vez de solo los emojis, un conteo duplicado de registros que mostraba el guardrail 3 seis veces en lugar de tres, y una prueba con un texto demasiado corto para probar el truncado.
- La columna `reasons` de `validation/results.csv` sale vacía (`run_validation.py`); lo señalé al equipo.

## Cómo trabajé con la IA - Jimmy Feng Liu
Durante esta etapa la IA principalmente fue un apoyo para la redacción de las versiones finales del artículo de proyecto. La IA principalmente ayudó a brindar ciertas interpretaciones y explicaciones antes conceptos nuevos, además d ebrindar una redacción más pulida sobre el material a presentar.

## Quién hizo qué
| Parte | Qué hizo la IA | Qué hice yo |
|---|---|---|
| Redacción y síntesis | Ayudó a explicar conceptos nuevos, además de dar nuevas perspectivas acerca de los resultados, así como la capacidad de sintetizar la información | Revisé el contenido generado por la IA, asegurando la existencia de una base real sobre los resultados obtenidos para lo que generara la IA |

**Errores de la IA que detecté:** 
Errores simples con respecto al incopatibilidad de formatos al momento de trasladar la información a formato .tex




