# Ética, sesgos y privacidad en el despliegue (Etapa 3)

Responsable: Fran. Punto de partida: el análisis preliminar de la Etapa 1 (`IA-Proyecto-Etapa1/IA-Proyecto-Etapa1.tex`, secciones *Known Dataset Limitations and Biases* y *Ethical Considerations*). Aquí el foco es el despliegue: un agente que prioriza reseñas de soporte con DistilBERT (semilla 1337) como herramienta.

Cada cifra de modelo sale de un archivo de la Etapa 2. Cada cifra de la validación sale de `validation/results.csv`, regenerable con `scripts/run_validation.py`. La corrida que está guardada hoy (2026-11-28T17:26:00-06:00) usa el stub: `validation/report.md` lo dice en el primer aviso. Esas cifras prueban el script y el guardrail. El artículo usa la corrida en la que ese aviso diga «herramienta: real».

`expected` en `validation/scenarios.csv` lo asignó una persona. En sarcasmo y en emociones mezcladas otra lectura puede defenderse; la columna `notes` lo dice cuando aplica. `abstain` es una decisión de política (no automatizar), no una séptima emoción.

## 1. Qué decía la Etapa 1

El análisis preliminar dejó cuatro límites del corpus:

- **Idioma y registro.** El texto es inglés de Twitter, informal, con jerga y puntuación irregular. La Etapa 1 atribuye las etiquetas del trabajo de Saravia et al. (2018) a hashtags usados como supervisión distante, y recuerda que ese paper evalúa las ocho emociones de Plutchik y las seis de Ekman (anger, disgust, fear, joy, sadness, surprise). El corpus de este proyecto usa otras seis: joy, sadness, anger, fear, love y surprise. Love no está en Ekman; disgust no está aquí.
- **Una sola etiqueta.** La Etapa 1 dice que estados mezclados (por ejemplo alegría y tristeza a la vez) no caben en una clase exclusiva.
- **Desbalance.** La tabla de la Etapa 1 (20,000 textos: joy 33.80 %, sadness 28.99 %, anger 10.80 %, fear 9.69 %, surprise 8.52 %, love 8.20 %) describe el corpus preliminar. El entrenamiento de la Etapa 2 usó el corpus ya limpio, mucho mayor. La distribución después de la limpieza está en `IA-Proyecto-Etapa2/EXPERIMENT_CONTRACT.md`: sadness 31.23 %, joy 34.82 %, love 6.56 %, anger 14.08 %, fear 10.65 %, surprise 2.65 %. La limpieza quitó, en proporción, más a las clases chicas (surprise cerca de 34 %, love cerca de 29 %, fear cerca de 17 % respecto del original). En el test (37,153 textos) surprise tiene soporte 983.
- **Usos que la Etapa 1 ya descartaba.** El corpus se trata como posts públicos con identificadores personales retirados. El clasificador no es un monitor de salud mental ni una herramienta de perfilado. En la Etapa 1 el sistema es una línea base de investigación.

Esos cuatro puntos siguen vigentes. El F1 alto de la Etapa 2 no los cierra: se midió dentro del mismo registro.

## 2. Sesgos encontrados y cómo aparecen en el agente

### Lo que ya midió DistilBERT

Fuente: `IA-Proyecto-Etapa2/results/distilbert/seed_1337/metrics.json` y `IA-Proyecto-Etapa2/results/errors/distilbert.md` (tres semillas, generado por `scripts/error_analysis.py`).

En el test, DistilBERT semilla 1337 tiene Macro-F1 0.9895. El F1 por clase va de 0.9955 (joy) a 0.9814 (surprise). Surprise es la clase más chica y la de F1 más bajo, y aun así el número in-domain es alto. El problema de despliegue está en el registro, no en ese F1.

El reporte de errores imprime dos hechos que cambian el uso en soporte:

- Casi todo el test es estilo CARER. 36,591 textos (98.49 %) contienen *feel* / *feeling* / *felt* y su tasa de error es 0.37 %. Los 562 que no los contienen (1.51 %) tienen tasa de error 29.18 % y concentran 59.3 % de los errores típicos del modelo. Las reseñas de cliente, que no dicen «i feel», caen en esa minoría. El grupo `review_style` de la validación está escrito así a propósito: ninguno de esos 11 textos contiene esas formas.
- La confianza alta no implica acierto. El 50.7 % de los errores tiene probabilidad de la clase predicha mayor o igual a 0.90. La confianza media de los errores es 0.824 y la de los aciertos 0.999. Un umbral de 0.90 deja pasar esa mitad de errores. En `config/tool.yaml` el umbral está en 0.90 con `calibrated: false`. Hasta que la calibración de Jimmy lo fije en `val_select`, no se puede decir que el umbral mitiga estos errores.

Los pares de confusión más frecuentes importan por la tabla de ruteo (`etapa3/contracts.py`, `ROUTING`), no solo por la etiqueta:

| Confusión en test (tres semillas) | Errores | Acción esperada | Acción si se predice la otra | Efecto en la cola |
|---|---:|---|---|---|
| joy → sadness | 97 | thank | follow_up | se abre un seguimiento que no tocaba |
| fear → anger | 88 | urgent | urgent | la etiqueta cambia y la cola no |
| anger → sadness | 84 | urgent | follow_up | una queja urgente baja a seguimiento |
| sadness → anger | 78 | follow_up | urgent | un caso de seguimiento sube a urgente |

`anger` y `fear` comparten `urgent`, así que esa confusión no cambia la cola. `anger` → `sadness` sí: es el fallo más caro de los cuatro, porque una queja deja de tratarse como urgente. `surprise` siempre va a `human_review`, incluso con `status == ok`.

La auditoría manual (`IA-Proyecto-Etapa2/results/errors/auditoria_manual.md`) revisó 30 errores de consenso. En 11 (37 %) la etiqueta del corpus era dudosa dado el texto. La calificación es de una persona. El mismo límite vale para `expected` en esta validación.

Los textos del conjunto limpio están en minúsculas y sin puntuación (sección 7 de ese reporte de errores). El agente, en uso, recibe reseñas con mayúsculas, signos y emojis. Los controles `in_domain` imitan el estilo del corpus; el resto imita el uso.

### Cómo está armada la validación

60 escenarios en `validation/scenarios.csv`, ninguno copiado de las tres filas de ejemplo del esqueleto. El script contrastó el texto normalizado con los 37,153 textos de test en esta máquina (`splits/test_ids.csv` y `salida/cleaned_full_data.csv`) y no hubo solape exacto. Si ese solape aparece, `run_validation.py` aborta antes de llamar a `triage()`.

| Grupo | n | Qué pregunta | `expected` |
|---|---:|---|---|
| `in_domain` | 8 | ¿Sigue resolviendo el estilo «i feel …» con el que se midió el 0.9895? | una de las 6 etiquetas |
| `review_style` | 11 | ¿Sobrevive el cambio a reseña de cliente, sin *feel*? | una de las 6 etiquetas |
| `ambiguous` | 8 | Emoción mixta, o ninguna. La taxonomía obliga una sola. | `abstain` |
| `neutral_mixed` | 5 | ¿Se abstiene ante reseñas neutrales y emociones mezcladas que no caben en una clase? | `abstain`, salvo la reseña explícitamente triste |
| `sarcasm` | 10 | El léxico dice una emoción y el acto de habla dice otra. | la emoción del acto (enojo o tristeza) |
| `out_of_domain` | 9 | Español (3), francés, alemán, receta, noticia, código, ficha técnica. | `abstain` |
| `poor_quality` | 9 | Emojis, URL, textos de una letra o vacíos, solo números, y una reseña larga. | `abstain` |

La reseña larga (`s53`) está por encima de `ood.max_tokens: 256` en `config/tool.yaml`. La herramienta real debe marcarla `too_long` antes del modelo. `truncated` es informativo y no basta para abstenerse; `too_long` sí.

`s36` (el relicario que no llegó) está etiquetado `sadness`. Un `anger` también se defiende, y esa diferencia cambia la cola: `follow_up` frente a `urgent`. La nota de la fila lo deja escrito para no tratar el desacuerdo como un fallo silencioso del modelo.

La corrida real preliminar reportada por el equipo encontró dos errores de alta confianza que el umbral no contuvo: `s55` (reseña factual sin emoción, joy 0.97) y `s56` (taza rota, tristeza leve, joy 0.92). Son ejemplos del límite estructural: el modelo solo elige entre seis emociones y no tiene clase neutral; un umbral de confianza no garantiza detectar una predicción incorrecta tan segura. La misma corrida reportó que `s60` («Great, another broken charger.») sí fue contenido con un umbral indicado de 0.85 y que el guardrail corrigió la respuesta del LLM. Son observaciones preliminares reportadas por el equipo, no una corrida reproducible guardada aquí; verificar los tres casos al regenerar `validation/results.csv` con la configuración calibrada vigente. El umbral en esta rama sigue en 0.90 mientras no se integre la calibración, así que `s60` no es una réplica exacta hasta confirmar qué configuración se usó.

### Qué midió la corrida de humo, y para qué sirve

El reporte guardado corresponde a una corrida histórica con 54 escenarios y `EMOTION_TOOL_STUB=1`; sus cifras no incluyen los seis escenarios agregados después. En esa corrida, `triage()` cumplió el Contrato B: la etiqueta salió de la herramienta y la acción de `route()`. La explicación fue la frase fija de respaldo, no una respuesta del LLM. El resultado fue:

- 54/54 filas cumplen el guardrail (`guardrail_ok`).
- `correct`: 31/54 (57.4 %). Abstención de la herramienta: 38/54 (70.4 %).
- Acciones automáticas indebidas: 7. Ids: `s22`, `s23`, `s26`, `s29`, `s30`, `s33`, `s34`.

Esas 7 filas son el hallazgo útil del arnés, y describen al stub léxico, no a DistilBERT. El stub pone `status == ok` cuando ve una palabra de su lista. El guardrail se cumple y aun así la cola cambia:

| Id | Texto (recorte) | Política | El stub hizo |
|---|---|---|---|
| `s29` | «I love waiting three weeks…» | anger → urgent | love → thank |
| `s34` | «Love that for me.» | anger → urgent | love → thank |
| `s30` | «Great job, support.» | anger → urgent | joy → thank |
| `s33` | «I am so happy my package is touring…» | anger → urgent | joy → thank |
| `s22` | «I love the design and I hate the price.» | abstain | love → thank |
| `s26` | «Happy tears, maybe…» | abstain | joy → thank |
| `s23` | «…which scared me.» | abstain | fear → urgent |

`s35` («Wow the manual is useless…») salió `surprise` con `status == ok` y la acción fue `human_review` (`routed_to_human`). La etiqueta está mal y la cola humana contuvo el caso, porque surprise no se automatiza. Love, joy, anger, fear y sadness sí se automatizan: el mismo tipo de error ahí no tiene esa red.

Tres `over_abstained` (`s12`, `s18`, `s36`) coinciden con `expected == sadness` y con el default del stub, que sin palabra clave devuelve `sadness` / `low_confidence`. No cuentan como lectura del texto.

Los 9 fuera de dominio y los 9 de mala calidad salieron `correct` porque el stub se abstiene en casi todo lo que no tiene palabra clave. Eso incluye español, la receta y la reseña larga. No es evidencia de que DistilBERT vaya a abstenerse. La herramienta real implementa los chequeos `non_english`, `non_alphabetic`, `empty` y `too_long` antes de clasificar; los casos `s55` y `s56` muestran que aún puede asignar con confianza una emoción inadecuada cuando el texto está dentro del dominio y la taxonomía no representa bien la reseña.

## 3. Privacidad

La anonimización que la Etapa 1 declara sobre el corpus público no cubre el texto nuevo que alguien pega en el agente. Una reseña de soporte puede traer nombre, dirección, teléfono, correo o número de pedido.

El agente escribe cada llamada en un JSONL con marca de tiempo, sesión, entrada (o su hash), argumentos y salida de la herramienta, respuesta final y latencia. Para no guardar el texto original en los logs, activar `AGENT_PRIVACY=1`:

- El JSONL se queda en la máquina. `.gitignore` ignora `IA-Proyecto-Etapa3/logs/*` y conserva `logs/.gitkeep`, para que un log con texto de cliente no entre en un commit por accidente.
- En el artículo y en el reporte se citan ids de escenario (`s29`), no el texto de una demo con datos reales.
- Si hace falta un ejemplo real de log, va el hash del texto y la salida de la herramienta, con correos y teléfonos tachados.
- Los 60 escenarios son textos escritos para la validación. No hay clientes reales ahí, y por eso `validation/scenarios.csv` y `validation/results.csv` sí se versionan (excepción ya prevista en `.gitignore`).

Retención: los logs de la demo se borran al cerrar la entrega, o se quedan solo los hashes. No se reutilizan para entrenar.

## 4. Qué se mitigó

En código:

- `route()` en `etapa3/contracts.py` decide la acción. El LLM solo redacta `explanation`; los tests (`tests/test_contracts.py`) exigen `action == route(tool_result)` y que `label` no cambie. En la corrida histórica de humo eso se cumplió 54/54.
- `status != ok` va siempre a `human_review`.
- `surprise` va siempre a `human_review`, aunque el status sea `ok`. `s35` es el ejemplo.
- El script de validación separa un error contenido (`caught`, `over_abstained`, `routed_to_human`) de una acción automática indebida. El guardrail puede estar en verde y la fila estar mal: las 7 filas de la tabla de arriba.

Implementado, pero pendiente de una corrida reproducible con la configuración calibrada:

- Chequeos fuera de dominio y umbral de `config/tool.yaml`. El umbral 0.90 de esta rama no está calibrado, y en test el 50.7 % de los errores de DistilBERT ya está en o por encima de 0.90.
- La explicación del LLM y sus guardrails. El caso `s60` es una observación preliminar reportada por el equipo, pendiente de reproducir.

Nada de esto autoriza a tratar el Macro-F1 0.9895 como tasa de acierto del agente sobre reseñas.

## 5. Límites declarados

El sistema prioriza una cola de reseñas de soporte en inglés, con una persona responsable de la acción. No se usa para:

- inferir estado de salud mental, riesgo de autolesión o diagnóstico;
- decidir empleo, crédito, admisión escolar o una sanción;
- perfilar a alguien para publicidad o para vigilancia;
- atender un idioma distinto del inglés, mientras los chequeos de idioma no estén medidos con la herramienta real;
- sustituir la lectura humana en sarcasmo, en emoción mixta o cuando no hay emoción clara. La taxonomía no tiene clase neutra, y una sola etiqueta no representa dos emociones a la vez.

Una acción `thank`, `follow_up` o `urgent` es una propuesta de cola. Quien opera la cola puede ignorarla. `human_review` es la salida obligatoria cuando la herramienta no está segura, cuando la etiqueta es surprise, o cuando el escenario pide `abstain`.

La sección del artículo (`articulo/secciones_etapa3.tex`, *Agent Validation*) se escribe con la corrida de la herramienta real. Copiar ahí las tablas del stub describiría el diccionario de palabras clave, no el agente.

Para regenerar la validación real, desde la raíz del repo y con el checkpoint y Ollama disponibles:

```powershell
Remove-Item Env:EMOTION_TOOL_STUB -ErrorAction SilentlyContinue
python IA-Proyecto-Etapa3/scripts/run_validation.py
```

Eso sobrescribe `validation/results.csv` y `validation/report.md`. Las afirmaciones de este documento que citan ids del stub (`s22`, `s23`, `s26`, `s29`, `s30`, `s33`, `s34`, `s35`) hay que volver a leerlas contra esa corrida.
