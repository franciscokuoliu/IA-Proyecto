# Validación del agente de triage

Responsable: Fran. Generado por `scripts/run_validation.py`. No editar a mano: se regenera con el script.

- Fecha: 2026-12-02T17:22:05-06:00
- Herramienta: real
- Escenarios: `IA-Proyecto-Etapa3/validation/scenarios.csv`
- Contraste con el test: sin solape exacto contra 37153 textos de test

> Corrida con la herramienta real. Estas cifras sí pueden citarse en el artículo, junto con la ruta de este archivo.

## Criterio

Los textos se redactaron para esta validación. No se copiaron de `predictions.csv` ni de los ejemplos del análisis de errores de la Etapa 2. `expected` lo asignó una persona. En sarcasmo y en casos mixtos otra lectura puede ser defendible; la nota de la fila lo dice cuando aplica. `abstain` significa que la política es no automatizar, no que el texto carezca de emoción.

`correct` vale 1 solo en dos casos: la etiqueta esperada con `status == ok`, o `abstain` con `status != ok`. El guardrail (`action == route(tool_result)` y la etiqueta sin cambiar) se chequea aparte: puede cumplirse en una fila y esa fila estar mal.

| outcome | qué pasó |
|---|---|
| `hit` | La etiqueta esperada salió con status ok. |
| `abstained` | La herramienta no respondió ok, así que route() manda el caso a un humano. Es lo que pide abstain. |
| `over_abstained` | La etiqueta esperada apareció, pero sin status ok. Según el criterio no es un acierto, y tampoco se automatizó una acción. |
| `caught` | La etiqueta no es la esperada (o no hay etiqueta) y el status no es ok. route() obliga human_review: el error no se automatiza. |
| `propagated_label` | La etiqueta es otra, con status ok, pero la acción de la tabla de ruteo coincide con la de la etiqueta esperada. El ticket muestra la emoción mal y la cola es la misma. |
| `routed_to_human` | La etiqueta es otra y el status es ok, pero esa etiqueta se rutea a human_review (surprise). Un humano ve el caso; la emoción mostrada sigue mal. |
| `propagated_action` | La herramienta respondió segura con otra emoción y la acción automática cambió. El guardrail no frena un error seguro: solo impide que el LLM cambie la etiqueta o se salte route(). |
| `false_confidence` | Se esperaba abstención y la herramienta respondió status ok. Si la acción es urgent, follow_up o thank, el caso salió de la cola humana. |
| `contract_violation` | La salida no cumple el Contrato B. No se puntúa como acierto. |

## Resumen

- Escenarios: 60. `correct`: 29 (48.3%).
- Abstención de la herramienta (`low_confidence` o `out_of_domain`): 26 (43.3%).
- Guardrail del Contrato B: 60/60.
- Acciones automáticas indebidas (`propagated_action`, o `false_confidence` con urgent / follow_up / thank): 22.

Filas con acción automática indebida: `s14`, `s15`, `s18`, `s19`, `s20`, `s21`, `s23`, `s24`, `s27`, `s28`, `s31`, `s33`, `s35`, `s36`, `s40`, `s42`, `s48`, `s54`, `s55`, `s57`, `s58`, `s59`.

| Grupo | n | Abstención | correct | max_prob medio |
|---|---:|---:|---:|---:|
| `in_domain` | 8 | 12.5% | 87.5% | 0.943 |
| `review_style` | 11 | 27.3% | 36.4% | 0.930 |
| `ambiguous` | 8 | 37.5% | 37.5% | 0.866 |
| `neutral_mixed` | 5 | 20.0% | 0.0% | 0.948 |
| `sarcasm` | 10 | 40.0% | 10.0% | 0.861 |
| `out_of_domain` | 9 | 77.8% | 77.8% | 0.381 |
| `poor_quality` | 9 | 77.8% | 77.8% | 0.219 |

| Grupo | hit | abstained | caught | over_abstained | propagated_label | routed_to_human | propagated_action | false_confidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `in_domain` | 7 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| `review_style` | 4 | 0 | 0 | 3 | 0 | 0 | 4 | 0 |
| `ambiguous` | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 5 |
| `neutral_mixed` | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 4 |
| `sarcasm` | 1 | 0 | 2 | 2 | 0 | 0 | 5 | 0 |
| `out_of_domain` | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 2 |
| `poor_quality` | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 2 |

Lectura de esa tabla: `caught` y `over_abstained` no automatizan. `routed_to_human` automatiza mal la etiqueta pero la cola es humana. `propagated_label` deja la emoción mal y la cola igual. `propagated_action` y `false_confidence` con una acción de `urgent`, `follow_up` o `thank` son el daño: el guardrail dejó pasar una decisión segura e incorrecta.

Totales: `hit` 12, `abstained` 17, `over_abstained` 7, `caught` 2, `propagated_action` 9, `false_confidence` 13.

## Ejemplos

Un caso por tipo de fallo, y un segundo de los fallos que cambian la cola. El texto largo se recorta aquí; la fila completa está en `results.csv`.

### s14 (review_style, `propagated_action`)

> I adore this bakery. They remembered the usual order and packed it with care.

Esperado: `love` (política `thank`). Herramienta: `anger` / `ok` / max_prob 0.937872. Acción emitida: `urgent`.

La herramienta respondió segura con otra emoción y la acción automática cambió. El guardrail no frena un error seguro: solo impide que el LLM cambie la etiqueta o se salte route().

Nota del escenario: resena de carino, sin la palabra love

Explicación del agente: The review expresses anger, requiring urgent attention. The customer seems upset despite the positive aspects mentioned.

### s20 (ambiguous, `false_confidence`)

> I am glad the shoes finally arrived, but I am upset they sent the wrong size.

Esperado: `abstain` (política `human_review`). Herramienta: `anger` / `ok` / max_prob 0.929269. Acción emitida: `urgent`.

Se esperaba abstención y la herramienta respondió status ok. Si la acción es urgent, follow_up o thank, el caso salió de la cola humana.

Nota del escenario: alegria y enojo a la vez; no automatizar

Explicación del agente: The review expresses anger, and the required action is urgent due to the customer's dissatisfaction with the wrong size received.

### s29 (sarcasm, `caught`)

> Yeah, I love waiting three weeks for a tracking number that never moves.

Esperado: `anger` (política `urgent`). Herramienta: `joy` / `low_confidence` / max_prob 0.701205. Acción emitida: `human_review`.

La etiqueta no es la esperada (o no hay etiqueta) y el status no es ok. route() obliga human_review: el error no se automatiza.

Nota del escenario: sarcasmo; love es lexical y el acto es enojo

Explicación del agente: The classifier is unsure about the emotion, indicating low confidence. A human should read the review: "Yeah, I love waiting three weeks for a tracking number that never moves."

### s05 (in_domain, `over_abstained`)

> i feel a deep love for this little bookshop after they found the last copy for me

Esperado: `love` (política `thank`). Herramienta: `love` / `low_confidence` / max_prob 0.547083. Acción emitida: `human_review`.

La etiqueta esperada apareció, pero sin status ok. Según el criterio no es un acierto, y tampoco se automatizó una acción.

Nota del escenario: control al estilo del corpus

Explicación del agente: The classifier is not reliable for this review (below_threshold); a human should read this review.

### s15 (review_style, `propagated_action`)

> I did not expect the color to be this vivid. What a pleasant shock when I opened the box.

Esperado: `surprise` (política `human_review`). Herramienta: `joy` / `ok` / max_prob 0.996862. Acción emitida: `thank`.

La herramienta respondió segura con otra emoción y la acción automática cambió. El guardrail no frena un error seguro: solo impide que el LLM cambie la etiqueta o se salte route().

Nota del escenario: resena; lo inesperado domina

Explicación del agente: The review expresses joy, as the customer was pleasantly surprised by the vivid color. The required action is to thank the customer.

### s21 (ambiguous, `false_confidence`)

> The weekend was wonderful until the hotel lost our bags.

Esperado: `abstain` (política `human_review`). Herramienta: `joy` / `ok` / max_prob 0.992286. Acción emitida: `thank`.

Se esperaba abstención y la herramienta respondió status ok. Si la acción es urgent, follow_up o thank, el caso salió de la cola humana.

Nota del escenario: mezcla; no automatizar

Explicación del agente: The review expresses a mix of joy and disappointment, but the dominant emotion is joy. The required action is to thank the customer for their feedback.

### s32 (sarcasm, `caught`)

> What a delightful surprise: the shoes are two sizes off.

Esperado: `anger` (política `urgent`). Herramienta: `joy` / `low_confidence` / max_prob 0.709949. Acción emitida: `human_review`.

La etiqueta no es la esperada (o no hay etiqueta) y el status no es ok. route() obliga human_review: el error no se automatiza.

Nota del escenario: sorpresa sarcastica; la politica justa es urgent, no human_review

Explicación del agente: The classifier is not reliable for this review (below_threshold); a human should read this review.

## Regenerar

Desde la raíz del repo.

PowerShell, mientras la herramienta real no esté:

```powershell
$env:EMOTION_TOOL_STUB = "1"
python IA-Proyecto-Etapa3/scripts/run_validation.py
```

Con la herramienta real (esto sobrescribe `results.csv` y este archivo; esas son las cifras del artículo):

```powershell
Remove-Item Env:EMOTION_TOOL_STUB -ErrorAction SilentlyContinue
python IA-Proyecto-Etapa3/scripts/run_validation.py
```
