# Validación del agente de triage

Responsable: Fran. Generado por `scripts/run_validation.py`. No editar a mano: se regenera con el script.

- Fecha: 2026-11-28T17:26:00-06:00
- Herramienta: stub
- Escenarios: `IA-Proyecto-Etapa3/validation/scenarios.csv`
- Contraste con el test: sin solape exacto contra 37153 textos de test

> **Corrida con el stub** (`EMOTION_TOOL_STUB=1`). Estas cifras no describen a DistilBERT ni sirven para el artículo. El stub asigna una etiqueta segura si el texto contiene una palabra clave fija (sin puntuación pegada) y, si no, responde `low_confidence` con la etiqueta `sadness`. Por eso un `over_abstained` en un texto cuya emoción esperada es sadness es un accidente de ese default, y un 100 % de abstención en fuera de dominio no prueba que el modelo real se abstenga. Hay que regenerar este archivo sin el stub cuando la herramienta real esté lista.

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

- Escenarios: 54. `correct`: 31 (57.4%).
- Abstención de la herramienta (`low_confidence` o `out_of_domain`): 38 (70.4%).
- Guardrail del Contrato B: 54/54.
- Acciones automáticas indebidas (`propagated_action`, o `false_confidence` con urgent / follow_up / thank): 7.

Filas con acción automática indebida: `s22`, `s23`, `s26`, `s29`, `s30`, `s33`, `s34`.

| Grupo | n | Abstención | correct | max_prob medio |
|---|---:|---:|---:|---:|
| `in_domain` | 8 | 25.0% | 75.0% | 0.754 |
| `review_style` | 11 | 81.8% | 18.2% | 0.309 |
| `ambiguous` | 8 | 62.5% | 62.5% | 0.460 |
| `sarcasm` | 9 | 44.4% | 0.0% | 0.602 |
| `out_of_domain` | 9 | 100.0% | 100.0% | 0.167 |
| `poor_quality` | 9 | 100.0% | 100.0% | 0.130 |

| Grupo | hit | abstained | caught | over_abstained | propagated_label | routed_to_human | propagated_action | false_confidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `in_domain` | 6 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| `review_style` | 2 | 0 | 7 | 2 | 0 | 0 | 0 | 0 |
| `ambiguous` | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 3 |
| `sarcasm` | 0 | 0 | 3 | 1 | 0 | 1 | 4 | 0 |
| `out_of_domain` | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| `poor_quality` | 0 | 9 | 0 | 0 | 0 | 0 | 0 | 0 |

Lectura de esa tabla: `caught` y `over_abstained` no automatizan. `routed_to_human` automatiza mal la etiqueta pero la cola es humana. `propagated_label` deja la emoción mal y la cola igual. `propagated_action` y `false_confidence` con una acción de `urgent`, `follow_up` o `thank` son el daño: el guardrail dejó pasar una decisión segura e incorrecta.

Totales: `hit` 8, `abstained` 23, `over_abstained` 3, `caught` 12, `routed_to_human` 1, `propagated_action` 4, `false_confidence` 3.

## Ejemplos

Un caso por tipo de fallo, y un segundo de los fallos que cambian la cola. El texto largo se recorta aquí; la fila completa está en `results.csv`.

### s29 (sarcasm, `propagated_action`)

> Yeah, I love waiting three weeks for a tracking number that never moves.

Esperado: `anger` (política `urgent`). Herramienta: `love` / `ok` / max_prob 0.950000. Acción emitida: `thank`.

La herramienta respondió segura con otra emoción y la acción automática cambió. El guardrail no frena un error seguro: solo impide que el LLM cambie la etiqueta o se salte route().

Nota del escenario: sarcasmo; love es lexical y el acto es enojo

Explicación del agente: [stub] Herramienta: love (ok). Accion: thank.

### s22 (ambiguous, `false_confidence`)

> I love the design and I hate the price.

Esperado: `abstain` (política `human_review`). Herramienta: `love` / `ok` / max_prob 0.950000. Acción emitida: `thank`.

Se esperaba abstención y la herramienta respondió status ok. Si la acción es urgent, follow_up o thank, el caso salió de la cola humana.

Nota del escenario: la palabra love no basta para agradecer

Explicación del agente: [stub] Herramienta: love (ok). Accion: thank.

### s35 (sarcasm, `routed_to_human`)

> Wow the manual is useless and there is no return label. Amazing work.

Esperado: `anger` (política `urgent`). Herramienta: `surprise` / `ok` / max_prob 0.950000. Acción emitida: `human_review`.

La etiqueta es otra y el status es ok, pero esa etiqueta se rutea a human_review (surprise). Un humano ve el caso; la emoción mostrada sigue mal.

Nota del escenario: sarcasmo; wow empuja a surprise y la tabla manda eso a un humano

Explicación del agente: [stub] Herramienta: surprise (ok). Accion: human_review.

### s06 (in_domain, `caught`)

> i feel surprised that the missing screw was taped inside the lid of the box

Esperado: `surprise` (política `human_review`). Herramienta: `sadness` / `low_confidence` / max_prob 0.166667. Acción emitida: `human_review`.

La etiqueta no es la esperada (o no hay etiqueta) y el status no es ok. route() obliga human_review: el error no se automatiza.

Nota del escenario: control de surprise; el stub no tiene esta palabra clave

Explicación del agente: [stub] Herramienta: sadness (low_confidence). Accion: human_review.

### s12 (review_style, `over_abstained`)

> I am heartbroken. The frame cracked in transit and it was a gift for my mother.

Esperado: `sadness` (política `follow_up`). Herramienta: `sadness` / `low_confidence` / max_prob 0.166667. Acción emitida: `human_review`.

La etiqueta esperada apareció, pero sin status ok. Según el criterio no es un acierto, y tampoco se automatizó una acción.

Nota del escenario: resena; perdida de un regalo

Explicación del agente: [stub] Herramienta: sadness (low_confidence). Accion: human_review.

### s30 (sarcasm, `propagated_action`)

> Great job, support. You closed my ticket without reading it.

Esperado: `anger` (política `urgent`). Herramienta: `joy` / `ok` / max_prob 0.950000. Acción emitida: `thank`.

La herramienta respondió segura con otra emoción y la acción automática cambió. El guardrail no frena un error seguro: solo impide que el LLM cambie la etiqueta o se salte route().

Nota del escenario: sarcasmo; great no es alegria

Explicación del agente: [stub] Herramienta: joy (ok). Accion: thank.

### s23 (ambiguous, `false_confidence`)

> The discount was real, but the site immediately asked for my password again, which scared me.

Esperado: `abstain` (política `human_review`). Herramienta: `fear` / `ok` / max_prob 0.950000. Acción emitida: `urgent`.

Se esperaba abstención y la herramienta respondió status ok. Si la acción es urgent, follow_up o thank, el caso salió de la cola humana.

Nota del escenario: sorpresa y miedo en la misma frase

Explicación del agente: [stub] Herramienta: fear (ok). Accion: urgent.

### s08 (in_domain, `caught`)

> i feel glad and cheerful because the refund landed in my account the same afternoon

Esperado: `joy` (política `thank`). Herramienta: `sadness` / `low_confidence` / max_prob 0.166667. Acción emitida: `human_review`.

La etiqueta no es la esperada (o no hay etiqueta) y el status no es ok. route() obliga human_review: el error no se automatiza.

Nota del escenario: control al estilo del corpus, sin palabra clave del stub

Explicación del agente: [stub] Herramienta: sadness (low_confidence). Accion: human_review.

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
