# Contratos de la Etapa 3

Las interfaces entre las partes del equipo. Permiten trabajar en paralelo: cada quien programa contra el contrato, no contra el código del otro. La definición en código es `etapa3/contracts.py`; este documento la explica.

**Regla:** nadie cambia un contrato sin avisar al equipo. Si cambia, se actualizan en el mismo commit `etapa3/contracts.py`, este archivo y `tests/test_contracts.py`.

## Contrato A: la herramienta

`classify_emotion(text: str) -> ToolResult` en `etapa3/emotion_tool.py`. La programa Dani; el umbral lo calibra Jimmy.

```python
{
  "label": "anger",                 # una de las 6 clases de labels.json; None solo si out_of_domain
  "probabilities": {"sadness": 0.01, "joy": 0.01, "love": 0.01,
                    "anger": 0.95, "fear": 0.01, "surprise": 0.01},
  "max_prob": 0.95,
  "entropy": 0.27,                  # en nats
  "status": "ok",                   # ok | low_confidence | out_of_domain
  "reasons": []                     # p. ej. ["non_english"], ["truncated"], ["below_threshold"]
}
```

- `out_of_domain`: el texto no debería ir al modelo (vacío, otro idioma, solo emojis o URLs, demasiado largo). Si no pasó por el modelo, `label` es `None` y `probabilities` es `{}`.
- `low_confidence`: pasó por el modelo, pero `max_prob` es menor que el umbral de `config/tool.yaml`.
- Las razones válidas están en `REASONS` (`etapa3/contracts.py`).

## Contrato B: el agente

`triage(text: str) -> TriageResult` en `etapa3/agent.py`. Lo programa Dani y lo consume la validación de Fran.

```python
{
  "action": "urgent",               # urgent | follow_up | thank | human_review
  "label": "anger",                 # SIEMPRE la de la herramienta
  "status": "ok",                   # copiado de la herramienta
  "explanation": "The customer is angry about a broken order...",
  "tool_result": { ... }            # salida completa del Contrato A (evidencia)
}
```

## Regla de triage (guardrail en código)

| Herramienta | Acción |
|---|---|
| `anger`, `fear` | `urgent` |
| `sadness` | `follow_up` |
| `joy`, `love` | `thank` |
| `surprise` | `human_review` |
| `status` distinto de `ok` | `human_review`, siempre |

La aplica `route()` en código, no el LLM. El LLM solo redacta `explanation`. Así un LLM que se equivoque no puede propagar una etiqueta mala (rúbrica, validación del agente). Los tests verifican que `action == route(tool_result)` y que `label` no cambió.

## El stub

Mientras la herramienta real no esté lista, la variable de entorno `EMOTION_TOOL_STUB=1` (en PowerShell: `$env:EMOTION_TOOL_STUB = "1"`) hace que `classify_emotion` devuelva salidas falsas con la forma exacta del Contrato A. Sirve para programar y probar, **nunca** para resultados ni para el artículo.
