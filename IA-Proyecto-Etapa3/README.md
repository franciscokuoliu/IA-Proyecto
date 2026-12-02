# Etapa 3: agente de triage de reseñas

El clasificador de la Etapa 2 (DistilBERT, semilla 1337, Macro-F1 0.9895 en test) se convierte en una **herramienta** que un **agente LLM en Ollama** (`qwen2.5:7b`, en la MacBook) llama por *tool calling*. Caso de uso: un equipo de soporte pega reseñas de clientes y el agente las prioriza (urgente, seguimiento, agradecer o revisión humana).

Por qué DistilBERT: está empatado estadísticamente con BERT-base (el IC del bootstrap pareado incluye 0 en las 3 semillas) y cuesta menos. Es el punto Pareto-óptimo de la Etapa 2.

Las interfaces entre las partes están en [`CONTRATOS.md`](CONTRATOS.md). Léanlo antes de empezar.

## Estructura

```
IA-Proyecto-Etapa3/
├── CONTRATOS.md            interfaces A (herramienta) y B (agente)
├── config/tool.yaml        umbral de confianza y reglas fuera de dominio
├── etapa3/
│   ├── contracts.py        contratos en código + regla de triage (route)
│   ├── emotion_tool.py     classify_emotion (real + stub)
│   └── agent.py            triage (Ollama + tool calling)
├── scripts/
│   ├── run_agent.py        CLI interactiva y por lotes
│   ├── calibrate_threshold.py
│   └── run_validation.py
├── tests/                  pruebas de los contratos
├── validation/             scenarios.csv, results.csv, report.md
├── results/calibration/    curva riesgo-cobertura y reporte del umbral
├── logs/                   JSONL de cada llamada (evidencia)
├── docs/etica_sesgos.md
└── articulo/               artículo IEEE (copia de la Etapa 2 + secciones_etapa3.tex)
```

El paquete se llama `etapa3/` y no `src/` porque la Etapa 2 ya tiene un paquete `src`, que se reutiliza para cargar el modelo; con el mismo nombre chocarían.

## Reparto

| Quién | Rama | Tareas |
|---|---|---|
| Dani | `feat/etapa3-herramienta-agente` | `emotion_tool.py` real, chequeos fuera de dominio, `agent.py` con Ollama, logs JSONL, `run_agent.py` |
| Jimmy | `feat/etapa3-calibracion-xai` | `calibrate_threshold.py` (solo `val_select`), XAI de DistilBERT (`IA-Proyecto-Etapa2/scripts/xai.py --model distilbert --seed 1337`) |
| Fran | `feat/etapa3-validacion-etica` | `scenarios.csv` (40 a 60 casos, ninguno del test), `run_validation.py`, `docs/etica_sesgos.md` |
| Los tres | cada quien en su rama | secciones del artículo |

Cada quien hace commit de su propia parte (la autoría se evalúa por commits). Se integra a `main` por PR.

## Cómo empezar (cada integrante)

**macOS / Linux:**

```bash
git checkout main && git pull
git checkout -b <tu-rama>          # ver tabla de reparto
source .venv/bin/activate
pip install -r IA-Proyecto-Etapa3/requirements.txt
EMOTION_TOOL_STUB=1 python -m unittest discover -s IA-Proyecto-Etapa3/tests -t IA-Proyecto-Etapa3 -v
```

**Windows (PowerShell):**

```powershell
git checkout main; git pull
git checkout -b <tu-rama>
.\.venv\Scripts\Activate.ps1
pip install -r IA-Proyecto-Etapa3/requirements.txt
$env:EMOTION_TOOL_STUB = "1"       # vale para toda la sesión de PowerShell
python -m unittest discover -s IA-Proyecto-Etapa3/tests -t IA-Proyecto-Etapa3 -v
```

Si las 4 pruebas pasan, ya puedes trabajar. Mientras la herramienta real no esté en `main`, trabaja con el stub activado.

**Ojo con la sintaxis de variables de entorno.** Los comandos de este README y de los encabezados de los scripts usan la forma de bash (`EMOTION_TOOL_STUB=1 python ...`). En PowerShell eso falla: primero `$env:EMOTION_TOOL_STUB = "1"` y luego el comando. Para apagar el stub: `Remove-Item Env:EMOTION_TOOL_STUB` (PowerShell) o `unset EMOTION_TOOL_STUB` (bash). Lo mismo con `OLLAMA_HOST` y `OLLAMA_MODEL`. Para integrar: `git push -u origin <tu-rama>` y abrir un PR hacia `main`.

| Quién | Primer archivo | Terminado cuando |
|---|---|---|
| Dani | `etapa3/emotion_tool.py` (`real_classify_emotion`, pasos numerados) y luego `etapa3/agent.py` | La herramienta reproduce una muestra de `results/distilbert/seed_1337/predictions.csv`; un lote de reseñas produce el reporte de triage y los logs JSONL; la demo corre en la Mac |
| Jimmy | `scripts/calibrate_threshold.py` (pasos en el encabezado) | El umbral está en `config/tool.yaml` con `calibrated: true` y la curva riesgo-cobertura en `results/calibration/`; el XAI de DistilBERT está en `IA-Proyecto-Etapa2/results/xai/distilbert/seed_1337/` |
| Fran | `validation/scenarios.csv` (reemplazar las 3 filas de ejemplo) y luego `scripts/run_validation.py` | 40 a 60 escenarios en todos los grupos; `validation/results.csv` y `validation/report.md` generados; `docs/etica_sesgos.md` con evidencia |

Grupos de escenarios: `in_domain`, `review_style`, `ambiguous`, `neutral_mixed`, `sarcasm`, `out_of_domain`, `poor_quality`. En `expected` va una etiqueta o `abstain` (el agente debe mandarlo a un humano). `neutral_mixed` mide explícitamente la falta de una clase neutral y las reseñas con emociones mezcladas.

Jimmy ya tiene el checkpoint en su máquina, así que puede empezar sin esperar a nadie. Fran no necesita el modelo: programa contra el Contrato B con el stub.

## Pendientes del artículo

El artículo (`articulo/IA-Proyecto-Etapa3.tex`) todavía es en buena parte el de la Etapa 2. Las secciones nuevas están en `articulo/secciones_etapa3.tex`; cada `\todo{}` rojo es algo pendiente y antes de entregar no debe quedar ninguno.

| Sección | Qué falta | Depende de | Responsable |
|---|---|---|---|
| Agent Integration (`secciones_etapa3.tex`) | Figura, tablas y evidencia listas; faltan los párrafos de decisiones (`\todo{Dani ...}`) | Umbral de Jimmy (rehacer la corrida de demo y `make_figures.py`) | Dani |
| Agent Validation (`secciones_etapa3.tex`) | Toda la sección | Corrida de validación | Fran |
| Confidence Threshold (`secciones_etapa3.tex`) | Toda la sección | `calibrate_threshold.py` | Jimmy |
| Ethical Considerations (`IA-Proyecto-Etapa3.tex`) | Reescribir enfocada en el despliegue (rúbrica, 3 pts). Verificar la afirmación de anonimización antes de dejarla | `docs/etica_sesgos.md`, logs de validación | Fran |
| Discussion (`IA-Proyecto-Etapa3.tex`) | **Integrar los hallazgos del XAI** (rúbrica) y los del agente (errores confiados, decisión de escalamiento) | XAI de DistilBERT, validación | Jimmy (XAI) + Dani (agente) |
| Conclusion (`IA-Proyecto-Etapa3.tex`) | Responder la pregunta de investigación y agregar el despliegue | Todo lo anterior | Los tres, al final |
| Título, abstract y keywords | Solo describen el benchmark | Todo lo anterior | El último en terminar |
| Introducción y trabajo relacionado | Pulir (rúbrica) y motivar el despliegue. Revisar "Gemma-2-2B/9B" (línea ~182): el modelo del equipo es Gemma 4 | Nada | Por definir |
| AI Usage Declaration (en el artículo) | Actualizar para la Etapa 3 | Nada | Cada quien su parte |

Fuera del artículo: sección de la Etapa 3 en este README (cómo correr el agente), `docs/ai_usage_log.md` de cada quien, video de demo (2 a 3 min) y preparación de la defensa.

## Calendario (una semana)

| Día | Hito |
|---|---|
| 1 | Esqueleto en `main` (este commit); cada quien crea su rama |
| 2-3 | Trabajo en paralelo |
| 4 | **Integración**: herramienta real + umbral calibrado + agente; validación con el modelo real |
| 5 | Reporte de validación, ética con evidencia, figuras del artículo |
| 6 | Artículo, video de demo (2 a 3 min), preguntas de la defensa |
| 7 | Margen y entrega |

Si alguien necesita cambiar un contrato, lo avisa en el grupo antes de hacer commit (ver `CONTRATOS.md`).

## Preparar el entorno (macOS)

Desde la raíz del repo, con el `.venv` de la Etapa 2:

```bash
source .venv/bin/activate
pip install -r IA-Proyecto-Etapa3/requirements.txt
```

Ollama (solo quien corre el agente): instalar desde ollama.com y luego `ollama pull qwen2.5:7b`.

**Dónde corre el agente.** Por defecto, en la MacBook de Dani (qwen2.5:7b necesita unos 5 GB de memoria). Nada del código depende de la Mac: la herramienta elige `cuda` > `mps` > `cpu` y el agente lee `OLLAMA_HOST`. Para usar el Ollama de la Mac desde otra computadora en la misma red: `OLLAMA_HOST=http://<ip-de-la-mac>:11434` (en la Mac, Ollama tiene que escuchar en la red: `OLLAMA_HOST=0.0.0.0 ollama serve`). Plan B si la Mac no está disponible: la RTX 2060 de Jimmy con `OLLAMA_MODEL=qwen2.5:3b`, declarando el cambio de modelo en el artículo.

**Checkpoint:** `IA-Proyecto-Etapa2/results/distilbert/seed_1337/model/trainable.pt` (unos 268 MB). No está en git (`*.pt` en `.gitignore`); se comparte por Drive.

## Pruebas

Desde la raíz del repo:

```bash
EMOTION_TOOL_STUB=1 python -m unittest discover -s IA-Proyecto-Etapa3/tests -t IA-Proyecto-Etapa3 -v
```

```powershell
$env:EMOTION_TOOL_STUB = "1"; python -m unittest discover -s IA-Proyecto-Etapa3/tests -t IA-Proyecto-Etapa3 -v
```

Con el stub verifican la forma de los contratos. Para validar el modelo y agente reales, asegúrate de tener el checkpoint DistilBERT y Ollama disponibles y corre sin `EMOTION_TOOL_STUB`.

Para generar la validación real en la Mac (con Ollama y el checkpoint DistilBERT disponibles), desde la raíz:

```bash
unset EMOTION_TOOL_STUB
export OLLAMA_HOST=http://localhost:11434
export OLLAMA_MODEL=qwen2.5:7b
export AGENT_PRIVACY=1
python IA-Proyecto-Etapa3/scripts/run_validation.py
```

Esto sobrescribe `IA-Proyecto-Etapa3/validation/results.csv` y `report.md`; no uses `EMOTION_TOOL_STUB=1` para cifras del reporte. `AGENT_PRIVACY=1` evita guardar el texto original de cada escenario en los logs del agente.

## Reglas que no cambian

- **Test solo para reportar.** Umbral, temperatura, prompts y reglas fuera de dominio se ajustan en `val_select` o en los escenarios, nunca en test (fuga, -15).
- Toda cifra del artículo sale de una corrida guardada o de un script que se pueda repetir.
- Toda referencia citada tiene que haberla leído el equipo (-10).
- Nada de `.venv`, datos ni `.pt` en git.
- Commits: Conventional Commits en español, alcance `etapa3`. Ejemplo: `feat(etapa3): agregar herramienta classify_emotion`.
