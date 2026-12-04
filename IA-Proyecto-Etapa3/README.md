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
| Agent Integration (`secciones_etapa3.tex`) | **Lista** (umbral final 0.959, figuras regeneradas). Falta solo compilar y revisar | Nada | Dani |
| Agent Validation (`secciones_etapa3.tex`) | Toda la sección | Corrida de validación | Fran |
| Confidence Threshold (`secciones_etapa3.tex`) | Toda la sección | `calibrate_threshold.py` | Jimmy |
| Ethical Considerations (`IA-Proyecto-Etapa3.tex`) | Reescribir enfocada en el despliegue (rúbrica, 3 pts). Verificar la afirmación de anonimización antes de dejarla | `docs/etica_sesgos.md`, logs de validación | Fran |
| Discussion (`IA-Proyecto-Etapa3.tex`) | **Integrar los hallazgos del XAI** (rúbrica) y los del agente (errores confiados, decisión de escalamiento) | XAI de DistilBERT, validación | Jimmy (XAI) + Dani (agente) |
| Conclusion (`IA-Proyecto-Etapa3.tex`) | Responder la pregunta de investigación y agregar el despliegue | Todo lo anterior | Los tres, al final |
| Título, abstract y keywords | Solo describen el benchmark | Todo lo anterior | El último en terminar |
| Introducción y trabajo relacionado | Pulir (rúbrica) y motivar el despliegue. Revisar "Gemma-2-2B/9B" (línea ~182): el modelo del equipo es Gemma 4 | Nada | Por definir |
| AI Usage Declaration (en el artículo) | Actualizar para la Etapa 3 | Nada | Cada quien su parte |

Fuera del artículo: la declaración de cada quien en `docs/ai_usage_log.md` (la de Dani ya está; Fran y Jimmy agregan la suya al final), video de demo (2 a 3 min) y preparación de la defensa. La guía para correr todo está en «Cómo correr y reproducir la Etapa 3».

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

Con el stub verifican la forma de los contratos. Sin `EMOTION_TOOL_STUB` corren también las pruebas de la herramienta real; se saltan solas si falta el checkpoint.

## Cómo correr y reproducir la Etapa 3

Todo desde la raíz del repo, con el entorno activado y **sin** `EMOTION_TOOL_STUB` (el stub nunca sirve para cifras). En PowerShell, cada `VAR=valor comando` se escribe `$env:VAR = "valor"` y luego el comando.

### Requisitos

| Qué | Para qué | Cómo |
|---|---|---|
| Checkpoint `IA-Proyecto-Etapa2/results/distilbert/seed_1337/model/trainable.pt` | Todo lo que usa el modelo real | Pedirlo al equipo (Drive); no está en git |
| Datos y particiones de la Etapa 2 (`salida/cleaned_full_data.csv`, `splits/`) | Verificación, calibración y chequeo de solape de la validación | `python IA-Proyecto-Etapa2/scripts/prepare_data.py` (README raíz, sección 2) |
| Ollama con `qwen2.5:7b` | El agente, la validación y la demo | ollama.com y `ollama pull qwen2.5:7b` |

### Orden de las corridas

Los pasos 1 y 2 solo usan DistilBERT. Los pasos 3 a 6 necesitan Ollama corriendo.

| Paso | Comando | Qué produce | Notas |
|---|---|---|---|
| 1. Verificar el modelo | `python IA-Proyecto-Etapa3/scripts/verify_tool.py --n 0` | `results/verify_tool.json` | Re-predice todo el test y lo compara con la Etapa 2. Solo comprueba identidad; no ajusta nada |
| 2. Calibrar el umbral | `python IA-Proyecto-Etapa3/scripts/calibrate_threshold.py --max-routing-error 0.003` | `results/calibration/` y el umbral en `config/tool.yaml` | Solo `val_select`. El valor de 0.003 está justificado en `config/tool.yaml` (PR #7) |
| 3. Probar el agente | `python IA-Proyecto-Etapa3/scripts/run_agent.py` | Respuestas en pantalla y un log en `logs/` | Modo interactivo: una reseña por línea; línea vacía o Ctrl-D para salir |
| 4. Demo por lotes | `python IA-Proyecto-Etapa3/scripts/run_agent.py --batch IA-Proyecto-Etapa3/demo/resenas_demo.csv` | `results/triage_report.md` | El reporte indica la sesión de log (`Sesión de log: ...`) |
| 5. Validación | `python IA-Proyecto-Etapa3/scripts/run_validation.py` | `validation/results.csv` y `validation/report.md` | 60 escenarios; sobrescribe los dos archivos |
| 6. Figuras del artículo | `python IA-Proyecto-Etapa3/scripts/make_figures.py --session <sesión de la demo> --excerpt "broken charger"` | `results/figures/` | Usar la sesión del paso 4; sin `--session` toma la última del log |

Las cifras del artículo salen de estas corridas con el umbral final 0.959: demo en la sesión `d10ffac76937` y validación en la sesión `108d4ab4d63f`. Las dos están versionadas en `logs/evidencia/`, así que el paso 6 se puede repetir sin volver a correr el agente:

```bash
python IA-Proyecto-Etapa3/scripts/make_figures.py --session d10ffac76937 --excerpt "broken charger"
```

### Variables de entorno

| Variable | Valor por defecto | Para qué |
|---|---|---|
| `OLLAMA_HOST` | `http://localhost:11434` | Usar el Ollama de otra máquina (ver «Dónde corre el agente») |
| `OLLAMA_MODEL` | `qwen2.5:7b` | Cambiar de LLM (declararlo en el artículo si se usa otro) |
| `AGENT_PRIVACY` | apagado | Con `1`, los logs guardan un hash en vez del texto de la reseña |
| `EMOTION_TOOL_STUB` | apagado | Con `1`, herramienta falsa para desarrollo. Nunca para cifras |

**Privacidad de los logs.** Los logs del agente no se versionan (`.gitignore`), porque con reseñas reales tendrían texto de clientes. Para eso existe `AGENT_PRIVACY=1`. La excepción es `logs/evidencia/`: las corridas finales usan solo reseñas escritas a mano (demo y escenarios), se hicieron sin `AGENT_PRIVACY` para que el extracto de log del artículo muestre el texto, y se versionan como evidencia para la rúbrica. Si se repiten, copiar la sesión nueva a `logs/evidencia/` y actualizar los ids de arriba.

## Reglas que no cambian

- **Test solo para reportar.** Umbral, temperatura, prompts y reglas fuera de dominio se ajustan en `val_select` o en los escenarios, nunca en test (fuga, -15).
- Toda cifra del artículo sale de una corrida guardada o de un script que se pueda repetir.
- Toda referencia citada tiene que haberla leído el equipo (-10).
- Nada de `.venv`, datos ni `.pt` en git.
- Commits: Conventional Commits en español, alcance `etapa3`. Ejemplo: `feat(etapa3): agregar herramienta classify_emotion`.
