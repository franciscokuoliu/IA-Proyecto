# Explicabilidad (XAI): distilbert, semilla 1337

Generado por `scripts/xai.py`. No se edita a mano: si algo cambia, se vuelve a correr el script. La interpretación va en el artículo, apoyada en estos números y en `examples.html`.

## 0. Qué se hizo

- Modelo: `distilbert-base-uncased` ajustado (checkpoint `results/distilbert/seed_1337/model/trainable.pt`).
- Muestra: 600 textos del test, estratificada por clase (hasta 100 por clase, semilla 1337), más 40 errores del test para el análisis cualitativo (el modelo se equivocó en 294 textos del test).
- Integrated Gradients: 64 puntos de Gauss-Legendre, baseline = [PAD] en cada palabra ([CLS] y [SEP] intactos), objetivo = logit de la clase predicha. La atribución de una palabra es la suma de la de sus sub-tokens.
- Atención: fila de [CLS] en la última capa (media de cabezas) y attention rollout (con conexiones residuales).
- Fidelidad: quitar (o dejar solo) las k palabras más importantes, con k en [1, 2, 3, 5]. "Quitar" pone en cero la máscara de atención de sus sub-tokens. Línea base: 5 sorteos de k palabras al azar por texto.
- Cálculo en fp32 en `cuda` (torch 2.9.1+cu128, transformers 5.22.1).

## 1. ¿Se puede confiar en el método? (verificaciones previas)

| Verificación | Resultado | Umbral orientativo |
|---|---|---|
| Predicciones recalculadas iguales a `predictions.csv` | 100.0% (0 de 640 difieren) | ≥ 99% (la corrida usó fp16, aquí se usa fp32) |
| Completitud de IG: \|suma de atribuciones − (F(x) − F(base))\| / \|F(x) − F(base)\| | media 0.3%, mediana 0.2%, p95 0.8% | media < 5% |
| Texto base ([CLS] [PAD] … [SEP]) clasificado como la clase que se explica | 16.0% de los textos | bajo; si es alto, las atribuciones de esa clase son pequeñas |
| Cordura: cabeza de clasificación aleatoria (Spearman con las atribuciones del modelo entrenado, 100 textos) | rho medio -0.085; misma palabra top-1 en 23.0% | rho cerca de 0 |
| Cordura: modelo entero aleatorio (Spearman con las atribuciones del modelo entrenado, 100 textos) | rho medio -0.004; misma palabra top-1 en 12.0% | rho cerca de 0 |

Si la completitud o la cordura fallan, las atribuciones no se interpretan: se sube `--ig-steps` o se revisa el checkpoint.

## 2. Fidelidad: ¿las palabras marcadas importan de verdad?

Caída de la probabilidad de la clase predicha. **Quitar** las k palabras más importantes: más caída = más fiel. **Dejar solo** esas k palabras: menos caída = más fiel. Entre paréntesis, el IC 95% aproximado (1.96 errores estándar). n es la cantidad de textos con más de k palabras.

| k | Método | n | Caída al quitar | Cambia la predicción al quitar | Caída al dejar solo | La decisión se mantiene al dejar solo |
|---|---|---|---|---|---|---|
| 1 | Integrated Gradients | 600 | 0.727 (±0.034) | 73.2% | 0.055 (±0.017) | 94.8% |
| 1 | Attention rollout | 600 | 0.656 (±0.036) | 65.5% | 0.109 (±0.023) | 88.7% |
| 1 | [CLS] attention, last layer | 600 | 0.526 (±0.038) | 52.7% | 0.264 (±0.033) | 73.8% |
| 1 | Random words | 600 | 0.069 (±0.010) | 7.0% | 0.759 (±0.020) | 23.2% |
| 2 | Integrated Gradients | 600 | 0.826 (±0.027) | 83.0% | 0.003 (±0.005) | 99.2% |
| 2 | Attention rollout | 600 | 0.735 (±0.032) | 73.8% | 0.048 (±0.016) | 94.8% |
| 2 | [CLS] attention, last layer | 600 | 0.640 (±0.036) | 63.7% | 0.133 (±0.026) | 86.2% |
| 2 | Random words | 600 | 0.131 (±0.014) | 13.3% | 0.699 (±0.020) | 29.7% |
| 3 | Integrated Gradients | 600 | 0.870 (±0.023) | 87.8% | 0.002 (±0.004) | 99.3% |
| 3 | Attention rollout | 600 | 0.750 (±0.031) | 75.7% | 0.017 (±0.010) | 97.8% |
| 3 | [CLS] attention, last layer | 600 | 0.695 (±0.034) | 70.2% | 0.071 (±0.020) | 92.7% |
| 3 | Random words | 600 | 0.167 (±0.016) | 17.0% | 0.653 (±0.022) | 34.7% |
| 5 | Integrated Gradients | 573 | 0.900 (±0.021) | 90.9% | 0.001 (±0.003) | 99.5% |
| 5 | Attention rollout | 573 | 0.761 (±0.031) | 77.1% | 0.007 (±0.006) | 99.0% |
| 5 | [CLS] attention, last layer | 573 | 0.740 (±0.032) | 74.9% | 0.031 (±0.014) | 96.5% |
| 5 | Random words | 573 | 0.271 (±0.022) | 27.3% | 0.550 (±0.024) | 45.0% |

AOPC (promedio de la caída al quitar sobre los k): Integrated Gradients 0.831, Attention rollout 0.725, [CLS] attention, last layer 0.650, Random words 0.159.

## 3. ¿Qué palabras usa el modelo?

| Clase predicha | Palabras con mas atribucion (aparece en N textos; * = palabra marcadora del entrenamiento) |
|---|---|
| sadness | feel (75), i (187), feeling (30), lost* (5), so (18), my (36), and (61), the (44) |
| joy | feel (72), feeling (27), i (159), more* (16), like (22), productive* (5), and (58), that (29) |
| love | feel (64), feeling (34), horny* (8), sympathetic* (8), naughty* (8), tender* (8), supportive* (6), loving* (8) |
| anger | rude* (8), disgusted* (7), irritated* (6), irritable* (5), grumpy* (5), feel (66), a (41), to (58) |
| fear | feel (65), feeling* (41), apprehensive* (5), i (186), shaky* (6), afraid* (7), nervous* (5), uncomfortable* (5) |
| surprise | feel (70), surprised* (17), funny* (18), dazed (13), impressed* (13), feeling (30), shocked* (13), amazed* (10) |

Sobre 600 textos de la muestra (con al menos 2 palabras):

- La palabra con más atribución (top-1) es una palabra marcadora de la clase predicha en 73.2% de los textos con IG, 67.8% con rollout y 49.3% con la atención de [CLS]. Si se eligiera una palabra al azar del texto, acertaría en 11.0%. Marcadoras = las 50 palabras con mayor razón de log-odds de cada clase en el subconjunto S de entrenamiento.
- El top-1 de IG es una stopword en 1.0% de los textos (al azar sería 53.2%).
- Posición del top-1 de IG respecto de la primera palabra de la familia feel/feeling/felt: antes de la palabra feel 0.2%, la propia palabra feel 5.2%, texto sin palabra feel 1.7%, 1 palabra después 32.3%, 2 palabras después 19.0%, 3 o más palabras después 41.7%.
- Acuerdo de IG con rollout: misma palabra top-1 en 80.5%, Spearman medio 0.334.
- Acuerdo de IG con la atención de [CLS]: misma palabra top-1 en 58.0%, Spearman medio 0.438.
- Masa de atención que cae en [CLS]/[SEP]: 13.5% (última capa) y 63.0% (rollout). Una masa alta en tokens especiales es una de las razones por las que la atención cruda se interpreta con cuidado.

## 4. Ejemplos

Ver `fig_xai_examples.png` (figura para el artículo) y `examples.html` (más ejemplos, con IG, rollout y atención). Errores analizados: palabras con mayor atribución hacia la clase predicha y hacia la verdadera.

- verdadera **joy**, predicha **sadness** (p=0.99): "i was last here i can feel a much darker spirit over this place much more despair very little optimism about resolving the issues that need to be resolved and i was horrified to see the fences" → hacia la predicha: was (+1.04), resolved (+0.86), horrified (+0.73); hacia la verdadera: resolved (+2.00), optimism (+0.56), be (+0.33)
- verdadera **sadness**, predicha **love** (p=0.95): "i am feeling morose and nostalgic this morning" → hacia la predicha: nostalgic (+13.77), this (+0.26), i (+0.03); hacia la verdadera: morose (+4.73), feeling (+3.67), am (+1.00)
- verdadera **fear**, predicha **sadness** (p=0.55): "after my car accident" → hacia la predicha: after (+1.17), accident (+0.44), my (+0.36); hacia la verdadera: accident (+1.01), after (+0.23), my (+0.03)
- verdadera **fear**, predicha **joy** (p=0.48): "introducing myself at a first tutorial this year at university" → hacia la predicha: introducing (+0.72), tutorial (+0.66), university (+0.33); hacia la verdadera: myself (+0.65), year (+0.52), at (+0.51)
- verdadera **fear**, predicha **anger** (p=0.51): "at the railway station" → hacia la predicha: the (+0.35), at (+0.15), railway (-0.95); hacia la verdadera: the (+0.61), station (+0.35), at (+0.25)
- verdadera **sadness**, predicha **joy** (p=0.64): "i was on my way back from the inter rail" → hacia la predicha: rail (+0.76), inter (+0.55), on (+0.51); hacia la verdadera: the (+0.19), was (+0.17), back (+0.16)
- verdadera **love**, predicha **sadness** (p=0.98): "i feel i just can t confess your family your loved ones all hurt too we know what it s like to bury you" → hacia la predicha: all (+3.02), hurt (+2.49), ones (+1.46); hacia la verdadera: loved (+3.64), feel (+2.93), i (+0.70)
- verdadera **fear**, predicha **sadness** (p=0.56): "when i was very young and we moved as a family to auckland from wellington" → hacia la predicha: family (+0.50), young (+0.38), moved (+0.29); hacia la verdadera: young (+0.52), very (+0.43), was (+0.37)
- verdadera **joy**, predicha **anger** (p=1.00): "i still have a fever and i m still feeling pretty pissy" → hacia la predicha: pissy (+5.62), pretty (+3.44), a (+1.05); hacia la verdadera: feeling (+3.11), still (+1.14), i (+0.50)
- verdadera **sadness**, predicha **fear** (p=1.00): "alone i am coming back home in the night after the serial explanation" → hacia la predicha: alone (+2.07), night (+1.55), in (+0.84); hacia la verdadera: alone (+0.43), after (+0.27), home (+0.26)
- verdadera **fear**, predicha **anger** (p=0.93): "when i dreamed that i was being attacked by a friend" → hacia la predicha: attacked (+2.11), when (+0.43), being (+0.40); hacia la verdadera: by (+0.53), that (+0.36), being (+0.34)
- verdadera **joy**, predicha **sadness** (p=1.00): "i didn t understand at the time is that men absolutely hate to feel like they are being manipulated or that you think they aren t intelligent or perceptive enough to know that you re putting on a little show" → hacia la predicha: manipulated (+4.56), being (+0.97), feel (+0.69); hacia la verdadera: intelligent (+2.21), or (+1.51), you (+0.59)

## 5. Lectura y límites (para el artículo y la defensa)

- La atribución explica **al modelo**, no a los datos: que una palabra reciba atribución dice que el modelo la usó, no que sea la causa real de la emoción.
- IG explica la diferencia entre el texto y el baseline. Si el baseline ya favorece la clase explicada, las atribuciones de esa clase son pequeñas y menos fiables. Otro baseline (cero, [MASK]) puede dar otro reparto; no se probó.
- Quitar una palabra con la máscara de atención no equivale a borrarla: el modelo ve un texto que nunca vio en el entrenamiento. Por eso se compara siempre contra quitar palabras al azar.
- La atención no es una explicación por sí sola (Jain y Wallace, 2019). Se reporta para contrastarla con IG, no como evidencia independiente.
- Las palabras marcadoras salen de la misma distribución del entrenamiento. Si el modelo las usa, aprendió pistas léxicas parecidas a las de un modelo lineal; es coherente con TF-IDF + regresión logística, pero no prueba que entienda la emoción.
- La muestra es de 600 textos y una sola semilla (1337); los IC son aproximados y no cubren la variación entre semillas.
