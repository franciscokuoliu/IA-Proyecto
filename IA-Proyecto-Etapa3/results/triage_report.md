# Reporte de triage

- Archivo: `resenas_demo.csv` (10 reseñas)
- LLM: `qwen2.5:7b` en `http://localhost:11434`; clasificador: DistilBERT semilla 1337
- Sesión de log: `27f4c778ccbe` (`IA-Proyecto-Etapa3/logs/`)
- Tiempo total: 33.5 s (3.35 s por reseña)

| Acción | Reseñas |
|---|---|
| URGENTE | 2 |
| Revisión humana | 3 |
| Seguimiento | 0 |
| Agradecer | 5 |

| Prioridad | id | Reseña | Emoción | Confianza | Estado | Explicación del agente |
|---|---|---|---|---|---|---|
| URGENTE | d01 | I ordered a birthday gift two weeks ago and it still hasn't arrived. Nobody answers my emails. This is unacceptable! | anger | 1.00 | ok | The customer is angry about their unresponsive support and delayed delivery. The required action is urgent. |
| URGENTE | d03 | The delivery guy left the box open on the street, I'm worried someone took things or saw my address. | fear | 0.94 | ok | The emotion is fear, requiring urgent action due to concerns about package security and privacy. |
| Revisión humana | d07 | El producto llegó roto y nadie me responde | - | 0.00 | out_of_domain (non_english) | The classifier is unsure due to the text being in Spanish. A human should read this review. |
| Revisión humana | d08 | 😡😡😡 | - | 0.00 | out_of_domain (non_alphabetic) | The classifier is unsure due to the presence of non-alphabetic characters. A human should read this review. |
| Revisión humana | d10 | Great, another broken charger. Just what I needed. | anger | 0.85 | low_confidence (below_threshold) | The classifier is not reliable for this review (below_threshold); a human should read this review. |
| Agradecer | d02 | Absolutely love this jacket, it fits perfectly and the color is gorgeous. | joy | 1.00 | ok | The review expresses joy, with a high confidence score. The required action is to thank the customer for their positive feedback. |
| Agradecer | d04 | I'm a bit sad the mug I was so excited about came chipped, but these things happen. | joy | 0.92 | ok | The review expresses joy despite the disappointment, indicating the customer is thankful for the overall experience. The required action is to thank the customer. |
| Agradecer | d05 | Thank you so much for the quick replacement, you made my week! | joy | 1.00 | ok | The review expresses joy, and the required action is to thank the support team for their quick replacement. |
| Agradecer | d06 | WOW I did NOT expect it to be this good | joy | 0.98 | ok | The review expresses joy with high confidence. The required action is to thank the customer for their positive feedback. |
| Agradecer | d09 | Package arrived. It's a phone case. | joy | 0.97 | ok | The review expresses joy with high confidence. The required action is to thank the customer for their feedback. |
