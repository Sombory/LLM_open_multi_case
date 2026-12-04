# ds-llm-casos-fintech

Plantilla corta para resolver casos de negocio fintech con **LLMs open source livianos**, con la misma estructura que los repos de Ciencia de Datos (notebooks, queries, pipelines, resources) para migrarla al GitLab corporativo sin cambios.

- **Modelo por defecto:** `Qwen/Qwen2.5-0.5B-Instruct` (Alibaba, Apache-2.0). Corre en CPU.
- **Hiperparámetros principales:** `temperature`, `max_new_tokens` (opcional: `top_p`).
- **Backends opcionales:** Hugging Face local (`hf`), cualquier API OpenAI-compatible (Ollama, vLLM, TGI), Amazon Bedrock, `mock` para CI.
- **Evals:** [promptfoo](https://www.promptfoo.dev/) con el mismo cliente LLM que la notebook.

## Casos ("cajas")

| `CASO` | Tipo | Salida | Métrica |
|---|---|---|---|
| `binario_churn` | binario | score 0–1 (logits del token `1` vs `0`) | AUC, KS, umbral F1 vs. regresión logística |
| `rag_kb` | agente RAG | `responder` / `derivar` + fuentes | % derivadas, hit rate de retrieval |
| `reclamos` | extracción | motivo, sentimiento, urgencia, resumen | accuracy, F1 macro |
| `consumos` | extracción | rubro + comercio limpio | accuracy, F1 macro |

## Uso rápido

```bash
pip install -r requirements.txt
jupyter lab notebooks/01-llm-casos-negocio.ipynb     # elegir CASO, FUENTE y modelo
pytest -q                                            # tests con backend mock
npx promptfoo@latest eval -c evals/reclamos.yaml && npx promptfoo@latest view
```

## Estructura

```
notebooks/01-llm-casos-negocio.ipynb   notebook única con las 4 cajas
prompts/                               un .txt por caso ([system] / [user], variables {{ }})
src/llm_cases/                         llm.py · cases.py · rag.py · data.py · batch.py
queries/{experiments,inference}/       SQL por caso (ilustrativas)
pipelines/batch_inference/pipeline.py  esqueleto SageMaker: get-data-sf -> llm-inference
resources/based-config.yaml            buckets, red, imágenes, modelo (placeholders)
evals/                                 promptfoo: provider.py + <caso>.yaml
data/sample · data/knowledge_base      datos y documentos SINTÉTICOS
```

## Cambiar de modelo

En `resources/based-config.yaml` (`llm.model`) o en la Caja 3 de la notebook. Alternativas comentadas en `src/llm_cases/llm.py`: Qwen2.5-1.5B, Qwen3-1.7B, Llama-3.2-1B, Gemma-3-1B, SmolLM2-1.7B, Phi-4-mini. Revisar la licencia de cada modelo antes de usarlo.

## Pasaje a GitLab corporativo

1. Completar los `<placeholders>` de `resources/based-config.yaml` (buckets, secreto de Snowflake, red). **No** subir esos valores a GitHub.
2. Reemplazar las tablas ilustrativas de `queries/` por las ABT reales.
3. Crear la imagen `llm-inference` (Python + torch CPU + `pip install .`) y validar `pipelines/batch_inference/pipeline.py` con MLOps.
4. `.gitlab-ci.yml` ya corre tests y la notebook en modo `mock`; la eval con promptfoo queda manual.

## Datos y cumplimiento

- Todo lo que hay en `data/` es sintético o ficticio. La base de conocimiento de ejemplo **no** es documentación oficial.
- No procesar DNI, CUIL/CUIT, números de tarjeta, CBU/CVU ni texto sin enmascarar fuera de entornos aprobados.
- Las salidas del LLM son apoyo a la decisión: validar con Riesgos, Compliance y Legales antes de usarlas en decisiones de crédito, cobranzas o atención regulada.
