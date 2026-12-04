# Arquitectura

```
Snowflake ──get-data-sf──▶ S3 data/raw/<pipeline>/<fecha> ──llm-inference (python -m llm_cases.batch)──▶ S3 data/inference/...
                                        ▲                                 │
                     queries/*.sql (bucket code)              prompts/*.txt (bucket code, .prebuild.sh)
```

- **Experimentación:** notebook + `data/sample` o parquet de `create-dataset`.
- **Batch:** `pipelines/batch_inference/pipeline.py` (2 steps). CPU para 0.5B–1.5B, GPU (`ml.g5.xlarge`) desde 3B.
- **Evaluación continua:** promptfoo sobre `evals/*.yaml`; agregar casos reales anonimizados como tests de regresión.
- **Escalar el RAG:** reemplazar `KnowledgeBase` (numpy/TF-IDF) por OpenSearch o Bedrock Knowledge Bases.
