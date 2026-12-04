# Changelog

## [0.1.0] - 2026-12-04
### Added
- Cliente LLM con Qwen2.5-0.5B-Instruct por defecto y backends opcionales (OpenAI-compatible/Ollama/vLLM, Bedrock, mock).
- 4 casos: binario churn, agente RAG, reclamos, consumos.
- Notebook `01-llm-casos-negocio.ipynb` con selector de caso, fuente de datos y generador de prompt.
- Evals con promptfoo, tests y CI para GitHub y GitLab.
