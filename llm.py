"""Cliente LLM mínimo y agnóstico del proveedor.

Principal: Qwen2.5-0.5B-Instruct (Alibaba, Apache-2.0). ~1 GB, corre en CPU (ml.m5.xlarge / laptop).
Solo 3 hiperparámetros relevantes: temperature, max_new_tokens, top_p.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Modelo principal
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
# Alternativas open source (cambiar `model` en resources/based-config.yaml):
#   "Qwen/Qwen2.5-1.5B-Instruct"          # Alibaba – más calidad, sigue en CPU
#   "Qwen/Qwen3-1.7B"                     # Alibaba – se desactiva "thinking" abajo
#   "meta-llama/Llama-3.2-1B-Instruct"    # Meta – aceptar licencia en Hugging Face
#   "google/gemma-3-1b-it"                # Google – aceptar licencia en Hugging Face
#   "HuggingFaceTB/SmolLM2-1.7B-Instruct" # Apache-2.0 – muy liviano
#   "microsoft/Phi-4-mini-instruct"       # MIT – 3.8B, conviene GPU (ml.g5.xlarge)
# Verificar versiones nuevas y licencias en huggingface.co antes de usar.
# ---------------------------------------------------------------------------


@dataclass
class LLMConfig:
    # --- principales ---
    model: str = DEFAULT_MODEL
    temperature: float = 0.0       # 0 = determinístico (recomendado para clasificar)
    max_new_tokens: int = 256
    # --- opcionales ---
    backend: str = "hf"            # hf | openai_compat | bedrock | mock
    top_p: float = 1.0
    base_url: str | None = None    # openai_compat: Ollama http://localhost:11434/v1, vLLM, TGI, LM Studio
    api_key_env: str = "LLM_API_KEY"  # nombre de la variable de entorno, nunca la clave en el código
    region: str = "us-east-1"      # bedrock


class LLM:
    def __init__(self, cfg: LLMConfig | None = None, **kwargs):
        self.cfg = cfg or LLMConfig(**kwargs)
        self._tok = self._mdl = None

    # ------------------------------------------------------------------ API
    def chat(self, system: str, user: str) -> str:
        return getattr(self, f"_chat_{self.cfg.backend}")(system, user)

    def chat_json(self, system: str, user: str, retries: int = 1) -> dict:
        for _ in range(retries + 1):
            parsed = parse_json(self.chat(system, user))
            if parsed is not None:
                return parsed
            user += "\n\nIMPORTANTE: respondé SOLO un objeto JSON válido."
        return {}

    def score_binary(self, system: str, user: str, pos: str = "1", neg: str = "0") -> float:
        """Probabilidad de la clase positiva. Con `hf` usa los logits del primer token
        (score continuo → AUC, umbral). Con otros backends parsea la respuesta (0/1)."""
        if self.cfg.backend == "hf":
            import torch
            enc = self._encode(system, user)
            with torch.no_grad():
                logits = self._mdl(**enc).logits[0, -1]
            ids = [self._tok.encode(t, add_special_tokens=False)[0] for t in (pos, neg)]
            return torch.softmax(logits[ids].float(), -1)[0].item()
        if self.cfg.backend == "mock":
            return int(hashlib.md5(user.encode()).hexdigest(), 16) % 1000 / 1000
        return 1.0 if self.chat(system, user).strip().startswith(pos) else 0.0

    # ------------------------------------------------------------- backends
    def _load(self):
        if self._mdl is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._tok = AutoTokenizer.from_pretrained(self.cfg.model)
            self._mdl = AutoModelForCausalLM.from_pretrained(self.cfg.model, torch_dtype="auto").to(device).eval()

    def _encode(self, system, user):
        self._load()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        text = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)  # Qwen3; otros lo ignoran
        return self._tok(text, return_tensors="pt").to(self._mdl.device)

    def _chat_hf(self, system, user):
        enc = self._encode(system, user)
        sample = self.cfg.temperature > 0
        out = self._mdl.generate(
            **enc, max_new_tokens=self.cfg.max_new_tokens, do_sample=sample,
            temperature=self.cfg.temperature if sample else None,
            top_p=self.cfg.top_p if sample else None, pad_token_id=self._tok.eos_token_id)
        return self._tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def _chat_openai_compat(self, system, user):
        body = {"model": self.cfg.model, "temperature": self.cfg.temperature, "top_p": self.cfg.top_p,
                "max_tokens": self.cfg.max_new_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        req = urllib.request.Request(
            f"{self.cfg.base_url.rstrip('/')}/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {os.getenv(self.cfg.api_key_env, 'none')}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

    def _chat_bedrock(self, system, user):
        # Modelos open-weight en Bedrock (Qwen, Llama, Mistral…): verificar modelId en la consola.
        import boto3
        r = boto3.client("bedrock-runtime", region_name=self.cfg.region).converse(
            modelId=self.cfg.model, system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": self.cfg.max_new_tokens, "temperature": self.cfg.temperature,
                             "topP": self.cfg.top_p})
        return r["output"]["message"]["content"][0]["text"]

    def _chat_mock(self, system, user):
        """Respuesta fija para CI/tests (sin descargar modelos)."""
        return '{"mock": true}'


def parse_json(text: str) -> dict | None:
    """Extrae el primer objeto JSON de la respuesta (los modelos chicos agregan texto o ```json)."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
