"""Cliente de LLM local (open-weight, CPU, sem chave) com a mesma interface mínima do cliente Anthropic.

Permite rodar `LLMClassifier` e o baseline zero-shot sem `ANTHROPIC_API_KEY`. Os resultados são de um
modelo PEQUENO (padrão Qwen2.5-1.5B-Instruct) e NÃO representam o desempenho de um LLM de fronteira.
Requer `pip install transformers torch`.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@dataclass
class _Block:
    text: str


@dataclass
class _Resp:
    content: list[_Block]


class _Messages:
    def __init__(self, owner: LocalChatClient):
        self._o = owner

    def create(self, model: str | None = None, max_tokens: int = 30, messages: list[dict] | None = None, **_):
        import torch

        o = self._o
        text = o.tok.apply_chat_template(messages or [], tokenize=False, add_generation_prompt=True)
        ids = o.tok(text, return_tensors="pt")
        with torch.no_grad():
            out = o.model.generate(**ids, max_new_tokens=max_tokens, do_sample=False)
        return _Resp([_Block(str(o.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)))])


class LocalChatClient:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(2)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).eval()
        self.messages = _Messages(self)
