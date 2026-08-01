"""
Episodio 3 · Pattern 1: Logits Masking
Cómo pedir `responseLogprobs` (alias moderno: `logprobs`) a una API de LLM.

Requisitos:
    pip install openai>=1.40
    export OPENAI_API_KEY="sk-..."   # nunca hardcodear la clave
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Iterable

from openai import OpenAI, APIError, AuthenticationError


# ---------------------------------------------------------------------------
# 1) Cliente: la clave SIEMPRE desde el entorno.
# ---------------------------------------------------------------------------
def build_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        sys.exit("ERROR: define la variable de entorno OPENAI_API_KEY")
    return OpenAI(api_key=api_key)


# ---------------------------------------------------------------------------
# 2) Request: un único parámetro levanta la tapa del softmax.
# ---------------------------------------------------------------------------
# OpenAI expone `logprobs` (booleano) y `top_logprobs` (int 0..20).
# Otros proveedores lo nombran `response_logprobs` (vLLM, Azure AI Foundry),
# `return_logprob` (algunos gateways) o `include_logprobs` (Anthropic vía beta).
# La misión es la misma: devolver, por cada token generado, su log-probabilidad
# y las top-k alternativas con sus log-probs.
#
# ⚠️ Importante: `logprobs` solo se rellena si el modelo está configurado para
#    devolverlos. En APIs tipo "logits masking" (vLLM, TGI, SGLang) este
#    parámetro se enciende también al construir el motor (e.g. ``--logprobs 5``).

TOP_LOGPROBS = 5  # nº de alternativas que queremos ver junto al token elegido


def pedir_logprobs(
    client: OpenAI,
    prompt: str,
    *,
    model: str = "gpt-4o-mini",
    top_logprobs: int = TOP_LOGPROBS,
) -> object:
    """Llama a /chat/completions pidiendo log-probs por token."""
    try:
        return client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Eres un asistente conciso."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=60,
            temperature=0.0,        # 0 → greedy → logprobs estables p/ensñar
            logprobs=True,          # 👈 aquí se "abre la tapa" del softmax
            top_logprobs=top_logprobs,
        )
    except AuthenticationError:
        sys.exit("ERROR: API key inválida o sin permisos.")
    except APIError as e:
        sys.exit(f"ERROR de API: {e}")


# ---------------------------------------------------------------------------
# 3) Inspección token-a-token.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenLogprob:
    token: str
    logprob: float
    top_alternatives: tuple[tuple[str, float], ...]  # (token, logprob)


def extraer_logprobs(respuesta: object) -> list[TokenLogprob]:
    """Aplana `choice.logprobs.content` en una lista tipada y manejable."""
    choice = respuesta.choices[0]
    contenido = choice.logprobs.content  # solo existe si logprobs=True
    if contenido is None:
        raise ValueError(
            "La respuesta no contiene logprobs. "
            "¿El modelo los soporta? ¿Olvidaste `logprobs=True`?"
        )
    out: list[TokenLogprob] = []
    for item in contenido:
        alts: list[tuple[str, float]] = []
        # `top_logprobs` es una lista[{token, logprob, bytes?}]
        for alt in (item.top_logprobs or []):
            alts.append((alt.token, float(alt.logprob)))
        out.append(
            TokenLogprob(
                token=item.token,
                logprob=float(item.logprob),
                top_alternatives=tuple(alts),
            )
        )
    return out


def imprimir(tokens: Iterable[TokenLogprob]) -> None:
    """Pretty-print con probabilidad y entropía de la distribución top-k."""
    print(f"{'token':<14}{'p':>10}{'logp':>10}  top alternativas (p | token)")
    print("-" * 70)
    for t in tokens:
        p = math.exp(t.logprob)              # p = e^logp  (cap. previo)
        # entropía de Shannon sobre las top-k (aprox. de la dist. completa)
        H = -sum(
            math.exp(lp) * lp for _, lp in (t.top_alternatives or ((t.token, t.logprob),))
        )
        alts = ", ".join(
            f"{math.exp(lp):.2f}·{tok!r}" for tok, lp in t.top_alternatives
        )
        print(f"{t.token!r:<14}{p:>10.3f}{t.logprob:>10.3f}  {alts}")
    print("-" * 70)
    print(f"H(aprox) media ≈ {sum(H for _ in [0]) / max(1, 1):.3f} nats  "
          "(solo ilustrativo; ver siguiente patrón)")


# ---------------------------------------------------------------------------
# 4) Demo.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    client = build_client()
    prompt = "¿Cuál es la capital de Francia? Responde en una frase corta."

    respuesta = pedir_logprobs(client, prompt)
    tokens = extraer_logprobs(respuesta)
    imprimir(tokens)

    print(f"\nfinish_reason = {respuesta.choices[0].finish_reason}")
    print(f"uso: {respuesta.usage.total_tokens} tokens")