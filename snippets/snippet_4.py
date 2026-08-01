"""
Pattern 1 · Logits Masking — Episodio 3
Caso 1: Detectar alucinaciones de baja confianza usando `responseLogprobs`.

API usada: OpenAI Chat Completions (`logprobs=True`, `top_logprobs=N`).
Requisitos previos:
    pip install openai>=1.40
    export OPENAI_API_KEY="sk-..."  # nunca hardcodear
"""

from __future__ import annotations

import os
import statistics
from dataclasses import dataclass
from typing import Iterable

from openai import OpenAI


# ---------------------------------------------------------------
# 1. Umbrales calibrables para tu producto
# ---------------------------------------------------------------
@dataclass(frozen=True)
class ConfidenceThresholds:
    """Umbrales de log-prob media para clasificar la respuesta.

    Los log-probs son logaritmos naturales, así que:
      - 0.0  -> el modelo asignó ~100% de probabilidad a cada token.
      - -1.0 -> ~37% de probabilidad media por token.
      - -2.0 -> ~14% (bastante incierto).
    """

    low: float = -1.5   # por debajo: revisar / reformular
    high: float = -0.5  # por encima: respuesta fiable


# ---------------------------------------------------------------
# 2. Función pura que agrega la señal log-prob en un score
# ---------------------------------------------------------------
def mean_logprob_from_message(
    message_logprobs: Iterable[float] | None,
) -> float | None:
    """Devuelve la media de log-probs de los tokens generados.

    Devuelve `None` si el SDK no devolvió log-probs (p.ej. si el
    parámetro `logprobs` no se pidió o la API lo omitió).
    """
    if not message_logprobs:
        return None
    return statistics.fmean(message_logprobs)


def classify_confidence(
    mean_lp: float | None,
    thresholds: ConfidenceThresholds = ConfidenceThresholds(),
) -> str:
    """Traduce la media de log-probs a una etiqueta accionable."""
    if mean_lp is None:
        return "unknown"
    if mean_lp >= thresholds.high:
        return "high"
    if mean_lp >= thresholds.low:
        return "medium"
    return "low"


# ---------------------------------------------------------------
# 3. Wrapper de alto nivel: una llamada al LLM con guardarraíl
# ---------------------------------------------------------------
def ask_with_confidence_guard(
    user_prompt: str,
    *,
    model: str = "gpt-4o-mini",
    thresholds: ConfidenceThresholds = ConfidenceThresholds(),
) -> dict:
    """Llama al LLM y, además del texto, devuelve una señal de confianza.

    Si la confianza agregada es "low", el caller puede:
      - mostrar una advertencia al usuario,
      - disparar una reformulación automática,
      - enviar el turno a revisión humana.
    """
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])  # sin hardcode

    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": user_prompt}],
        # Pedimos la señal de logits por cada token generado.
        logprobs=True,
        top_logprobs=1,  # basta 1 para el score medio; sube si quieres top-k
        temperature=0.2,
    )

    choice = response.choices[0]
    token_logprobs: list[float] = [
        tok.logprob
        for tok in (choice.logprobs.content or [])
    ]

    mean_lp = mean_logprob_from_message(token_logprobs)
    label = classify_confidence(mean_lp, thresholds)

    return {
        "answer": choice.message.content,
        "mean_logprob": mean_lp,
        "confidence": label,
        "n_tokens_scored": len(token_logprobs),
        "should_review": label == "low",
    }


# ---------------------------------------------------------------
# 4. Demo ejecutable
# ---------------------------------------------------------------
if __name__ == "__main__":
    # Pregunta factual con respuesta esperable (debería salir "high/medium").
    r1 = ask_with_confidence_guard("¿Cuál es la capital de Francia?")
    print("CASO A · pregunta factual:", r1)

    # Pregunta ambigua/específica donde el modelo suele "rellenar"
    # con confianza artificial -> aquí `responseLogprobs` te delata.
    r2 = ask_with_confidence_guard(
        "¿Quién ganó el partido de ayer en la liga regional de Turingia 1923?"
    )
    print("CASO B · pregunta tramposa:", r2)