"""
Episodio 3 — Pattern 1: Logits Masking
¿Qué es responseLogprobs y por qué importa?

Demuestra cómo pedirle a un LLM que exponga la distribución de probabilidad
sobre los posibles tokens siguientes (responseLogprobs) y cómo inspeccionarla.
Ejecuta con:  OPENAI_API_KEY=sk-... python logprobs_demo.py
"""
from __future__ import annotations

import math
import os
from typing import Any

from openai import OpenAI


def get_response_logprobs(
    client: OpenAI,
    *,
    question: str,
    model: str = "gpt-4o-mini",
    top_logprobs: int = 5,
) -> tuple[str, list[dict[str, Any]]]:
    """Llama al endpoint /chat/completions con logprobs y devuelve la respuesta
    junto con la lista de log-probabilidades por token generado."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Responde de forma breve y en español. "
                    "Si la pregunta es ambigua, explicita tu suposición."
                ),
            },
            {"role": "user", "content": question},
        ],
        temperature=0.0,           # determinista: la elección será la de máxima probabilidad
        max_tokens=64,
        logprobs=True,             # <- activa responseLogprobs
        top_logprobs=top_logprobs, # <- cuántas alternativas top queremos ver por token
    )

    choice = response.choices[0]
    answer = choice.message.content or ""

    # responseLogprobs viaja en choice.logprobs.content (lista de ChoiceLogprob)
    logprob_items: list[dict[str, Any]] = []
    content_logprobs = choice.logprobs.content if choice.logprobs else []
    for tok_lp in content_logprobs:
        logprob_items.append(
            {
                "token": tok_lp.token,
                "logprob": tok_lp.logprob,
                # logprob = ln(p)  =>  p = exp(logprob)
                "prob": math.exp(tok_lp.logprob),
                "top_alternatives": [
                    {"token": alt.token, "logprob": alt.logprob}
                    for alt in tok_lp.top_logprobs
                ],
            }
        )
    return answer, logprob_items


def summarize(logprobs: list[dict[str, Any]]) -> dict[str, float]:
    """Pequeño resumen numérico que justifica 'por qué importa':
    - Confianza media: probabilidad media del token elegido.
    - Perplejidad del 'top-1': una medida clásica de incertidumbre.
    """
    if not logprobs:
        return {"avg_prob": 0.0, "perplexity_top1": 0.0}

    probs = [item["prob"] for item in logprobs]
    avg_prob = sum(probs) / len(probs)
    # Perplejidad = exp(- mean(logprob))  => tokens muy improbables inflan la perplejidad
    perplexity = math.exp(-sum(item["logprob"] for item in logprobs) / len(logprobs))
    return {"avg_prob": avg_prob, "perplexity_top1": perplexity}


def render_table(logprobs: list[dict[str, Any]], *, max_tokens: int = 8) -> None:
    """Imprime una tabla compacta con el primer token y sus top-K alternativas."""
    print("\nTabla de responseLogprobs (primer token elegido + top alternativas):\n")
    header = f"{'token elegido':<14} {'p(elegido)':>10}  " + "  ".join(
        f"top{i}={i}" for i in range(1, len(logprobs[0]['top_alternatives']) + 1)
    )
    print(header)
    print("-" * len(header) * 3)
    for item in logprobs[:max_tokens]:
        alt_str = "  ".join(f"{a['token']:<8}({a['logprob']:+.2f})"
                             for a in item["top_alternatives"])
        print(f"{item['token']:<14} {item['prob']:>10.3f}  {alt_str}")


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Falta la variable de entorno OPENAI_API_KEY")

    client = OpenAI(api_key=api_key)

    # Prompt deliberadamente ambiguo para que se vean varias alternativas competitivas.
    question = "¿Qué pesa más, un kilogramo de plumas o uno de plomo? Responde corto."

    try:
        answer, logprobs = get_response_logprobs(client, question=question)
    except Exception as exc:  # noqa: BLE001 — surface any API/SDK error clearly
        raise SystemExit(f"Error al llamar a la API de OpenAI: {exc}") from exc

    print(f"Pregunta : {question}")
    print(f"Respuesta: {answer}")

    if not logprobs:
        print("\nEl modelo no devolvió logprobs (revisa permisos o el modelo).")
        return

    render_table(logprobs, max_tokens=6)
    metrics = summarize(logprobs)
    print("\nResumen numérico:")
    print(f"  • confianza media del token elegido    : {metrics['avg_prob']:.3f}")
    print(f"  • perplejidad (1 ≈ modelo seguro)      : {metrics['perplexity_top1']:.2f}")

    print(
        "\n💡 Idea clave: cada token 'elegido' convive con alternativas casi igual "
        "de probables. Esa distribución es materia prima para Pattern 1: Logits Masking."
    )


if __name__ == "__main__":
    main()