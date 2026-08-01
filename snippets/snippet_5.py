def evaluate(output, prompt, rubrica):
    # 1) Pre-filtro barato con logprobs
    if mean_logprob(output) < -1.5:
        return REJECT  # ni lo mira nadie más

    # 2) Regex / validador sintáctico
    if not matches_schema(output):
        return REJECT

    # 3) Métrica de referencia si existe gold
    if gold := rubrica.get("reference"):
        if rouge_l(output, gold) < 0.3:
            return REJECT

    # 4) Juez caro solo si pasó las tres
    return llm_as_judge(prompt, output)