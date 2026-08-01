import statistics

def es_sospechoso(respuesta):
    logprobs_data = respuesta["choices"][0]["logprobs"]["content"]
    media = statistics.mean(t["logprob"] for t in logprobs_data)
    return media < -1.5