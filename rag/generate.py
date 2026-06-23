"""Generate answers using Claude with retrieved context."""
import anthropic


_SYSTEM = """\
Sos un asistente experto que responde preguntas basándose ÚNICAMENTE en los documentos proporcionados.
Si la información no está en los documentos, decilo claramente.
Citá la fuente cuando sea posible."""


def build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.get("source", "desconocida")
        parts.append(f"[Documento {i} — {source}]\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


def answer(query: str, chunks: list[dict], stream: bool = True) -> str:
    """Call Claude with the retrieved chunks and return the answer."""
    client = anthropic.Anthropic()
    context = build_context(chunks)
    user_message = f"Contexto:\n\n{context}\n\nPregunta: {query}"

    if stream:
        result = []
        with client.messages.stream(
            model="claude-opus-4-8",
            max_tokens=2048,
            thinking={"type": "adaptive"},
            system=_SYSTEM,
            messages=[{"role": "user", "content": user_message}],
        ) as stream_ctx:
            for text in stream_ctx.text_stream:
                print(text, end="", flush=True)
                result.append(text)
        print()
        return "".join(result)

    response = client.messages.create(
        model="claude-opus-4-8",
        max_tokens=2048,
        thinking={"type": "adaptive"},
        system=_SYSTEM,
        messages=[{"role": "user", "content": user_message}],
    )
    return response.content[-1].text
