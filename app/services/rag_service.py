from ollama import chat

from app.core.config import settings
from app.services.ticket_service import search_similar_tickets

def build_context_from_matches(matches: list[dict]) -> tuple[str, list[dict]]:
    context_parts = []
    sources = []

    for match in matches:
        metadata = match['metadata']

        context_parts.append(
            f"Ticket {metadata['ticket_id']}: {metadata['text']}"
        )

        sources.append({
            'ticket_id' : metadata['ticket_id'],
            'score'     : match['score'],
        })

    context = '\n'.join(context_parts)

    return context, sources


def build_context(query: str, top_k: int = 5) -> tuple[str, list[dict]]:
    results = search_similar_tickets(query = query, top_k = top_k)

    return build_context_from_matches(results['matches'])


def _build_prompt(query: str, context: str) -> str:
    return f"""
        You are a customer support assistant.

        Answer the customer's question using the provided context.

        Rules:
        - Use the context as the primary source of information.
        - Do not invent facts that are not supported by the context.
        - If the context does not contain enough information to answer the question, say that you do not have enough information.
        - Answer in 2-3 sentences.
        - Keep the answer under 50 words.
        - Focus only on information relevant to the customer's question.
        - Do not summarize every retrieved ticket.
        - Be helpful and professional.

        Context:
        {context}

        Customer question:
        {query}
        """


def _generate_with_ollama(prompt: str) -> str:
    response = chat(
        model=settings.ollama_model,
        messages=[
            {
                'role': 'user',
                'content': prompt,
            }
        ],
    )

    return response.message.content


def _generate_with_groq(prompt: str) -> str:
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is required when LLM_PROVIDER=groq")

    from groq import Groq

    client = Groq(api_key=settings.groq_api_key)
    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
    )

    return response.choices[0].message.content


def generate_answer(query: str, context: str) -> str:
    prompt = _build_prompt(query=query, context=context)
    provider = settings.llm_provider.lower().strip()

    if provider == "ollama":
        return _generate_with_ollama(prompt)

    if provider == "groq":
        return _generate_with_groq(prompt)

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. Use 'ollama' or 'groq'."
    )

def answer_from_matches(query: str, matches: list[dict]) -> dict:
    context, sources = build_context_from_matches(matches)

    if not sources:
        return {
            'answer'    : 'I do not have enough information to answer that question.',
            'sources'   : [],
        }

    answer = generate_answer(query = query, context = context)

    return {
        'answer'    : answer,
        'sources'   : sources,
    }


def answer_query(query: str, top_k: int = 5) -> dict:
    results = search_similar_tickets(query = query, top_k = top_k)

    return answer_from_matches(query = query, matches = results['matches'])