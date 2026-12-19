"""Retrieval-augmented generation: turn retrieved tickets into an answer.

The service builds a text context from Pinecone matches, asks the configured
LLM (local Ollama or hosted Groq) to answer only from that context, and
returns the answer together with the source ticket ids and scores.

Example: ``answer_query("I was charged twice for one purchase", top_k=3)`` ->
``{"answer": "We're sorry you see a duplicate charge...", "sources":
[{"ticket_id": 8, "score": 0.632}, ...]}``.
"""

from ollama import chat

from app.core.config import settings
from app.services.ticket_service import search_similar_tickets

def build_context_from_matches(matches: list[dict]) -> tuple[str, list[dict]]:
    """Build the prompt context text and a compact list of sources.

    Example: ``matches`` with ``[{"score": 0.63, "metadata": {"ticket_id": 8,
    "text": "Why was I charged twice?"}}]`` returns ``("Ticket 8: Why was I
    charged twice?", [{"ticket_id": 8, "score": 0.63}])``.
    """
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
    """Search for a query and return its context text plus sources.

    Example: ``build_context("charged twice", top_k=3)`` -> context string
    with up to three "Ticket <id>: <text>" lines and a list of
    ``{"ticket_id", "score"}`` dicts.
    """
    results = search_similar_tickets(query = query, top_k = top_k)

    return build_context_from_matches(results['matches'])


def _build_prompt(query: str, context: str) -> str:
    """Fill the grounded-answer prompt template with context and question.

    Example: returns a string containing the rules (answer in 2-3 sentences,
    under 50 words, no invented facts), the ``Ticket <id>: <text>`` context,
    and the customer question. Output is plain text for the LLM.
    """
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
    """Ask the local Ollama chat model for an answer.

    Example return: ``"Contact support to block your card."`` Uses
    ``settings.ollama_model`` (default ``qwen2.5:3b``).
    """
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
    """Ask Groq's hosted chat completion API for an answer.

    Example return: ``"Duplicate charges can happen..."`` Uses
    ``settings.groq_model`` (default ``openai/gpt-oss-20b``); raises
    ValueError if ``GROQ_API_KEY`` is missing.
    """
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
    """Route one prompt to Ollama or Groq based on ``LLM_PROVIDER``.

    Example: with ``LLM_PROVIDER=groq`` returns ``"We're sorry you see a
    duplicate charge..."``; an unknown provider raises ValueError listing the
    supported values.
    """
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
    """Answer a question from already-retrieved matches, with a safe fallback.

    Example: with non-empty matches returns ``{"answer": "We're sorry you see
    a duplicate charge...", "sources": [{"ticket_id": 8, "score": 0.632}]}``.
    With no matches it skips the LLM and returns ``{"answer": "I do not have
    enough information to answer that question.", "sources": []}``.
    """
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
    """Search for a query and generate a grounded answer in one call.

    Example: ``answer_query("I was charged twice for one purchase", top_k=3)``
    returns ``{"answer": "We're sorry you see a duplicate charge...",
    "sources": [{"ticket_id": 8, "score": 0.632}, {"ticket_id": 27, ...}]}``.
    """
    results = search_similar_tickets(query = query, top_k = top_k)

    return answer_from_matches(query = query, matches = results['matches'])
