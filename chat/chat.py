from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from chat.schemas import Question

client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

sessions: dict[str, list[ChatCompletionMessageParam]] = {}

"""
Debe ser inpar, para que las respuestas se agrupen a pares,
es porque el pmensaje system siempre debe estar
"""
MAX_MESSAGES = 5
SYSTEM_PROMPT: ChatCompletionMessageParam = {
    "role": "system",
    "content": "Eres un asistente amable y breve. /no_think",
}


def slice_messages(
    history: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    if len(history) >= MAX_MESSAGES:
        new_history: list[ChatCompletionMessageParam] = [SYSTEM_PROMPT]

        for message in history[-(MAX_MESSAGES - 1) :]:
            new_history.append(message)

        return new_history
    else:
        return history


async def llm(question: Question):
    if question.session_id not in sessions:
        sessions[question.session_id] = [SYSTEM_PROMPT]

    history = sessions[question.session_id]
    history.append({"role": "user", "content": question.question})

    stream = await client.chat.completions.create(
        model="qwen3",
        temperature=0,
        messages=sessions[question.session_id],
        stream=True,
    )

    content = ""
    try:
        async for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            content += token
            yield token
    finally:
        await stream.close()
        history.append({"role": "assistant", "content": content})
        sessions[question.session_id] = slice_messages(history=history)

        print(f"DEBUG: {sessions}")
