from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

response = client.chat.completions.create(
    model="qwen3",
    temperature=0,
    messages=[
        {
            "role": "system",
            "content": "Eres un asistente que responde en una sola frase. /no_think",
        },
        {"role": "user", "content": "¿Qué es FastApi?"},
    ],
)

print(response.choices[0].message.content)
print(response.usage)
