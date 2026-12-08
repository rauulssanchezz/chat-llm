import json
from typing import Any, Callable

from openai import OpenAI
from openai.types.chat import ChatCompletionToolParam

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

PRECIOS = {
    "entrecot de ternera con patatas": "20€",
    "espaguetis bolongesa": "10€",
    "huevos rotos con jamón": "12€",
    "cocido madrileño": "15€",
    "bocadillo de calamares": "10€",
}


def buscar_precio(plato: str):
    precio = PRECIOS.get(plato)

    if precio is None or precio == "":
        return "Precio no encontrado."

    return f"Precio: {precio}"


FUNCTIONS: dict[str, Callable] = {"buscar_precio": buscar_precio}

TOOLS: list[ChatCompletionToolParam] = [
    {
        "type": "function",
        "function": {
            "name": "buscar_precio",
            "description": "Devuelve el precio actual en euros de un plato del restaurante",
            "parameters": {
                "type": "object",
                "properties": {
                    "plato": {
                        "type": "string",
                        "description": "Nombre del plato, ej: espaguetis bolongesa",
                    }
                },
                "required": ["plato"],
            },
        },
    }
]

messages: list[Any] = [
    {
        "role": "system",
        "content": """Eres un agente experto que trabaja para un restaurante, 
        tu trabajo se basa en responder las dudas de los clientes.""",
    }
]

while True:
    user_message = str(input("Plato:"))
    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model="qwen3", temperature=0, messages=messages, tools=TOOLS
    )
    client_message = response.choices[0].message

    if client_message.tool_calls:
        messages.append(client_message.model_dump(exclude_none=True))
        tools_response = (
            response.choices[0].message.tool_calls
            if response.choices[0].message.tool_calls
            else []
        )
        for tool in tools_response:
            if tool.type != "function":
                continue
            fun = FUNCTIONS.get(tool.function.name)
            if fun is None:
                result = f"Error: la herramienta '{tool.function.name}' no existe"
            else:
                args = json.loads(tool.function.arguments)
                result = fun(**args)

            messages.append(
                {"role": "tool", "tool_call_id": tool.id, "content": result}
            )

        response_chunks = client.chat.completions.create(
            model="qwen3", temperature=0, messages=messages, tools=TOOLS, stream=True
        )
        content = ""
        for chunk in response_chunks:
            client_message = chunk.choices[0].delta.content or ""
            content += client_message
            print(client_message, end="", flush=True)

        messages.append({"role": "assistant", "content": content})
    else:
        messages.append({"role": "assistant", "content": client_message.content})
        print(client_message.content)
