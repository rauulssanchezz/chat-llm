import json

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

class Product(BaseModel):
    nombre: str
    cantidad: str
    precio_estimado: float
    categoria: str

class ShoppingList(BaseModel):
    products: list[Product]

def llm_chat(messages):
    response = client.chat.completions.parse(
        model="qwen3",
        temperature=0,
        messages=messages,
        response_format=ShoppingList
    )

    return response.choices[0].message.parsed

SYSTEM_MESSAGE: ChatCompletionMessageParam = {
    "role": "system",
    "content": """
        Eres un experto en cocina e ingredientes, apartir de una receta que recibirás como input debes 
        responder los ingredientes necesarios en el formato solicitado, 
        indica al lado de la cantidad siempre si usas gr unidades litros etc.
        Indica la moneda que estas usando en l precio: cent, eur, dolar etc.
        Las categorias que sean el tipo de producto que son: carne, lacteos, especias, frutas etc.
    """
}

messages: list[ChatCompletionMessageParam] = [
    SYSTEM_MESSAGE
]

messages.append(
    {
        "role": "user",
        "content": """
            Espaguetis carbonara para dos personas.
        """
    }
)
result = llm_chat(messages=messages)
print(f"DEBUG: {result}")
messages.pop()

messages.append(
    {
        "role": "user",
        "content": """
            Pasta con salmón para dos personas.
        """
    }
)
result = llm_chat(messages=messages)
print(f"DEBUG: {result}")
messages.pop()