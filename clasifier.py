import json
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")

CATEGORY = ["facturacion", "tecnico", "cuenta", "envio", "otro"]
URGENCY = {"baja", "media", "alta"}
SYSTEM_PROMPT: ChatCompletionMessageParam = {
    "role": "system",
    "content": f"""
        Eres un experto clasificador de tickets, asigna a cada ticket una categoría: {CATEGORY} y una urgencia: {URGENCY}.
        Una urgencia alta sería que el cliente o nosotros perdamos dinero, una urgencia baja no implica ningún gasto por parte del 
        cliente o nosotros, una urgencia media puede tener que ver con un gasto o no, valoralo especialmente por el tiempo perdido por ambas partes.
        Responde: categoria|urgencia, por ejemplo: tecnico|alta , si hay dos categorias posibles pon la que mas coincida, si hay dos urgencias posibles pon la mas alta.
        /no_think
    """,
}
CASES: list[ChatCompletionMessageParam] = [
    {"role": "user", "content": "Me habéis cobrado dos veces el mismo pedido"},
    {"role": "user", "content": "¿Cuándo llega mi pedido? Lo hice hace 3 días"},
    {"role": "user", "content": "No puedo iniciar sesión, me dice contraseña incorrecta"},
    {"role": "user", "content": "La web da error 500 al pagar"},
    {"role": "user", "content": "Quiero cambiar mi dirección de email"},
    {"role": "user", "content": "El paquete llegó roto y lo necesito para mañana"},
    {"role": "user", "content": "¿Tenéis tienda física en Granada?"},
    {"role": "user", "content": "Me cobrasteis y el pedido no aparece en mi cuenta"},
]
CASES_EXPECT_RESULT = {
    "Me habéis cobrado dos veces el mismo pedido": "facturacion|alta",
    "¿Cuándo llega mi pedido? Lo hice hace 3 días": "envio|baja",
    "No puedo iniciar sesión, me dice contraseña incorrecta": "cuenta|media",
    "La web da error 500 al pagar": "tecnico|alta",
    "Quiero cambiar mi dirección de email": "cuenta|baja",
    "El paquete llegó roto y lo necesito para mañana": "envio|alta",
    "¿Tenéis tienda física en Granada?": "otro|baja",
    "Me cobrasteis y el pedido no aparece en mi cuenta": "facturacion|alta",
}

results = {}
messages: list[ChatCompletionMessageParam] = [SYSTEM_PROMPT]
for case  in CASES:
    messages.append(case)
    response = client.chat.completions.create(
        model="qwen3",
        temperature=0,
        messages=messages
    )
    results.update({messages[1].get("content"): response.choices[0].message.content or ""})
    messages.pop()

cases_results = {}
for question in CASES_EXPECT_RESULT.keys():
    if results.get(question) == CASES_EXPECT_RESULT.get(question):
        cases_results.update({question: True})
    else:
        cases_results.update({question: False})

print(f"DEBUG: {json.dumps(obj=results, ensure_ascii=False, indent=2)}")
print(f"DEBUG: {json.dumps(obj=cases_results, ensure_ascii=False, indent=2)}")