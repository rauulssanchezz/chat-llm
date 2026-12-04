from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from chat.chat import llm

from chat.schemas import Question

app = FastAPI()


@app.post("/chat")
async def chat(question: Question):
    return StreamingResponse(
        llm(question=question), media_type="text/plain; charset=utf-8"
    )
