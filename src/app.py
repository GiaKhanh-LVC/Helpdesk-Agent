from fastapi import FastAPI
from contextlib import asynccontextmanager
from datetime import datetime
from src.llm_eval.keep_warm import scheduler
from src.core.contracts import ChatRequest, ChatResponse
from src.llm_eval.service import Service
from src.llm_eval.llm_core import configured_core


def create_app(service=None, keep_warm=None, interval_seconds=300):
    service = service if service is not None else Service(core=configured_core())
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")

    @asynccontextmanager
    async def lifespan(app):
        try:
            with scheduler(keep_warm, interval_seconds):
                yield
        finally:
            service.backend.close()

    app = FastAPI(lifespan=lifespan)

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        result = service.chat(request)
        if keep_warm and result.route != "blocked":
            keep_warm.last_activity = datetime.now().astimezone()
        return result

    return app


app = create_app()
