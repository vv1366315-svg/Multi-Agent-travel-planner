import logging
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from backend import (
    ConfigurationError,
    DatabaseConnectionError,
    InvalidThreadIdError,
    get_thread_history,
    run_travel_agent,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Roamly - Multi-Agent Travel Planner",
    description="LangGraph Multi-Agent Travel Planner with FastAPI Frontend",
    version="1.0.0",
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)

templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)


class TravelRequest(BaseModel):
    message: str
    thread_id: str | None = None


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.post("/api/travel")
def travel_planner(request_data: TravelRequest):
    try:
        user_message = request_data.message.strip()

        if not user_message:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Message cannot be empty.",
                },
            )

        thread_id = (
            request_data.thread_id.strip()
            if request_data.thread_id and request_data.thread_id.strip()
            else None
        )

        result = run_travel_agent(
            user_input=user_message,
            thread_id=thread_id,
        )

        return JSONResponse(
            content={
                "success": True,
                "thread_id": result["thread_id"],
                "answer": result["answer"],
                "flight_results": result["flight_results"],
                "hotel_results": result["hotel_results"],
                "itinerary": result["itinerary"],
                "llm_calls": result["llm_calls"],
            }
        )

    except InvalidThreadIdError as exc:
        logger.warning("Invalid thread_id in /api/travel: %s", exc)
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": str(exc),
            },
        )

    except ConfigurationError as exc:
        logger.error("Configuration error in /api/travel: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error": str(exc),
            },
        )

    except DatabaseConnectionError as exc:
        logger.error("Database error in /api/travel: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error": str(exc),
            },
        )

    except Exception as exc:
        logger.exception("Unhandled error in /api/travel (%s).", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": (
                    "Failed to generate travel plan due to an internal or "
                    "external service error. Please try again later."
                ),
            },
        )


@app.get("/api/history/{thread_id}")
def get_history(thread_id: str):
    try:
        history = get_thread_history(thread_id)
        if history is None:
            return JSONResponse(
                status_code=404,
                content={
                    "success": False,
                    "error": "No saved travel plan found for this thread ID.",
                },
            )

        return JSONResponse(
            content={
                "success": True,
                "thread_id": history["thread_id"],
                "answer": history["answer"],
                "user_query": history["user_query"],
                "flight_results": history["flight_results"],
                "hotel_results": history["hotel_results"],
                "itinerary": history["itinerary"],
                "messages": history["messages"],
            }
        )

    except InvalidThreadIdError as exc:
        logger.warning("Invalid thread_id in /api/history: %s", exc)
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": str(exc),
            },
        )

    except ConfigurationError as exc:
        logger.error("Configuration error in /api/history: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error": str(exc),
            },
        )

    except DatabaseConnectionError as exc:
        logger.error("Database error in /api/history: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error": str(exc),
            },
        )

    except Exception as exc:
        logger.exception("Unhandled error in /api/history (%s).", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "Failed to retrieve saved travel history. Please try again later.",
            },
        )


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "message": "AI Travel Planner API is running",
    }


@app.get("/favicon.ico")
async def favicon():
    return JSONResponse(content={})


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
    )
