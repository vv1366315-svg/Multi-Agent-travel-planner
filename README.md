# Roamly — Trust-Controlled Multi-Agent Travel Planner

An AI travel planner that turns a natural-language trip request into a structured travel plan with flight information, hotel suggestions, and a day-by-day itinerary. Built with **FastAPI**, **LangGraph**, **Groq**, **Tavily**, **AviationStack**, and **Neon PostgreSQL**.

## Architecture

- **Flight Agent**: Looks up flight status/route information via AviationStack.
- **Hotel Agent**: Researches hotel options via Tavily search.
- **Itinerary Agent**: Generates a practical day-by-day itinerary with Groq (`openai/gpt-oss-120b`).
- **Final Response Agent**: Formats the complete travel plan.
- **Persistence**: Saves LangGraph checkpoints per `thread_id` in **Neon PostgreSQL** via `PostgresSaver` and a lazy, serverless-safe `psycopg_pool.ConnectionPool`.

## Project Structure

```text
.
├── app.py              # FastAPI entrypoint (detected natively by Vercel)
├── backend.py          # LangGraph workflow & lazy Neon PostgreSQL checkpointer
├── requirements.txt    # Python dependencies
├── .env.example        # Placeholder environment variable template
├── static/             # CSS and JavaScript assets
├── templates/          # Jinja2 HTML template
└── tools/              # Flight (AviationStack) and search (Tavily) tools
```

## API Endpoints

- `GET /` — Web interface
- `POST /api/travel` — Generate a travel plan (`{"message": "...", "thread_id": optional}`)
- `GET /health` — Health check
- `GET /favicon.ico` — Favicon placeholder

## Environment Variables

Copy `.env.example` to `.env` for local development and fill in your real values (never commit `.env` or `.env.local`):

- `GROQ_API_KEY`
- `TAVILY_API_KEY`
- `AVIATIONSTACK_API_KEY`
- `DATABASE_URL` (Neon PostgreSQL **pooled** connection string with `sslmode=require`)
- `DEFAULT_ORIGIN_DATA` (or `DEFAULT_ORIGIN_IATA`, defaults to `DAC`)
- `LANGSMITH_TRACING`, `LANGSMITH_ENDPOINT`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` (optional)

## Local Development (Windows PowerShell)

```powershell
conda create -n travel python=3.11 -y
conda activate travel
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env with your API keys and Neon DATABASE_URL
python app.py
```

Open `http://127.0.0.1:8000/`.

## Deployment (Vercel + Neon PostgreSQL)

Vercel natively detects `app.py` and `requirements.txt` as a FastAPI application using its Python runtime (default Python 3.12). No `vercel.json`, `api/index.py`, or Dockerfile is required.

1. Create a Neon PostgreSQL database and copy the **pooled** connection string (contains `-pooler` and `sslmode=require`).
2. Add your environment variables in the Vercel project settings (`GROQ_API_KEY`, `TAVILY_API_KEY`, `AVIATIONSTACK_API_KEY`, `DATABASE_URL`, `DEFAULT_ORIGIN_DATA`, and optional `LANGSMITH_*`).
3. Confirm the Vercel project **Root Directory** is `.` (repository root).
4. Deploy with Vercel CLI (`vercel --prod`) or by pushing to GitHub.
