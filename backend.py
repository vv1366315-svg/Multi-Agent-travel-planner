import logging
import os
import random
import threading
import time
import uuid
from typing import Annotated, TypedDict
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import operator

import certifi
from dotenv import load_dotenv
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq

from tools.tavily_tool import tavily_search
from tools.flight_tool import search_flights

# ==========================================
# LOGGING & ENVIRONMENT CONFIGURATION
# ==========================================

logger = logging.getLogger(__name__)

# Load local .env without overriding platform-provided environment variables
# (such as Vercel environment variables in production).
load_dotenv(override=False)

# Ensure SSL root certificates are available without overriding explicit overrides.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())


# ==========================================
# CUSTOM EXCEPTIONS
# ==========================================

class ConfigurationError(ValueError):
    """Raised when required environment variables are missing or invalid."""


class DatabaseConnectionError(RuntimeError):
    """Raised when PostgreSQL connection or checkpointer initialization fails."""


# ==========================================
# DATABASE & LLM CONFIGURATION HELPERS
# ==========================================

def get_database_url() -> str:
    """Read and validate DATABASE_URL safely for Neon PostgreSQL (SSL required)."""
    database_url = os.getenv("DATABASE_URL", "").strip()

    if not database_url:
        raise ConfigurationError(
            "DATABASE_URL is missing. Please add your Neon PostgreSQL "
            "connection string to your environment variables or .env file."
        )

    parts = urlsplit(database_url)
    if parts.scheme not in {"postgres", "postgresql"} or not parts.hostname:
        raise ConfigurationError(
            "DATABASE_URL must be a valid PostgreSQL connection string "
            "(starting with postgresql:// or postgres://)."
        )

    query_params = parse_qsl(parts.query, keep_blank_values=True)
    has_sslmode = any(key.lower() == "sslmode" for key, _ in query_params)
    if not has_sslmode:
        query_params.append(("sslmode", "require"))

    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            parts.path,
            urlencode(query_params),
            parts.fragment,
        )
    )


def get_groq_api_key() -> str:
    """Read and validate GROQ_API_KEY lazily."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ConfigurationError(
            "GROQ_API_KEY is missing. Please add it to your environment "
            "variables or .env file."
        )
    return api_key


# ==========================================
# TRAVEL STATE
# ==========================================

class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int


# ==========================================
# LAZY RUNTIME SINGLETONS (SERVERLESS-SAFE)
# ==========================================

_runtime_lock = threading.RLock()
_llm: ChatGroq | None = None
_pool: ConnectionPool | None = None
_pool_conninfo: str | None = None
_pool_users: dict[ConnectionPool, int] = {}
_retired_pools: set[ConnectionPool] = set()
_checkpointer: PostgresSaver | None = None
_travel_graph = None
_setup_complete: bool = False


def get_llm() -> ChatGroq:
    """Lazily create and reuse the Groq LLM client."""
    global _llm
    api_key = get_groq_api_key()
    with _runtime_lock:
        if _llm is None:
            _llm = ChatGroq(
                model="openai/gpt-oss-120b",
                api_key=api_key,
            )
        return _llm


# ==========================================
# FLIGHT AGENT
# ==========================================

def flight_agent(state: TravelState):
    logger.info("[Flight Agent] Searching for flights...")
    query = state["user_query"]
    flight_data = search_flights(query)

    return {
        "flight_results": flight_data,
        "messages": [
            AIMessage(content="Flight search completed.")
        ],
    }


# ==========================================
# HOTEL AGENT
# ==========================================

def hotel_agent(state: TravelState):
    logger.info("[Hotel Agent] Searching for hotels...")
    query = f"Best hotels for {state['user_query']}"
    hotel_results = tavily_search(query)

    return {
        "hotel_results": hotel_results,
        "messages": [
            AIMessage(content="Hotel information retrieved.")
        ],
    }


# ==========================================
# ITINERARY AGENT
# ==========================================

def itinerary_agent(state: TravelState):
    logger.info("[Itinerary Agent] Creating travel itinerary...")

    prompt = f"""

You are an expert travel planner.

Create a detailed and practical travel itinerary.

USER REQUEST:
{state['user_query']}


FLIGHT INFORMATION:
{state['flight_results']}


HOTEL INFORMATION:
{state['hotel_results']}


INSTRUCTIONS:

1. Create a day-by-day travel itinerary.
2. Consider the user's total budget.
3. Include suitable tourist attractions.
4. Suggest practical transportation options.
5. Recommend restaurants and food options.
6. Consider travel time between attractions.
7. Avoid unrealistic schedules.
8. Provide estimated expenses.
9. Clearly distinguish verified information from estimates.
10. Never invent confirmed flight or hotel bookings.

If information is unavailable, clearly mention it.

Make the itinerary easy to understand and follow.

"""

    response = get_llm().invoke([
        SystemMessage(content="You are an expert AI travel planning assistant."),
        HumanMessage(content=prompt),
    ])

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# ==========================================
# FINAL RESPONSE AGENT
# ==========================================

def final_agent(state: TravelState):
    logger.info("[Final Agent] Preparing final travel plan...")

    final_prompt = f"""

You are a professional AI travel planning assistant.

Prepare the final travel plan using the information below.

USER REQUEST:
{state['user_query']}


FLIGHT RESULTS:
{state['flight_results']}


HOTEL RESULTS:
{state['hotel_results']}


GENERATED ITINERARY:
{state['itinerary']}


FORMAT YOUR RESPONSE USING THESE SECTIONS:


1. TRIP SUMMARY

- Destination
- Duration
- Starting location
- Total budget


2. FLIGHT INFORMATION

- Available flight information
- Departure and arrival details if available
- Estimated prices if available

Mention if live flight prices are unavailable.


3. HOTEL SUGGESTIONS

- Hotel name
- Location
- Available information
- Estimated price if available

Do not claim that a hotel is booked.


4. DAY-BY-DAY ITINERARY

Provide a clear schedule for each day.


5. ESTIMATED BUDGET

Break down expenses into:

- Flights
- Accommodation
- Food
- Transportation
- Sightseeing
- Miscellaneous

Show the estimated total.

Ensure the estimated expenses do not exceed the user's budget.
If the budget cannot realistically cover the trip, explain why.


6. FINAL RECOMMENDATIONS

Provide useful travel tips and recommendations.


IMPORTANT:

- Be practical and realistic.
- Do not fabricate booking confirmations.
- Do not present estimated prices as verified prices.
- Mention information that requires verification.
- Clearly identify missing information.
- Keep the response organized and readable.

"""

    response = get_llm().invoke([
        SystemMessage(content="You are a professional AI travel planning assistant."),
        HumanMessage(content=final_prompt),
    ])

    return {
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# ==========================================
# BUILD LANGGRAPH WORKFLOW (NO DB AT IMPORT)
# ==========================================

def build_workflow() -> StateGraph:
    """Build the uncompiled LangGraph workflow graph (no side effects)."""
    workflow = StateGraph(TravelState)

    # Register agents
    workflow.add_node("flight_agent", flight_agent)
    workflow.add_node("hotel_agent", hotel_agent)
    workflow.add_node("itinerary_agent", itinerary_agent)
    workflow.add_node("final_agent", final_agent)

    # Define sequential execution edges
    workflow.add_edge(START, "flight_agent")
    workflow.add_edge("flight_agent", "hotel_agent")
    workflow.add_edge("hotel_agent", "itinerary_agent")
    workflow.add_edge("itinerary_agent", "final_agent")
    workflow.add_edge("final_agent", END)

    return workflow


graph = build_workflow()


# ==========================================
# LAZY NEON POSTGRESQL POOL & CHECKPOINTER
# ==========================================

def _create_pool(database_url: str) -> ConnectionPool:
    """Create a serverless-friendly psycopg ConnectionPool for Neon PostgreSQL."""
    return ConnectionPool(
        conninfo=database_url,
        min_size=0,
        max_size=2,
        num_workers=1,
        open=False,
        timeout=15.0,
        max_idle=60.0,
        max_lifetime=300.0,
        check=ConnectionPool.check_connection,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            # Disable automatic server-side prepared statements for compatibility
            # with PgBouncer / Neon pooled connection strings in transaction mode.
            "prepare_threshold": None,
            "connect_timeout": 10,
        },
    )


def _close_pool_quietly(pool: ConnectionPool | None) -> None:
    if pool is None:
        return
    try:
        pool.close(timeout=5.0)
    except Exception:
        logger.debug("Ignoring error while closing PostgreSQL pool.", exc_info=True)


def _retire_pool_locked(pool: ConnectionPool | None) -> ConnectionPool | None:
    """Mark a pool for closure once all in-flight users finish.

    Must be called while holding _runtime_lock. Returns the pool to close
    immediately outside the lock if no request is currently using it.
    """
    if pool is None:
        return None
    if _pool_users.get(pool, 0) > 0:
        _retired_pools.add(pool)
        return None
    _retired_pools.discard(pool)
    _pool_users.pop(pool, None)
    return pool


def _acquire_pool() -> ConnectionPool:
    """Acquire the shared pool with an in-flight usage count to prevent early close."""
    with _runtime_lock:
        pool = get_pool()
        _pool_users[pool] = _pool_users.get(pool, 0) + 1
        return pool


def _release_pool(pool: ConnectionPool) -> None:
    """Release an in-flight usage count and close the pool if retired and idle."""
    pool_to_close: ConnectionPool | None = None
    with _runtime_lock:
        remaining = _pool_users.get(pool, 0) - 1
        if remaining > 0:
            _pool_users[pool] = remaining
        else:
            _pool_users.pop(pool, None)
            if pool in _retired_pools:
                _retired_pools.discard(pool)
                pool_to_close = pool
    if pool_to_close is not None:
        _close_pool_quietly(pool_to_close)


def reset_runtime(reset_llm: bool = False) -> None:
    """Detach cached DB runtime safely without interrupting in-flight requests.

    Retired pools stay open until active requests release them, then close
    automatically. Cached LLM state is preserved unless reset_llm=True.
    """
    global _llm, _pool, _pool_conninfo, _checkpointer, _travel_graph, _setup_complete
    pool_to_close: ConnectionPool | None = None
    with _runtime_lock:
        old_pool = _pool
        _pool = None
        _pool_conninfo = None
        _checkpointer = None
        _travel_graph = None
        _setup_complete = False
        if reset_llm:
            _llm = None
        pool_to_close = _retire_pool_locked(old_pool)
    if pool_to_close is not None:
        _close_pool_quietly(pool_to_close)


_TRANSIENT_SETUP_ERRORS = (
    psycopg.OperationalError,
    psycopg.InterfaceError,
    psycopg.errors.UniqueViolation,
    psycopg.errors.DuplicateTable,
    psycopg.errors.DuplicateObject,
    psycopg.errors.DeadlockDetected,
)


def _initialize_checkpointer_tables(checkpointer: PostgresSaver) -> None:
    """Safely initialize LangGraph checkpoint tables with retries for cold-start races.

    PostgresSaver.setup() uses idempotent CREATE IF NOT EXISTS migrations and
    does not delete or reset existing checkpoint data.
    """
    max_attempts = 3
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            checkpointer.setup()
            return
        except _TRANSIENT_SETUP_ERRORS as exc:
            last_error = exc
            if attempt < max_attempts - 1:
                delay = 0.3 * (attempt + 1) + random.uniform(0.0, 0.2)
                logger.warning(
                    "Transient error during checkpoint table setup; retrying "
                    "(attempt %d/%d, %s).",
                    attempt + 1,
                    max_attempts,
                    type(exc).__name__,
                )
                time.sleep(delay)
                continue
            raise
    if last_error is not None:
        raise last_error


def get_pool() -> ConnectionPool:
    """Lazily initialize and return the shared PostgreSQL connection pool."""
    global _pool, _pool_conninfo, _checkpointer, _travel_graph, _setup_complete
    database_url = get_database_url()

    pool_to_close: ConnectionPool | None = None
    with _runtime_lock:
        if _pool is not None and _pool_conninfo == database_url and not _pool.closed:
            return _pool

        if _pool is not None:
            pool_to_close = _retire_pool_locked(_pool)
            _pool = None
            _pool_conninfo = None
            _checkpointer = None
            _travel_graph = None
            _setup_complete = False

        pool = _create_pool(database_url)
        try:
            pool.open(wait=True, timeout=15.0)
        except Exception as exc:
            _close_pool_quietly(pool)
            logger.error("Failed to open PostgreSQL connection pool (%s).", type(exc).__name__)
            if pool_to_close is not None:
                _close_pool_quietly(pool_to_close)
            raise DatabaseConnectionError(
                "Could not initialize connection to PostgreSQL database. "
                "Please verify DATABASE_URL and try again."
            ) from exc

        _pool = pool
        _pool_conninfo = database_url

    if pool_to_close is not None:
        _close_pool_quietly(pool_to_close)
    return pool


def get_checkpointer() -> PostgresSaver:
    """Lazily initialize and return the shared PostgresSaver instance."""
    global _checkpointer, _setup_complete
    with _runtime_lock:
        pool = _acquire_pool()
        try:
            if _checkpointer is not None and _setup_complete:
                return _checkpointer

            checkpointer = PostgresSaver(pool)
            try:
                _initialize_checkpointer_tables(checkpointer)
            except ConfigurationError:
                raise
            except Exception as exc:
                logger.error(
                    "Failed to connect to PostgreSQL or initialize checkpoint tables (%s).",
                    type(exc).__name__,
                )
                # Keep the pool alive for concurrent requests; leave setup incomplete
                # so the next request safely retries initialization.
                _checkpointer = None
                _setup_complete = False
                raise DatabaseConnectionError(
                    "Could not connect to PostgreSQL or initialize checkpoint tables. "
                    "Please verify your Neon DATABASE_URL and SSL settings."
                ) from exc

            _checkpointer = checkpointer
            _setup_complete = True
            return _checkpointer
        finally:
            _release_pool(pool)


def _acquire_graph_runtime():
    """Return (pool, compiled_graph) with an active usage count on the pool."""
    global _travel_graph
    with _runtime_lock:
        pool = _acquire_pool()
        try:
            checkpointer = get_checkpointer()
            if _travel_graph is None:
                _travel_graph = graph.compile(checkpointer=checkpointer)
            return pool, _travel_graph
        except Exception:
            _release_pool(pool)
            raise


def get_travel_graph():
    """Lazily compile and reuse the LangGraph workflow with PostgresSaver."""
    with _runtime_lock:
        checkpointer = get_checkpointer()
        global _travel_graph
        if _travel_graph is None:
            _travel_graph = graph.compile(checkpointer=checkpointer)
        return _travel_graph


def verify_database_connection() -> bool:
    """Verify Neon PostgreSQL connectivity by executing a real SELECT 1 query."""
    pool = _acquire_pool()
    try:
        with pool.connection(timeout=15.0) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok")
                row = cur.fetchone()
                return bool(row and row.get("ok") == 1)
    except Exception as exc:
        logger.error("Database connectivity check failed (%s).", type(exc).__name__)
        # Do not close or reset the shared pool; ConnectionPool discards broken
        # connections automatically and validates connections on checkout.
        raise DatabaseConnectionError(
            "PostgreSQL connectivity check failed. Please verify DATABASE_URL."
        ) from exc
    finally:
        _release_pool(pool)


# ==========================================
# MAIN FUNCTION FOR FASTAPI
# ==========================================

def run_travel_agent(
    user_input: str,
    thread_id: str | None = None,
):
    """Execute the sequential multi-agent travel workflow with checkpoint persistence."""
    # Ensure required configuration is present before invoking graph/tools
    get_groq_api_key()
    get_database_url()

    # Generate unique thread ID if not provided
    cleaned_thread_id = (thread_id or "").strip()
    if not cleaned_thread_id:
        cleaned_thread_id = f"user_{uuid.uuid4().hex}"

    # LangGraph configuration
    config = {
        "configurable": {
            "thread_id": cleaned_thread_id,
        }
    }

    # Initial state
    initial_state = {
        "messages": [
            HumanMessage(content=user_input)
        ],
        "user_query": user_input,
        "flight_results": "",
        "hotel_results": "",
        "itinerary": "",
        "llm_calls": 0,
    }

    # Lazily obtain the compiled graph and hold a usage count on its pool
    pool, travel_graph = _acquire_graph_runtime()

    try:
        result = travel_graph.invoke(initial_state, config=config)
    except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
        logger.error("Database error during workflow execution (%s).", type(exc).__name__)
        # Do not reset or close the shared pool while other requests may use it;
        # psycopg_pool discards broken connections and checks future checkouts.
        raise DatabaseConnectionError(
            "Database connection was interrupted while saving your travel plan. "
            "Please try again."
        ) from exc
    finally:
        _release_pool(pool)

    # Extract final response safely
    messages = result.get("messages") or []
    final_answer = messages[-1].content if messages else ""

    return {
        "thread_id": cleaned_thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }


# ==========================================
# END OF BACKEND
# ==========================================
