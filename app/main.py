"""FastAPI application factory and shared resource lifespan management."""

import os

# Enforce strict checkpoint deserialization before importing LangGraph.
os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"

from contextlib import AsyncExitStack, asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.store.postgres.aio import AsyncPostgresStore
from psycopg_pool import AsyncConnectionPool

from app.api.v1.endpoints.auth import router as auth_router
from app.api.v1.endpoints.chat import router as chat_router
from app.api.v1.endpoints.content import router as content_router
from app.api.v1.endpoints.ingestion import router as ingestion_router
from app.api.v1.endpoints.memory import router as memory_router
from app.api.v1.endpoints.rag import router as rag_router
from app.auth.memory_repository import InMemoryAuthRepository
from app.auth.password_reset_request_repository import (
    InMemoryPasswordResetRequestRepository,
    PostgresPasswordResetRequestRepository,
)
from app.auth.refresh_repository import (
    InMemoryRefreshTokenRepository,
    PostgresRefreshTokenRepository,
)
from app.auth.repository import AuthRepository
from app.exception_handlers import (
    app_error_handler,
    validation_error_handler,
)
from app.exceptions import AppError
from app.memory.container import build_memory_services
from app.memory.postgres_config import get_postgres_uri
from app.memory.proposal_repository import (
    InMemoryMemoryProposalRepository,
    MemoryProposalRepository,
    PostgresMemoryProposalRepository,
)
from app.rag.evidence_sufficiency import EvidenceSufficiencyEvaluator
from app.rag.rag_graph import RAGGraph
from app.rag.research_query_planner import ResearchQueryPlanner
from app.services.document_ingestion_service import DocumentIngestionService
from app.services.ingestion_job_repository import (
    InMemoryIngestionJobRepository,
    PostgresIngestionJobRepository,
)
from app.services.ingestion_job_worker import IngestionJobWorker


def configure_app_resources(
    application: FastAPI,
    store: BaseStore,
    checkpointer,
    proposal_repository: MemoryProposalRepository,
) -> None:
    """Create and register application-wide service dependencies."""
    memory_services = build_memory_services(
        store=store,
        proposal_repository=proposal_repository,
    )

    application.state.store = store
    application.state.checkpointer = checkpointer
    application.state.memory_services = memory_services

    rag_graph = RAGGraph(
        store=store,
        checkpointer=checkpointer,
        query_planner=ResearchQueryPlanner(),
        evidence_evaluator=EvidenceSufficiencyEvaluator(),
    )

    application.state.rag_graph = rag_graph

    application.state.document_ingestion_service = DocumentIngestionService(
        store=rag_graph.retriever.store
    )


def create_app(
    use_in_memory: bool | None = None,
) -> FastAPI:
    """Create the FastAPI application and manage its shared resources."""
    if use_in_memory is None:
        use_in_memory = (
            os.getenv("APP_ENV", "development").strip().lower()
            == "test"
        )

    @asynccontextmanager
    async def lifespan(
        application: FastAPI,
    ) -> AsyncIterator[None]:
        if use_in_memory:
            store = InMemoryStore()
            checkpointer = InMemorySaver()
            proposal_repository = InMemoryMemoryProposalRepository()

            # Auth repository (users table equivalent).
            auth_repository = InMemoryAuthRepository()
            await auth_repository.setup()
            application.state.auth_repository = auth_repository

            # Refresh token repository (sessions per device).
            refresh_token_repository = InMemoryRefreshTokenRepository()
            await refresh_token_repository.setup()
            application.state.refresh_token_repository = (
                refresh_token_repository
            )

            # Password reset requests (security question + admin approval).
            reset_request_repo = InMemoryPasswordResetRequestRepository()
            await reset_request_repo.setup()
            application.state.password_reset_request_repository = (
                reset_request_repo
            )

            configure_app_resources(
                application=application,
                store=store,
                checkpointer=checkpointer,
                proposal_repository=proposal_repository,
            )

            # Durable ingestion jobs (in-memory equivalent + lightweight worker).
            ingestion_job_repo = InMemoryIngestionJobRepository()
            await ingestion_job_repo.setup()
            application.state.ingestion_job_repository = ingestion_job_repo

            ingestion_job_worker = IngestionJobWorker(
                repository=ingestion_job_repo,
                ingestion_service=application.state.document_ingestion_service,
                poll_interval_seconds=0.1,
            )
            application.state.ingestion_job_worker = ingestion_job_worker
            await ingestion_job_worker.start()

            try:
                yield
            finally:
                await ingestion_job_worker.stop()
            return

        postgres_uri = get_postgres_uri()

        async with AsyncExitStack() as stack:
            store = await stack.enter_async_context(
                AsyncPostgresStore.from_conn_string(postgres_uri)
            )

            checkpointer = await stack.enter_async_context(
                AsyncPostgresSaver.from_conn_string(postgres_uri)
            )

            # Connection pool for transactional repository operations
            # (proposals, auth, refresh tokens, password reset requests, jobs).
            proposal_pool = AsyncConnectionPool(
                conninfo=postgres_uri,
                min_size=1,
                max_size=5,
                open=False,
            )

            stack.push_async_callback(proposal_pool.close)

            await proposal_pool.open()
            await proposal_pool.wait()

            proposal_repository = PostgresMemoryProposalRepository(
                pool=proposal_pool
            )
            await proposal_repository.setup()

            # Auth first — its `users` table is referenced by foreign
            # keys from refresh_sessions and password_reset_requests.
            auth_repository = AuthRepository(pool=proposal_pool)
            await auth_repository.setup()
            application.state.auth_repository = auth_repository

            refresh_token_repository = PostgresRefreshTokenRepository(
                pool=proposal_pool
            )
            await refresh_token_repository.setup()
            application.state.refresh_token_repository = (
                refresh_token_repository
            )

            reset_request_repo = PostgresPasswordResetRequestRepository(
                pool=proposal_pool
            )
            await reset_request_repo.setup()
            application.state.password_reset_request_repository = (
                reset_request_repo
            )

            ingestion_job_repo = PostgresIngestionJobRepository(
                pool=proposal_pool
            )
            await ingestion_job_repo.setup()
            application.state.ingestion_job_repository = ingestion_job_repo

            await store.setup()
            await checkpointer.setup()

            configure_app_resources(
                application=application,
                store=store,
                checkpointer=checkpointer,
                proposal_repository=proposal_repository,
            )

            ingestion_job_worker = IngestionJobWorker(
                repository=ingestion_job_repo,
                ingestion_service=application.state.document_ingestion_service,
            )
            application.state.ingestion_job_worker = ingestion_job_worker
            await ingestion_job_worker.start()
            # Stop the background worker BEFORE closing the PostgreSQL pool.
            stack.push_async_callback(ingestion_job_worker.stop)

            yield

    application = FastAPI(
        title="AI Content Copilot",
        version="0.1.0.dev0",
        lifespan=lifespan,
    )

    application.add_exception_handler(
        AppError,
        app_error_handler,
    )

    application.add_exception_handler(
        RequestValidationError,
        validation_error_handler,
    )

    application.include_router(auth_router)
    application.include_router(content_router)
    application.include_router(memory_router)
    application.include_router(ingestion_router)
    application.include_router(rag_router)
    application.include_router(chat_router)

    @application.get("/")
    async def root():
        return {
            "status": "ok",
            "service": "AI Content Copilot",
            "version": "0.1.0.dev0",
        }

    return application


# Normal development execution uses PostgreSQL.
# The test environment can select in-memory resources.
app = create_app()
