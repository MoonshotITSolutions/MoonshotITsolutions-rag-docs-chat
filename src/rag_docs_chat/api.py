"""HTTP API. Deliberately thin: every route calls RagService, which is where the logic and the tests live."""
from __future__ import annotations

import math
import time
import uuid

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import __version__
from .audit import AuditLog, fingerprint
from .auth import ANONYMOUS, KeyRing, Principal, RateLimiter
from .config import Settings
from .errors import ConfigError, LLMError, NotFoundError, PayloadTooLargeError, RagError, ValidationError
from .observability import Metrics, configure_logging, log
from .service import RagService, build_service


class DocumentIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1)
    source: str | None = Field(default=None, max_length=500)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int | None = Field(default=None, ge=1, le=20)


def _status_for(error: RagError) -> int:
    if isinstance(error, NotFoundError):
        return 404
    if isinstance(error, PayloadTooLargeError):
        return 413
    if isinstance(error, ValidationError):
        return 400
    if isinstance(error, LLMError):
        return 502
    if isinstance(error, ConfigError):
        return 500
    return 500


INGEST_COST = 5.0  # an ingest is much heavier than a question, so it uses five tokens of the rate limit


def create_app(service: RagService | None = None, settings: Settings | None = None, *,
               keyring: KeyRing | None = None, audit: AuditLog | None = None) -> FastAPI:
    settings = settings or (service.settings if service else Settings.from_env())
    service = service or build_service(settings)
    keyring = keyring or KeyRing(settings.keys_file, settings.api_key)
    limiter = RateLimiter(settings.rate_per_minute)
    audit = audit or (AuditLog(settings.audit_path) if settings.audit_path else None)
    metrics = Metrics()
    configure_logging(settings.log_level)
    app = FastAPI(title="rag-docs-chat", version=__version__)

    def record(principal: Principal, action: str, collection: str = "", target: str = "", **detail) -> None:
        if audit:
            audit.record(principal.key_id, action, collection, target, **detail)

    def authenticate(authorization: str | None) -> Principal:
        if not keyring.enabled:
            return ANONYMOUS  # open mode: only for local development
        scheme, _, token = (authorization or "").partition(" ")
        principal = keyring.authenticate(token) if scheme.lower() == "bearer" else None
        if principal is None:
            metrics.inc("rag_auth_failures_total")
            if audit:
                audit.record("unknown", "auth_denied")
            raise HTTPException(status_code=401, detail="invalid or missing token", headers={"WWW-Authenticate": "Bearer"})
        return principal

    def throttle(principal: Principal, cost: float) -> None:
        wait = limiter.check(principal.key_id, cost)
        if wait:
            metrics.inc("rag_rate_limited_total")
            raise HTTPException(status_code=429, detail="rate limit exceeded",
                                headers={"Retry-After": str(max(1, math.ceil(wait)))})

    def guard(action: str, cost: float = 1.0):
        def dependency(request: Request, collection: str, authorization: str | None = Header(default=None)) -> Principal:
            principal = authenticate(authorization)
            request.state.actor = principal.key_id
            if not principal.allows(action, collection):
                metrics.inc("rag_forbidden_total")
                record(principal, "forbidden", collection, detail_action=action)
                raise HTTPException(status_code=403, detail="this key may not do that in this collection")
            throttle(principal, cost)
            return principal
        return dependency

    def any_key(request: Request, authorization: str | None = Header(default=None)) -> Principal:
        principal = authenticate(authorization)
        request.state.actor = principal.key_id
        return principal

    @app.exception_handler(RagError)
    async def rag_error(_: Request, error: RagError) -> JSONResponse:
        # LLMError messages are written to be safe to show: they never include keys or provider bodies.
        return JSONResponse({"error": str(error)}, status_code=_status_for(error))

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex[:16]
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception as error:  # noqa: BLE001 - last resort: never leak details to the client
            log("unhandled error", request_id=request_id, error=type(error).__name__)
            response = JSONResponse({"error": "internal error"}, status_code=500)
        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        template = getattr(route, "path", "unmatched")
        metrics.inc("rag_http_requests_total", method=request.method, route=template, status=str(status))
        metrics.observe("rag_http_request_seconds", elapsed, route=template)
        log("request", request_id=request_id, method=request.method, route=template, status=status,
            ms=round(elapsed * 1000, 1), actor=getattr(request.state, "actor", "-"))
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "version": __version__, "schema": service.store.schema_version, **service.store.stats()}

    @app.get("/metrics", dependencies=[Depends(any_key)], response_class=Response, include_in_schema=False)
    def prometheus():
        return Response(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.post("/collections/{collection}/documents", status_code=201)
    def add_document(collection: str, body: DocumentIn, principal: Principal = Depends(guard("ingest", INGEST_COST))) -> dict:
        result = service.ingest_text(collection, body.title, body.text, body.source)
        record(principal, "ingest", collection, result.document_id, status=result.status, chunks=result.chunks,
               flagged=result.flagged_chunks, redactions=sum(result.redactions.values()))
        metrics.inc("rag_ingests_total", status=result.status)
        return vars(result)

    @app.post("/collections/{collection}/documents/file", status_code=201)
    async def add_file(collection: str, request: Request, filename: str = Query(min_length=1, max_length=255),
                       principal: Principal = Depends(guard("ingest", INGEST_COST))) -> dict:
        """Send the raw file as the request body, with the name in ?filename=. Supports .txt .md .html .pdf .docx."""
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > settings.max_doc_bytes:
            raise PayloadTooLargeError(f"file is larger than the {settings.max_doc_bytes} byte limit")
        data = await request.body()
        result = await run_in_threadpool(service.ingest_bytes, collection, filename, data)
        record(principal, "ingest", collection, result.document_id, status=result.status, chunks=result.chunks,
               flagged=result.flagged_chunks, redactions=sum(result.redactions.values()))
        metrics.inc("rag_ingests_total", status=result.status)
        return vars(result)

    @app.get("/collections/{collection}/documents")
    def list_documents(collection: str, principal: Principal = Depends(guard("read"))) -> list[dict]:
        return [vars(d) for d in service.list_documents(collection)]

    @app.get("/collections/{collection}/quarantine")
    def quarantine(collection: str, principal: Principal = Depends(guard("read"))) -> list[dict]:
        """Passages held back from answers because they look like instructions to the model."""
        return service.quarantined(collection)

    @app.delete("/collections/{collection}/documents/{document_id}", status_code=204)
    def delete_document(collection: str, document_id: str, principal: Principal = Depends(guard("delete"))) -> None:
        service.delete_document(collection, document_id)
        record(principal, "delete", collection, document_id)

    @app.post("/collections/{collection}/ask")
    def ask(collection: str, body: AskIn, principal: Principal = Depends(guard("read"))) -> dict:
        answer = service.ask(body.question, collection, body.k)
        outcome = "refused" if answer.refused else ("answered" if answer.grounded else "ungrounded")
        metrics.inc("rag_answers_total", outcome=outcome)
        if answer.unsupported:
            metrics.inc("rag_unsupported_sentences_total", len(answer.unsupported))
        record(principal, "ask", collection, fingerprint(body.question), outcome=outcome,
               question_chars=len(body.question), citations=len(answer.citations))
        return answer.to_dict()

    return app
