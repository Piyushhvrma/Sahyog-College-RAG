"""Secret-protected, read-only PYQ analytics endpoints used by the portal's AI Buddy.

All endpoints read the in-memory analytics index (built lazily from approved documents/chunks only) and never
write to MongoDB. Inputs are validated and bounded; failures return 503 without internal details."""
import logging
from typing import Any, Callable, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from pymongo.database import Database
from pymongo.errors import PyMongoError

from app.analytics import analysis
from app.analytics.index import AnalyticsUnavailable, AnalyticsWarmingUp, Index, cache
from app.api.routes import get_database
from app.api.security import require_secret
from app.config.settings import Settings, get_settings

log = logging.getLogger(__name__)
router = APIRouter(prefix="/analytics", dependencies=[Depends(require_secret)])
Branch = Literal["IT", "CSE", "ECE", "EE", "ME", "CE", "MINING", "MME", "CHE", "BT", "BME"]


class Filters(BaseModel):
    subject: Optional[str] = Field(default=None, max_length=120, description="Exact catalogue subject name")
    subject_query: Optional[str] = Field(default=None, max_length=300, description="Free text naming a subject")
    branch: Optional[Branch] = None
    semester: Optional[int] = Field(default=None, ge=1, le=8)
    year: Optional[int] = Field(default=None, ge=2000, le=2100)
    exam_type: Optional[Literal["mid", "end", "class test", "supplementary"]] = None
    limit: Optional[int] = Field(default=None, ge=1, le=50)
    offset: int = Field(default=0, ge=0, le=5000)

    def as_filters(self) -> dict[str, Any]:
        return self.model_dump(exclude={"limit", "offset"}, exclude_none=True)


class PapersRequest(Filters):
    include_questions: bool = True


class QuestionsRequest(Filters):
    text: Optional[str] = Field(default=None, max_length=300)
    topic: Optional[str] = Field(default=None, max_length=120)
    paper_id: Optional[str] = Field(default=None, max_length=120)


class RepeatsRequest(Filters):
    kind: Literal["all", "exact", "changed", "near", "topics"] = "all"


UNAVAILABLE = {"status": "unavailable", "message": "PYQ analytics are temporarily unavailable."}


def get_index(db: Database = Depends(get_database), settings: Settings = Depends(get_settings)) -> Index:
    """The analytics index, without ever building it inside this request: a request waits at most
    ANALYTICS_WAIT_SECONDS for the background build, then gets a structured 503 the portal can explain."""
    try:
        return cache.get(db, wait_s=settings.analytics_wait_seconds)
    except AnalyticsWarmingUp as exc:
        log.info("PYQ analytics index still building; asked the client to retry in %ss", exc.retry_after)
        raise HTTPException(503, {"status": "warming_up", "retry_after": exc.retry_after,
                                  "message": "The PYQ analytics index is being prepared; retry shortly."},
                            headers={"Retry-After": str(exc.retry_after)}) from exc
    except AnalyticsUnavailable as exc:
        log.error("PYQ analytics index unavailable (%s)", exc)
        raise HTTPException(503, UNAVAILABLE) from exc
    except PyMongoError as exc:
        log.error("Analytics index unavailable (%s)", type(exc).__name__)
        raise HTTPException(503, UNAVAILABLE) from exc
    except Exception as exc:  # noqa: BLE001 - never leak internals
        log.exception("Analytics index build failed")
        raise HTTPException(503, UNAVAILABLE) from exc


def _run(fn: Callable, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("Analytics query failed")
        raise HTTPException(500, "PYQ analytics query failed") from exc


@router.post("/overview")
def overview(req: Filters, index: Index = Depends(get_index)):
    return _run(analysis.overview, index, req.as_filters())


@router.post("/subjects")
def subjects(req: Filters, index: Index = Depends(get_index)):
    return _run(analysis.subjects, index, req.as_filters(), limit=req.limit)


@router.get("/catalogue")
def catalogue(index: Index = Depends(get_index)):
    return _run(analysis.catalogue, index)


@router.post("/papers")
def papers(req: PapersRequest, index: Index = Depends(get_index)):
    return _run(analysis.papers, index, req.as_filters(), include_questions=req.include_questions,
                limit=req.limit, offset=req.offset)


@router.post("/questions")
def questions(req: QuestionsRequest, index: Index = Depends(get_index)):
    filters = req.as_filters()
    filters.pop("text", None)
    filters.pop("topic", None)
    return _run(analysis.questions, index, filters, text=req.text, topic=req.topic, limit=req.limit,
                offset=req.offset)


@router.post("/repeats")
def repeats(req: RepeatsRequest, index: Index = Depends(get_index)):
    filters = req.as_filters()
    filters.pop("kind", None)
    return _run(analysis.repeats, index, filters, kind=req.kind, limit=req.limit)


@router.post("/topics")
def topics(req: Filters, index: Index = Depends(get_index)):
    return _run(analysis.topics, index, req.as_filters(), limit=req.limit)


@router.post("/priorities")
def priorities(req: Filters, index: Index = Depends(get_index)):
    return _run(analysis.priorities, index, req.as_filters())


@router.post("/compare")
def compare(req: Filters, index: Index = Depends(get_index)):
    return _run(analysis.compare, index, req.as_filters())
