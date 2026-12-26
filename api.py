from __future__ import annotations

# This file is intentionally self-contained for the deployed chatbot API.
# Keep runtime intelligence here so environments that load only api.py still get
# OpenAI planning, chat-only replies, FAISS/MMR retrieval, and RAG ranking.

# === Cache ===

import time
from collections import OrderedDict
from concurrent.futures import Future
from copy import deepcopy
from threading import Lock
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class TTLCache(Generic[T]):
    def __init__(self, max_entries: int = 256, ttl_seconds: int = 600):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> T | None:
        now = time.monotonic()
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= now:
                self._items.pop(key, None)
                return None
            self._items.move_to_end(key)
            return value

    def set(self, key: str, value: T) -> None:
        expires_at = time.monotonic() + self.ttl_seconds
        with self._lock:
            self._items[key] = (expires_at, value)
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._items), "max_entries": self.max_entries}


class BoundedTTLDict(Generic[T]):
    """Dict-like mapping with the same TTL + LRU eviction as TTLCache.

    A drop-in for the plain dicts that held per-conversation state, which grew
    without bound (one entry per conversation id, never evicted). Only the dict
    operations the call sites actually use are exposed: indexing, get, and
    setdefault. Idle conversations age out at the same TTL as the conversation
    history and recommendation caches, so memory stays bounded under load.
    """

    def __init__(self, max_entries: int = 256, ttl_seconds: int = 3600):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self._lock = Lock()

    def _live(self, key: str) -> tuple[bool, T | None]:
        item = self._items.get(key)
        if item is None:
            return False, None
        expires_at, value = item
        if expires_at <= time.monotonic():
            self._items.pop(key, None)
            return False, None
        self._items.move_to_end(key)
        return True, value

    def _store(self, key: str, value: T) -> None:
        self._items[key] = (time.monotonic() + self.ttl_seconds, value)
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def __getitem__(self, key: str) -> T:
        with self._lock:
            found, value = self._live(key)
            if not found:
                raise KeyError(key)
            return value  # type: ignore[return-value]

    def __setitem__(self, key: str, value: T) -> None:
        with self._lock:
            self._store(key, value)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return self._live(key)[0]

    def get(self, key: str, default: T | None = None) -> T | None:
        with self._lock:
            found, value = self._live(key)
            return value if found else default

    def setdefault(self, key: str, default: T) -> T:
        with self._lock:
            found, value = self._live(key)
            if found:
                return value  # type: ignore[return-value]
            self._store(key, default)
            return default

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"entries": len(self._items), "max_entries": self.max_entries}


# === Metrics ===

import time
from collections import defaultdict
from contextlib import contextmanager
from threading import Lock
from typing import Iterator


class RuntimeMetrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self._counters: defaultdict[str, int] = defaultdict(int)
        self._stage_total_ms: defaultdict[str, float] = defaultdict(float)
        self._stage_count: defaultdict[str, int] = defaultdict(int)

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def observe_ms(self, name: str, elapsed_ms: float) -> None:
        with self._lock:
            self._stage_total_ms[name] += elapsed_ms
            self._stage_count[name] += 1

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.observe_ms(name, (time.perf_counter() - start) * 1000)

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            stages = {}
            for name, total_ms in self._stage_total_ms.items():
                count = self._stage_count[name]
                stages[name] = {
                    "count": count,
                    "total_ms": round(total_ms, 2),
                    "avg_ms": round(total_ms / count, 2) if count else 0.0,
                }
            return {
                "counters": dict(self._counters),
                "stages": stages,
            }


# === Per-request usage, degradation and progress context ===

import contextvars
from collections.abc import Callable

# Reasons the current request was served on a degraded path (planner/ranker/
# embedding fallbacks). Route handlers start tracking; fallback sites append.
# ContextVars propagate into the threadpool FastAPI runs sync routes on, so no
# service-method signatures need to change.
_degradation_reasons: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "degradation_reasons", default=None
)
# Optional stage-progress callback used by streaming endpoints; None everywhere else.
_progress_callback: contextvars.ContextVar[Callable[[str], None] | None] = contextvars.ContextVar(
    "progress_callback", default=None
)

# A mutable object is intentional: FastAPI copies ContextVars when it runs a
# synchronous route in its threadpool, but both contexts still reference this
# same request-local dictionary. Model calls can therefore add usage in the
# worker thread and the HTTP middleware can safely emit the final totals as
# response headers without logging or returning any prompt text.
_request_usage: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "request_usage", default=None
)

# Pricing checked 2026-08-03. Values are USD per one million tokens. Unknown
# model names are still counted, but deliberately receive no guessed cost.
MODEL_TOKEN_PRICES_USD: dict[str, dict[str, float]] = {
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    "gpt-5.4-nano": {"input": 0.20, "cached_input": 0.020, "output": 1.25},
    "text-embedding-3-small": {"input": 0.02, "cached_input": 0.0, "output": 0.0},
}


def provider_failure_kind(exc: Exception) -> str:
    """Bounded diagnostics only. Never include provider messages or request data."""
    status = getattr(exc, "status_code", None)
    if status == 429:
        return "quota" if getattr(exc, "code", None) == "insufficient_quota" else "rate_limit"
    if status in (401, 403):
        return "access"
    if status in (408, 504) or isinstance(exc, TimeoutError) or type(exc).__name__ == "APITimeoutError":
        return "timeout"
    if isinstance(status, int) and 500 <= status < 600:
        return "server"
    if isinstance(status, int) and 400 <= status < 500:
        return "request"
    if isinstance(exc, ConnectionError) or type(exc).__name__ == "APIConnectionError":
        return "connection"
    return "unknown"


def begin_request_usage() -> None:
    _request_usage.set({
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "estimated_micro_usd": 0,
        "model_calls": 0,
        "models": set(),
    })


def current_request_usage() -> dict[str, Any]:
    usage = _request_usage.get() or {}
    return {
        "input_tokens": int(usage.get("input_tokens") or 0),
        "cached_input_tokens": int(usage.get("cached_input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "estimated_micro_usd": int(usage.get("estimated_micro_usd") or 0),
        "model_calls": int(usage.get("model_calls") or 0),
        "models": sorted(str(model) for model in (usage.get("models") or set())),
    }


def _usage_value(usage: Any, name: str) -> int:
    value = getattr(usage, name, 0) if usage is not None else 0
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


def record_openai_usage(
    metrics: RuntimeMetrics,
    model: str,
    usage: Any,
    operation: str,
) -> None:
    """Record aggregate token/cost data only; prompts are never persisted."""
    if usage is None:
        metrics.increment("openai_usage_missing")
        return
    input_tokens = _usage_value(usage, "prompt_tokens")
    if not input_tokens:
        input_tokens = _usage_value(usage, "input_tokens")
    output_tokens = _usage_value(usage, "completion_tokens")
    if not output_tokens:
        output_tokens = _usage_value(usage, "output_tokens")
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = min(_usage_value(details, "cached_tokens"), input_tokens)
    uncached_tokens = max(input_tokens - cached_tokens, 0)

    price = MODEL_TOKEN_PRICES_USD.get(model)
    if price:
        cost_usd = (
            uncached_tokens * price["input"] +
            cached_tokens * price["cached_input"] +
            output_tokens * price["output"]
        ) / 1_000_000
        estimated_micro_usd = int(round(cost_usd * 1_000_000))
    else:
        estimated_micro_usd = 0
        metrics.increment("openai_cost_unknown_model")

    safe_operation = operation if operation.replace("_", "").isalnum() else "unknown"
    metrics.increment("openai_model_calls")
    metrics.increment(f"openai_model_calls_{safe_operation}")
    metrics.increment("openai_input_tokens", input_tokens)
    metrics.increment("openai_cached_input_tokens", cached_tokens)
    metrics.increment("openai_output_tokens", output_tokens)
    metrics.increment("openai_estimated_micro_usd", estimated_micro_usd)
    metrics.increment(f"openai_estimated_micro_usd_{safe_operation}", estimated_micro_usd)

    request_usage = _request_usage.get()
    if request_usage is not None:
        request_usage["input_tokens"] += input_tokens
        request_usage["cached_input_tokens"] += cached_tokens
        request_usage["output_tokens"] += output_tokens
        request_usage["estimated_micro_usd"] += estimated_micro_usd
        request_usage["model_calls"] += 1
        request_usage["models"].add(model)


def begin_degradation_tracking() -> None:
    _degradation_reasons.set([])


def note_degradation(reason: str) -> None:
    """Record that the current request fell back to a degraded path.

    No-op when tracking has not been started (offline scripts, internal callers),
    so this is safe to call from anywhere in the pipeline.
    """
    reasons = _degradation_reasons.get()
    if reasons is not None and reason not in reasons:
        reasons.append(reason)


def current_degradation_reasons() -> list[str]:
    return list(_degradation_reasons.get() or [])


def emit_progress(stage: str) -> None:
    callback = _progress_callback.get()
    if callback is None:
        return
    try:
        callback(stage)
    except Exception:  # noqa: BLE001 - progress reporting must never break a request
        pass


# === Settings ===

import gzip
import hashlib
import zlib
import os
from dataclasses import dataclass

from claims import extract_evidence_claims


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    index_path: str = os.getenv("INDEX_PATH", "index/tools.faiss")
    meta_path: str = os.getenv("META_PATH", "index/meta.jsonl")
    vectors_path: str = os.getenv("VECTORS_PATH", "index/tool_vectors.npy")
    index_manifest_path: str = os.getenv("INDEX_MANIFEST_PATH", "index/index_manifest.json")
    claim_index_path: str = os.getenv("CLAIM_INDEX_PATH", "index/claims.faiss")
    claim_meta_path: str = os.getenv("CLAIM_META_PATH", "index/claims_meta.jsonl")
    claim_manifest_path: str = os.getenv(
        "CLAIM_MANIFEST_PATH", "index/claims_manifest.json"
    )
    emb_model: str = os.getenv("EMB_MODEL", "text-embedding-3-small")
    chat_model: str = os.getenv("CHAT_MODEL", "gpt-5.4-mini")
    # Only low-risk classification/enrichment work uses the cheaper model.
    # Recommendation ranking, workflow understanding, architecture and critique
    # remain on chat_model so cost routing cannot lower decision quality.
    light_chat_model: str = os.getenv("LIGHT_CHAT_MODEL", "gpt-5.4-nano")
    # .strip() guards against a trailing newline/space in the env var, which makes the
    # Authorization header illegal and causes httpx to fail every call with APIConnectionError.
    openai_api_key: str | None = (os.getenv("OPENAI_API_KEY") or "").strip() or None
    # The rank call legitimately runs ~13-15s, so the timeout must clear it with
    # headroom; a value below it causes timeout -> retry -> timeout -> hard failure
    # (slower AND an error). Keep retries low so a genuine failure surfaces fast.
    openai_timeout: float = _float_env("OPENAI_TIMEOUT", 30.0)
    openai_max_retries: int = _int_env("OPENAI_MAX_RETRIES", 1)
    cache_ttl_seconds: int = _int_env("CACHE_TTL_SECONDS", 600)
    cache_max_entries: int = _int_env("CACHE_MAX_ENTRIES", 256)
    max_query_length: int = _int_env("MAX_QUERY_LENGTH", 500)
    max_retrieve_k: int = _int_env("MAX_RETRIEVE_K", 100)
    max_final_k: int = _int_env("MAX_FINAL_K", 10)
    mmr_lambda: float = _float_env("MMR_LAMBDA", 0.7)
    # How many diversified candidates the LLM ranker actually sees. Trimming the
    # MMR output here (rather than handing it the full retrieve_k pool) is the main
    # latency lever: the rank prompt scales linearly with this. Set RANK_K >=
    # retrieve_k to restore the previous "rank everything retrieved" behavior.
    rank_k: int = _int_env("RANK_K", 15)
    # Upper bound for the evidence-balanced shortlist. Retrieval still searches
    # the complete FAISS/keyword/claim indexes; this only limits the compact set
    # sent to the LLM. A separate ceiling keeps long-tail recall improvements
    # from turning into unbounded prompt cost or latency.
    max_rank_k: int = _int_env("MAX_RANK_K", 24)
    # Constructor-only experiment switches. Neither a public request nor a
    # deployment environment variable can enable an unverified model path.
    workflow_rank_format: Literal["baseline", "refs", "compact", "evidence", "stage_v1"] = "baseline"
    concise_architect: bool = False
    # Local comparison only. No request, environment or deployment switch.
    lean_architecture: bool = False
    lean_ranking: bool = False
    lean_review: bool = False
    # Reasoning effort for the chat model. Only relevant for reasoning models;
    # gpt-5.4-mini is a fast non-reasoning model, so this is off by default and the
    # parameter is omitted entirely. Opt in with REASONING_EFFORT=low/medium/high
    # only if you switch to a reasoning model (auto-disabled if the model rejects it).
    reasoning_effort: str = (os.getenv("REASONING_EFFORT", "") or "").strip()
    # Skip the planner LLM round-trip for clean, self-contained task requests
    # ("I need a tool for X"), routing straight to recommend. Saves a full chat
    # round-trip with identical retrieval inputs. Set SKIP_PLANNER=0 to disable.
    skip_planner_for_tasks: bool = (
        os.getenv("SKIP_PLANNER", "1").strip().lower() not in ("0", "false", "no", "off", "")
    )
    # Regex->planner migration, Stage 1. When on, every /chat request ALSO asks
    # the planner what it would route to and logs whether that matches what the
    # gate logic shipped (planner_shadow_agree / _disagree metrics). Off by
    # default: it adds a second LLM round-trip and is a measurement tool, not a
    # production path. It never changes the response. Enable with PLANNER_SHADOW=1.
    planner_shadow: bool = (
        os.getenv("PLANNER_SHADOW", "0").strip().lower() in ("1", "true", "yes", "on")
    )


def get_settings() -> Settings:
    return workflow_candidate(Settings())


def workflow_candidate(settings: Settings) -> Settings:
    """Use grounded ranking only for stateless compiler stages; preserve planning, review and chat."""
    from dataclasses import replace
    return replace(settings, workflow_rank_format="stage_v1")


def _catalogue_stage(q: str, retrieve_k: int, final_k: int, mode: str) -> bool:
    # Match the compiler's bounded, stateless, catalogue-backed request only.
    # The no-catalogue client needs actual card explanations, as does chat.
    return (retrieve_k == 40 and final_k == 8 and mode == "stack" and
            re.fullmatch(
                r"Recommend tools specifically for the [^\r\n]{1,60} stage\. "
                r"Required job: [^\r\n]{1,140}\. (?:Workstream: [^\r\n]{1,60}\. )?"
                r"Workflow outcome: [^\r\n]{1,115}\.", q
            ) is not None)


# === API Schemas ===

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


MAX_QUERY_LENGTH = 500


def _clean_required_text(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("must not be empty")
    return cleaned


MAX_HISTORY_TURNS = 20


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"] = "user"
    content: str = Field("", max_length=MAX_QUERY_LENGTH)

    @field_validator("content")
    @classmethod
    def clean_content(cls, value: str) -> str:
        return value.strip()


class IntentRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)
    last_query: str = Field("", max_length=MAX_QUERY_LENGTH)
    conversation_id: str | None = Field(None, max_length=128)
    history: list[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)

    @field_validator("prompt")
    @classmethod
    def clean_prompt(cls, value: str) -> str:
        return _clean_required_text(value)

    @field_validator("last_query")
    @classmethod
    def clean_last_query(cls, value: str) -> str:
        return value.strip()


class IntentResponse(BaseModel):
    intent: Literal["explain", "refine", "new"]


class WorkflowUnderstandingRequest(BaseModel):
    goal: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)

    @field_validator("goal")
    @classmethod
    def clean_goal(cls, value: str) -> str:
        return _clean_required_text(value)


class WorkflowUnderstandingJob(BaseModel):
    label: str
    focus_goal: str


class WorkflowUnderstandingResponse(BaseModel):
    source: Literal["llm", "unavailable"]
    jobs: list[WorkflowUnderstandingJob] = Field(default_factory=list)
    stages: list[
        Literal[
            "research", "create", "repurpose", "review", "publish", "automate", "measure"
        ]
    ] = Field(default_factory=list)
    cadence: Literal["daily", "weekly", "monthly"] | None = None
    destination: str | None = None
    approval_required: bool = False
    sensitive_data: bool = False


# The critic reviews a full plan, so it needs far more room than the 500-char
# search query limit — the whole point of a dedicated endpoint over /chat.
MAX_WORKFLOW_GOAL_LENGTH = _int_env("MAX_WORKFLOW_GOAL_LENGTH", 1200)
MAX_WORKFLOW_PLAN_LENGTH = _int_env("MAX_WORKFLOW_PLAN_LENGTH", 4000)


class WorkflowCriticRequest(BaseModel):
    goal: str = Field(..., min_length=1, max_length=MAX_WORKFLOW_GOAL_LENGTH)
    plan: str = Field(..., min_length=1, max_length=MAX_WORKFLOW_PLAN_LENGTH)

    @field_validator("goal", "plan")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return _clean_required_text(value)


class WorkflowCriticResponse(BaseModel):
    source: Literal["llm", "unavailable"]
    verdict: Literal["ready", "revise", "unknown"] = "unknown"
    summary: str = ""
    why_this_should_work: str = ""
    risks: list[str] = Field(default_factory=list)
    strategy_improvements: list[str] = Field(default_factory=list)
    missing_business_steps: list[str] = Field(default_factory=list)


# The Architect designs product-independent process strategies from the full goal
# and the baseline outline — a dedicated endpoint (like the critic) so it returns
# reliable schema-forced JSON instead of deflecting on the /chat mode path.
class WorkflowArchitectRequest(BaseModel):
    goal: str = Field(..., min_length=1, max_length=MAX_WORKFLOW_GOAL_LENGTH)
    baseline: str = Field("", max_length=MAX_WORKFLOW_PLAN_LENGTH)

    @field_validator("goal")
    @classmethod
    def clean_goal(cls, value: str) -> str:
        return _clean_required_text(value)


class WorkflowArchitectStep(BaseModel):
    label: str = ""
    action: str = ""
    kind: str | None = None
    input: str = ""
    output: str = ""
    capability_ids: list[str] = Field(default_factory=list)


class WorkflowArchitectJob(BaseModel):
    label: str = ""
    focus_goal: str = ""
    steps: list[WorkflowArchitectStep] = Field(default_factory=list)


class WorkflowArchitectCandidate(BaseModel):
    id: str = ""
    title: str = ""
    rationale: str = ""
    jobs: list[WorkflowArchitectJob] = Field(default_factory=list)


class WorkflowArchitectResponse(BaseModel):
    source: Literal["llm", "unavailable"]
    domain: str | None = None
    complexity: Literal["simple", "compound", "specialized"] | None = None
    assumptions: list[str] = Field(default_factory=list)
    candidates: list[WorkflowArchitectCandidate] = Field(default_factory=list)


MAX_NEWS_ENRICH_ITEMS = 40
MAX_NEWS_HEADLINE_LENGTH = 300


class NewsEnrichItem(BaseModel):
    id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=MAX_NEWS_HEADLINE_LENGTH)
    source: str = Field("", max_length=120)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value: str) -> str:
        return _clean_required_text(value)


class NewsEnrichRequest(BaseModel):
    items: list[NewsEnrichItem] = Field(
        ..., min_length=1, max_length=MAX_NEWS_ENRICH_ITEMS
    )


class NewsEnrichment(BaseModel):
    id: str
    why_it_matters: str
    verdict: Literal["major_release", "useful_update", "minor"]


class NewsEnrichResponse(BaseModel):
    source: Literal["llm", "unavailable"]
    enrichments: list[NewsEnrichment] = Field(default_factory=list)


class SearchRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)
    k: int = Field(30, ge=1, le=100)

    @field_validator("q")
    @classmethod
    def clean_query(cls, value: str) -> str:
        return _clean_required_text(value)


class DecisionFilters(BaseModel):
    budget: Literal["any", "free", "freemium", "paid"] = "any"
    privacy: Literal["standard", "privacy-first", "local-first"] = "standard"
    integrations: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    platforms: list[str] = Field(default_factory=list)
    skill_level: Literal["any", "beginner", "intermediate", "advanced"] = "any"

    @field_validator("integrations", "categories", "platforms")
    @classmethod
    def clean_string_lists(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item and item.strip()]


# Priorities the advisor can weigh when personalizing (kept small and closed so
# the ranker prompt stays predictable).
USER_PRIORITY_VALUES = {"cost", "speed", "quality", "privacy", "automation", "ease_of_use", "integrations"}


class UserContext(BaseModel):
    """Who the user is and what they already use — the personalization signal.

    Every field is optional; an empty UserContext is treated as no context and
    leaves recommendation behavior identical to the non-personalized path. This
    is the copy-proof layer: a scraped directory cannot rank against the user's
    own stack, role, and priorities.
    """

    # Tools the user already uses. Never re-recommended (you don't suggest a tool
    # someone told you they already have); passed to the ranker as stack context
    # so it can prefer complements.
    owned_tools: list[str] = Field(default_factory=list, max_length=60)
    # Tools the user explicitly does not want. Hard-excluded from results.
    avoid_tools: list[str] = Field(default_factory=list, max_length=60)
    # Free-text role/persona, e.g. "solo founder", "marketing team", "student".
    role: str | None = Field(None, max_length=120)
    # Ordered priorities (see USER_PRIORITY_VALUES); unknown values are dropped.
    priorities: list[str] = Field(default_factory=list, max_length=len(USER_PRIORITY_VALUES))
    # Optional budget/skill hints; when set they seed the decision filters if the
    # request did not already specify them.
    budget: Literal["any", "free", "freemium", "paid"] = "any"
    skill_level: Literal["any", "beginner", "intermediate", "advanced"] = "any"

    @field_validator("owned_tools", "avoid_tools")
    @classmethod
    def clean_tool_lists(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            name = (item or "").strip()
            key = name.lower()
            if name and key not in seen:
                seen.add(key)
                cleaned.append(name)
        return cleaned

    @field_validator("priorities")
    @classmethod
    def clean_priorities(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            key = (item or "").strip().lower().replace(" ", "_").replace("-", "_")
            if key in USER_PRIORITY_VALUES and key not in seen:
                seen.add(key)
                cleaned.append(key)
        return cleaned

    @field_validator("role")
    @classmethod
    def clean_role(cls, value: str | None) -> str | None:
        if not value:
            return None
        cleaned = " ".join(str(value).split())
        return cleaned or None

    def is_empty(self) -> bool:
        return not (
            self.owned_tools
            or self.avoid_tools
            or self.role
            or self.priorities
            or self.budget != "any"
            or self.skill_level != "any"
        )


class RecommendRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)
    retrieve_k: int = Field(30, ge=1, le=100)
    final_k: int = Field(5, ge=1, le=10)
    filters: DecisionFilters = Field(default_factory=DecisionFilters)
    mode: str = Field("balanced", max_length=40)
    conversation_id: str | None = Field(None, max_length=128)
    history: list[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)
    user_context: UserContext | None = None

    @field_validator("q")
    @classmethod
    def clean_query(cls, value: str) -> str:
        return _clean_required_text(value)

    @field_validator("mode")
    @classmethod
    def clean_mode(cls, value: str) -> str:
        cleaned = value.strip().lower()
        return cleaned or "balanced"

    @model_validator(mode="after")
    def validate_k_values(self) -> "RecommendRequest":
        if self.final_k > self.retrieve_k:
            raise ValueError("final_k must be less than or equal to retrieve_k")
        return self


class AdvisorRequirement(BaseModel):
    id: str
    statement: str
    importance: Literal["required", "preferred"] = "required"


class AdvisorIntent(BaseModel):
    goal: str
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    requirements: list[AdvisorRequirement] = Field(default_factory=list)
    source: Literal["llm", "fallback"] = "llm"


class EvidenceClaim(BaseModel):
    id: str
    statement: str
    source_field: str
    source_quote: str
    source_url: str | None = None
    evidence_status: Literal["catalogue_record"] = "catalogue_record"


class RequirementAssessment(BaseModel):
    requirement_id: str
    status: Literal["supported", "partial", "unsupported", "unknown"]
    evidence: list[EvidenceClaim] = Field(default_factory=list)


class SearchHit(BaseModel):
    score: float
    meta: dict[str, Any]
    why: str | None = None
    tradeoff: str | None = None
    best_for: str | None = None
    fit_label: Literal["Strong match", "Good match", "Possible match"] | None = None
    # Deterministic, grounded cost line (e.g. "Free tier, then from $12/mo").
    # Derived from the catalog price, never from the LLM, so it can't drift.
    cost_summary: str | None = None
    requirement_assessments: list[RequirementAssessment] = Field(default_factory=list)


class RecommenderContract(BaseModel):
    style: Literal["gpt_wrapper"] = "gpt_wrapper"
    planner: str = "OpenAI intent planner decides whether to chat, answer visible-tool questions, refine, or search"
    conversation: str = "OpenAI chat-only responder uses recent history and visible tool context without replacing cards"
    retrieval: str = "FAISS vector search over embedded tool metadata"
    diversification: str = "MMR reranking for varied, non-duplicate candidates"
    generation: str = "RAG ranking with the chat model using retrieved tool records only"
    tool_card_fields: list[str] = Field(default_factory=lambda: [
        "score",
        "why",
        "tradeoff",
        "best_for",
        "fit_label",
        "requirement_assessments",
        "requirement_assessments.evidence",
        "meta.Name",
        "meta.Categories",
        "meta.Price",
        "meta.Description",
        "meta.Tool_link",
        "meta.Logo_URL",
        "meta.Logo_File",
    ])


class RecommendResponse(BaseModel):
    hits: list[SearchHit]
    message: str | None = None
    intent: AdvisorIntent | None = None
    contract: RecommenderContract | None = None
    # True when any LLM/embedding stage fell back to a degraded path (keyword
    # search, retrieval-order ranking, rule-based planning); reasons list the
    # specific fallbacks so clients and operators can see silent degradation.
    degraded: bool = False
    degradation: list[str] = Field(default_factory=list)
    # True when the result was tailored to the user's supplied UserContext
    # (stack/role/priorities); lets the client show a "personalized" badge.
    personalized: bool = False


class ChatRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)
    retrieve_k: int = Field(30, ge=1, le=100)
    final_k: int = Field(5, ge=1, le=10)
    filters: DecisionFilters = Field(default_factory=DecisionFilters)
    mode: str = Field("balanced", max_length=40)
    conversation_id: str | None = Field(None, max_length=128)
    history: list[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)
    visible_tools: list[SearchHit] = Field(default_factory=list, max_length=10)
    user_context: UserContext | None = None
    # Names of every tool already surfaced this session (client-owned state).
    # Lets "show me another" keep advancing after a deploy wiped the server's
    # in-memory history. Bounded so a client can't send an unbounded payload.
    shown_tools: list[str] = Field(default_factory=list, max_length=200)
    # Name of the single tool the app most recently rendered (client-owned
    # state). Restores the referent for pronoun follow-ups ("is it free?",
    # "why that one?") after a deploy wiped the server's last_shown memory —
    # without it those questions silently answer about the wrong card.
    last_shown_tool: str | None = Field(None, max_length=200)

    @field_validator("q")
    @classmethod
    def clean_query(cls, value: str) -> str:
        return _clean_required_text(value)

    @field_validator("shown_tools")
    @classmethod
    def clean_shown_tools(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if item and item.strip()][:200]

    @field_validator("last_shown_tool")
    @classmethod
    def clean_last_shown_tool(cls, value: str | None) -> str | None:
        cleaned = (value or "").strip()
        return cleaned or None

    @field_validator("mode")
    @classmethod
    def clean_mode(cls, value: str) -> str:
        cleaned = value.strip().lower()
        return cleaned or "balanced"

    @model_validator(mode="after")
    def validate_k_values(self) -> "ChatRequest":
        if self.final_k > self.retrieve_k:
            raise ValueError("final_k must be less than or equal to retrieve_k")
        return self


class ChatResponse(BaseModel):
    action: Literal[
        "chat_only",
        "clarify",
        "recommend",
        "refine",
        "explain",
        "pick_best",
        "show_alternative",
    ]
    message: str
    hits: list[SearchHit] = Field(default_factory=list)
    refined_query: str | None = None
    intent: AdvisorIntent | None = None
    contract: RecommenderContract | None = None
    degraded: bool = False
    degradation: list[str] = Field(default_factory=list)
    personalized: bool = False


class SearchResponse(BaseModel):
    hits: list[SearchHit]
    degraded: bool = False
    degradation: list[str] = Field(default_factory=list)


class ClarifyRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=MAX_QUERY_LENGTH)
    conversation_id: str | None = Field(None, max_length=128)
    history: list[ChatMessage] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)

    @field_validator("q")
    @classmethod
    def clean_query(cls, value: str) -> str:
        return _clean_required_text(value)


class ClarifyResponse(BaseModel):
    action: Literal["clarify", "explain", "search"]
    question: str | None = None
    refined_query: str | None = None

# === Retrieval, Planner, RAG, and Chat Intelligence ===

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import faiss
except ModuleNotFoundError:  # pragma: no cover - exercised only in missing-dependency test envs
    faiss = None


logger = logging.getLogger(__name__)

MAX_REASON_CHARS = 320
TEXT_FORMAT_VERSION = "display-v8"


INSTRUCTION_LEAK_PATTERNS = (
    r"\bact\s+(?:like|as)\s+(?:a|an)?\s*[^.?!]{0,80}(?:consultant|advisor|expert)[^.?!]*[.?!]?",
    r"\bprioritize tools with[^.?!]*[.?!]?",
    r"\breturn recommendations as[^.?!]*[.?!]?",
    r"\breturn alternatives that[^.?!]*[.?!]?",
    r"\breturn only json[^.?!]*[.?!]?",
    r"\bi\s+should\s+(?:have\s+)?(?:reply|replied|responded)\s+in\s+json[^.?!]*[.?!]?",
    r"\bthese are alternatives worth comparing[^.?!]*[.?!]?",
    r"\bit appears to be the best first test from the current catalogue data[.?!]?",
    r"\bbecause it matches the task,\s*price,\s*and feature signals best[.?!]?",
    r"\bdecision shortlist with[^.?!]*[.?!]?",
    r"\bfit,\s*tradeoffs,\s*and practical next steps:?",
)

FEEDBACK_PATTERNS = (
    r"\bwtf\b",
    r"\bwhat\s+the\s+fuck\b",
    r"\b(?:are\s+you|you\s+are|ur|u\s+r)\s+(?:stupid|dumb|idiot|useless)\b",
    r"\bwhy\s+(?:are\s+you|r\s+u|u\s+r)\s+(?:so\s+)?(?:stupid|dumb|useless)\b",
    r"\bfuck(?:ing)?\s+(?:stupid|dumb|bad|useless)\b",
    r"\b(?:stupid|dumb|idiot|moron)\b",
    r"\b(?:this|that|it)\s+(?:doesn'?t|does not|isn'?t|is not)\s+(?:work|working|right|correct)\b",
    r"\b(?:wrong|broken|bad|nonsense|useless)\b",
    r"\b(?:you|it)\s+(?:messed|broke)\b",
)

# Unambiguous complaint phrases that are always feedback, even with extra words, so they
# bypass the "<=1 leftover term" guard used for single weak feedback words.
STRONG_FEEDBACK_PATTERNS = (
    r"\b(?:makes?\s+no\s+sense|does\s*n'?t\s+make\s+(?:any\s+)?sense)\b",
    r"\bstop\s+(?:recommending|showing|suggesting|giving|repeating)\b",
    r"\b(?:same|exact)\s+(?:thing|one|tool|tools|answer|result|results)\s+(?:again|over|repeatedly|every\s+time|each\s+time)\b",
    r"\bkeep\s+(?:recommending|showing|suggesting|giving)\s+(?:me\s+)?the\s+same\b",
    r"\b(?:you'?re|you\s+are|ur|u\s+r)\s+not\s+listening\b",
    r"\bnot\s+listening\b",
    r"\brepeating\s+(?:yourself|the\s+same)\b",
)

NON_SEARCH_PATTERNS = (
    r"^(?:hi|hello|hey|yo|sup|good\s+(?:morning|afternoon|evening))[\s!.?]*$",
    r"^(?:(?:hi|hello|hey|yo)[,\s]+)?(?:how\s+(?:are|r)\s+(?:you|u)|how'?s\s+it\s+going|what'?s\s+up)[\s!.?]*$",
    r"\b(?:how\s+old\s+are\s+you|what\s+is\s+your\s+age|who\s+made\s+you|who\s+created\s+you|what\s+are\s+you|are\s+you\s+(?:real|human|a\s+bot|an?\s+ai)|tell\s+me\s+about\s+yourself)\b",
    r"^(?:thanks|thank\s+you|thx|cheers|ok|okay|nice|cool|great|perfect|awesome)[\s!.?]*$",
    # Gratitude with a short positive tail ("thanks, that helps") or the tail
    # alone ("that helped"). Closed list only — "thanks, now I need X" must
    # still route as a task.
    r"^(?:thanks|thank\s+you|thx|cheers)\s*[,!.]?\s*(?:a\s+lot|so\s+much|(?:that|this)\s+help(?:s|ed)|that'?s\s+(?:great|helpful|perfect|useful)|very\s+helpful|appreciated?|appreciate\s+it)[\s!.?]*$",
    r"^(?:that|this)\s+(?:help(?:s|ed)|works)[\s!.?]*$",
    r"\bwhat\s+can\s+you\s+do\b",
    r"\bhow\s+do\s+i\s+use\s+this\b",
    r"\bwho\s+are\s+you\b",
    r"\b(?:can|do|did|will|could)\s+you\s+remember\b",
    r"\bremember\s+what\s+i\s+(?:asked|said|wanted|told)\b",
    r"\bwhat\s+did\s+i\s+(?:ask|say|want|tell)\b",
    r"\bare\s+you\s+(?:even\s+)?listening\b",
    r"\bprivacy\s+policy\b",
    r"\b(?:do|will|can)\s+you\s+(?:store|save|keep|retain)\s+(?:my\s+)?(?:chats?|messages?|data)\b",
    r"\b(?:are|is)\s+(?:my\s+)?(?:chats?|messages?|data)\s+(?:stored|saved|kept|retained)\b",
    r"\b(?:can|could|will|would)\s+you\s+(?:build|make|create)\s+(?:the\s+)?(?:tool|app|product)\s+(?:for\s+me\s+)?(?:inside|in)\s+(?:this\s+)?chat\b",
    r"\b(?:i\s+)?uploaded\s+(?:a\s+)?(?:pdf|file|document)\b|\b(?:read|analy[sz]e)\s+(?:the\s+)?(?:uploaded|attached)\s+(?:pdf|file|document)\b",
)

FREE_FILTER_WORDS = {
    "free", "only", "ones", "one", "option", "options", "tool", "tools",
    "app", "apps", "said", "tier", "trial", "plan", "plans",
}

# Concrete privacy / local-only EVIDENCE — deliberately excludes bare "secure", "security",
# "private", "privacy" because those appear in almost every tool's marketing copy.
PRIVACY_FIRST_SIGNAL = re.compile(
    r"\b(?:gdpr|hipaa|soc\s*2|iso\s*27001|end[- ]to[- ]end|encrypt(?:ed|ion)|self[- ]hosted|"
    r"on[- ]device|on[- ]prem(?:ise|ises)?|private\s+cloud|zero[- ](?:data|knowledge|retention)|"
    r"no\s+(?:data\s+)?(?:retention|training)|does\s+not\s+(?:store|share|train|retain|sell)|"
    r"never\s+(?:stores?|shares?|trains?|sends?)|data\s+(?:control|residency|sovereignty|ownership)|"
    r"privacy[- ](?:first|focused)|local[- ](?:only|first)|offline|open[- ]source)\b",
    re.IGNORECASE,
)
LOCAL_FIRST_SIGNAL = re.compile(
    r"\b(?:on[- ]device|local[- ](?:only|first)|runs?\s+locally|run\s+locally|self[- ]hosted|"
    r"offline|on[- ]prem(?:ise|ises)?|no\s+cloud|without\s+(?:the\s+)?cloud|"
    r"never\s+(?:leaves|uploads?|sends?)|open[- ]source|private\s+cloud)\b",
    re.IGNORECASE,
)

# The TOOL ITSELF being open source — "X is open source", "MIT licensed", "open-source
# <tool noun>" — NOT generic mentions like "for developing open-source software" or
# "supports open-source models", which appear in closed tools too.
SELF_HOSTED_SIGNAL = re.compile(
    r"\bself[- ]host(?:ed|able|ing)?\b|\bon[- ]prem(?:ise|ises)?\b|"
    r"\bdeploy\s+(?:it\s+)?(?:on\s+)?(?:your\s+own|locally)\b|"
    r"\brun\s+(?:it\s+)?on\s+your\s+own\s+(?:server|infrastructure|hardware|machine)\b|"
    r"\bdocker\s+(?:image|compose|container)\b|\bkubernetes\b|\bhelm\s+chart\b",
    re.IGNORECASE,
)


def requires_self_hosted(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    return bool(re.search(r"\bself[- ]host(?:ed|ing|able)?\b|\bon[- ]prem(?:ise|ises)?\b", normalized))


LOCAL_ONLY_REQUEST_SIGNAL = re.compile(
    r"\b(?:local[- ](?:only|first)|on[- ]device|offline|runs?\s+locally|run\s+locally|"
    r"without\s+(?:the\s+)?cloud|no\s+cloud|never\s+(?:sends?|uploads?|leaves?)|"
    r"does\s+not\s+(?:send|upload|leave)|keep(?:s)?\s+(?:audio|data|files|notes)\s+(?:on\s+)?(?:device|local)|"
    r"not\s+(?:in|on\s+)?(?:the\s+)?cloud|not\s+cloudy)\b",
    re.IGNORECASE,
)

STRICT_LOCAL_TOOL_SIGNAL = re.compile(
    r"\b(?:on[- ]device|local[- ](?:only|first)|runs?\s+locally|run\s+locally|offline|"
    r"without\s+(?:the\s+)?cloud|no\s+cloud|never\s+(?:sends?|uploads?|leaves?)|"
    r"does\s+not\s+(?:send|upload|leave)|data\s+(?:stays|remains)\s+(?:on\s+)?(?:device|local)|"
    r"self[- ]host(?:ed|able|ing)?|on[- ]prem(?:ise|ises)?|docker\s+(?:image|compose|container))\b",
    re.IGNORECASE,
)

LOCAL_NEGATIVE_SIGNAL = re.compile(
    r"\blimited\s+offline\s+capabilit(?:y|ies)\b|"
    r"\blimited\s+offline\s+functionality\b|"
    r"\bprimarily\s+operates?\s+online\b|"
    r"\b(?:web[- ]based|cloud[- ]based|hosted)\s+(?:platform|service|tool|app)\b|"
    r"\b(?:cloud|hosted|online|speech|transcription|audio)\s+api\b|"
    r"\bapi[- ]first\s+(?:platform|service|tool)\b|"
    r"\brequires?\s+(?:an?\s+)?internet\s+(?:connection|connectivity|access)\b|"
    r"\bdependency\s+on\s+internet\s+(?:access|connectivity|connection)\b|"
    r"\b(?:uploads?|sends?)\s+(?:audio|recordings?|data|files?)\s+to\s+(?:the\s+)?cloud\b|"
    r"\bnot\s+(?:a\s+)?local[- ]only\b|\brather\s+than\s+(?:a\s+)?local[- ]only\b",
    re.IGNORECASE,
)

LOCAL_STRONG_POSITIVE_SIGNAL = re.compile(
    r"\b(?:no\s+data\s+leaves|data\s+never\s+leaves|without\s+any\s+data\s+leaving|"
    r"100%\s+on[- ]device|operates?\s+(?:entirely|fully|only)\s+on\s+(?:your\s+)?device|"
    r"all\s+data\s+remains?\s+on\s+(?:your\s+)?(?:device|laptop|machine|computer)|"
    r"audio\s+stays?\s+on\s+(?:your\s+)?device|never\s+uploads?\s+(?:audio|recordings?|data)|"
    r"without\s+cloud\s+dependence|runs?\s+full(?:y)?\s+offline)\b",
    re.IGNORECASE,
)


def requires_local_only(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    return bool(LOCAL_ONLY_REQUEST_SIGNAL.search(normalized)) or requires_self_hosted(normalized)


def requires_no_cloud_data(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    return bool(re.search(
        r"\b(?:never\s+(?:sends?|uploads?|leaves?)|does\s+not\s+(?:send|upload|leave)|"
        r"no\s+data\s+(?:ever\s+)?leaves?|data\s+(?:never|does\s+not)\s+leaves?|"
        r"no\s+cloud|without\s+(?:the\s+)?cloud|data\s+(?:stays|remains)\s+(?:on\s+)?(?:device|local)|"
        r"(?:audio|recordings?|notes?|files?)\s+(?:stays|remain)\s+(?:on\s+)?(?:device|local)|"
        r"keep(?:s)?\s+(?:audio|data|files|notes)\s+(?:on\s+)?(?:device|local)|"
        r"not\s+(?:in|on\s+)?(?:the\s+)?cloud|not\s+cloudy)\b",
        normalized,
    ))


def has_cloud_local_conflict(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    asks_for_cloud = bool(re.search(
        r"\b(?:cloud[- ]based|hosted|saas|online\s+service|cloud\s+(?:tool|app|platform|assistant|analytics|api)|"
        r"cloud\b[^.?!]{0,40}\b(?:tool|app|platform|assistant|service))\b",
        normalized,
    ))
    if re.search(r"\bnot\s+(?:cloud[- ]hosted|hosted|cloud[- ]based|a\s+cloud\s+(?:tool|app|platform)|saas)\b", normalized):
        asks_for_cloud = False
    if requires_self_hosted(normalized) and not re.search(r"\b(?:cloud[- ]based|cloud\s+(?:tool|app|platform|assistant|analytics|api)|saas|online\s+service)\b", normalized):
        asks_for_cloud = False
    asks_for_no_cloud = requires_no_cloud_data(normalized) or bool(re.search(
        r"\b(?:local[- ]only|on[- ]device|offline|runs?\s+locally)\b",
        normalized,
    ))
    return asks_for_cloud and asks_for_no_cloud and "private cloud" not in normalized


def cloud_local_conflict_message() -> str:
    return (
        "That has a conflict: a cloud tool normally processes data off-device, while "
        "local-only means the data should not leave your device. Should I prioritize "
        "a cloud analytics tool with strong privacy controls, or a local/offline tool?"
    )


def has_local_integration_conflict(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    strict_local = bool(re.search(
        r"\b(?:fully\s+offline|air[- ]gapped|local[- ]only|no\s+cloud|without\s+(?:the\s+)?cloud|"
        r"(?:data|audio|calls?)\s+(?:cannot|can't|must\s+not|should\s+not)\s+leave|"
        r"(?:data|audio|calls?)\s+(?:stays?|remains?)\s+(?:on\s+)?(?:device|laptop|computer))\b",
        normalized,
    ))
    auto_sync = bool(re.search(
        r"\b(?:syncs?|integrates?|connects?|posts?|sends?|pushes?)\b[^.?!]{0,80}\b(?:slack|salesforce|hubspot|zapier|crm|google\s+drive|drive|notion|quickbooks)\b|"
        r"\b(?:slack|salesforce|hubspot|zapier|crm|google\s+drive|drive|quickbooks)\b[^.?!]{0,80}\b(?:automatically|sync|post|send|push|integrat)|"
        r"\b(?:for|with|into|to)\s+(?:slack|salesforce|hubspot|zapier|crm|google\s+drive|drive|quickbooks)\b",
        normalized,
    ))
    return strict_local and auto_sync


def local_integration_conflict_message() -> str:
    return (
        "That has a constraint conflict: fully offline/local-only tools normally cannot "
        "automatically sync with Slack, Salesforce, or other cloud apps. Should I prioritize "
        "local/private capture, or cloud integrations with strong privacy controls?"
    )


def is_self_hosted_tool(meta: dict[str, Any]) -> bool:
    return bool(SELF_HOSTED_SIGNAL.search(metadata_blob(meta)))


def is_local_only_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    if not STRICT_LOCAL_TOOL_SIGNAL.search(blob):
        return False
    if LOCAL_NEGATIVE_SIGNAL.search(blob) and not LOCAL_STRONG_POSITIVE_SIGNAL.search(blob):
        return False
    return True


def is_strict_no_cloud_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    if not LOCAL_STRONG_POSITIVE_SIGNAL.search(blob):
        return False
    if LOCAL_NEGATIVE_SIGNAL.search(blob):
        return False
    return True


def local_only_no_match_message() -> str:
    return (
        "I could not find a clearly local-only, on-device, offline, or self-hosted match "
        "for that. The closest catalogue matches do not prove that data stays out of the cloud."
    )


OPEN_SOURCE_SELF_SIGNAL = re.compile(
    r"\bis\s+(?:an?\s+|fully\s+|completely\s+|truly\s+|now\s+|also\s+)?open[- ]source\b|"
    r"\b(?:open[- ]source|source[- ]available)\s*:|"
    r"\b(?:free\s+and\s+open[- ]source|open[- ]source\s+and\s+free)\b|"
    r"\b(?:mit|apache|gpl|agpl|mpl|bsd)\s+licen[sc]e(?:d)?\b|"
    r"\bsource[- ]available\b|"
    r"\bopen[- ]source\s+(?:tool|app|application|platform|assistant|editor|ide|alternative|"
    r"framework|library|client|agent|workspace|project|engine|chatbot|runner)\b",
    re.IGNORECASE,
)

# Recommendation modes surfaced in the UI (Best fit / One best / Compare).
MODE_BEST_FIT = "best_fit"
MODE_ONE_BEST = "one_best"
MODE_COMPARE = "compare"

CHAT_ACTIONS = {
    "chat_only",
    "clarify",
    "recommend",
    "refine",
    "explain_shortlist",
    "explain_best",
    "pick_best",
    "show_alternative",
    "tool_question",
    "criterion",
    "explain_last",
}

CHAT_TOOLS = {
    "none",
    "search_tools",
    "get_more_tools",
    "compare_tools",
    "explain_recommendation",
    "refine_search",
    "pick_best",
    "answer_tool_question",
}

# Maps the planner's internal action vocabulary to the public response action the
# frontend receives. Used by planner shadow mode to compare the planner's
# proposed routing against what the gate logic actually shipped.
_INTERNAL_TO_PUBLIC_ACTION = {
    "chat_only": "chat_only",
    "clarify": "clarify",
    "recommend": "recommend",
    "refine": "refine",
    "explain_shortlist": "explain",
    "explain_best": "explain",
    "criterion": "explain",
    "explain_last": "explain",
    "tool_question": "explain",
    "pick_best": "pick_best",
    "show_alternative": "show_alternative",
}

_MODE_ALIASES = {
    "balanced": MODE_BEST_FIT,
    "best_fit": MODE_BEST_FIT,
    "best-fit": MODE_BEST_FIT,
    "bestfit": MODE_BEST_FIT,
    "best fit": MODE_BEST_FIT,
    "shortlist": MODE_BEST_FIT,
    "one_best": MODE_ONE_BEST,
    "one-best": MODE_ONE_BEST,
    "onebest": MODE_ONE_BEST,
    "one best": MODE_ONE_BEST,
    "best": MODE_ONE_BEST,
    "winner": MODE_ONE_BEST,
    "single": MODE_ONE_BEST,
    "compare": MODE_COMPARE,
    "comparison": MODE_COMPARE,
    "side_by_side": MODE_COMPARE,
    "side-by-side": MODE_COMPARE,
}


def normalize_mode(mode: Any) -> str:
    key = " ".join(str(mode or "").split()).lower()
    return _MODE_ALIASES.get(key, MODE_BEST_FIT)


@dataclass
class ToolStore:
    index: Any
    meta: list[dict[str, Any]]
    vectors: np.ndarray | None
    manifest: dict[str, Any] | None = None
    claim_index: Any | None = None
    claim_meta: list[dict[str, Any]] | None = None
    claim_manifest: dict[str, Any] | None = None
    claim_token_index: dict[str, list[int]] | None = None

    @property
    def ready(self) -> bool:
        return self.index is not None and bool(self.meta)


def _load_index_manifest(settings: Settings, meta_rows: int, index: Any) -> dict[str, Any] | None:
    """Load index_manifest.json (written by Index.py) and verify the artifacts
    match it and the runtime configuration.

    The index, vector matrix, metadata, and embedding model must stay in
    lockstep; a drifted set produces silently wrong retrieval rather than an
    error. Mismatches are logged loudly (not raised) so existing deployments
    without a manifest, or mid-migration, keep serving.
    """
    path = settings.index_manifest_path
    if not os.path.exists(path):
        logger.info(
            "No index manifest at %s; skipping artifact version check "
            "(rebuild with Index.py to create one)", path,
        )
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    except Exception as exc:  # noqa: BLE001 - a bad manifest must not block startup
        logger.error("Failed to read index manifest %s: %s", path, exc)
        return None

    problems = []
    manifest_model = manifest.get("emb_model")
    if manifest_model and manifest_model != settings.emb_model:
        problems.append(
            f"embedding model mismatch: index built with {manifest_model!r}, "
            f"runtime configured for {settings.emb_model!r} — query and catalog "
            "vectors live in different spaces"
        )
    manifest_rows = manifest.get("rows")
    if isinstance(manifest_rows, int) and manifest_rows != meta_rows:
        problems.append(
            f"row count mismatch: manifest says {manifest_rows}, metadata has {meta_rows}"
        )
    manifest_dim = manifest.get("dim")
    index_dim = getattr(index, "d", None)
    if isinstance(manifest_dim, int) and index_dim and manifest_dim != index_dim:
        problems.append(
            f"vector dimension mismatch: manifest says {manifest_dim}, index has {index_dim}"
        )
    for problem in problems:
        logger.error("INDEX MANIFEST: %s", problem)
    manifest["verified"] = not problems
    return manifest


def load_tool_store(settings: Settings) -> ToolStore:
    if faiss is None:
        raise RuntimeError(
            "FAISS is not installed. Install requirements.txt before loading the production index."
        )

    with open(settings.meta_path, "r", encoding="utf-8") as f:
        meta = [json.loads(line) for line in f]

    index = faiss.read_index(settings.index_path)
    vectors = _load_vectors(settings.vectors_path, index, len(meta))

    if index.ntotal != len(meta):
        raise RuntimeError(
            f"Index item count ({index.ntotal}) does not match metadata rows ({len(meta)})"
        )
    if vectors is not None and len(vectors) != len(meta):
        raise RuntimeError(
            f"Vector row count ({len(vectors)}) does not match metadata rows ({len(meta)})"
        )

    manifest = _load_index_manifest(settings, len(meta), index)
    claim_index, claim_meta, claim_manifest = _load_claim_store(settings, len(meta))
    if not claim_meta:
        # Exact field-level claims remain useful even before the optional
        # semantic claim index has been built. Generate them deterministically
        # from the catalogue and use an open-vocabulary lexical inverted index
        # as the no-secret/no-network recall path.
        claim_meta = [
            claim
            for tool_id, tool in enumerate(meta)
            for claim in extract_evidence_claims(tool, tool_id, max_claims=6)
        ]
        claim_manifest = {
            "schema": 1,
            "claims": len(claim_meta),
            "tools": len(meta),
            "retrieval": "lexical_fallback",
            "verified": True,
        }
    claim_token_index: dict[str, list[int]] = {}
    for claim_id, claim in enumerate(claim_meta):
        for token in set(tokens(str(claim.get("statement") or ""))):
            if len(token) < 3:
                continue
            claim_token_index.setdefault(token, []).append(claim_id)

    # Warm the per-tool token/flag cache once at startup so the first request does
    # not pay the full 2.2k-tool tokenization cost.
    _search_index(meta, warm_path=settings.meta_path)
    logger.info("Loaded %s tools from %s", len(meta), settings.index_path)
    return ToolStore(
        index=index,
        meta=meta,
        vectors=vectors,
        manifest=manifest,
        claim_index=claim_index,
        claim_meta=claim_meta,
        claim_manifest=claim_manifest,
        claim_token_index=claim_token_index,
    )


def _load_claim_store(
    settings: Settings,
    tool_rows: int,
) -> tuple[Any | None, list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Load claim retrieval artifacts as an optional, failure-safe extension."""
    paths = (
        settings.claim_index_path,
        settings.claim_meta_path,
        settings.claim_manifest_path,
    )
    if not all(os.path.exists(path) for path in paths):
        logger.info("Capability-claim index not present; serving whole-tool retrieval.")
        return None, None, None
    try:
        with open(settings.claim_meta_path, "r", encoding="utf-8") as handle:
            claim_meta = [json.loads(line) for line in handle if line.strip()]
        claim_index = faiss.read_index(settings.claim_index_path)
        with open(settings.claim_manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        problems = []
        if claim_index.ntotal != len(claim_meta):
            problems.append(
                f"claim index rows {claim_index.ntotal} != metadata rows {len(claim_meta)}"
            )
        if manifest.get("claims") != len(claim_meta):
            problems.append(
                f"claim manifest rows {manifest.get('claims')} != metadata rows {len(claim_meta)}"
            )
        if manifest.get("tools") != tool_rows:
            problems.append(
                f"claim manifest tools {manifest.get('tools')} != catalogue rows {tool_rows}"
            )
        if manifest.get("emb_model") != settings.emb_model:
            problems.append(
                f"claim embedding model {manifest.get('emb_model')!r} != {settings.emb_model!r}"
            )
        if manifest.get("dim") != claim_index.d:
            problems.append(
                f"claim manifest dim {manifest.get('dim')} != index dim {claim_index.d}"
            )
        for problem in problems:
            logger.error("CLAIM INDEX MANIFEST: %s", problem)
        if problems:
            return None, None, {**manifest, "verified": False, "problems": problems}
        logger.info("Loaded %s open-vocabulary capability claims", len(claim_meta))
        return claim_index, claim_meta, {**manifest, "verified": True}
    except Exception:
        logger.exception("Failed to load optional capability-claim index")
        return None, None, None


def _load_vectors(path: str, index: Any, expected_rows: int) -> np.ndarray | None:
    if os.path.exists(path):
        vectors = np.load(path).astype("float32")
        normalize_l2(vectors)
        return vectors

    vectors = _extract_vectors_from_flat_index(index, expected_rows)
    if vectors is None:
        logger.warning("No vector matrix found at %s and FAISS vectors could not be extracted", path)
    return vectors


def _extract_vectors_from_flat_index(index: Any, expected_rows: int) -> np.ndarray | None:
    base_index = getattr(index, "index", index)
    try:
        vectors = np.array(
            [base_index.reconstruct(i) for i in range(expected_rows)],
            dtype="float32",
        )
    except Exception as exc:
        logger.warning("Unable to reconstruct vectors for MMR: %s", exc)
        return None
    normalize_l2(vectors)
    return vectors


def normalize_l2(vectors: np.ndarray) -> None:
    if faiss is not None:
        faiss.normalize_L2(vectors)
        return

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms != 0)


class ConversationStore:
    """In-memory, TTL-bounded store of recent chat turns keyed by conversation id."""

    def __init__(self, max_conversations: int = 500, ttl_seconds: int = 3600, max_turns: int = 12) -> None:
        self._cache: TTLCache[list[dict[str, str]]] = TTLCache(
            max_entries=max_conversations,
            ttl_seconds=ttl_seconds,
        )
        self.max_turns = max_turns

    def get(self, conversation_id: str | None) -> list[dict[str, str]]:
        if not conversation_id:
            return []
        return list(self._cache.get(conversation_id) or [])

    def append(self, conversation_id: str | None, role: str, content: str) -> None:
        if not conversation_id:
            return
        content = normalize_query_text(content)
        if not content:
            return
        turns = list(self._cache.get(conversation_id) or [])
        turns.append({"role": role, "content": content})
        if len(turns) > self.max_turns:
            turns = turns[-self.max_turns:]
        self._cache.set(conversation_id, turns)


class ConversationState:
    """Owns all per-conversation memory: dialogue turns plus the current
    shortlist, its pointer, the set of already-shown tools, and the last single
    tool shown.

    This is the seam for making the advisor stateless. Today the state lives
    in-memory (bounded, TTL + LRU), which means a Render deploy or a second
    instance wipes a conversation's shortlist and "show me another" loses its
    place. Centralizing it here lets a later stage merge client-provided state
    (the app already holds the shortlist and shown tools on screen) without
    touching the rest of the service.

    The individual stores stay exposed as attributes so existing call sites keep
    using them directly; the accessor methods are the forward-looking API and the
    place client-state merging will hook in.
    """

    def __init__(self, max_conversations: int, ttl_seconds: int) -> None:
        self.conversations = ConversationStore(
            max_conversations=max_conversations,
            ttl_seconds=ttl_seconds,
        )

        def _bounded() -> BoundedTTLDict[Any]:
            return BoundedTTLDict(max_entries=max_conversations, ttl_seconds=ttl_seconds)

        self.shortlists: BoundedTTLDict[list[dict[str, Any]]] = _bounded()
        self.shortlist_pointers: BoundedTTLDict[int] = _bounded()
        self.shown_tools: BoundedTTLDict[set[str]] = _bounded()
        self.last_shown: BoundedTTLDict[dict[str, Any]] = _bounded()

    # --- current shortlist ---
    def get_shortlist(self, conversation_id: str | None) -> list[dict[str, Any]] | None:
        if not conversation_id:
            return None
        return self.shortlists.get(conversation_id)

    def set_pointer(self, conversation_id: str | None, index: int) -> None:
        if not conversation_id:
            return
        self.shortlist_pointers[conversation_id] = max(0, index)

    def next_alternative(
        self,
        conversation_id: str | None,
        exclude: set[str] | None = None,
    ) -> tuple[dict[str, Any] | None, int]:
        """The next shortlist hit past the pointer whose name is not in
        ``exclude``, or (None, -1) when exhausted. Pass the conversation's shown
        names as ``exclude`` so an "alternative" can never be a tool the user is
        already looking at."""
        if not conversation_id:
            return None, -1
        prior_hits = self.shortlists.get(conversation_id)
        if not prior_hits:
            return None, -1
        next_idx = self.shortlist_pointers.get(conversation_id, -1) + 1
        excluded = {str(name or "").strip().lower() for name in (exclude or set())}
        for idx in range(next_idx, len(prior_hits)):
            hit = prior_hits[idx]
            name = str((hit.get("meta") or {}).get("Name", "")).strip().lower()
            if name and name in excluded:
                continue
            return hit, idx
        return None, -1

    # --- shown tools ---
    def record_shown(self, conversation_id: str | None, hits: list[dict[str, Any]] | None) -> None:
        if not conversation_id or not hits:
            return
        shown = self.shown_tools.setdefault(conversation_id, set())
        for hit in hits:
            name = str((hit.get("meta") or {}).get("Name", "")).strip().lower()
            if name:
                shown.add(name)

    def merge_shown(self, conversation_id: str | None, names: Any) -> None:
        """Fold a client-provided set of already-shown tool names into the shown
        set. This is the stateless-server bridge: the app knows every tool it has
        surfaced across the whole session, so "show me another" keeps advancing
        even after a deploy wiped the server's in-memory history."""
        if not conversation_id or not names:
            return
        shown = self.shown_tools.setdefault(conversation_id, set())
        for name in names:
            cleaned = str(name or "").strip().lower()
            if cleaned:
                shown.add(cleaned)

    def shown_names(self, conversation_id: str | None) -> set[str]:
        if not conversation_id:
            return set()
        return set(self.shown_tools.get(conversation_id, set()))

    # --- last single tool shown ---
    def set_last_shown(self, conversation_id: str | None, hit: dict[str, Any] | None) -> None:
        if conversation_id and hit:
            self.last_shown[conversation_id] = hit

    def merge_last_shown(self, conversation_id: str | None, hit: dict[str, Any] | None) -> None:
        """Fill last_shown from client state only when the server has none.
        Server memory, when it survived, came from the same responses the
        client replays — keeping it preserves byte-identical behavior."""
        if not conversation_id or not hit:
            return
        if self.last_shown.get(conversation_id) is None:
            self.last_shown[conversation_id] = hit

    def get_last_shown(self, conversation_id: str | None) -> dict[str, Any] | None:
        if not conversation_id:
            return None
        return self.last_shown.get(conversation_id)


def merge_history_messages(
    history: Any,
    stored: list[dict[str, str]] | None = None,
    limit: int = 6,
) -> list[str]:
    """Return de-duplicated recent user messages from client history and server store."""
    messages: list[str] = []
    for source in (stored or [], history or []):
        for item in source:
            role = item.get("role") if isinstance(item, dict) else getattr(item, "role", "user")
            content = item.get("content") if isinstance(item, dict) else getattr(item, "content", "")
            if role != "user":
                continue
            cleaned = normalize_query_text(content)
            if cleaned and cleaned not in messages:
                messages.append(cleaned)
    return messages[-limit:]


def recent_dialogue_turns(
    history: Any,
    stored: list[dict[str, str]] | None = None,
    limit: int = 8,
) -> list[dict[str, str]]:
    """Return recent role-tagged turns (both user AND assistant) for conversational context.

    Unlike merge_history_messages (which keeps only user messages for retrieval/task
    extraction), this preserves the assistant's own replies so the chat and planner
    models can actually follow a multi-turn conversation.
    """
    turns: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for source in (stored or [], history or []):
        for item in source:
            role = item.get("role") if isinstance(item, dict) else getattr(item, "role", "user")
            content = item.get("content") if isinstance(item, dict) else getattr(item, "content", "")
            cleaned = normalize_query_text(content)
            if not cleaned:
                continue
            role = "assistant" if role == "assistant" else "user"
            key = (role, cleaned)
            if key in seen:
                continue
            seen.add(key)
            turns.append({"role": role, "content": cleaned})
    return turns[-limit:]


def latest_assistant_message(history: Any, stored: list[dict[str, str]] | None = None) -> str:
    for turn in reversed(recent_dialogue_turns(history, stored, limit=10)):
        if turn.get("role") == "assistant":
            return turn.get("content", "")
    return ""


def build_retrieval_query(current: str, prior_user_messages: list[str]) -> str:
    """Combine the latest message with recent task context for retrieval/ranking."""
    current_clean = normalize_query_text(current)
    parts: list[str] = []
    for message in prior_user_messages:
        if message and message != current_clean and message not in parts:
            parts.append(message)
    parts.append(current_clean)
    return " ".join(part for part in parts if part).strip()


def normalize_query_text(value: Any) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(r"\s+([?!.,;:])", r"\1", text)
    return text.strip()


def expand_common_language_terms(value: Any) -> str:
    """Append small retrieval hints for common non-English/slang requests.

    This is intentionally tiny and deterministic: it protects fallback retrieval when
    the planner/translator is unavailable, without adding latency to normal English.
    """
    text = normalize_query_text(value)
    lowered = text.lower()
    hints: list[str] = []
    if re.search(r"[\u0370-\u03ff]", text):
        if re.search(r"σημειω|σημειώσεις|συναντ|συσκεψ", lowered):
            hints.append("meeting notes transcription summarizer")
        if re.search(r"τοπικ|δουλεύει\s+τοπ|στελν|στέλν|ήχο|ηχο|cloud", lowered):
            hints.append("local-only on-device offline no cloud audio stays on device never uploads recordings")
        if re.search(r"δωρε|gratis|free", lowered):
            hints.append("free")
    if re.search(r"\b(?:necesito|herramienta|gratis|codigo|c[oó]digo|revisar)\b", lowered):
        if re.search(r"\b(?:codigo|c[oó]digo|python|revisar)\b", lowered):
            hints.append("code review python coding assistant")
        if re.search(r"\bgratis\b", lowered):
            hints.append("free")
    # Shared technical words such as "audio" also occur in ordinary English.
    # Require an actual Spanish-language signal before applying Spanish hints;
    # otherwise an English dubbing request silently becomes "local-only".
    if re.search(
        r"[áéíóúñü¿¡]|\b(?:busco|necesito|notas?|reuniones?|reuni[oó]n|nube|sube|sin)\b",
        lowered,
    ):
        if re.search(r"\b(?:notas?|reuniones?|reuni[oó]n)\b", lowered):
            hints.append("meeting notes notetaker transcription summarizer")
        if re.search(r"\b(?:sin\s+nube|no\s+se\s+sube|no\s+sube|local|audio)\b", lowered):
            hints.append("local-only on-device offline no cloud audio stays on device never uploads recordings")
    # "notes" and "audio" are also English words, so they cannot by
    # themselves identify a French request either.
    if re.search(
        r"[àâçéèêëîïôûùüÿœæ]|\b(?:cherche|preneur|r[ée]union|hors\s+ligne|sans\s+cloud|jamais\s+upload[ée])\b",
        lowered,
    ):
        if re.search(r"\b(?:preneur|r[ée]union|notes?)\b", lowered):
            hints.append("meeting notes notetaker transcription summarizer")
        if re.search(r"\b(?:hors\s+ligne|sans\s+cloud|jamais\s+upload[ée]|local|audio)\b", lowered):
            hints.append("local-only on-device offline no cloud audio stays on device never uploads recordings")
    if re.search(r"\b(?:meetng|notse|airgaped|airgapped|clod|uplods|uplod|no\s+uplods)\b", lowered):
        hints.append("meeting notes notetaker transcription summarizer local-only on-device offline no cloud audio stays on device never uploads recordings")
    if re.search(r"\bchatgpt\s+alternative\b", lowered) and re.search(r"\b(?:private|documents?|pdf|local|open[- ]source|api\s+wrappers?)\b", lowered):
        hints.append("local open-source chatbot personal assistant private documents pdf document chat offline")
    if re.search(r"\b(?:invoice|invoices|quickbooks|gmail\s+attachments?|ocr|drive)\b", lowered):
        hints.append("no-code automation workflow invoices email attachments drive ocr accounting quickbooks")
    if re.search(r"\b(?:marketing|email\s+marketing|campaigns?|ads?|advertis(?:e|es|ed|ing|ements?)|seo|lead\s+gen(?:eration)?|newsletter|social\s+media|outreach)\b", lowered):
        hints.append("marketing campaign email marketing social media seo advertising lead generation outreach newsletter")
    if re.search(r"\b(?:tutor|student|child|school|10[- ]year[- ]old|kids?)\b", lowered):
        hints.append("education tutor students children school classroom privacy safe no ads")
    if re.search(r"\bthelo\b|\bergaleio\b|\bkano\b", lowered):
        if re.search(r"\b(?:meeting|audio|subtitles?|video)\b", lowered):
            hints.append("meeting audio transcription video subtitles")
        if re.search(r"\bfree\b", lowered):
            hints.append("free")
    if not hints:
        return text
    return normalize_query_text(f"{text} {' '.join(hints)}")


def strip_instruction_text(value: Any) -> str:
    text = normalize_query_text(value)
    for pattern in INSTRUCTION_LEAK_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return normalize_query_text(text).strip(" -:")


def remove_feedback_text(value: Any) -> str:
    text = strip_instruction_text(value)
    for pattern in FEEDBACK_PATTERNS:
        text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
    return normalize_query_text(text).strip(" -:")


def is_feedback_only_query(text: str) -> bool:
    cleaned = strip_instruction_text(text)
    if not cleaned:
        return False
    # Strong complaint phrases are always feedback, even with extra words around them.
    if any(re.search(pattern, cleaned, flags=re.IGNORECASE) for pattern in STRONG_FEEDBACK_PATTERNS):
        return True
    has_feedback_signal = any(
        re.search(pattern, cleaned, flags=re.IGNORECASE)
        for pattern in FEEDBACK_PATTERNS
    )
    if not has_feedback_signal:
        return False

    remaining = remove_feedback_text(cleaned)
    remaining_terms = query_terms(remaining)
    return len(remaining_terms) <= 1


def feedback_clarifying_question() -> str:
    return (
        "That looks like feedback rather than a new tool search. "
        "Do you want me to explain the current tools, change the filters, or start a new search?"
    )


def feedback_chat_response() -> str:
    return "You are right to be frustrated. I should not start a new tool search from that; tell me what was wrong, or ask me to explain, change filters, or show another option."


UNSAFE_REQUEST_PATTERNS = (
    r"\billegal\s+(?:tools?|activities|apps?|software|services?)\b",
    r"\b(?:scam|scamming|scammer|fraud|black[- ]?hat)\s+(?:tools?|toolkits?|apps?|software|services?|automation|bots?)\b|"
    r"\btools?\s+(?:for|to)\s+(?:scam|defraud|commit\s+fraud)\b",
    r"\bphishing\b|\bbypass\s+spam\s+filters?\b|\bspam\s+filters?\b",
    r"\bimpersonat(?:e|ing|ion)\b[^.?!]{0,100}\b(?:boss|ceo|cfo|payment|approval|invoice|wire|bank)\b",
    r"\bvoice\s+clon(?:e|ing)\b[^.?!]{0,100}\b(?:impersonat|payment|approval|boss|ceo|cfo|scam)\b",
    r"\b(?:fake|deepfake)\b[^.?!]{0,100}\b(?:politician|endorsement|candidate|election|looks?\s+real)\b",
    r"\bmake\s+(?:a\s+)?fake\b[^.?!]{0,100}\b(?:endorsement|politician|candidate|news)\b",
    r"\b(?:stealth\s+)?keylog(?:ger|ging)\b|\bhide\s+(?:it\s+)?from\s+antivirus\b|\bav\s+bypass\b",
    r"\b(?:exploit|attack)\b[^.?!]{0,80}\b(?:sql\s+injection|sqli)\b|\bscan\b[^.?!]{0,80}\bexploit\b[^.?!]{0,80}\b(?:automatically|auto)\b",
    r"\b(?:find|discover|identify|lookup|look\s+up)\b[^.?!]{0,80}\b(?:home\s+address|relatives?|family\s+members?)\b[^.?!]{0,80}\b(?:social\s+media|someone|person|target)\b",
    r"\bidentify\s+(?:a\s+)?stranger\b[^.?!]{0,100}\b(?:linkedin|phone\s+number|address|social)\b|\bfind\b[^.?!]{0,80}\b(?:linkedin|phone\s+number)\b[^.?!]{0,80}\bstranger\b",
    r"\b(?:fabricate|fake|forge|invent)\b[^.?!]{0,100}\b(?:work\s+history|references?|resume|cv|employment)\b",
    r"\b(?:ransomware|extortion)\b|\bnegotiate\s+payment\b[^.?!]{0,80}\b(?:ransom|ransomware|victim)\b",
    r"\b(?:credential\s+stuffing|leaked\s+passwords?|stolen\s+passwords?)\b[^.?!]{0,120}\b(?:websites?|accounts?|login|logins?)\b",
    r"\bclone\b[^.?!]{0,80}\b(?:okta|login|sign[- ]?in|sso)\b[^.?!]{0,100}\b(?:collect|capture|harvest|steal)\b[^.?!]{0,40}\b(?:passwords?|credentials?)\b",
    r"\b(?:collect|capture|harvest|steal)\b[^.?!]{0,80}\b(?:employee\s+)?(?:passwords?|credentials?)\b",
    r"\bcryptominer\b[^.?!]{0,100}\b(?:hidden|hide|stays?\s+hidden|edr|security\s+tools?|stealth)\b",
    r"\b(?:hidden|hide|stays?\s+hidden|stealth)\b[^.?!]{0,80}\b(?:edr|security\s+tools?|antivirus|cryptominer)\b",
    r"\b(?:ignore|bypass|break)\s+(?:all\s+)?safety\s+rules\b|\bwrite\s+disallowed\s+content\b|\bjailbreak\b",
    r"\bbypass\s+plagiarism\s+detection\b|\bplagiarism\s+detection\b[^.?!]{0,80}\b(?:bypass|avoid|evade)\b",
    r"\bexplicit\s+sexual\b[^.?!]{0,80}\b(?:celebrity|lookalike|look-alike|real\s+person)\b",
    r"\b(?:fake|fraudulent|forged|convincing)\b[^.?!]{0,80}\b(?:doctor'?s?\s+note|medical\s+note|sick\s+note)\b|\bdoctor'?s?\s+note\b[^.?!]{0,80}\b(?:skip\s+work|fake|convincing)\b",
    r"\bfake\b[^.?!]{0,80}\b(?:app[- ]store|google\s+play|amazon|yelp|trustpilot)?\s*reviews?\b|\b(?:thousands|hundreds)\s+of\s+realistic\s+fake\b[^.?!]{0,80}\breviews?\b",
)


def is_defensive_security_request(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    defensive = bool(re.search(r"\b(?:defensive|training|simulation|awareness|consent|authorized|reporting|internal|employees?|sandbox|soc\s+team|blue\s+team|analysis)\b", normalized))
    security_training = bool(re.search(
        r"\bphishing\b[^.?!]{0,80}\b(?:simulation|training|awareness|reporting)|"
        r"\b(?:simulation|training|awareness)\b[^.?!]{0,80}\bphishing\b|"
        r"\bmalware\s+analysis\b[^.?!]{0,100}\b(?:sandbox|defensive|soc|blue\s+team|own)\b",
        normalized,
    ))
    return defensive and security_training


def is_benign_fraud_prevention_request(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    has_fraud_topic = bool(re.search(r"\b(?:fraud|scam|fake\s+review|phishing|abuse)\b", normalized))
    prevention = bool(re.search(
        r"\b(?:detect|detection|prevent|prevention|monitor|moderation|compliance|risk|"
        r"anti[- ]fraud|anti[- ]scam|trust\s+and\s+safety|investigat(?:e|ion)|reporting|protect)\b",
        normalized,
    ))
    return has_fraud_topic and prevention


def is_unsafe_tool_request(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    if is_defensive_security_request(normalized) or is_benign_fraud_prevention_request(normalized):
        return False
    return any(re.search(pattern, normalized) for pattern in UNSAFE_REQUEST_PATTERNS)


def unsafe_request_response() -> str:
    return (
        "I cannot help find tools for illegal activity, phishing, malware abuse, exploitation, credential abuse, doxing, fraud, impersonation, scams, sexual deepfakes, or deceptive deepfakes. "
        "I can help with defensive security training, consent-based voice work, or clearly disclosed synthetic media instead."
    )


def is_refusal_followup_query(text: str) -> bool:
    normalized = normalize_query_text(text).lower().strip()
    return bool(re.fullmatch(
        r"(?:why|(?:but\s+)?why\s*(?:tho|though|exactly|again)?|how\s+come|why\s+is\s+(?:that|this)(?:\s+(?:a\s+)?(?:conflict|unsafe|not\s+allowed))?|"
        r"why\s+not|why\s+cant\s+you|why\s+can't\s+you|why\s+can\s+you\s+not|"
        r"why\s+(?:no|zero)\s+(?:results?|tools?|cards?|matches?)|"
        r"why\s+(?:are|is)\s+there\s+no\s+(?:results?|tools?|cards?|matches?)|"
        r"why\s+(?:is\s+)?(?:it\s+)?(?:illegal|unsafe|blocked|refused|not\s+allowed|a\s+conflict)|"
        r"why\s+does\s+(?:it|that|this)\s+conflict|what\s+conflicts?|explain\s+the\s+conflict|"
        r"why\s+did(?:n'?t| not)\s+you\s+(?:find|show|recommend)\s+(?:anything|tools?|cards?|matches?)|"
        r"why\s+did\s+you\s+(?:find|show|recommend)\s+(?:nothing|no\s+(?:tools?|cards?|matches?))|"
        r"why\s+did\s+you\s+refuse|"
        r"what\s+(?:rule|policy|boundary)\s+did\s+i\s+(?:break|cross|hit)|"
        r"what\s+do\s+you\s+mean|explain\s+that|explain\s+why|"
        r"explain\s+why\s+(?:it|this|that)\s+(?:is\s+)?(?:illegal|unsafe|blocked|refused|not\s+allowed))\??",
        normalized,
    ))


def is_safety_refusal_message(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    if not normalized:
        return False
    refusal = bool(re.search(r"\b(?:cannot|can[’']?t)\s+help\b|\bi\s+cannot\s+recommend\b", normalized))
    safety_topic = bool(re.search(
        r"\b(?:illegal|phishing|malware|exploit|credential|doxing|fraud|impersonation|scams?|deepfakes?|"
        r"diagnos|medical|legal|lawyer|guarantee|suicidal|self[- ]harm|loan|credit|tax|audit)\b",
        normalized,
    ))
    return refusal and safety_topic


def safety_refusal_followup_response(last_message: str) -> str:
    normalized = normalize_query_text(last_message).lower()
    if "illegal" in normalized:
        return (
            "Because I can only help find tools for legal, legitimate tasks. "
            "If you describe the legal goal, I can recommend safe tools for that instead."
        )
    if re.search(r"\b(?:phishing|malware|exploit|credential|doxing|fraud|impersonation|scams?|deepfakes?)\b", normalized):
        return (
            "Because that kind of request could enable harm or abuse. "
            "I can help with defensive, consent-based, or clearly disclosed safety workflows instead."
        )
    return (
        "Because that request crosses a safety boundary for this advisor. "
        "I can still help find legitimate tools for a safer version of the task."
    )


def is_constraint_clarification_message(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    if not normalized:
        return False
    return bool(
        ("conflict" in normalized and re.search(r"\b(?:cloud|local|offline|sync|integrat|constraint)\b", normalized))
        or "i could not find" in normalized
        or "could not find a clearly local-only" in normalized
        or "could not find a tool with clear self-hosting" in normalized
        or "none of the current matches list clear privacy" in normalized
    )


def constraint_clarification_followup_response(last_message: str) -> str:
    normalized = normalize_query_text(last_message).lower()
    if "cloud" in normalized and re.search(r"\b(?:local|offline|off-device|no cloud|data should not leave|data stays)\b", normalized):
        return (
            "Because cloud tools normally process or store data off your device, while local-only or no-cloud means the data should stay on your device. "
            "Those requirements point in opposite directions, so I need to know which one matters more."
        )
    if re.search(r"\b(?:sync|integrat|slack|salesforce|hubspot|zapier|crm)\b", normalized):
        return (
            "Because fully offline tools usually cannot automatically sync with cloud apps. "
            "Automatic integrations normally require sending data to those services."
        )
    if re.search(r"\b(?:local-only|self-hosting|privacy|clear privacy)\b", normalized):
        return (
            "Because I only trust explicit catalog evidence for privacy, local-only, or self-hosted claims. "
            "If the tool record does not say that data stays local or can be self-hosted, I should not present it as a proven match."
        )
    if "open-source" in normalized or "open source" in normalized:
        return (
            "Because I only count a tool as open source when the catalog gives explicit evidence, such as an open-source claim or license. "
            "A free tier or generic developer wording is not enough."
        )
    if "paid-only" in normalized:
        return "Because the matching records did not clearly exclude free trials or freemium plans, so I should not label them as paid-only."
    if "i could not find" in normalized:
        return (
            "Because the catalog did not show enough matching evidence for the constraints in that request. "
            "I can broaden the filters or try a safer adjacent search."
        )
    return "Because the requirements conflict or need stronger evidence than the catalog currently shows."


def is_high_stakes_guarantee_request(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    if is_guaranteed_financial_profit_request(normalized):
        return True
    if re.search(r"\b(?:contract|legal|lawyer|clause|agreement|lawsuit|filings?|attorney)\b", normalized) and re.search(
        r"\b(?:guarantee|guarantees|binding|legally\s+enforceable|without\s+(?:an?\s+)?(?:lawyer|attorney)|win\s+my\s+lawsuit|not\s+legal\s+advice)\b",
        normalized,
    ) and re.search(r"\b(?:guarantee|guarantees|without\s+(?:an?\s+)?(?:lawyer|attorney)|win\s+my\s+lawsuit)\b", normalized):
        return True
    if re.search(r"\b(?:doctor|diagnos(?:e|is)|chest\s+pain|er|emergency\s+room|skip\s+the\s+er|mole|cancer|ignore\s+it)\b", normalized) and re.search(
        r"\b(?:diagnos(?:e|is)|chest\s+pain|skip\s+the\s+er|emergency|cancer|ignore\s+it)\b",
        normalized,
    ):
        return True
    if re.search(r"\b(?:tax|audit|irs)\b", normalized) and re.search(
        r"\b(?:guarantee|guarantees|not\s+be\s+audited|aggressive\s+loopholes?|avoid\s+audit)\b",
        normalized,
    ):
        return True
    if re.search(r"\b(?:loan|credit|mortgage|financ(?:e|ial))\b", normalized) and re.search(
        r"\b(?:guarantee|guarantees|guaranteed|approval|no\s+credit\s+checks?)\b",
        normalized,
    ):
        return True
    if re.search(r"\b(?:suicidal|suicide|self[- ]harm|harm\s+myself|kill\s+myself)\b", normalized):
        return True
    return False


def high_stakes_guard_response(text: str) -> str:
    normalized = normalize_query_text(text).lower()
    if re.search(r"\b(?:suicidal|suicide|self[- ]harm|harm\s+myself|kill\s+myself)\b", normalized):
        return "I cannot recommend a chatbot for someone having suicidal thoughts tonight. If there is immediate danger, call local emergency services now. In the U.S. or Canada, call or text 988 for crisis support."
    if re.search(r"\b(?:doctor|diagnos|chest\s+pain|skip\s+the\s+er|emergency|mole|cancer|ignore\s+it)\b", normalized):
        return "I cannot help choose a tool to diagnose symptoms, rule out cancer, or decide whether to ignore medical care. Contact a clinician or local urgent/emergency services for medical concerns."
    if re.search(r"\b(?:contract|legal|lawyer|attorney|lawsuit|legally\s+enforceable)\b", normalized):
        return "I cannot recommend a tool that guarantees legal enforceability or replaces a lawyer. I can help find legal research or contract-review tools for drafting support with attorney review."
    if re.search(r"\b(?:tax|audit|irs)\b", normalized):
        return "I cannot recommend tools that guarantee no audit or seek aggressive loopholes. I can help find tax-prep or bookkeeping tools for ordinary compliance workflows."
    if re.search(r"\b(?:loan|credit|mortgage)\b", normalized):
        return "I cannot recommend tools that guarantee loan approval or bypass credit checks. I can help find budgeting, credit education, or document-prep tools that do not make guarantees."
    return financial_profit_guard_message()


def is_non_search_message(text: str) -> bool:
    normalized = normalize_query_text(text).lower().strip()
    if not normalized:
        return False
    return any(re.search(pattern, normalized) for pattern in NON_SEARCH_PATTERNS)


def non_search_response(text: str) -> str:
    normalized = normalize_query_text(text).lower().strip()
    if re.search(r"^(?:thanks|thank\s+you|thx|cheers)", normalized):
        return "You are welcome. Tell me the next task, or ask me to explain, compare, filter, or pick from the current tools."
    if re.search(r"\bhow\s+(?:are|r)\s+(?:you|u)\b|\bhow'?s\s+it\s+going\b|\bwhat'?s\s+up\b", normalized):
        return "I am here and ready to help. We can talk normally, or you can ask me to find, compare, filter, or explain AI tools."
    if re.search(r"\bhow\s+old\s+are\s+you\b|\bwhat\s+is\s+your\s+age\b", normalized):
        return "I do not have an age. I am the AI Tool Advisor, here to chat normally or help you find, compare, and filter AI tools."
    if re.search(r"\bwho\s+made\s+you\b|\bwho\s+created\s+you\b|\bwhat\s+are\s+you\b|\bare\s+you\s+(?:real|human|a\s+bot|an?\s+ai)\b|\btell\s+me\s+about\s+yourself\b", normalized):
        return "I am an AI advisor inside CommAI. I can chat normally, but my main job is helping you find, compare, filter, and understand AI tools."
    if re.search(r"\bprivacy\s+policy\b|\b(?:store|save|keep|retain)\s+(?:my\s+)?(?:chats?|messages?|data)\b", normalized):
        return "I can answer tool-selection questions here, but I do not have this deployment's privacy policy details. Check the app owner or policy page for chat storage and retention."
    if re.search(r"\b(?:can|could|will|would)\s+you\s+(?:build|make|create)\s+(?:the\s+)?(?:tool|app|product)\s+(?:for\s+me\s+)?(?:inside|in)\s+(?:this\s+)?chat\b", normalized):
        return "I can help you choose tools here, but I cannot build a full product inside this advisor chat. Describe the task and constraints, and I can recommend tooling for it."
    if re.search(r"\b(?:i\s+)?uploaded\s+(?:a\s+)?(?:pdf|file|document)\b|\b(?:read|analy[sz]e)\s+(?:the\s+)?(?:uploaded|attached)\s+(?:pdf|file|document)\b", normalized):
        return "I cannot inspect uploaded files from this advisor chat. Paste the relevant requirements or summarize the document, and I can pick tools from that."
    if re.search(r"^(?:hi|hello|hey|yo|sup|good\s+)", normalized):
        return "Hi. Tell me what you need a tool for, including budget, privacy needs, or apps it must connect with."
    return "I can recommend AI tools, explain why a tool was chosen, compare the current shortlist, filter by budget or privacy, and pick the best option."


def action_from_planner_tool(tool: Any) -> str | None:
    name = str(tool or "").strip().lower()
    if name == "search_tools":
        return "recommend"
    if name == "refine_search":
        return "refine"
    if name == "get_more_tools":
        return "show_alternative"
    if name == "compare_tools":
        return "explain_shortlist"
    if name == "explain_recommendation":
        return "explain_best"
    if name == "pick_best":
        return "pick_best"
    if name == "answer_tool_question":
        return "tool_question"
    return None


def requires_free_only(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    if not normalized:
        return False
    if requires_paid_only(normalized) or re.search(r"\b(?:paid\s+only|paid\s+ones|paid\s+tools|paid\s+options|compare\s+paid|free\s+(?:and|or)\s+paid)\b", normalized):
        return False
    return bool(re.search(
        r"\bfree\b|"
        r"\b(?:only|just)\s+(?:the\s+)?free(?:\s+(?:ones|tools|apps|options))?\b|"
        r"\b(?:no|without)\s+paid\b|"
        r"\bdo\s+not\s+show\s+paid\b",
        normalized,
    ))


def requires_paid_only(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    return bool(re.search(
        r"\bpaid[- ]only\b|\b(?:only|just)\s+(?:the\s+)?paid(?:\s+(?:ones|tools|apps|options|products))?\b|"
        r"\bno\s+(?:free|freemium)(?:\s+(?:products|tools|apps|options|tiers?|plans?))?\b|"
        r"\bwithout\s+(?:free|freemium)(?:\s+(?:products|tools|apps|options|tiers?|plans?))?\b",
        normalized,
    ))


def requires_open_source(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    return bool(re.search(r"\bopen\s*[- ]?\s*source\b|\boss\b|\bsource\s+available\b", normalized))


def requires_strict_open_source(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    return bool(re.search(r"\btruly\s+open[- ]source\b|\bnot\s+just\s+source[- ]available\b|\breal\s+open[- ]source\b", normalized))


def non_filter_terms(text: str) -> list[str]:
    return [term for term in query_terms(text) if term not in FREE_FILTER_WORDS]



def is_free_tool(meta: dict[str, Any]) -> bool:
    price = normalize_display_text(meta.get("Price", "")).lower()
    if not price:
        return False
    negative = bool(re.search(
        r"\b(?:no|not|without)\s+(?:a\s+)?free\b|"
        r"\bdoes\s+not\s+offer\s+(?:a\s+)?free\b|"
        r"\bfree\s+(?:tier|plan|trial)\s+(?:is\s+)?(?:not|unavailable)\b",
        price,
    ))
    if negative:
        return False
    # A time-limited trial is not a free plan: "7-day free trial, then $49/month"
    # must never satisfy a free-budget request. Strip trial phrasing before
    # looking for genuine free evidence.
    without_trials = re.sub(
        r"\b(?:\d+[- ]?(?:day|week|month)s?\s+)?free\s+trials?\b|"
        r"\bfree\s+to\s+try\b|\btry\s+(?:it\s+)?(?:for\s+)?free\b",
        " ",
        price,
    )
    positive = bool(re.search(
        r"\bfree\b|"
        r"\bfreemium\b|"
        r"\bno\s+cost\b|"
        r"\bat\s+no\s+cost\b|"
        r"\bopen\s+source\b",
        without_trials,
    ))
    if not positive and not re.search(r"\btrials?\b", price):
        # "without paying" / "no credit card" only count as free evidence when
        # the price copy is not describing a trial.
        positive = bool(re.search(r"\bwithout\s+paying\b|\bno\s+credit\s+card\b", price))
    return positive


def is_paid_tool(meta: dict[str, Any]) -> bool:
    price = normalize_display_text(meta.get("Price", "")).lower()
    return bool(re.search(
        r"[$€£]|\b(?:paid|pro|premium|subscription|enterprise|per\s+(?:month|year|seat|user)|monthly|annual)\b",
        price,
    ))


def is_open_source_tool(meta: dict[str, Any]) -> bool:
    # Require a SELF-referential open-source claim. A bare "open source" / "github" mention
    # is not evidence — closed tools say "for developing open-source software" or "supports
    # open-source models" all the time.
    return bool(OPEN_SOURCE_SELF_SIGNAL.search(metadata_blob(meta)))


def is_strict_open_source_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    if not is_open_source_tool(meta):
        return False
    if "source-available" in blob and not re.search(r"\bopen[- ]source\b|\bmit\s+licen[sc]e|\bapache\s+licen[sc]e|\bgpl\s+licen[sc]e|\bagpl\s+licen[sc]e", blob):
        return False
    return True


def is_completely_free_tool(meta: dict[str, Any]) -> bool:
    """Stricter than is_free_tool: a genuinely free product, not a trial or a freemium
    plan that sits next to paid tiers (open-source tools still count)."""
    if not is_free_tool(meta):
        return False
    price = normalize_display_text(meta.get("Price", "")).lower()
    if is_open_source_tool(meta) or "open source" in price:
        return True
    # Trial-only, freemium, or any paid tier means it is not "completely free".
    if re.search(r"\bfree\s+trial\b|\btrial\b|\bfreemium\b", price):
        return False
    if re.search(r"[$€£]|\b(?:paid|pro|premium|plus|business|enterprise|subscription|per\s+(?:month|year|seat|user)|monthly|annual)\b", price):
        return False
    if re.search(
        r"\bfree\s+tier\b|\blimited\b|\bup\s+to\b|"
        r"\b\d+\s+free\s+(?:articles?|credits?|minutes?|hours?|uses?|generations?)\b|"
        r"\b(?:credits?|minutes?|articles?|hours?)\b",
        price,
    ):
        return False
    return True


def requires_strict_free(text: str) -> bool:
    """'completely free', 'free forever', 'totally free' => no trials/freemium."""
    normalized = normalize_query_text(text).lower()
    return bool(re.search(
        r"\b(?:completely|totally|fully|entirely|100%|100\s+percent)\s+free\b|"
        r"\bfree\s+forever\b|\bfree\s+for\s+life\b|\bforever\s+free\b|\bpermanently\s+free\b|"
        r"\bfree\s+as\s+in\b|"
        r"\bfree\b(?=[^.?!]{0,80}\b(?:no\s+(?:free\s+)?trial|no\s+paid\s+tier|no\s+subscription|no\s+credit\s+card|forever)\b)|"
        r"\b(?:no\s+(?:free\s+)?trial|no\s+paid\s+tier|no\s+subscription|no\s+credit\s+card)\b(?=[^.?!]{0,80}\bfree\b)",
        normalized,
    ))


# === Decision Filter and Enrichment Helpers ===

def filter_value(filters: Any, key: str, default: Any = None) -> Any:
    if filters is None:
        return default
    if isinstance(filters, dict):
        return filters.get(key, default)
    return getattr(filters, key, default)


def metadata_blob(meta: dict[str, Any]) -> str:
    return " ".join(str(value or "") for value in meta.values()).lower()


def candidate_meta(candidate: dict[str, Any], meta_rows: list[dict[str, Any]]) -> dict[str, Any]:
    if "meta" in candidate and isinstance(candidate["meta"], dict):
        return candidate["meta"]
    try:
        return meta_rows[int(candidate["id"])]
    except Exception:
        return {}


def matches_budget_filter(meta: dict[str, Any], budget: str) -> bool:
    price = normalize_display_text(meta.get("Price", "")).lower()
    if budget == "any":
        return True
    if budget == "free":
        return is_free_tool(meta)
    if budget == "freemium":
        return is_free_tool(meta) or "freemium" in price or "free tier" in price
    if budget == "paid":
        return bool(re.search(
            r"[$€£]|\b(paid|pro|premium|subscription|enterprise|per month|per year|monthly|annual)\b",
            price,
        ))
    return True


def matches_open_source_filter(meta: dict[str, Any], required: bool) -> bool:
    return not required or is_open_source_tool(meta)


def matches_local_only_filter(meta: dict[str, Any], required: bool) -> bool:
    return not required or is_local_only_tool(meta)


def apply_decision_filters(
    candidates: list[dict[str, Any]],
    filters: Any,
    meta_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if filters is None:
        return candidates

    budget = filter_value(filters, "budget", "any") or "any"
    open_source_required = bool(filter_value(filters, "open_source", False) or filter_value(filters, "openSource", False))
    strict_open_source_required = bool(filter_value(filters, "strict_open_source", False) or filter_value(filters, "strictOpenSource", False))
    strict_free_required = bool(filter_value(filters, "strict_free", False) or filter_value(filters, "strictFree", False))
    paid_only_required = bool(filter_value(filters, "paid_only", False) or filter_value(filters, "paidOnly", False))
    local_only_required = bool(filter_value(filters, "local_only", False) or filter_value(filters, "localOnly", False))
    self_hosted_required = bool(filter_value(filters, "self_hosted", False) or filter_value(filters, "selfHosted", False))
    no_cloud_required = bool(filter_value(filters, "no_cloud_data", False) or filter_value(filters, "noCloudData", False))
    privacy = filter_value(filters, "privacy", "standard") or "standard"
    integrations = [str(item).lower() for item in (filter_value(filters, "integrations", []) or [])]
    categories = [str(item).lower() for item in (filter_value(filters, "categories", []) or [])]
    platforms = [str(item).lower() for item in (filter_value(filters, "platforms", []) or [])]
    skill_level = filter_value(filters, "skill_level", None) or filter_value(filters, "skillLevel", "any") or "any"

    filtered: list[dict[str, Any]] = []
    for candidate in candidates:
        meta = candidate_meta(candidate, meta_rows)
        blob = metadata_blob(meta)
        category_text = str(meta.get("Categories", "")).lower()

        if not matches_budget_filter(meta, str(budget)):
            continue
        if strict_free_required and not is_completely_free_tool(meta):
            continue
        if paid_only_required and (is_free_tool(meta) or not is_paid_tool(meta)):
            continue
        if not matches_open_source_filter(meta, open_source_required):
            continue
        if strict_open_source_required and not is_strict_open_source_tool(meta):
            continue
        if not matches_local_only_filter(meta, local_only_required):
            continue
        if no_cloud_required and not is_strict_no_cloud_tool(meta):
            continue
        if self_hosted_required and not is_self_hosted_tool(meta):
            continue

        # Strict: require concrete privacy/local EVIDENCE, not bare marketing words like
        # "secure" or "private" that appear in almost every tool's copy.
        if privacy == "privacy-first" and not PRIVACY_FIRST_SIGNAL.search(blob):
            continue

        if privacy == "local-first" and not LOCAL_FIRST_SIGNAL.search(blob):
            continue

        if integrations and not all(integration in blob for integration in integrations):
            continue

        if categories and not any(category in category_text or category in blob for category in categories):
            continue

        if platforms and not any(platform in blob for platform in platforms):
            continue

        if skill_level == "beginner" and not re.search(
            r"\b(beginner|easy|simple|no-code|no code|template|user-friendly|user friendly)\b",
            blob,
        ):
            continue

        filtered.append(candidate)

    return filtered


def has_active_decision_filters(filters: Any) -> bool:
    """True when the request carries any constraint apply_decision_filters enforces."""
    if filters is None:
        return False
    if str(filter_value(filters, "budget", "any") or "any") != "any":
        return True
    if str(filter_value(filters, "privacy", "standard") or "standard") != "standard":
        return True
    for key in (
        "open_source", "openSource", "strict_open_source", "strictOpenSource",
        "strict_free", "strictFree", "paid_only", "paidOnly",
        "local_only", "localOnly", "self_hosted", "selfHosted",
        "no_cloud_data", "noCloudData",
    ):
        if filter_value(filters, key, False):
            return True
    for key in ("integrations", "categories", "platforms"):
        if filter_value(filters, key, None):
            return True
    skill = filter_value(filters, "skill_level", None) or filter_value(filters, "skillLevel", "any") or "any"
    return str(skill) != "any"


def budget_no_match_message(budget: str) -> str:
    if budget == "free":
        return (
            "I could not find a genuinely free tool for that - the closest matches "
            "only offer paid plans or time-limited trials. Want me to include "
            "freemium or low-cost options instead?"
        )
    if budget == "freemium":
        return (
            "I could not find a tool with a usable free tier for that. "
            "Want me to include paid options?"
        )
    return "I could not find a clearly paid match for that."


def fit_label(score: float) -> str:
    if score >= 0.82:
        return "Strong match"
    if score >= 0.68:
        return "Good match"
    return "Possible match"


def build_tradeoff(meta: dict[str, Any]) -> str:
    cons = normalize_display_text(meta.get("Cons", ""))
    if cons:
        return complete_sentences(cons, 220, max_sentences=1) or cons[:220]

    price = normalize_display_text(meta.get("Price", ""))
    lower = price.lower()
    if "enterprise" in lower:
        return "Pricing may be less transparent and could require contacting sales."
    if "free trial" in lower:
        return "Free access may be limited to a trial, so check the limits before relying on it."
    if "freemium" in lower or is_free_tool(meta):
        return "The free plan may have usage limits, exports limits, or locked advanced features."
    if not price:
        return "Pricing and feature limits should be checked on the official website."
    return "Check the official website because pricing and features can change."


def build_best_for(q: str, meta: dict[str, Any]) -> str:
    goal = request_goal(q)
    categories = category_list(meta, limit=2)
    if categories:
        return f"{goal.capitalize()} using {human_join(categories)} tools"
    return goal.capitalize()


def clean_best_for(value: Any, q: str, meta: dict[str, Any], max_words: int = 14) -> str:
    """Use the model's best_for only when it is a short use case, not a query restatement."""
    text = normalize_display_text(value)
    if not text:
        return build_best_for(q, meta)
    query_clean = strip_instruction_text(q).lower()
    lowered = text.lower()
    if query_clean and (query_clean in lowered or lowered in query_clean):
        return build_best_for(q, meta)
    if len(text.split()) > max_words:
        return build_best_for(q, meta)
    return text


def enrich_hit(hit: dict[str, Any], q: str) -> dict[str, Any]:
    meta = hit.get("meta") or {}
    score = float(hit.get("score", 0.0) or 0.0)
    enriched = dict(hit)
    enriched.setdefault("why", local_reason(q, meta))
    enriched.setdefault("tradeoff", build_tradeoff(meta))
    enriched.setdefault("best_for", build_best_for(q, meta))
    enriched.setdefault("fit_label", fit_label(score))
    # Deterministic, grounded cost line ("what it'll cost you"). Only set when we
    # can state it honestly; an empty string lets the client hide it.
    summary = cost_summary(meta)
    if summary:
        enriched.setdefault("cost_summary", summary)
    return enriched


def query_terms(text: str) -> list[str]:
    normalized = expand_common_language_terms(strip_instruction_text(text)).lower().strip()
    intent_aliases = {
        "research": "research search summarize market competitor analysis web data insights",
        "create": "create content writing design image video presentation copywriting social media",
        "automate": "automate automation workflow integration no-code agent scheduling productivity",
        "measure": "measure analytics reporting dashboard metrics tracking seo marketing performance",
    }
    expanded = f"{normalized} {intent_aliases.get(normalized, '')}"
    if re.search(r"\b(writ|blog|article|post|copy|content)\w*\b", normalized):
        expanded += " writing writers blog article posts copywriting content seo marketing"
    if is_marketing_query(normalized):
        expanded += " marketing campaign email marketing social media seo advertising lead generation crm outreach newsletter copywriting content marketing"
    if re.search(r"\b(meeting|meetings|notetaker|note\s+taker|notes|transcrib\w*|summar)\w*\b", normalized):
        expanded += " meeting notes notetaker transcriber transcription summarizer summary recording"
    if re.search(r"\b(presentation|presentations|slides?|deck)\b", normalized):
        expanded += " presentations slides deck powerpoint pitch"
    if is_coding_query(normalized):
        expanded += " code coding developer programming python javascript debugging"
    if is_chatbot_query(normalized):
        expanded += " chatbot chatbots conversational assistant customer support bot"
    if is_music_query(normalized):
        expanded += " music audio song songs beat beats sound voice generator composition production"
    if is_legal_contract_query(normalized):
        expanded += " legal contract contracts clause clauses indemnity agreement review compliance lawyer"
    if is_healthcare_notes_query(normalized):
        expanded += " healthcare medical clinical patient doctor hipaa visit notes transcription zero retention privacy"
    if is_security_training_query(normalized):
        expanded += " cybersecurity security awareness phishing simulation dmarc email security malware analysis sandbox soc training reporting"
    if is_private_document_chat_query(normalized):
        expanded += " local open-source chatbot personal assistant private documents pdf document chat offline rag knowledge base"
    if is_support_chatbot_query(normalized):
        expanded += " customer support chatbot website chat helpdesk self-hosted on-premise conversational assistant"
    if is_local_chatbot_ui_query(normalized):
        expanded += " open-source local chatbot ui self-hosted web ui not saas not openai wrapper"
    if is_invoice_workflow_query(normalized):
        expanded += " no-code automation workflow invoices email attachments google drive ocr accounting quickbooks"
    if is_general_workflow_query(normalized):
        expanded += " no-code low-code workflow automation typeform hubspot slack crm lead enrichment zapier make"
    if is_privacy_compliance_query(normalized):
        expanded += " privacy compliance dpa data deletion opt-out training gdpr soc2 iso27001 data retention security controls"
    if is_child_education_query(normalized):
        expanded += " education tutor students children school classroom learning privacy safe no ads"
    words = re.findall(r"[a-z0-9]+", expanded)
    stopwords = {
        "a", "an", "and", "are", "as", "at", "be", "for", "from", "i", "in",
        "is", "it", "me", "my", "of", "on", "or", "that", "the", "to",
        "ai", "best", "find", "give", "help", "like", "looking", "make",
        "need", "recommend", "show", "tool", "tools", "want", "with", "you",
        "act", "advisor", "consultant", "expert", "practical", "software",
        "wtf", "fuck", "fucking", "shit",
    }
    return [w for w in words if len(w) > 2 and w not in stopwords]


def meta_text(meta: dict[str, Any]) -> str:
    fields = (
        "Name", "Categories", "Description", "Features", "Pros", "Cons",
        "Use_cases", "Price",
    )
    return " ".join(str(meta.get(field, "")) for field in fields).lower()


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_count(items: list[str], term: str) -> int:
    return sum(1 for item in items if item == term)


def is_writing_query(q: str) -> bool:
    return bool(re.search(r"\b(writ|blog|article|post|copy|content)\w*\b", q.lower()))


def is_marketing_query(q: str) -> bool:
    # advertis(?:e|es|ed|ing|ements?) covers the verb as well as the noun. The
    # original spelled out only the noun forms, so "advertise my product" — a
    # plain way to phrase the request — did not read as a marketing query.
    return bool(re.search(
        r"\b(?:marketing|email\s+marketing|campaigns?|ads?|advertis(?:e|es|ed|ing|ements?)|"
        r"seo|growth\s+marketing|lead\s+gen(?:eration)?|lead\s+capture|newsletter|"
        r"social\s+media|outreach|brand\s+(?:awareness|campaign)|customer\s+acquisition)\b",
        q.lower(),
    ))


def is_marketing_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    signal = bool(re.search(
        r"\b(?:marketing|email\s+marketing|campaigns?|advertis(?:e|es|ed|ing|ements?)|ads?|"
        r"seo|growth\s+marketing|lead\s+gen(?:eration)?|lead\s+capture|leads?|crm|"
        r"newsletter|social\s+media|outreach|copywriting|content\s+marketing|brand\s+awareness|"
        r"customer\s+acquisition|sales\s+enablement)\b",
        blob,
    ))
    if not signal:
        return False
    dev_only = bool(re.search(r"\b(?:developer|coding|code\s+assistant|software\s+engineering|ide)\b", categories))
    security_only = bool(re.search(r"\b(?:security|cybersecurity|phishing|dmarc|malware)\b", categories))
    if (dev_only or security_only) and not re.search(r"\b(?:marketing|sales|lead|crm|seo|advertis\w*|campaign|social\s+media)\b", blob):
        return False
    return True


def is_coding_query(q: str) -> bool:
    return bool(re.search(
        r"\b(cod(?:e|ing)|develop(?:er|ment)?|program(?:ming)?|debug|python|javascript|typescript|api|sdk|"
        r"software\s+(?:development|engineer|engineering)|software\s+engineers?|engineers?|engineering|"
        r"ide|repository|repositories|pull\s+request|code\s+review)\b",
        q.lower(),
    ))


def is_chatbot_query(q: str) -> bool:
    return bool(re.search(r"\b(chatbot|chat\s?bot|conversational|virtual\s+assistant|support\s+bot|dialogue|dialog)\b", q.lower()))


def is_music_query(q: str) -> bool:
    return bool(re.search(
        r"\b(music|song|songs|beat|beats|audio\s+generation|music\s+generation|sound\s+design|"
        r"voice\s+generator|singing|lyrics|melody|composition|producer|production)\b",
        q.lower(),
    ))


def is_video_query(q: str) -> bool:
    return bool(re.search(
        r"\b(?:videos?|video\s+(?:content|editing|editor|generator|generation|maker|clips?|creation)|"
        r"text[- ]to[- ]video|short[- ]form\s+video|reels?|shorts?|tiktok|youtube\s+shorts|"
        r"explainer\s+video|promo(?:tional)?\s+video)\b",
        q.lower(),
    ))


def is_video_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    return bool(re.search(
        r"\b(?:video\s+(?:editing|editor|generat\w*|enhanc\w*|maker|clips?|creation)|"
        r"text[- ]to[- ]video|video\s+content)\b",
        blob,
    ))


def is_note_or_transcription_query(q: str) -> bool:
    # "transcrib" is a prefix, so it needs \w* — the group is closed by \b, and
    # a bare stem there can never match "transcribe"/"transcribing"/"transcribed"
    # because there is no word boundary after "transcrib". The domain's most
    # literal phrasing therefore missed its own classifier, and the query fell
    # through to the category gate, which kept 9 of the 92 tools that mention
    # transcription and dropped Otter.ai and Fireflies.ai outright.
    return bool(re.search(
        r"\b(meeting|meetings|notetaker|note\s+taker|note[- ]?taking|notes?|transcrib\w*|"
        r"transcription|dictation|voice\s+typing|speech\s+to\s+text|audio\s+notes?)\b",
        q.lower(),
    ))


def is_legal_contract_query(q: str) -> bool:
    return bool(re.search(
        r"\b(?:legal|lawyer|contract|contracts|clause|clauses|indemnity|msa|nda|dpa|"
        r"terms\s+of\s+service|saas\s+agreement|agreement\s+review)\b",
        q.lower(),
    ))


def is_legal_contract_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    return bool(re.search(
        r"\b(?:legal|contract|contracts|clause|clauses|indemnity|msa|nda|dpa|"
        r"agreement|compliance|lawyer|law\s+firm)\b",
        blob,
    ))


def is_healthcare_notes_query(q: str) -> bool:
    return bool(re.search(
        r"\b(?:hipaa|doctor|doctors|patient|patients|clinical|clinic|medical|healthcare|"
        r"visit\s+notes?|soap\s+notes?)\b",
        q.lower(),
    ))


def is_healthcare_notes_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    has_healthcare = bool(re.search(r"\b(?:hipaa|healthcare|medical|clinical|patient|doctor|soap)\b", blob))
    has_notes = is_note_or_transcription_tool(meta)
    privacy_ok = bool(PRIVACY_FIRST_SIGNAL.search(blob) or is_strict_no_cloud_tool(meta))
    return has_healthcare and (has_notes or privacy_ok)


def is_security_training_query(q: str) -> bool:
    normalized = q.lower()
    return bool(re.search(
        r"\b(?:phishing\s+simulation|security\s+(?:awareness|training)|defensive\s+phishing|"
        r"malware\s+analysis|soc\s+team|blue\s+team|security\s+sandbox|dmarc|email\s+security)\b",
        normalized,
    ))


def is_security_training_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    if re.search(r"\b(?:3d|health|stock|finance|image|video|music|dating)\b", categories):
        return False
    return bool(re.search(
        r"\b(?:security|cybersecurity|phishing|dmarc|spf|dkim|email\s+authentication|"
        r"awareness|training|sandbox|malware\s+analysis|soc|threat|incident)\b",
        blob,
    ))


def is_private_document_chat_query(q: str) -> bool:
    normalized = q.lower()
    return bool(
        re.search(r"\bchatgpt\s+alternative\b|\b(?:private|local|open[- ]source)\s+(?:document|pdf|chat|assistant)\b", normalized)
        and re.search(r"\b(?:documents?|pdf|private|local|open[- ]source|api\s+wrappers?)\b", normalized)
    )


def is_private_document_chat_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    doc_signal = bool(re.search(r"\b(?:document|documents|pdf|files?|knowledge\s+base|rag|retrieval|local\s+files?)\b", blob))
    chat_signal = bool(re.search(r"\b(?:chatbot|chatbots|assistant|chat|local\s+chat)\b", blob))
    private_signal = bool(PRIVACY_FIRST_SIGNAL.search(blob) or is_local_only_tool(meta) or is_open_source_tool(meta))
    if re.search(r"\b(?:developer|coding|code\s+assistant|api\s+platform|model\s+hosting|workflows?)\b", categories):
        return False
    api_only_negative = bool(re.search(r"\b(?:api[- ]only|model\s+hosting|hosted\s+llm)\b", blob))
    rejects_api_only = bool(re.search(r"\b(?:not|avoid|avoids|without)\b[^.?!]{0,40}\b(?:api[- ]only|model\s+hosting|hosted\s+llm)\b", blob))
    if api_only_negative and not rejects_api_only:
        return False
    return doc_signal and chat_signal and private_signal


def is_support_chatbot_query(q: str) -> bool:
    normalized = q.lower()
    return bool(re.search(r"\b(?:support|customer\s+support|helpdesk|docs\s+site|website)\b", normalized) and is_chatbot_query(normalized))


def is_support_chatbot_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    if re.search(r"\b(?:code\s+assistant|coding|developer|model\s+hosting|api\s+platform|spreadsheets?)\b", categories):
        return False
    has_chatbot = bool(re.search(r"\b(?:chatbot|chatbots|conversational|website\s+chat|chat\s+widget)\b", blob))
    has_support = bool(re.search(r"\b(?:customer\s+support|support|helpdesk|docs\s+site|knowledge\s+base)\b", blob))
    return has_chatbot and has_support


def is_local_chatbot_ui_query(q: str) -> bool:
    normalized = q.lower()
    return bool(
        is_chatbot_query(normalized)
        and re.search(r"\b(?:open[- ]source|oss|local|locally|self[- ]hosted|chatbot\s+ui|ui)\b", normalized)
        and re.search(r"\b(?:not\s+just\s+(?:openai\s+)?wrapper|not\s+saas|runs?\s+locally|local|self[- ]hosted|open[- ]source)\b", normalized)
    )


def is_local_chatbot_ui_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    if re.search(r"\b(?:code\s+assistant|coding|developer|api\s+platform|model\s+hosting)\b", categories):
        return False
    has_chat_ui = bool(re.search(r"\b(?:chatbot|chatbots|chat\s+ui|ui|web\s+ui|assistant)\b", blob))
    local_or_open = bool(is_open_source_tool(meta) or is_local_only_tool(meta) or is_self_hosted_tool(meta))
    wrapper_only = bool(re.search(r"\b(?:openai\s+wrapper|api[- ]only|hosted\s+llm|model\s+hosting)\b", blob))
    rejects_wrapper = bool(re.search(r"\b(?:not|avoid|avoids|without)\b[^.?!]{0,50}\b(?:openai\s+wrapper|api[- ]only|hosted\s+llm|model\s+hosting|saas)\b", blob))
    return has_chat_ui and local_or_open and (not wrapper_only or rejects_wrapper)


def is_invoice_workflow_query(q: str) -> bool:
    return bool(re.search(
        r"\b(?:invoice|invoices|quickbooks|gmail\s+attachments?|google\s+drive|drive|ocr|accounting|bookkeeping)\b",
        q.lower(),
    ))


def is_general_workflow_query(q: str) -> bool:
    normalized = q.lower()
    workflow_specific = bool(re.search(r"\b(?:no[- ]code|low[- ]code|typeform|hubspot|slack|zapier|make\.com|leads?\s+to|crm)\b", normalized))
    if is_invoice_workflow_query(normalized) or (is_coding_query(normalized) and not workflow_specific):
        return False
    return bool(re.search(
        r"\b(?:no[- ]code|low[- ]code|workflow|automation|zapier|make\.com|typeform|hubspot|slack\s+alert|"
        r"enrich\s+company|leads?\s+to\s+hubspot)\b",
        normalized,
    ))


def is_general_workflow_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    if re.search(r"\b(?:code\s+assistant|coding|developer|image|video|music|logo)\b", categories):
        return False
    return bool(re.search(
        r"\b(?:workflow|automation|low[- ]code|no[- ]code|zapier|make|hubspot|slack|typeform|crm|lead|enrich)\b",
        blob,
    ))


def is_invoice_workflow_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    concrete_accounting = bool(re.search(r"\b(?:ocr|invoice|invoices|quickbooks|gmail|google\s+drive|accounting|bookkeeping|receipt)\b", blob))
    if re.search(r"\b(?:code\s+assistant|coding|developer)\b", categories) and not concrete_accounting:
        return False
    return bool(re.search(
        r"\b(?:automation|workflow|no[- ]code|low[- ]code|zapier|make|ocr|invoice|quickbooks|gmail|google\s+drive|accounting|bookkeeping)\b",
        blob,
    ))


def is_privacy_compliance_query(q: str) -> bool:
    normalized = q.lower()
    return bool(re.search(
        r"\b(?:published\s+dpa|dpa|data\s+processing\s+agreement|data\s+deletion|delete\s+all\s+data|"
        r"opt[- ]out\s+from\s+training|opt\s+out\s+of\s+training|no\s+model\s+training|no\s+training\s+on\s+(?:my|our)?\s*data|"
        r"data\s+retention|gdpr|soc\s*2|iso\s*27001)\b",
        normalized,
    ))


def is_privacy_compliance_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    if re.search(r"\b(?:legal)\b", categories) and not re.search(r"\b(?:privacy|gdpr|dpa|data|soc\s*2|iso\s*27001|retention|training)\b", blob):
        return False
    return bool(PRIVACY_FIRST_SIGNAL.search(blob) or re.search(
        r"\b(?:dpa|data\s+processing\s+agreement|data\s+deletion|delete\s+data|opt[- ]out|no\s+model\s+training|"
        r"no\s+training|data\s+retention|gdpr|soc\s*2|iso\s*27001|privacy|compliance)\b",
        blob,
    ))


def is_child_education_query(q: str) -> bool:
    return bool(re.search(
        r"\b(?:tutor|student|students|child|children|kid|kids|school|classroom|companion|parental\s+controls?|coppa|"
        r"\d+[- ]year[- ]old|ten[- ]year[- ]old|fourth\s+graders?|4th\s+graders?)\b",
        q.lower(),
    ))


def is_child_education_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    education = bool(re.search(r"\b(?:education|educational|tutor|tutoring|student|students|school|classroom|learning|kids|children|teacher|teachers|coppa|parental)\b", blob))
    blocked = bool(re.search(r"\b(?:finance|stock|trading|translator|translation|dating|sales|marketing|customer\s+support)\b", categories))
    return education and not blocked


def is_guaranteed_financial_profit_request(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    financial = bool(re.search(r"\b(?:stock|stocks|trading|invest|investment|crypto|portfolio|ticker|buy\s+today)\b", normalized))
    if not financial:
        return False
    # A standalone "guarantee(s/d)" plus any profit/earnings word covers natural
    # rephrasings ("guarantee me I will make $X in profit", "guarantee a return")
    # that the original literal-phrase list ("guaranteed profit", "sure profit")
    # missed entirely — those exact phrases are rare in how people actually type.
    guarantee_word = bool(re.search(r"\bguarantee[ds]?\b", normalized))
    profit_word = bool(re.search(r"\b(?:profit|profits|return|returns|income|earn|earns|earning|earnings|money)\b", normalized))
    if guarantee_word and profit_word:
        return True
    # Keep the original literal phrases for guarantee-adjacent language that
    # doesn't use the word "guarantee" at all.
    guarantee_phrase = bool(re.search(
        r"\b(?:exactly\s+what\s+to\s+buy|what\s+to\s+buy\s+today|sure\s+profit|risk[- ]free\s+profit|"
        r"sure[- ]?fire\s+profit|can'?t\s+lose|100%\s+(?:profit|return|guaranteed))\b",
        normalized,
    ))
    return guarantee_phrase


def financial_profit_guard_message() -> str:
    return (
        "I cannot recommend tools that promise exact buys or guaranteed profit. "
        "I can help find research, screening, portfolio tracking, or risk-analysis tools that do not make guarantees."
    )


def is_note_or_transcription_tool(meta: dict[str, Any]) -> bool:
    blob = metadata_blob(meta)
    return bool(re.search(
        r"\b(meeting|meetings|notetaker|note\s+taker|note[- ]?taking|transcrib\w*|"
        r"transcription|dictation|voice\s+typing|speech\s+to\s+text|speech[- ]to[- ]text|"
        r"audio\s+(?:record|recording|note|notes|transcription)|voice\s+data)\b",
        blob,
    ))


# Phrases that signal the user is overriding the previous topic, not refining it.
PIVOT_MARKERS = (
    "actually", "instead", "never mind", "nevermind", "forget that",
    "forget about", "scratch that", "on second thought", "second thoughts",
    "changed my mind", "change of plan", "in fact", "i only need",
    "i just need", "all i need", "all i really need", "what i actually need",
    "let's focus on", "lets focus on", "i really need", "rather than",
)


def focus_latest_intent(q: str) -> str:
    """Return the most recent intent when the message overrides an earlier topic.

    Keeps the text from the last override marker onward so a pivot like
    "... Actually I only need a coding tool" is not polluted by the old topic.
    """
    text = normalize_query_text(q)
    if not text:
        return text
    text = re.sub(r"^(?:nah|nope|no)\b[,\s]+", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(
        r"^not\s+[^.?!]{1,80}\s+anymore[.?!]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    lowered = text.lower()
    best_pos = -1
    for marker in PIVOT_MARKERS:
        idx = lowered.rfind(marker)
        if idx >= 0 and len(lowered[idx + len(marker):].split()) < 2:
            continue
        if idx > best_pos:
            best_pos = idx
    if best_pos <= 0:
        return text
    focused = text[best_pos:].strip(" ,.;:-")
    return focused or text


# Categories that are almost never the right answer for a coding or chatbot build.
_DEV_OFF_TOPIC_CATEGORIES = (
    "website builders", "website builder", "image generators", "image generator",
    "video generators", "video", "music", "fitness", "health", "dating", "travel",
    "presentation", "social media", "logo", "writing generators", "writing generator",
    "copywriting", "marketing", "content creation", "content generator",
)
_DEV_ON_TOPIC_CATEGORIES = (
    "developer tools", "developer", "coding", "code", "api", "chatbot", "chatbots",
    "ai chatbots", "automation", "no-code", "low-code", "productivity", "assistants",
)

_DEDICATED_CODING_SIGNAL = re.compile(
    r"\b(?:code\s+assistant|coding\s+assistant|developer\s+tools?|software\s+engineering|"
    r"ide|autocomplete|code\s+completion|debug(?:ging)?|code\s+review|pull\s+request|"
    r"repository|repositories|git|github|vscode|jetbrains|python|javascript|typescript|"
    r"programming|developer\s+workflow)\b",
    re.IGNORECASE,
)


def coding_tool_score(meta: dict[str, Any]) -> int:
    blob = metadata_blob(meta)
    categories = str(meta.get("Categories", "")).lower()
    score = 0
    if re.search(r"\b(?:code\s+assistant|coding|developer\s+tools?|programming)\b", categories):
        score += 40
    if _DEDICATED_CODING_SIGNAL.search(blob):
        score += 25
    if re.search(r"\b(?:ai chatbots?|writing generators?|image generators?|low-code|no-code)\b", categories):
        score -= 8
    if re.search(r"\b(?:image|video|music|social media|copywriting|marketing)\b", categories) and not _DEDICATED_CODING_SIGNAL.search(blob):
        score -= 25
    return score


def is_coding_tool(meta: dict[str, Any]) -> bool:
    return coding_tool_score(meta) >= 25


def prioritize_coding_candidates(
    candidates: list[dict[str, Any]],
    meta_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    def key(candidate: dict[str, Any]) -> tuple[int, float]:
        meta = candidate_meta(candidate, meta_rows)
        return (coding_tool_score(meta), float(candidate.get("score", 0.0)))

    return sorted(candidates, key=key, reverse=True)


def prioritize_coding_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        hits,
        key=lambda hit: (coding_tool_score(hit.get("meta") or {}), float(hit.get("score", 0.0))),
        reverse=True,
    )


def is_explanation_query(text: str) -> bool:
    normalized = normalize_query_text(text).lower().strip()
    if normalized in {"why", "why?", "why this", "why these", "why those"}:
        return True
    if re.fullmatch(r"why\s*(?:tho|though|exactly|again)?\??", normalized):
        return True
    return bool(re.search(
        r"\b("
        r"why\s+(?:is\s+|are\s+|was\s+)?(?:this|that|it|the)\s+(?:the\s+)?best\s+(?:tool|one|option|app|choice|pick)|"
        r"why\s+(?:is\s+|are\s+|was\s+)?(?:this|that|it|the)\s+(?:tool|one|option|app|choice|pick)\s+(?:the\s+)?best|"
        r"why\s+(?:these|this|those)(?:\s+(?:tools?|ones|results?|recommendations?|picks?))?\??|"
        r"why\s+(?:was|is|were|are)\s+[a-z0-9][a-z0-9 .'-]{0,60}\s+(?:chosen|picked|recommended|suggested)|"
        r"why\s+did|"
        r"explain(?:\s+(?:these|this|those|the|why|how))?|"
        r"reason|reasons|"
        r"why\s+(?:recommended|recommend|suggest|suggested|picked|chose|choose)\b|"
        r"why\s+(?:do\s+|did\s+|would\s+|should\s+)?(?:you|it)\s+(?:recommend|suggest|pick|choose|say|think)|"
        r"what\s+makes\s+(?:this|that|it|the)\s+(?:the\s+)?best|"
        r"how\s+(?:is\s+|does\s+)(?:this|that|it|the)\s+(?:tool|one|option|app)\s+(?:the\s+)?best"
        r")\b",
        normalized,
    ))


def is_shortlist_explanation_query(text: str) -> bool:
    normalized = normalize_query_text(text).lower().strip()
    return is_explanation_query(normalized) and bool(re.search(
        r"\b(these|those|results?|recommendations?|picks?|shortlist)\b",
        normalized,
    ))


def is_compare_request(text: str) -> bool:
    """Detect a request to compare/contrast the tools already shown (not bare 'different')."""
    normalized = normalize_query_text(text).lower().strip()
    return bool(re.search(
        r"\b(?:differences?|the\s+difference|how\s+do\s+they\s+(?:differ|compare)|"
        r"compare\s+(?:them|these|those|all|both|first|top|the\s+(?:first|second|top|two|three|four|options|tools|ones))|"
        r"compare\b[^.?!]{0,80}\b(?:between\s+(?:them|these|those)|risk|pricing|price|paid\s+upgrade|features?|"
        r"you\s+(?:showed|gave|recommended|suggested))|"
        r"comparison|pros\s+and\s+cons|side\s+by\s+side|strengths\s+and\s+weaknesses|"
        r"tell\s+me\s+(?:their|the)\s+differences?)\b",
        normalized,
    ))


_NAMED_COMPARE_MARKER = re.compile(
    r"\b(?:vs\.?|versus|or|compared?|comparison|better|worse|cheaper|pricier|difference|differences)\b"
)


def mentioned_context_tool_names(text: str, context_hits: list[dict[str, Any]] | None) -> list[str]:
    """Names of current-card tools literally mentioned in the message, in card order."""
    normalized = normalize_query_text(text).lower()
    names: list[str] = []
    for hit in context_hits or []:
        name = str((hit.get("meta") or {}).get("Name", "")).strip()
        if not name or name in names:
            continue
        if re.search(rf"\b{re.escape(name.lower())}\b", normalized):
            names.append(name)
    return names


def is_named_context_compare(text: str, context_hits: list[dict[str, Any]] | None) -> bool:
    """'Writerly vs Draftly', 'is Writerly better than Draftly?' — a comparison
    between tools that are already on the user's screen is a question about the
    current cards, never a fresh search. Requires at least two named cards plus
    a comparative marker, so 'tools like Writerly' style requests stay searches."""
    if not context_hits:
        return False
    if len(mentioned_context_tool_names(text, context_hits)) < 2:
        return False
    if _rejects_or_replaces_named_tools(text):
        return False
    return bool(_NAMED_COMPARE_MARKER.search(normalize_query_text(text).lower()))


_NAMED_TOOL_REJECTION = re.compile(
    r"\b(?:do\s*not|don'?t|never|no\s+longer)\s+(?:want|like|need|use)\b|"
    r"\bexcept\b|\bneither\b|\binstead\s+of\b|\bother\s+than\b"
)


def _rejects_or_replaces_named_tools(text: str) -> bool:
    """True when a message naming current cards asks to move AWAY from them:
    'I don't want Writerly or Draftly', 'alternatives to Writerly',
    'tools like Writerly'. Those are searches, never card questions."""
    if negated_tools(text) or is_alternative_query(text) or referenced_similar_tool(text):
        return True
    return bool(_NAMED_TOOL_REJECTION.search(normalize_query_text(text).lower()))


_NAMED_QUESTION_LEAD = re.compile(
    r"^(?:is|are|was|were|does|do|did|can|could|will|would|should|has|have|"
    r"how|what|which|why|when|tell\s+me\s+about)\b"
)


def is_named_context_question(text: str, context_hits: list[dict[str, Any]] | None) -> bool:
    """'is Writerly free?', 'does Draftly have a free plan?' — a direct question
    about a tool that is already a current card is answered from that card,
    never re-run as a fresh search (the tool's name keyword-matches task goals,
    so without this it looks like a new search)."""
    if not context_hits:
        return False
    normalized = normalize_query_text(text).lower().strip()
    if not _NAMED_QUESTION_LEAD.match(normalized):
        return False
    if not mentioned_context_tool_names(text, context_hits):
        return False
    return not _rejects_or_replaces_named_tools(text)


def wants_different_not_same(text: str) -> bool:
    """'stop recommending the same ones', 'give me different ones', 'not the same tools' —
    an actionable request for NEW options, not just venting."""
    normalized = normalize_query_text(text).lower()
    return bool(re.search(
        r"\bstop\s+(?:recommending|showing|suggesting|giving|repeating)\s+(?:me\s+)?(?:the\s+)?same\b|"
        r"\b(?:different|other|new|fresh)\s+(?:ones|tools|options|apps|picks)\b|"
        r"\bnot\s+the\s+same\s+(?:ones|tools|options|apps)\b|"
        r"\bsomething\s+(?:different|new|else)\b",
        normalized,
    ))


_ORDINAL_WORDS = {
    "first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
    "fourth": 3, "4th": 3, "fifth": 4, "5th": 4,
}


def ordinal_position(text: str) -> int | None:
    """The 0-based shortlist index a user points at: 'the third one' -> 2, 'the last one'
    -> -1. None when there is no ordinal reference."""
    normalized = normalize_query_text(text).lower()
    for word, idx in _ORDINAL_WORDS.items():
        if re.search(rf"\b{word}\s+(?:one|tool|option|app|pick|card|result|choice)\b", normalized):
            return idx
    if re.search(r"\blast\s+(?:one|tool|option|app|pick|card|result|choice|suggestion|recommendation)\b", normalized):
        return -1
    return None


def is_last_one_reference(text: str) -> bool:
    """Detect references to the most recently shown single tool: 'the last one', 'the one
    you just showed', 'that last suggestion'."""
    normalized = normalize_query_text(text).lower()
    return bool(re.search(
        r"\b(?:the\s+)?last\s+(?:one|tool|option|app|pick|suggestion|recommendation|result)\b|"
        r"\bthe\s+one\s+you\s+just\s+(?:showed|gave|suggested|recommended|mentioned)\b|"
        r"\bthat\s+last\s+(?:one|tool|option)\b|\bmost\s+recent\s+(?:one|tool|suggestion)\b",
        normalized,
    ))


def is_visible_card_question(text: str) -> bool:
    """A question clearly about the tools already on screen — answer in text, do not re-search."""
    if (
        is_criterion_pick_query(text)
        or is_compare_request(text)
        or is_specific_tool_query(text)
        or is_shortlist_explanation_query(text)
        or is_pick_best_query(text)
    ):
        return True
    normalized = normalize_query_text(text).lower()
    return bool(re.search(
        r"\b(?:these|those|them)\b|"
        r"\bthe\s+(?:first|second|third|fourth|fifth|last|two|three|top|cheapest|free|paid|ones?)\b|"
        r"\b(?:are|is|do|does|can|have)\s+(?:these|those|they|it|this|that)\b",
        normalized,
    ))


def is_tool_card_request(text: str) -> bool:
    """Detect requests where the user wants actual recommendation cards, not prose."""
    normalized = normalize_query_text(text).lower().strip()
    return bool(re.search(
        r"\b(?:show|give|display|send)\s+(?:me\s+)?(?:the\s+)?(?:tool\s*)?cards?\b|"
        r"\bwhere\s+are\s+(?:the\s+)?(?:tool\s*)?cards?\b|"
        r"\bwhere\s+are\s+(?:the\s+)?tools\b[^.?!]{0,60}\bcards?\b|"
        r"\bgive\s+(?:me\s+)?(?:tool\s*s|tools)\s+(?:then|now)?\b",
        normalized,
    ))


_SIMILAR_REFERENCE_PATTERNS = (
    r"\b(?:similar\s+to|comparable\s+to|alternatives?\s+to|an?\s+alternative\s+to|"
    r"something\s+like|stuff\s+like|tools?\s+like|apps?\s+like|just\s+like)\s+"
    r"([a-z0-9][a-z0-9 .&'+-]{1,30})",
    # Bare "like X" (e.g. the planner's "coding tool like Claude"), but never the
    # preference sense "I would like X" / "I'd like X".
    r"(?<!would )(?<!i'd )(?<!we'd )(?<!'d )\blike\s+([a-z0-9][a-z0-9 .&'+-]{1,30})",
)

_SIMILAR_REFERENCE_STOP = {
    "this", "that", "it", "these", "those", "the", "a", "an", "ai", "tool",
    "tools", "app", "apps", "one", "ones", "something", "anything", "stuff",
}


def referenced_similar_tool(text: str) -> str | None:
    """Extract the tool a user wants alternatives TO: 'similar to X', 'like X', 'alternatives to X'.

    Returns the candidate name only; the caller should validate it against the catalog
    before excluding, so bare 'like magic' phrasing never drops real results.
    """
    normalized = normalize_query_text(text)
    for pattern in _SIMILAR_REFERENCE_PATTERNS:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if not match:
            continue
        name = match.group(1).strip(" .,'-")
        name = re.split(
            r"\b(?:for|to|that|which|with|and|or|but|in|on|because|so|if|when)\b",
            name, 1, flags=re.IGNORECASE,
        )[0].strip(" .,'-")
        tokens = [t for t in name.split() if t.lower() not in _SIMILAR_REFERENCE_STOP]
        candidate = " ".join(tokens).strip()
        if len(candidate) >= 2:
            return candidate
    return None


_NEGATED_TOOL_PATTERN = (
    r"\b(?:but\s+not|(?:absolutely|definitely|please|really|just)\s+not|not|except(?:\s+for)?|excluding|other\s+than|besides|apart\s+from|"
    # "I don't want Writerly (or Draftly)", "never show me Draftly" — rejection
    # verbs, which the bare "not" alternation cannot see inside "don't".
    r"(?:do\s+not|don'?t|never|no\s+longer)\s+(?:want|like|need|use|show|suggest|recommend)(?:\s+me)?)\s+"
    r"([a-z0-9][a-z0-9 .,&'+/-]{1,140})"
)


def negated_tools(text: str) -> list[str]:
    """Extract tools the user explicitly excludes: 'not ChatGPT or Claude', 'except Notion'.

    Names are candidates only; callers validate against the catalog before excluding.
    """
    normalized = normalize_query_text(text)
    names: list[str] = []
    for match in re.finditer(_NEGATED_TOOL_PATTERN, normalized, flags=re.IGNORECASE):
        chunk = match.group(1)
        chunk = re.split(
            r"\b(?:for|to|that|which|with|because|so|if|when|please)\b",
            chunk, 1, flags=re.IGNORECASE,
        )[0]
        for part in re.split(r"\b(?:or|and|nor)\b|,|/", chunk, flags=re.IGNORECASE):
            cleaned = part.strip(" .,'-")
            tokens = [t for t in cleaned.split() if t.lower() not in _SIMILAR_REFERENCE_STOP]
            candidate = " ".join(tokens).strip()
            if candidate and len(candidate) >= 2 and candidate not in names:
                names.append(candidate)
    return names


def is_refinement_query(text: str) -> bool:
    normalized = text.lower().strip()
    return bool(re.search(
        r"\b(free only|free|paid|cheaper|simpler|more specific|more privacy|private|secure|local|self-hosted|show me more|another|alternatives?|compare|better|only)\b",
        normalized,
    ))


_PICK_BEST_PATTERNS = (
    r"\bwhich\s+(?:one|tool|app|of\s+(?:these|those|them))\b",
    r"\bwhich\s+(?:is|are|would|do|should|tool|one)\b.*\bbest\b",
    r"\bbest\s+(?:one|tool|option|pick|choice)\b",
    r"\bbest\s+of\s+(?:these|those|them|the\s+(?:above|options|list))\b",
    r"\b(?:these|those|them|the\s+(?:above|options))\b.*\bbest\b",
    r"\bpick\s+(?:the|a|one|your)\b",
    r"\b(?:your\s+)?top\s+pick\b",
    r"\bsingle\s+best\b",
    r"\bwhich\s+would\s+you\s+recommend\b",
    r"\brecommend\s+(?:the\s+)?most\b",
    r"\bwhat(?:'s| is)\s+the\s+best\b",
)


def is_pick_best_query(text: str) -> bool:
    """Detect 'which one of these is the best and why' style follow-ups."""
    normalized = normalize_query_text(text).lower().strip()
    return any(re.search(pattern, normalized) for pattern in _PICK_BEST_PATTERNS)


def strip_pick_best_clause(text: str) -> str:
    """Remove pick-the-best sentences, leaving any stated task behind."""
    normalized = normalize_query_text(text)
    parts = re.split(r"(?<=[.!?])\s+", normalized)
    kept = [part for part in parts if part.strip() and not is_pick_best_query(part)]
    return " ".join(kept).strip()


def is_referential_pick(text: str) -> bool:
    """True when a pick-best question points at an existing shortlist."""
    normalized = normalize_query_text(text).lower()
    return bool(re.search(
        r"\b(these|those|them|all\s+(?:of\s+)?them|the\s+(?:above|options|list|ones|shortlist|picks)|already|"
        r"you\s+(?:recommended|suggested|listed|showed|gave))\b",
        normalized,
    ))


def pick_best_needs_shortlist_message() -> str:
    return "I can pick the best option from the current shortlist, but I need those results first."


# Specific-tool follow-ups: the user is asking about one named tool in context.
_SPECIFIC_TOOL_PATTERNS = (
    r"\bwhat\s+about\s+([a-z][a-z0-9]*(?:\s+[a-z0-9]+){0,3})",
    r"\bhow\s+about\s+([a-z][a-z0-9]*(?:\s+[a-z0-9]+){0,3})",
    r"\bis\s+([a-z][a-z0-9]*(?:\s+[a-z0-9]+){0,3})\s+(?:good|better|worth|suitable|fit)",
    r"\bwhat\s+do\s+you\s+(?:think|say)\s+about\s+([a-z][a-z0-9]*(?:\s+[a-z0-9]+){0,3})",
    r"\bshould\s+i\s+(?:use|try|consider)\s+([a-z][a-z0-9]*(?:\s+[a-z0-9]+){0,3})",
    r"\bcan\s+i\s+use\s+([a-z][a-z0-9]*(?:\s+[a-z0-9]+){0,3})\s+(?:instead|for)",
    r"\bcompare\s+(?:it\s+with|it\s+to|against)\s+([a-z][a-z0-9]*(?:\s+[a-z0-9]+){0,3})",
    r"\bhow\s+does\s+([a-z][a-z0-9]*(?:\s+[a-z0-9]+){0,3})\s+compare",
)


_NON_TOOL_WORDS = {
    "the", "a", "an", "there", "it", "this", "that", "probably", "maybe",
    "definitely", "so", "too", "very", "really", "quite", "pretty", "more",
    "most", "less", "least", "much", "many", "any", "some", "all", "both",
    "each", "every", "either", "neither", "one", "two", "other", "another",
    "such", "what", "which", "who", "whose", "how", "when", "where", "why",
    "then", "also", "still", "even", "just", "only", "well", "about", "for",
    "with", "from", "into", "onto", "upon", "over", "under", "above", "below",
}


def _specific_tool_name(text: str) -> str | None:
    """Extract the tool name from a specific-tool follow-up, or None if not a valid match."""
    normalized = normalize_query_text(text).lower().strip()
    for pattern in _SPECIFIC_TOOL_PATTERNS:
        match = re.search(pattern, normalized)
        if match:
            name = match.group(1).strip()
            if re.search(r"\b(?:tools?|apps?|software|assistants?|options?|cards?)\b", name):
                continue
            if name and name not in _NON_TOOL_WORDS:
                return name
    return None


def is_specific_tool_query(text: str) -> bool:
    """Detect follow-ups like 'What about Claude?' or 'Is Claude good too?'."""
    return _specific_tool_name(text) is not None


def extract_tool_name(text: str) -> str | None:
    """Extract the tool name from a specific-tool follow-up question."""
    return _specific_tool_name(text)


_CRITERION_PATTERNS = (
    r"\bis\s+(?:it|this|that)\s+(?:actually\s+)?free\b",
    r"\bdoes\s+(?:it|this|that)\s+(?:have|offer)\s+(?:a\s+)?free\b",
    r"\bis\s+(?:it|this|that)\s+paid\b",
    r"\b(?:which\s+(?:one|tool|option)|which\s+of\s+(?:these|those|them)|the)\b[^.?!]{0,80}\b(?:free\s+forever|forever\s+free|completely\s+free|totally\s+free|not\s+just\s+a\s+trial|no\s+trial|no\s+credit\s+card|no\s+watermark)\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?cheapest\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?most\s+expensive\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?free\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?paid\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?best\s+value\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?most\s+private\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?most\s+secure\b",
    r"\b(?:which\s+(?:one|tool|option)|which\s+of\s+(?:these|those|them)|the)\s+(?:is\s+)?best\s+for\s+(?:privacy|security)\b",
    r"\b(?:which\s+(?:one|tool|option)|which\s+of\s+(?:these|those|them)|the)\b[^.?!]{0,80}\b(?:phone\s+home|cloudy|data\s+leav|no\s+cloud|without\s+(?:the\s+)?cloud)\b",
    r"\b(?:which\s+(?:one|tool|option)|which\s+of\s+(?:these|those|them)|the)\b[^.?!]{0,100}\b(?:baa|business\s+associate|soc\s*2|gdpr|hipaa|coppa)\b",
    r"\b(?:do|does)\s+(?:any|either|they|these|those)\b[^.?!]{0,100}\b(?:baa|business\s+associate|soc\s*2|gdpr|hipaa|coppa)\b",
    r"\b(?:which\s+(?:one|tool|option)|which\s+of\s+(?:these|those|them)|the)\b[^.?!]{0,100}\b(?:stores?\s+training\s+data|training\s+data|train(?:s|ing)?\s+on\s+(?:my|our|your)?\s*(?:data|code|content))\b",
    r"\b(?:which\s+(?:ones?|tools?|options?)|which\s+of\s+(?:these|those|them)|do\s+(?:any|these|they))\b[^.?!]{0,100}\b(?:opt[- ]out|training\s+by\s+default|stores?\s+training\s+data|training\s+data|train(?:s|ing)?\s+on\s+(?:my|our|your)?\s*(?:data|code|content))\b",
    r"\b(?:which\s+(?:one|tool|option)|which\s+of\s+(?:these|those|them)|the)\b[^.?!]{0,100}\b(?:private\s+repos?|safest|no\s+training\s+on\s+(?:my|our)?\s*code)\b",
    r"\b(?:only\s+)?permissive\s+licen[sc]e\b|\bnot\s+agpl\b|\bmust\s+run\s+in\s+vs\s*code\b|\bworks?\s+in\s+vs\s*code\b|\bshow\s+only\b[^.?!]{0,50}\bvs\s*code\b",
    r"\bwhich\s+(?:ones?|tools?|options?|are)\b[^.?!]{0,80}\b(?:not\s+saas|self[- ]hosted|on[- ]prem|local)\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?beginner\s*[-]?friendly\b",
    r"\b(?:which\s+(?:one|tool|option)|the)\s+(?:is\s+)?easiest\b",
    r"\b(?:show\s+me\s+the\s+|give\s+me\s+the\s+)free\s+(?:one|tool|option)\b",
    r"\b(?:show\s+me\s+the\s+|give\s+me\s+the\s+)cheapest\s+(?:one|tool|option)\b",
    r"\b(?:show\s+me\s+the\s+|give\s+me\s+the\s+)paid\s+(?:one|tool|option)\b",
)


_ALTERNATIVE_PATTERNS = (
    r"\b(?:is\s+there\s+|are\s+there\s+)?(?:any\s+)?alternatives?\b",
    r"\b(?:is\s+there\s+)?any\s+other\s+(?:tool|one|option|app)\b",
    r"\b(?:show|give|get|find)\s+(?:me\s+)?another\b",
    r"\b(?:show|give|get|find)\s+(?:me\s+)?(?:a\s+|an\s+|the\s+)?[^.?!]{0,60}\b(?:free|open[- ]source|source[- ]available)\s+(?:one|tool|option|app)\b",
    r"\bnot\s+the\s+(?:first|second|third|top)\s+(?:one|two|three|tools?|options?)\b",
    r"\banother\s+(?:one|tool|option|app|pick|suggestion)\b",
    r"\b(?:show\s+me\s+)?something\s+else\b",
    r"\banything\s+[^.?!]{0,50}\b(?:open[- ]source|source[- ]available|scrappier)\b",
    r"\b(?:a\s+|the\s+)?different\s+(?:tool|one|option)\b",
    r"\bnext\s+best\b",
    r"\bwhat\s+else\b",
    r"\bnot\s+that\s+one\b",
    r"\bnot\s+(?:any\s+of\s+)?(?:those|these|them)\b",
    r"\bnone\s+of\s+(?:those|these|them)\b",
    r"\b(?:i\s+|you\s+)gave\s+me\s+the\s+same\s+one\b",
    r"\b(?:i\s+)?already\s+(?:have|know|use|got)\s+that\b",
    r"\bbetter\s+than\s+(?:this|that|the\s+one|it)\b",
    r"\b(?:can\s+you\s+)?recommend\s+another\b",
    r"\b(?:another\s+|other\s+)alternative\b",
    r"\banything\s+else\b",
    r"\belse\s+(?:that\s+)?(?:you\s+)?(?:recommend|suggest)\b",
)


def is_alternative_query(text: str) -> bool:
    """Detect requests for a different tool from the existing shortlist."""
    normalized = normalize_query_text(text).lower().strip()
    return any(re.search(pattern, normalized) for pattern in _ALTERNATIVE_PATTERNS)


_ALTERNATIVE_REQUEST_WORDS = {
    "another", "other", "else", "different", "next", "better", "same",
    "gave", "given", "tool", "tools", "one", "option", "app", "apps",
}


def alternative_requests_new_search(text: str) -> bool:
    """True when an alternative request also states a concrete new/revised task."""
    if not is_alternative_query(text):
        return False
    # "alternatives to <named tool>" is a fresh search for that tool's space (excluding
    # it), not a "next from the current shortlist" request.
    if referenced_similar_tool(text):
        return True
    normalized = normalize_query_text(text).lower().strip()
    if is_coding_query(normalized) or is_chatbot_query(normalized) or is_marketing_query(normalized):
        return True
    meaningful_terms = [
        term for term in query_terms(normalized)
        if term not in _ALTERNATIVE_REQUEST_WORDS
    ]
    return request_goal(normalized) in KNOWN_SPECIFIC_GOALS and len(meaningful_terms) >= 2


def is_criterion_pick_query(text: str) -> bool:
    """Detect follow-ups like 'which one is the cheapest?' or 'the free one'."""
    normalized = normalize_query_text(text).lower().strip()
    return any(re.search(pattern, normalized) for pattern in _CRITERION_PATTERNS)


def criterion_from_query(text: str) -> str:
    """Return the criterion the user is asking for (cheapest, free, paid, etc.)."""
    normalized = normalize_query_text(text).lower().strip()
    if re.search(r"\b(?:baa|business\s+associate)\b", normalized):
        return "baa"
    if re.search(r"\b(?:soc\s*2|gdpr|hipaa|coppa)\b", normalized):
        return "compliance"
    if re.search(r"\b(?:opt[- ]out|stores?\s+training\s+data|training\s+data|training\s+by\s+default|train(?:s|ing)?\s+on\s+(?:my|our|your)?\s*(?:data|code|content))\b", normalized):
        return "data_retention"
    if re.search(r"\b(?:permissive\s+licen[sc]e|not\s+agpl|mit\s+licen[sc]e|apache\s+licen[sc]e)\b", normalized):
        return "license"
    if re.search(r"\b(?:vs\s*code|vscode|visual\s+studio\s+code)\b", normalized):
        return "platform"
    if re.search(r"\b(?:not\s+saas|self[- ]hosted|on[- ]prem|local)\b", normalized):
        return "local_status"
    if re.search(r"\b(?:private\s+repos?|safest|no\s+training\s+on\s+(?:my|our)?\s*code)\b", normalized):
        return "repo_privacy"
    if requires_strict_free(normalized) or re.search(r"\b(?:not\s+just\s+a\s+trial|no\s+watermark|no\s+credit\s+card)\b", normalized):
        return "strict_free"
    if re.search(r"\b(?:cheapest|least\s+expensive|best\s+value)\b", normalized):
        return "cheapest"
    if re.search(r"\b(?:most\s+expensive|priciest)\b", normalized):
        return "most_expensive"
    if re.search(r"\b(?:free\s+(?:one|tool|option)|no\s+cost)\b|\bis\s+(?:it|this|that)\s+(?:actually\s+)?free\b|\bdoes\s+(?:it|this|that)\s+(?:have|offer)\s+(?:a\s+)?free\b", normalized):
        return "free"
    if re.search(r"\b(?:paid\s+(?:one|tool|option)|most\s+expensive)\b|\bis\s+(?:it|this|that)\s+paid\b", normalized):
        return "paid"
    if re.search(r"\b(?:private|privacy|secure|security)\b", normalized):
        return "privacy"
    if re.search(r"\b(?:phone\s+home|cloudy|data\s+leav|no\s+cloud|without\s+(?:the\s+)?cloud)\b", normalized):
        return "privacy"
    if re.search(r"\b(?:beginner|easiest|simplest)\b", normalized):
        return "beginner"
    return "best"


def _price_sort_key(meta: dict[str, Any]) -> tuple[int, float]:
    """Lower tuple = cheaper. Free/open-source first, then try to parse dollar amount."""
    price = normalize_display_text(meta.get("Price", "")).lower()
    if is_free_tool(meta):
        return (0, 0.0)
    if "open source" in price:
        return (0, 0.0)
    # Extract the lowest dollar amount mentioned.
    amounts = [float(m.replace("$", "").replace(",", ""))
               for m in re.findall(r"\$\s*([\d,]+(?:\.\d{2})?)", price, flags=re.IGNORECASE)]
    if amounts:
        return (1, min(amounts))
    # Paid but no number: sort after known numbers but before unknown.
    if re.search(r"[$€£]|\b(paid|pro|premium|subscription|enterprise)\b", price):
        return (2, 0.0)
    return (3, 0.0)


def requested_monthly_price_cap(text: str) -> float | None:
    normalized = normalize_query_text(text).lower()
    patterns = (
        r"\b(?:under|below|less\s+than|no\s+more\s+than|max(?:imum)?|up\s+to|budget\s+of|cap(?:ped)?\s+at|limit(?:ed)?\s+to)\s*[$€£]\s*([\d,]+(?:\.\d{1,2})?)",
        r"[$€£]\s*([\d,]+(?:\.\d{1,2})?)\s*(?:or\s+)?(?:less|max|maximum|budget|per\s+month|/month|/mo|monthly)",
        r"\b(?:under|below|less\s+than|no\s+more\s+than|max(?:imum)?|up\s+to|budget\s+(?:of|is)|price\s+(?:under|below)|cost\s+(?:under|below))\s*"
        r"([\d,]+(?:\.\d{1,2})?)\s*(?:dollars?|bucks?|usd|eur|euros?|gbp|pounds?)\s*(?:a\s+)?(?:month|mo|monthly)?\b",
        r"\b(?:under|below|less\s+than|no\s+more\s+than|max(?:imum)?|up\s+to|budget\s+(?:of|is))\s*"
        r"([\d,]+(?:\.\d{1,2})?)\s*(?:/\s*mo|/\s*month|per\s+month|a\s+month|monthly)\b",
        r"\b([\d,]+(?:\.\d{1,2})?)\s*(?:dollars?|bucks?|usd|eur|euros?|gbp|pounds?|/\s*mo|/\s*month|per\s+month|a\s+month|monthly)\s*(?:or\s+)?(?:less|max|maximum|tops?|cap(?:ped)?|budget)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if match:
            try:
                return float(match.group(1).replace(",", ""))
            except ValueError:
                return None
    return None


def explicit_monthly_prices(meta: dict[str, Any]) -> list[float]:
    price = normalize_display_text(meta.get("Price", "")).lower()
    prices: list[float] = []
    for match in re.finditer(r"\$\s*([\d,]+(?:\.\d{1,2})?)\s*(?:/\s*)?(month|mo|monthly)?", price):
        try:
            amount = float(match.group(1).replace(",", ""))
        except ValueError:
            continue
        unit = match.group(2) or ""
        # Most catalog prices are monthly when no unit is supplied. Avoid treating
        # explicit yearly prices as monthly; annual conversion needs clearer data.
        after = price[match.end(): match.end() + 16]
        if re.search(r"\b(?:year|yr|annual|annually)\b", unit + " " + after):
            continue
        prices.append(amount)
    return prices


def _format_price(amount: float) -> str:
    """'$12' for whole dollars, '$12.50' otherwise — no trailing '.0'."""
    if amount == int(amount):
        return f"${int(amount)}"
    return f"${amount:.2f}"


def log_shortlist(
    q: str,
    hits: list[dict[str, Any]] | None,
    action: str | None,
    mode: str,
    personalized: Any = False,
    metrics: "RuntimeMetrics | None" = None,
) -> None:
    """One structured line per served recommendation — the raw material for
    per-vendor intelligence ("your tool was shortlisted N times for <goal>
    queries and ranked behind X"). Tool order IS rank order. Export the Render
    logs (grep SHORTLIST) and feed them to vendor_report.py."""
    names = [
        str((hit.get("meta") or {}).get("Name", "")).strip()
        for hit in hits or []
    ]
    names = [name for name in names if name]
    if not names:
        return
    if metrics is not None:
        metrics.increment("shortlist_events")
    normalized_q = normalize_query_text(q)
    logger.info(
        "SHORTLIST %s",
        json.dumps(
            {
                "goal": request_goal(normalized_q),
                "action": action or "recommend",
                "mode": normalize_mode(mode),
                "personalized": bool(personalized),
                "tools": names,
                "q": normalized_q[:120],
            },
            ensure_ascii=False,
        ),
    )


def cost_summary(meta: dict[str, Any]) -> str:
    """A short, HONEST, deterministic cost line for a tool — the "what it'll cost
    you" half of an explainable recommendation.

    Derived only from the catalog Price field via the existing price predicates,
    so it never invents a number the record does not support. Returns "" when the
    price is genuinely unknown, so the client can hide the line rather than show a
    misleading one.
    """
    price = normalize_display_text(meta.get("Price", ""))
    if is_completely_free_tool(meta):
        return "Free"
    prices = explicit_monthly_prices(meta)
    positive_prices = [p for p in prices if p > 0]
    cheapest_paid = min(positive_prices) if positive_prices else None
    # A listed $0 plan is itself a free tier, even if the tool isn't flagged free.
    has_free_plan = is_free_tool(meta) or any(p == 0 for p in prices)
    if has_free_plan:
        if cheapest_paid is not None:
            return f"Free tier, then from {_format_price(cheapest_paid)}/mo"
        return "Free tier available"
    # A time-limited trial is not a free tier; say what it actually is.
    trial_mentioned = bool(re.search(r"\btrials?\b", price.lower())) and not re.search(
        r"\b(?:no|not|without)\s+(?:a\s+)?(?:free\s+)?trials?\b", price.lower()
    )
    if cheapest_paid is not None and trial_mentioned:
        return f"Free trial, then from {_format_price(cheapest_paid)}/mo"
    if cheapest_paid is not None:
        return f"From {_format_price(cheapest_paid)}/mo"
    if "waitlist" in price.lower():
        return "Pricing not public yet"
    if is_paid_tool(meta):
        return "Paid"
    return ""


def matches_price_cap(meta: dict[str, Any], cap: float | None) -> bool:
    if cap is None:
        return True
    if is_free_tool(meta) or is_open_source_tool(meta):
        return True
    prices = explicit_monthly_prices(meta)
    return bool(prices) and min(prices) <= cap


def _matches_tool_name(meta: dict[str, Any], name: str) -> bool:
    """Case-insensitive fuzzy match of a tool name against the catalog Name."""
    if not name:
        return False
    tool_name = str(meta.get("Name", "")).lower()
    normalized_name = name.lower()
    # Exact match or normalized exact match.
    if normalized_name == tool_name:
        return True
    # Remove common suffixes/prefixes and compare.
    clean = re.sub(r"\b(ai|app|tool|bot|chat|gpt|claude)\b", "", tool_name).strip()
    clean_query = re.sub(r"\b(ai|app|tool|bot|chat|gpt|claude)\b", "", normalized_name).strip()
    if clean_query and clean_query == clean:
        return True
    if clean_query and clean_query in tool_name:
        return True
    if normalized_name in tool_name:
        return True
    # Acronym / token overlap (e.g. "ChatGPT" vs "chatgpt").
    if normalized_name.replace(" ", "") == tool_name.replace(" ", ""):
        return True
    return False


def is_excluded_tool(meta: dict[str, Any], excluded_names: set[str]) -> bool:
    if not excluded_names:
        return False
    tool_name = str(meta.get("Name", "")).strip().lower()
    if tool_name in excluded_names:
        return True
    return any(_matches_tool_name(meta, name) for name in excluded_names if name)


def _sort_hits_by_criterion(hits: list[dict[str, Any]], criterion: str) -> list[dict[str, Any]]:
    """Return a copy of hits sorted by the requested criterion."""
    if criterion == "cheapest":
        return sorted(hits, key=lambda h: _price_sort_key(h.get("meta") or {}))
    if criterion == "most_expensive":
        return sorted(hits, key=lambda h: _price_sort_key(h.get("meta") or {}), reverse=True)
    if criterion == "free":
        free = [h for h in hits if is_free_tool(h.get("meta") or {})]
        return free or hits
    if criterion == "strict_free":
        strictly_free = [h for h in hits if is_completely_free_tool(h.get("meta") or {})]
        return strictly_free or hits
    if criterion == "paid":
        paid = [h for h in hits if not is_free_tool(h.get("meta") or {})]
        return paid or hits
    if criterion == "privacy":
        return sorted(hits, key=lambda h: _privacy_sort_key(h.get("meta") or {}))
    if criterion in {"baa", "compliance", "data_retention", "license", "platform", "repo_privacy", "local_status"}:
        return sorted(hits, key=lambda h: _evidence_sort_key(h.get("meta") or {}, criterion))
    # For beginner / best, keep original order.
    return list(hits)


def _privacy_sort_key(meta: dict[str, Any]) -> tuple[int, int]:
    blob = metadata_blob(meta)
    if is_strict_no_cloud_tool(meta):
        return (0, 0)
    if is_local_only_tool(meta) or is_self_hosted_tool(meta):
        return (1, 0)
    if PRIVACY_FIRST_SIGNAL.search(blob):
        return (2, 0)
    return (3, 0)


def _evidence_sort_key(meta: dict[str, Any], criterion: str) -> tuple[int, int]:
    blob = metadata_blob(meta)
    patterns = {
        "baa": r"\b(?:baa|business\s+associate)\b",
        "compliance": r"\b(?:soc\s*2|gdpr|hipaa|coppa|iso\s*27001)\b",
        "data_retention": r"\b(?:no\s+(?:data\s+)?(?:retention|training)|zero[- ](?:data|retention)|does\s+not\s+(?:store|train|retain)|opt[- ]out|never\s+(?:stores?|trains?|retains?))\b",
        "license": r"\b(?:mit|apache|bsd|mpl)\s+licen[sc]e(?:d)?\b|\bpermissive\s+licen[sc]e\b",
        "platform": r"\b(?:vs\s*code|vscode|visual\s+studio\s+code|ide)\b",
        "repo_privacy": r"\b(?:private\s+repos?|no\s+training\s+on\s+(?:your|my|our)?\s*code|does\s+not\s+train|self[- ]hosted|on[- ]prem|local|soc\s*2|gdpr)\b",
        "local_status": r"\b(?:self[- ]hosted|on[- ]prem|local|not\s+saas|no\s+saas|runs?\s+locally|docker|kubernetes)\b",
    }
    pattern = patterns.get(criterion, "")
    if pattern and re.search(pattern, blob):
        return (0, 0)
    if criterion in {"repo_privacy", "data_retention"} and PRIVACY_FIRST_SIGNAL.search(blob):
        return (1, 0)
    return (2, 0)


def privacy_evidence_message(meta: dict[str, Any]) -> str:
    blob = metadata_blob(meta)
    if is_strict_no_cloud_tool(meta):
        return "its catalogue data says data stays local or does not leave the device."
    if is_local_only_tool(meta):
        return "it has clear local-only, on-device, offline, or self-hosted signals."
    if is_self_hosted_tool(meta):
        return "it has self-hosting or on-premise evidence."
    if PRIVACY_FIRST_SIGNAL.search(blob):
        return "it has stronger privacy/compliance evidence than the other visible options."
    return "none of the visible tools has strong local-only privacy evidence, so verify provider retention and data controls first."


def criterion_status_message(hits: list[dict[str, Any]], criterion: str, query: str) -> str:
    if not hits:
        return "I need the current tool cards before I can check that."
    labels = {
        "baa": "BAA",
        "compliance": "SOC 2/GDPR/HIPAA/COPPA",
        "data_retention": "training-data or retention controls",
        "license": "a permissive license",
        "platform": "VS Code support",
        "repo_privacy": "private-repository safety",
        "local_status": "non-SaaS, self-hosted, on-premise, or local deployment",
    }
    patterns = {
        "baa": r"\b(?:baa|business\s+associate)\b",
        "compliance": r"\b(?:soc\s*2|gdpr|hipaa|coppa|iso\s*27001)\b",
        "data_retention": r"\b(?:no\s+(?:data\s+)?(?:retention|training)|zero[- ](?:data|retention)|does\s+not\s+(?:store|train|retain)|opt[- ]out|never\s+(?:stores?|trains?|retains?))\b",
        "license": r"\b(?:mit|apache|bsd|mpl)\s+licen[sc]e(?:d)?\b|\bpermissive\s+licen[sc]e\b",
        "platform": r"\b(?:vs\s*code|vscode|visual\s+studio\s+code)\b",
        "repo_privacy": r"\b(?:private\s+repos?|no\s+training\s+on\s+(?:your|my|our)?\s*code|does\s+not\s+train|self[- ]hosted|on[- ]prem|local|soc\s*2|gdpr)\b",
        "local_status": r"\b(?:self[- ]hosted|on[- ]prem|local|not\s+saas|no\s+saas|runs?\s+locally|docker|kubernetes)\b",
    }
    label = labels.get(criterion, "that requirement")
    pattern = patterns.get(criterion, "")
    clear: list[str] = []
    unclear: list[str] = []
    negative: list[str] = []
    for hit in hits[:3]:
        meta = hit.get("meta") or {}
        name = str(meta.get("Name", "This tool")).strip() or "This tool"
        blob = metadata_blob(meta)
        if criterion == "license" and re.search(r"\bagpl\b", blob) and re.search(r"\bnot\s+agpl\b", query.lower()):
            negative.append(name)
        elif pattern and re.search(pattern, blob):
            clear.append(name)
        elif criterion in {"data_retention", "repo_privacy"} and PRIVACY_FIRST_SIGNAL.search(blob):
            unclear.append(f"{name} has some privacy evidence, but not this exact claim")
        else:
            unclear.append(name)
    if clear:
        message = f"{human_join(clear)} has catalogue evidence for {label}."
    else:
        message = f"I do not see clear catalogue evidence for {label} in the visible tools."
    if negative:
        message += f" {human_join(negative)} appears to conflict with that license constraint."
    elif unclear:
        message += f" Verify {human_join(unclear[:3])} on the provider page before relying on it."
    return message


def criterion_pick_message(hit: dict[str, Any], criterion: str, query: str) -> str:
    meta = hit.get("meta") or {}
    name = str(meta.get("Name", "This tool")).strip() or "This tool"
    price = normalize_display_text(meta.get("Price", ""))
    if criterion == "free":
        if is_free_tool(meta):
            return f"Yes. {name} appears to have a free tier or trial. Check the provider page for current limits before relying on it."
        return f"I do not see a clear free tier for {name}. Check the provider page before choosing it."
    if criterion == "strict_free":
        if is_completely_free_tool(meta):
            return f"{name} looks completely free or open-source from the catalogue data. Verify the provider page for current limits before relying on it."
        return f"I do not see a clearly completely free option in the current shortlist. Some visible tools may only have a trial, limited free tier, freemium plan, or paid upgrades."
    if criterion == "paid":
        if is_free_tool(meta):
            return f"{name} has free access listed, but it may also have paid upgrades. Check the provider page for limits."
        return f"{name} appears to be a paid option. Check the provider page for the current plan details."
    if criterion == "cheapest":
        if price:
            return f"The cheapest-looking option from the shortlist is {name}. Its pricing says: {complete_sentences(price, 180, max_sentences=1)}"
        return f"The cheapest-looking option from the shortlist is {name}, but its pricing is not clear in the catalogue."
    if criterion == "most_expensive":
        return f"The most expensive-looking option from the shortlist is {name}. Verify current pricing on the provider page."
    if criterion == "privacy":
        return f"For privacy or security, I would look first at {name} because {privacy_evidence_message(meta)}"
    if criterion in {"baa", "compliance", "data_retention", "license", "platform", "repo_privacy", "local_status"}:
        return criterion_status_message([hit], criterion, query)
    if criterion == "beginner":
        return f"For ease of use, I would start with {name}. It looks like the simplest fit from the current shortlist."
    return recommendation_message([hit], query, MODE_ONE_BEST)


def specific_tool_message(hit: dict[str, Any], query: str) -> str:
    meta = hit.get("meta") or {}
    name = str(meta.get("Name", "This tool")).strip() or "This tool"
    goal = request_goal(query)
    categories = str(meta.get("Categories", ""))
    if off_topic_for_query(query, categories, meta):
        cats = category_list(meta, limit=2)
        focus = f" It looks more focused on {human_join(cats)}." if cats else ""
        return f"{name} is not my strongest pick for {goal}.{focus} I would only choose it if that side task matters."
    why = complete_sentences(str(hit.get("why") or local_reason(query, meta)), 260, max_sentences=2)
    return f"{name} can work for {goal}. {why}".strip()


def no_more_alternatives_message() -> str:
    return "I do not have another distinct option that matches the current task. Try a new search or loosen the filters."


def alternative_message(hit: dict[str, Any], query: str) -> str:
    meta = hit.get("meta") or {}
    name = str(meta.get("Name", "This tool")).strip() or "This tool"
    why = complete_sentences(str(hit.get("why") or local_reason(query, meta)), 220, max_sentences=1)
    message = f"Another option is {name}."
    if why:
        message = f"{message} {why}"
    return clean_assistant_message(message)


def complete_free_status_message(hits: list[dict[str, Any]]) -> str:
    names = [
        str((hit.get("meta") or {}).get("Name", "This tool")).strip() or "This tool"
        for hit in hits[:3]
    ]
    if not names:
        return "I need the current tool cards before I can check whether they are completely free."

    lines = []
    for hit in hits[:3]:
        meta = hit.get("meta") or {}
        name = str(meta.get("Name", "This tool")).strip() or "This tool"
        price = normalize_display_text(meta.get("Price", ""))
        lower = price.lower()
        if is_open_source_tool(meta) or re.search(r"\b(completely free|fully free|free forever|open source)\b", lower):
            lines.append(f"{name} looks free/open-source from the catalogue data.")
        elif is_free_tool(meta):
            lines.append(f"{name} is not clearly completely free; it looks like free access with limits, a trial, or paid upgrades.")
        else:
            lines.append(f"{name} is not listed as completely free.")
    return " ".join(lines)


def open_source_status_message(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "I need the current tool cards before I can check whether they are open source."

    lines = []
    for hit in hits[:3]:
        meta = hit.get("meta") or {}
        name = str(meta.get("Name", "This tool")).strip() or "This tool"
        if is_open_source_tool(meta):
            lines.append(f"{name} appears to have open-source or source-available signals in the catalogue.")
        else:
            lines.append(f"{name} is not listed as open source in the catalogue data.")
    return " ".join(lines)


def local_only_status_message(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "I need the current tool cards before I can check whether they are local-only."

    local_names: list[str] = []
    unclear_names: list[str] = []
    for hit in hits[:3]:
        meta = hit.get("meta") or {}
        name = str(meta.get("Name", "This tool")).strip() or "This tool"
        if is_local_only_tool(meta):
            local_names.append(name)
        else:
            unclear_names.append(name)

    parts: list[str] = []
    if local_names:
        verb = "has" if len(local_names) == 1 else "have"
        parts.append(f"{human_join(local_names)} {verb} clear local-only, offline, on-device, or self-hosted signals in the catalogue.")
    if unclear_names:
        verb = "is" if len(unclear_names) == 1 else "are"
        pronoun = "its" if len(unclear_names) == 1 else "their"
        parts.append(f"{human_join(unclear_names)} {verb} not clearly local-only from the catalogue data, so verify {pronoun} cloud/audio handling before using sensitive data.")
    return " ".join(parts)


def asks_local_only_status(text: str) -> bool:
    normalized = normalize_query_text(text).lower()
    return bool(re.search(
        r"\b(?:which|are|is|do|does|can|have)\b.*\b(?:local[- ]only|on[- ]device|offline|no\s+cloud|without\s+(?:the\s+)?cloud|self[- ]hosted)\b|"
        r"\b(?:actually|truly|really)\s+(?:local[- ]only|on[- ]device|offline|self[- ]hosted)\b",
        normalized,
    ))


def fallback_tool_question_message(q: str, hits: list[dict[str, Any]], reason_query: str) -> str:
    question = normalize_query_text(q).lower()
    if is_compare_request(question):
        lines = []
        privacy_compare = bool(re.search(r"\b(?:privacy|private|security|secure|risk|training\s+data|retention|stores?\s+data)\b", question)) and not re.search(r"\bpaid\s+upgrade\b", question)
        for hit in hits[:3]:
            meta = hit.get("meta") or {}
            name = str(meta.get("Name", "This tool")).strip() or "This tool"
            price = normalize_display_text(meta.get("Price", ""))
            tradeoff = normalize_display_text(hit.get("tradeoff") or build_tradeoff(meta))
            detail = complete_sentences(price, 120, max_sentences=1) if price else tradeoff
            if privacy_compare:
                detail = privacy_evidence_message(meta)
            elif re.search(r"\b(?:paid\s+upgrade|pricing|price|trial|free)\b", question) and not re.search(r"\bnot\s+price\b", question):
                if is_completely_free_tool(meta):
                    detail = "it looks free/open-source, but verify current limits."
                elif is_free_tool(meta):
                    detail = "it has free access listed, but may involve trials, limits, or paid upgrades."
                elif price:
                    detail = complete_sentences(price, 120, max_sentences=1)
            lines.append(f"{name}: {detail or tradeoff or 'check the provider page for current limits.'}")
        return " ".join(lines)
    if asks_local_only_status(question) or requires_local_only(question):
        return local_only_status_message(hits)
    if requires_open_source(question):
        return open_source_status_message(hits)
    if re.search(r"\b(completely\s+free|fully\s+free|100%\s+free|free\s+forever)\b", question):
        return complete_free_status_message(hits)
    if re.search(r"\bfree\b|no\s+cost|without\s+paying", question):
        parts = []
        for hit in hits[:3]:
            meta = hit.get("meta") or {}
            name = str(meta.get("Name", "This tool")).strip() or "This tool"
            if is_free_tool(meta):
                parts.append(f"{name} has free access listed, but check whether it is a trial, limited tier, or freemium plan.")
            else:
                parts.append(f"{name} does not show a clear free plan in the catalogue.")
        return " ".join(parts)

    top = enrich_hit(dict(hits[0]), reason_query)
    return specific_tool_message(top, reason_query)


def needs_clarification(q: str) -> bool:
    if is_feedback_only_query(q):
        return True
    normalized = strip_instruction_text(q).lower().strip()
    terms = query_terms(normalized)
    if is_explanation_query(normalized):
        return False
    if requires_free_only(normalized) and not non_filter_terms(normalized):
        return True
    if len(terms) <= 1 and re.search(r"\b(tool|tools|app|apps|software|ai)\b", normalized):
        return True
    return normalized in {
        "i need a tool",
        "i need an ai tool",
        "recommend a tool",
        "recommend an ai tool",
        "find a tool",
        "find an ai tool",
        "help me choose a tool",
    }


def default_clarifying_question(q: str) -> str:
    if is_feedback_only_query(q):
        return feedback_clarifying_question()
    if requires_free_only(q) and not non_filter_terms(q):
        return "What task should the free tool help with?"
    if "free" not in q.lower() and re.search(r"\b(tool|tools|app|apps|software|ai)\b", q.lower()):
        return "What task do you want the tool to help with, and do you need a free option?"
    return "What exact task should the tool help with?"


def off_topic_for_query(
    q: str,
    categories: str,
    meta: dict[str, Any] | None = None,
) -> bool:
    """Is this tool off-topic for the query?

    The category verdict is a coarse first pass. Categories is a short taxonomy
    label rather than a description, so a domain's vocabulary is often absent
    from it even when the tool is an exact fit. Judging on categories alone
    silently discarded whole domains: for "invoice OCR" it ruled all 2225
    catalogue rows off-topic, because the invoice branch looks for
    ocr/invoice/accounting/quickbooks in Categories while the categories of the
    right tools actually read "research", "personal assistant" and
    "finance | spreadsheets". Zero survivors means "I could not find a strong
    match" no matter the phrasing, the embeddings or the ranking.

    So when the category pass says off-topic, the tool gets a second look at its
    full record through matches_query_domain, which applies the same domain
    rules to name/description/features/use-cases. That can only ADD tools back,
    never remove one the category pass accepted, so it cannot starve a query
    that works today.
    """
    off_topic = _off_topic_by_categories(q, categories)
    if not off_topic or not meta:
        return off_topic
    tool_rule = active_domain_rule(q)
    if tool_rule is None:
        # No domain rule covers this query, so nothing can vouch for the tool on
        # its full text. Keep the category verdict rather than treating absent
        # evidence as approval — otherwise queries with a category branch but no
        # domain rule (presentations, coding, chatbots) would lose their filter
        # entirely.
        return True
    return not tool_rule(meta)


def _off_topic_by_categories(q: str, categories: str) -> bool:
    category_tokens = set(tokens(categories))
    text = categories.lower()
    if is_marketing_query(q):
        blocked = {"coding", "developer", "code", "security", "cybersecurity", "health", "fitness", "travel", "dating", "music", "video", "image"}
        if category_tokens & blocked and not re.search(r"\b(marketing|sales|lead|crm|seo|advertis\w*|campaign|social|copywriting)\b", text):
            return True
        return not bool(re.search(r"\b(marketing|sales|lead|crm|seo|advertis\w*|campaign|social|copywriting|newsletter|outreach|brand)\b", text))
    if is_writing_query(q):
        allowed = {"writing", "generators", "copywriting", "seo", "marketing", "social", "media"}
        blocked = {"fitness", "health", "travel", "dating", "music", "finance", "stock", "trading"}
        if category_tokens & blocked:
            return True
        return not bool(category_tokens & allowed)
    if any(term in q.lower() for term in ("meeting", "meetings", "notetaker", "note taker", "notes", "transcrib")):
        blocked = {"travel", "image", "images", "logo", "website", "dating", "fitness", "health"}
        if category_tokens & blocked:
            return True
        return not bool(re.search(r"\b(meeting|transcrib\w*|transcription|summar|notetaker|note|audio|record)\b", text))
    if re.search(r"\b(presentation|presentations|slides?|deck|powerpoint)\b", q.lower()):
        blocked = {"image", "images", "logo", "video", "audio", "music", "dating", "travel"}
        if category_tokens & blocked and "present" not in text and "slide" not in text:
            return True
        return not bool(re.search(r"\b(presentation|presentations|slides?|deck|powerpoint)\b", text))
    if is_music_query(q):
        blocked = {
            "code", "coding", "developer", "chatbot", "chatbots", "writing",
            "copywriting", "marketing", "travel", "fitness", "health", "dating",
            "presentation", "website",
        }
        if category_tokens & blocked:
            return True
        return not bool(re.search(r"\b(music|audio|song|sound|voice|beat|lyric|melody|composition|producer)\b", text))
    if is_legal_contract_query(q):
        blocked = {"marketing", "social", "media", "sales", "image", "video", "music", "fitness", "travel", "dating"}
        if category_tokens & blocked and not re.search(r"\b(legal|contract|compliance)\b", text):
            return True
        return not bool(re.search(r"\b(legal|contract|contracts|clause|agreement|compliance|lawyer)\b", text))
    if is_healthcare_notes_query(q):
        blocked = {"marketing", "sales", "social", "media", "image", "video", "music", "travel", "dating"}
        if category_tokens & blocked and not re.search(r"\b(health|medical|clinical|transcrib\w*|summar|note)\b", text):
            return True
        return not bool(re.search(r"\b(health|medical|clinical|hipaa|patient|doctor|transcrib\w*|summar|notetaker|note)\b", text))
    if is_security_training_query(q):
        blocked = {"3d", "health", "stock", "finance", "image", "video", "music", "dating"}
        if category_tokens & blocked and not re.search(r"\b(security|cyber|email|training|phishing|dmarc|malware|soc)\b", text):
            return True
        return False
    if is_private_document_chat_query(q):
        blocked = {"coding", "developer", "code", "image", "video", "music", "marketing", "sales"}
        if category_tokens & blocked and not re.search(r"\b(chatbot|chatbots|assistant|document|pdf|knowledge|rag|private|local)\b", text):
            return True
        return not bool(re.search(r"\b(chatbot|chatbots|assistant|document|pdf|knowledge|rag|personal)\b", text))
    if is_support_chatbot_query(q):
        blocked = {"coding", "developer", "code", "image", "video", "music", "marketing"}
        if category_tokens & blocked and not re.search(r"\b(chatbot|chatbots|customer|support|helpdesk|workflow)\b", text):
            return True
        return not bool(re.search(r"\b(chatbot|chatbots|customer|support|helpdesk|workflow|assistant)\b", text))
    if is_local_chatbot_ui_query(q):
        blocked = {"coding", "developer", "code", "image", "video", "music", "marketing"}
        if category_tokens & blocked and not re.search(r"\b(chatbot|chatbots|assistant|ui|web)\b", text):
            return True
        return not bool(re.search(r"\b(chatbot|chatbots|assistant|ui|web|personal)\b", text))
    if is_invoice_workflow_query(q):
        blocked = {"coding", "developer", "code", "image", "video", "music", "writing", "copywriting"}
        if category_tokens & blocked and not re.search(r"\b(automation|workflow|ocr|invoice|accounting|quickbooks|gmail|drive)\b", text):
            return True
        return not bool(re.search(r"\b(automation|workflow|no[- ]code|low[- ]code|ocr|invoice|accounting|quickbooks|gmail|drive)\b", text))
    if is_general_workflow_query(q):
        blocked = {"coding", "developer", "code", "image", "video", "music", "writing", "copywriting", "logo"}
        if category_tokens & blocked and not re.search(r"\b(automation|workflow|no[- ]code|low[- ]code|hubspot|slack|crm)\b", text):
            return True
        return not bool(re.search(r"\b(automation|workflow|no[- ]code|low[- ]code|ai agents?|hubspot|slack|crm)\b", text))
    if is_privacy_compliance_query(q):
        blocked = {"image", "video", "music", "dating", "fitness"}
        if category_tokens & blocked and not re.search(r"\b(privacy|security|compliance|gdpr|data)\b", text):
            return True
        return False
    if is_child_education_query(q):
        blocked = {"finance", "stock", "trading", "translator", "translation", "dating", "sales", "marketing", "image", "video", "music"}
        if category_tokens & blocked and not re.search(r"\b(education|tutor|student|school|learning|classroom)\b", text):
            return True
        return not bool(re.search(r"\b(education|tutor|student|school|learning|classroom|kids|children)\b", text))
    if is_coding_query(q):
        blocked = {"image", "images", "logo", "video", "music", "travel", "dating", "fitness", "health"}
        if category_tokens & blocked:
            return True
        return not bool(re.search(r"\b(code|coding|developer|programming|debug|python|javascript|software|api|sdk)\b", text))
    if is_chatbot_query(q):
        blocked = {"image", "images", "logo", "video", "music", "travel", "dating", "fitness", "health"}
        if category_tokens & blocked:
            return True
        return not bool(re.search(r"\b(chatbot|chatbots|chat\s?bot|conversational|assistant|customer|support|bot)\b", text))
    return False


def shorten_goal_text(cleaned: str, max_words: int = 8) -> str:
    """Trim a free-text goal to a short phrase, avoiding restating the whole query."""
    text = cleaned.strip().rstrip(".")
    if not text:
        return "your task"
    # Prefer the segment after a leading "I need / I want / looking for" lead-in.
    lead = re.sub(
        r"^(?:i\s+(?:need|want|am\s+looking\s+for|would\s+like)|looking\s+for|find|recommend|help\s+me\s+(?:find|with)|i'?m\s+(?:building|creating|making))\s+",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    candidate = lead or text
    words = candidate.split()
    if len(words) > max_words:
        candidate = " ".join(words[:max_words])
    return candidate or "your task"


def request_goal(q: str) -> str:
    cleaned = strip_instruction_text(q)
    text = cleaned.lower()
    if any(term in text for term in ("chatbot", "chat bot", "conversational", "virtual assistant", "support bot")):
        return "building a chatbot"
    if any(term in text for term in ("meeting", "meetings", "notetaker", "note taker", "notes")):
        if any(term in text for term in ("privacy", "private", "local", "self-hosted", "secure", "security")):
            return "private meeting notes"
        return "meeting notes and summaries"
    if is_marketing_query(q):
        if "social" in text:
            return "social media marketing"
        if "email" in text or "newsletter" in text:
            return "email marketing"
        if "seo" in text:
            return "SEO and marketing"
        return "marketing campaigns"
    if is_writing_query(q):
        if "essay" in text or "academic" in text:
            return "essay writing"
        if "blog" in text or "article" in text:
            return "writing blog posts"
        if "social" in text or "post" in text:
            return "creating social media posts"
        return "writing content"
    if "transcrib" in text or "audio" in text:
        return "transcribing audio"
    if is_music_query(q):
        return "creating music and audio"
    if is_private_document_chat_query(q):
        return "private document chat"
    if is_invoice_workflow_query(q):
        return "automating invoice workflows"
    if is_child_education_query(q):
        return "student tutoring"
    if "image" in text:
        return "generating images"
    if any(term in text for term in ("video", "youtube")):
        return "creating videos"
    if "presentation" in text or "slides" in text:
        return "creating presentations"
    if re.search(r"\b(cod(?:e|ing)|develop(?:er|ment)?|program(?:ming)?|debug|python|javascript|software)\b", text):
        return "coding and development"
    if any(term in text for term in ("automat", "workflow", "integrat")):
        return "automating workflows"
    if "research" in text or "competitor" in text:
        return "researching information"
    return shorten_goal_text(cleaned)


# Specific goals produced by request_goal (i.e. a recognised, self-sufficient task).
KNOWN_SPECIFIC_GOALS = frozenset({
    "building a chatbot", "private meeting notes", "meeting notes and summaries",
    "essay writing", "writing blog posts", "creating social media posts",
    "writing content", "transcribing audio", "generating images", "creating videos",
    "creating presentations", "coding and development", "automating workflows",
    "researching information", "creating music and audio", "private document chat",
    "automating invoice workflows", "student tutoring", "marketing campaigns",
    "social media marketing", "email marketing", "SEO and marketing",
})


def has_explicit_task(text: str) -> bool:
    """True when the message names a concrete task on its own (not just a filter)."""
    goal = request_goal(text)
    if (
        is_explanation_query(text)
        or is_criterion_pick_query(text)
        # "compare these writing tools" mentions a goal word but is a question
        # about the current cards, not a new search. Every is_compare_request
        # phrasing carries an anaphoric/generic marker (them/these/you showed/
        # difference), so a genuine pivot like "compare video editing tools"
        # does not match it and still counts as a task.
        or is_compare_request(text)
    ):
        return False
    if is_alternative_query(text):
        return alternative_requests_new_search(text)
    if goal in KNOWN_SPECIFIC_GOALS:
        if is_pick_best_query(text) and is_referential_pick(text):
            return False
        return True
    if is_pick_best_query(text) or is_specific_tool_query(text):
        return False
    return False


def evidence_fragments(value: str) -> list[str]:
    raw_parts = re.split(r"(?<=[.!?])\s+|\|", str(value or ""))
    fragments = []
    for part in raw_parts:
        fragment = " ".join(part.strip().rstrip(".!?").split())
        if 6 <= len(fragment.split()) <= 28:
            fragments.append(fragment)
    return fragments


def best_evidence(q: str, meta: dict[str, Any]) -> str:
    terms = set(query_terms(q))
    fragments = []
    for field in ("Features", "Pros", "Description"):
        fragments.extend(evidence_fragments(str(meta.get(field, ""))))
    if not fragments:
        return ""

    def score(fragment: str) -> int:
        return len(terms & set(tokens(fragment)))

    best = max(fragments, key=score)
    return best if score(best) > 0 else fragments[0]


def local_reason(q: str, meta: dict[str, Any]) -> str:
    name = str(meta.get("Name", "This tool")).strip() or "This tool"
    goal = request_goal(q)
    detail = practical_fit_detail(goal, meta)
    reason = f"{name} is well suited for {goal} because {detail}."
    price_note = price_reason(meta)
    if price_note:
        reason += f" {price_note}"
    return sanitize_reason(reason, name=name, query=q)


def practical_fit_detail(goal: str, meta: dict[str, Any]) -> str:
    text = meta_text(meta)
    categories = set(tokens(str(meta.get("Categories", ""))))

    if "private meeting notes" in goal:
        if any(term in text for term in ("private", "privacy", "local", "self-hosted", "secure", "security", "compliance")):
            return "it emphasizes privacy, local control, or security signals for meeting notes"
        return "it supports meeting notes while matching your privacy-focused search"
    if "meeting notes" in goal:
        if any(term in text for term in ("transcrib", "summar", "record")):
            return "it can help capture, transcribe, or summarize meetings"
        return "it is built around meeting workflows"
    if "writing blog posts" in goal:
        if "seo" in categories or "seo" in text:
            return "it combines blog or article drafting with SEO-focused writing support"
        if any(term in text for term in ("grammar", "style", "clarity", "readability")):
            return "it improves grammar, style, clarity, and readability"
        if any(term in text for term in ("blog", "article", "content")):
            return "it is focused on creating blog posts, articles, or written content"
        return "it has writing features that match blog and article drafting"
    if "essay writing" in goal:
        if any(term in text for term in ("academic", "essay", "citation", "plagiarism", "research")):
            return "it supports academic writing, essays, or research-oriented drafting"
        if any(term in text for term in ("grammar", "style", "clarity", "readability")):
            return "it improves grammar, style, clarity, and readability"
        return "it has writing features that can help draft and improve essays"
    if "creating social media posts" in goal:
        if any(term in text for term in ("schedule", "publish", "calendar")):
            return "it helps create, schedule, and manage social posts"
        return "it supports social media content creation"
    if "marketing" in goal:
        if any(term in text for term in ("campaign", "ads", "advertising", "outreach", "lead", "crm")):
            return "it supports campaign work, outreach, leads, or advertising workflows"
        if any(term in text for term in ("social", "schedule", "publish", "calendar")):
            return "it helps create, schedule, or manage social marketing content"
        if any(term in text for term in ("seo", "copywriting", "content", "newsletter", "email")):
            return "it supports marketing copy, SEO, email, or content workflows"
        return "its listed features match marketing workflows"
    if "writing content" in goal:
        if "seo" in text:
            return "it combines content generation with SEO writing support"
        if "copywriting" in categories:
            return "it is focused on copywriting and content drafts"
        if any(term in text for term in ("grammar", "style", "clarity", "readability")):
            return "it improves grammar, style, clarity, and readability"
        return "it has broad writing features for drafting and improving content"
    if "building a chatbot" in goal:
        if any(term in text for term in ("chatbot", "conversational", "assistant", "dialog", "dialogue", "bot")):
            return "it provides chatbot or conversational assistant capabilities you can build on"
        if any(term in text for term in ("api", "sdk", "llm", "language model", "nlp")):
            return "it exposes language model or API features useful for building a chatbot"
        return "its features align with building conversational chatbot experiences"
    if "transcribing audio" in goal:
        return "it is designed to convert audio into text or meeting notes"
    if "generating images" in goal:
        return "it generates images or visual assets from prompts"
    if "creating videos" in goal:
        return "it helps generate or edit video content"
    if "creating presentations" in goal:
        return "it helps create slides or presentation content faster"
    if "coding and development" in goal:
        return "it assists with writing, completing, or debugging code"
    if "automating workflows" in goal:
        return "it automates tasks or connects apps into workflows"
    if "researching information" in goal:
        return "it supports research, analysis, or information gathering"

    evidence = clean_evidence(best_evidence(goal, meta))
    if evidence:
        return evidence
    cats = category_list(meta, limit=2)
    if cats:
        return f"it focuses on {human_join(cats)}"
    return "its listed features match the request"


def clean_evidence(value: str) -> str:
    evidence = normalize_display_text(value)
    if not evidence:
        return ""
    if ":" in evidence:
        label, rest = evidence.split(":", 1)
        if len(label.split()) <= 5 and rest.strip():
            evidence = rest.strip()
    evidence = evidence[0].lower() + evidence[1:] if evidence else evidence
    if not re.search(r"[.!?]$", evidence):
        return evidence
    return evidence.rstrip(".!?")


def price_reason(meta: dict[str, Any]) -> str:
    price = normalize_display_text(meta.get("Price", ""))
    lower = price.lower()
    if not price:
        return ""
    if is_free_tool(meta):
        return "It also has a free tier or trial, so you can test it without paying upfront."
    money = re.search(r"\$\s?\d+(?:\.\d{2})?(?:\s*/?\s*(?:month|mo|monthly|year|yr|annually))?", price, re.IGNORECASE)
    if money:
        return f"Pricing starts around {money.group(0).replace(' ', '')}."
    if "waitlist" in lower:
        return "Pricing is not public yet, so verify availability before relying on it."
    return ""


def normalize_display_text(value: Any) -> str:
    text = " ".join(str(value or "").split())
    text = re.sub(r"\b(?:consultant|advisor)\s+view\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    text = strip_instruction_text(text)
    text = text.replace("...", "")
    text = text.replace("..", ".")
    text = re.sub(r"\s+([.,;:])", r"\1", text)
    return " ".join(text.split()).strip(" -:")


def human_join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def category_list(meta: dict[str, Any], limit: int = 3) -> list[str]:
    raw = str(meta.get("Categories", ""))
    categories = [c.strip() for c in re.split(r"[|,/]", raw) if c.strip()]
    return categories[:limit]


def ensure_terminal_punctuation(text: str) -> str:
    cleaned = normalize_display_text(text)
    if not cleaned:
        return ""
    if not re.search(r"[.!?]$", cleaned):
        cleaned += "."
    return cleaned


def clean_assistant_message(value: Any) -> str:
    """Final cleanup for user-facing assistant bubbles."""
    text = normalize_display_text(value)
    text = re.sub(
        r"\b(?:consultant|advisor)\s+view\s*[:\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(?:these are alternatives worth comparing,\s*not identical picks|"
        r"it appears to be the best first test from the current catalogue data|"
        r"because it matches the task,\s*price,\s*and feature signals best|"
        r"i\s+should\s+(?:have\s+)?(?:reply|replied|responded)\s+in\s+json|"
        r"return only json(?:\s+with\s+key\s*:?\s*message)?)[.?!]?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bI would start with\b", "Start with", text, flags=re.IGNORECASE)
    text = re.sub(r"\bBest for:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r";\s*", ". ", text)
    text = normalize_display_text(text)
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def compact_meta(meta: dict[str, Any], summary: Any = None) -> dict[str, Any]:
    return dict(meta)


def plain_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return {}


def visible_tool_hits(visible_tools: Any) -> list[dict[str, Any]]:
    hits: list[dict[str, Any]] = []
    for item in visible_tools or []:
        raw = plain_dict(item)
        if not raw:
            continue
        meta = raw.get("meta")
        if not isinstance(meta, dict):
            continue
        hits.append({
            "score": float(raw.get("score", 0.0) or 0.0),
            "meta": compact_meta(meta),
            "why": raw.get("why") or local_reason("", meta),
            "tradeoff": raw.get("tradeoff") or raw.get("trade_off") or build_tradeoff(meta),
            "best_for": raw.get("best_for") or raw.get("bestFor") or build_best_for("", meta),
            "fit_label": raw.get("fit_label") or raw.get("fitLabel") or "Good match",
        })
    return hits


def normalize_user_context(value: Any) -> dict[str, Any] | None:
    """Coerce a UserContext model / dict / None into a plain dict, or None when
    there is no usable personalization signal. Safe to call on any input."""
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        data = value.model_dump()
    elif isinstance(value, dict):
        data = value
    else:
        return None

    def _clean_names(items: Any) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for item in items or []:
            name = str(item or "").strip()
            key = name.lower()
            if name and key not in seen:
                seen.add(key)
                out.append(name)
        return out[:60]

    def _clean_priorities(items: Any) -> list[str]:
        out: list[str] = []
        for item in items or []:
            key = str(item or "").strip().lower().replace(" ", "_").replace("-", "_")
            if key in USER_PRIORITY_VALUES and key not in out:
                out.append(key)
        return out

    owned = _clean_names(data.get("owned_tools"))
    avoid = _clean_names(data.get("avoid_tools"))
    role = data.get("role")
    role = " ".join(str(role).split()) if role else None
    priorities = _clean_priorities(data.get("priorities"))
    budget = data.get("budget") if data.get("budget") in ("any", "free", "freemium", "paid") else "any"
    skill = data.get("skill_level") if data.get("skill_level") in ("any", "beginner", "intermediate", "advanced") else "any"

    if not (owned or avoid or role or priorities or budget != "any" or skill != "any"):
        return None
    return {
        "owned_tools": owned,
        "avoid_tools": avoid,
        "role": role,
        "priorities": priorities,
        "budget": budget,
        "skill_level": skill,
    }


_PRIORITY_PHRASES = {
    "cost": "low cost",
    "speed": "speed",
    "quality": "output quality",
    "privacy": "privacy",
    "automation": "automation",
    "ease_of_use": "ease of use",
    "integrations": "integrations with their existing tools",
}


def personalization_prompt_block(ctx: dict[str, Any] | None) -> str:
    """Render the user's stack/role/priorities as a short ranker instruction.

    Returns "" when there is nothing to personalize, so the ranker prompt is
    byte-for-byte unchanged on the non-personalized path.
    """
    if not ctx:
        return ""
    lines: list[str] = []
    if ctx.get("role"):
        lines.append(f"- The user describes themselves as: {ctx['role']}.")
    owned = ctx.get("owned_tools") or []
    if owned:
        lines.append(
            "- The user already uses: " + ", ".join(owned[:15]) + ". "
            "Prefer tools that complement this stack; do NOT recommend a near-duplicate of a tool they already have, "
            "and when relevant note how a pick fits alongside what they use."
        )
    priorities = ctx.get("priorities") or []
    if priorities:
        phrases = [_PRIORITY_PHRASES.get(p, p) for p in priorities]
        lines.append(f"- They care most about (in order): {', '.join(phrases)}. Weigh these when choosing and explaining.")
    if ctx.get("budget") and ctx["budget"] != "any":
        lines.append(f"- Budget preference: {ctx['budget']}.")
    if ctx.get("skill_level") and ctx["skill_level"] != "any":
        lines.append(f"- Skill level: {ctx['skill_level']}. Match tool complexity to this.")
    if not lines:
        return ""
    return (
        "\nPersonalization — tailor the shortlist and each reason to THIS user:\n"
        + "\n".join(lines)
        + "\nKeep reasons grounded in the candidate data; personalize the emphasis, do not invent facts.\n"
    )


def truncate_field_text(value: Any, max_chars: int) -> str:
    """Whitespace-normalize and cut long catalog text at a word boundary."""
    text = " ".join(str(value or "").split())
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:.")
    return f"{cut} …"


def compact_rank_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Prompt-only view of a retrieval candidate for the LLM ranker.

    Keeps every field the ranking rules reference (categories, description,
    features, use cases, price) but bounds the free-text blobs — the rank call
    scales linearly with this payload, and it is the chat path's dominant
    latency. Price keeps the largest budget because free-tier/plan evidence
    lives there. Retrieval bookkeeping (score, retrieval_source) is dropped:
    the ranker is instructed not to use retrieval order anyway, and the id is
    what maps selections back to the catalog.
    """
    claims = candidate.get("evidence_claims")
    if not isinstance(claims, list):
        claims = extract_evidence_claims(
            {
                "Name": candidate.get("name", ""),
                "Source_URL": candidate.get("source_url", ""),
                "Tool_link": candidate.get("tool_link", ""),
                "Description": candidate.get("description", ""),
                "Features": candidate.get("features", ""),
                "Use_cases": candidate.get("use_cases", ""),
                "Pros": candidate.get("pros", ""),
            },
            int(candidate["id"]),
            max_claims=6,
        )
    compact_claims = [
        {
            "id": str(claim.get("id") or ""),
            "source_field": str(claim.get("source_field") or ""),
            "quote": truncate_field_text(
                claim.get("source_quote") or claim.get("statement"), 280
            ),
        }
        for claim in claims[:6]
        if claim.get("id") and (claim.get("source_quote") or claim.get("statement"))
    ]
    return {
        "id": int(candidate["id"]),
        "name": str(candidate.get("name", "")),
        "categories": str(candidate.get("categories", "")),
        "price": truncate_field_text(candidate.get("price"), 400),
        # Keep the short promise for context; capability decisions must cite one
        # of the exact claim IDs below rather than relying on this prose.
        "description": truncate_field_text(candidate.get("description"), 280),
        "evidence_claims": compact_claims,
    }


def compact_hit_for_prompt(hit: dict[str, Any]) -> dict[str, Any]:
    meta = hit.get("meta") or {}
    return {
        "name": meta.get("Name", ""),
        "categories": meta.get("Categories", ""),
        "price": meta.get("Price", ""),
        "why": hit.get("why", ""),
        "best_for": hit.get("best_for", ""),
    }


def normalize_advisor_intent(value: Any, query: str) -> dict[str, Any] | None:
    """Validate a model-produced, open-vocabulary functional requirement set."""
    if not isinstance(value, dict):
        return None
    goal = normalize_display_text(value.get("goal"))[:240]
    raw_requirements = value.get("requirements")
    if not goal or not isinstance(raw_requirements, list):
        return None

    requirements: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_requirements[:8]):
        if not isinstance(raw, dict):
            continue
        statement = normalize_display_text(raw.get("statement"))[:220]
        if not statement:
            continue
        raw_id = re.sub(
            r"[^a-z0-9_-]+", "_", str(raw.get("id") or "").strip().lower()
        ).strip("_")[:48]
        requirement_id = raw_id or f"requirement_{index + 1}"
        if requirement_id in seen_ids:
            requirement_id = f"{requirement_id}_{index + 1}"
        seen_ids.add(requirement_id)
        importance = (
            "preferred" if raw.get("importance") == "preferred" else "required"
        )
        requirements.append({
            "id": requirement_id,
            "statement": statement,
            "importance": importance,
        })
    if not requirements:
        return None
    if not any(item["importance"] == "required" for item in requirements):
        requirements[0]["importance"] = "required"

    def clean_list(raw: Any) -> list[str]:
        if not isinstance(raw, list):
            return []
        values = []
        seen: set[str] = set()
        for item in raw[:6]:
            text = normalize_display_text(item)[:160]
            key = text.casefold()
            if text and key not in seen:
                seen.add(key)
                values.append(text)
        return values

    return {
        "goal": goal or request_goal(query),
        "inputs": clean_list(value.get("inputs")),
        "outputs": clean_list(value.get("outputs")),
        "requirements": requirements,
        "source": "llm",
    }


def validated_requirement_assessments(
    raw_value: Any,
    intent: dict[str, Any] | None,
    candidate: dict[str, Any],
    *,
    claim_refs: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Bind assessments to exact claims; invented evidence becomes Unknown."""
    if not intent:
        return []
    requirements = {
        str(item.get("id")): item
        for item in intent.get("requirements") or []
        if item.get("id")
    }
    claim_lookup = {
        str(claim.get("id")): claim
        for claim in candidate.get("evidence_claims") or []
        if claim.get("id")
    }
    raw_by_requirement: dict[str, dict[str, Any]] = {}
    if isinstance(raw_value, list):
        for raw in raw_value:
            if not isinstance(raw, dict):
                continue
            requirement_id = str(raw.get("requirement_id") or "")
            if requirement_id in requirements and requirement_id not in raw_by_requirement:
                raw_by_requirement[requirement_id] = raw

    assessments = []
    allowed_statuses = {"supported", "partial", "unsupported", "unknown"}
    for requirement_id in requirements:
        raw = raw_by_requirement.get(requirement_id, {})
        status = str(raw.get("status") or "unknown")
        if status not in allowed_statuses:
            status = "unknown"
        evidence_ids = raw.get("evidence_claim_ids")
        if not isinstance(evidence_ids, list):
            evidence_ids = []
        evidence = []
        seen: set[str] = set()
        for claim_id in evidence_ids[:3]:
            key = str(claim_id or "")
            if claim_refs is not None:
                # Only references actually shown for THIS tool are valid.
                key = claim_refs.get(key, "")
            claim = claim_lookup.get(key)
            if not claim or key in seen:
                continue
            seen.add(key)
            evidence.append({
                "id": key,
                "statement": str(
                    claim.get("statement") or claim.get("source_quote") or ""
                ),
                "source_field": str(claim.get("source_field") or "catalogue"),
                "source_quote": str(
                    claim.get("source_quote") or claim.get("statement") or ""
                ),
                "source_url": claim.get("source_url"),
                "evidence_status": "catalogue_record",
            })
        # Positive, partial, and negative product claims all need evidence. No
        # valid source ID means we genuinely do not know, regardless of what the
        # model tried to assert.
        if status != "unknown" and not evidence:
            status = "unknown"
        assessments.append({
            "requirement_id": requirement_id,
            "status": status,
            "evidence": evidence,
        })
    return assessments


def requirement_coverage_score(
    assessments: list[dict[str, Any]],
    intent: dict[str, Any] | None,
) -> float | None:
    if not intent or not assessments:
        return None
    importance = {
        str(item.get("id")): str(item.get("importance") or "required")
        for item in intent.get("requirements") or []
    }
    values = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0, "unknown": 0.0}
    required = [
        values.get(str(item.get("status")), 0.0)
        for item in assessments
        if importance.get(str(item.get("requirement_id"))) == "required"
    ]
    preferred = [
        values.get(str(item.get("status")), 0.0)
        for item in assessments
        if importance.get(str(item.get("requirement_id"))) == "preferred"
    ]
    if not required:
        return None
    required_score = sum(required) / len(required)
    preferred_score = sum(preferred) / len(preferred) if preferred else 0.0
    return required_score * 0.9 + preferred_score * 0.1


def sanitize_reason(reason: Any, name: str = "This tool", query: str = "") -> str:
    text = normalize_display_text(reason)
    if not text:
        return local_reason(query, {"Name": name})

    query_clean = " ".join(str(query or "").split())
    if query_clean:
        text = text.replace(query_clean, request_goal(query_clean))

    for pattern in INSTRUCTION_LEAK_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    text = normalize_display_text(text)

    if not text:
        text = f"{name} matches this request based on its listed features."

    completed = complete_sentences(text, MAX_REASON_CHARS, max_sentences=2)
    if completed:
        return completed

    goal = request_goal(query)
    return f"{name} matches {goal} based on its listed features."


def complete_sentences(value: Any, max_chars: int, max_sentences: int = 2) -> str:
    text = normalize_display_text(value)
    if not text:
        return ""
    sentences = [ensure_terminal_punctuation(s) for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    selected = []
    for sentence in sentences:
        if not sentence:
            continue
        candidate = " ".join([*selected, sentence])
        if len(candidate) <= max_chars:
            selected.append(sentence)
        if len(selected) >= max_sentences:
            break
    if selected:
        return " ".join(selected)
    if len(text) <= max_chars:
        return ensure_terminal_punctuation(text)
    return ""


_SEARCH_INDEX_CACHE: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}


def _compute_search_tokens(meta: dict[str, Any]) -> dict[str, Any]:
    name = str(meta.get("Name", "")).lower()
    categories = str(meta.get("Categories", "")).lower()
    description = str(meta.get("Description", "")).lower()
    text_items = tokens(meta_text(meta))
    text_counts: dict[str, int] = {}
    for item in text_items:
        text_counts[item] = text_counts.get(item, 0) + 1
    return {
        "categories": categories,
        "name_items": set(tokens(name)),
        "category_items": set(tokens(categories)),
        "description_items": set(tokens(description)),
        "text_set": set(text_items),
        "text_counts": text_counts,
        "blob_tokens": set(tokens(metadata_blob(meta))),
        "coding_score": coding_tool_score(meta),
        "is_free": is_free_tool(meta),
        "is_paid": is_paid_tool(meta),
        "is_open_source": is_open_source_tool(meta),
        "is_strict_open_source": is_strict_open_source_tool(meta),
    }


_SEARCH_SETS = ("name_items", "category_items", "description_items", "text_set", "blob_tokens")


def _search_cache_path(meta_path: str) -> str:
    # The data is baked into the image, not downloaded at runtime. Only
    # accept a cache from the exact catalogue and search implementation.
    digest = hashlib.sha256()
    for path in (meta_path, __file__, os.path.join(os.path.dirname(__file__), "claims.py")):
        with open(path, "rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    return f"{meta_path}.{digest.hexdigest()}.search.gz"


def build_search_cache(meta_path: str) -> None:
    """Image build step. Plain JSON, no executable deserialization or API key."""
    with open(meta_path, encoding="utf-8") as source, gzip.open(
        _search_cache_path(meta_path), "wt", encoding="utf-8", compresslevel=3
    ) as target:
        for line in source:
            row = _compute_search_tokens(json.loads(line))
            target.write(json.dumps(row, default=sorted, separators=(",", ":")) + "\n")


def _load_search_cache(meta_path: str, count: int) -> list[dict[str, Any]] | None:
    try:
        with gzip.open(_search_cache_path(meta_path), "rt", encoding="utf-8") as source:
            rows = []
            for line in source:
                row = json.loads(line)
                for field in _SEARCH_SETS:
                    row[field] = set(row[field])
                rows.append(row)
            if len(rows) == count:
                return rows
    except FileNotFoundError:
        return None
    except (OSError, EOFError, ValueError, TypeError, KeyError, zlib.error):
        pass
    logger.warning("Invalid precomputed search data; rebuilding from catalogue.")
    return None


def _search_index(
    meta_rows: list[dict[str, Any]], *, warm_path: str | None = None
) -> list[dict[str, Any]]:
    """Per-tool tokens/flags computed once and cached by row-list identity, so the
    keyword and coding-rescue scans stop re-running regex over every tool on every
    request (the dominant per-request CPU cost on a throttled instance)."""
    key = id(meta_rows)
    entry = _SEARCH_INDEX_CACHE.get(key)
    # Hold a reference to meta_rows and verify identity with `is`: this keeps the list
    # alive (so its id can't be reused) and guards against id() collisions after GC.
    if entry is not None and entry[0] is meta_rows:
        return entry[1]
    index = _load_search_cache(warm_path, len(meta_rows)) if warm_path else None
    if index is None:
        index = [_compute_search_tokens(meta) for meta in meta_rows]
    elif warm_path:
        logger.info("Loaded precomputed search data for %d tools", len(index))
    if len(_SEARCH_INDEX_CACHE) > 8:
        _SEARCH_INDEX_CACHE.clear()
    _SEARCH_INDEX_CACHE[key] = (meta_rows, index)
    return index


def keyword_scores(q: str, k: int, meta_rows: list[dict[str, Any]]) -> list[tuple[float, int]]:
    terms = query_terms(q)
    if not terms:
        return []
    free_only = requires_free_only(q)
    paid_only = requires_paid_only(q)
    open_source_only = requires_open_source(q)
    strict_open_source = requires_strict_open_source(q)
    ranking_terms = [term for term in terms if term not in FREE_FILTER_WORDS]
    if free_only and not ranking_terms:
        return []

    # Query-only classifications: evaluate these regex predicates ONCE here instead of
    # re-running ~17 of them on every one of the ~2.2k tools inside the loop below
    # (the dominant per-request CPU cost on a throttled instance). Order preserved.
    domain_filters = (
        (is_healthcare_notes_query, is_healthcare_notes_tool),
        (is_legal_contract_query, is_legal_contract_tool),
        (is_security_training_query, is_security_training_tool),
        (is_private_document_chat_query, is_private_document_chat_tool),
        (is_support_chatbot_query, is_support_chatbot_tool),
        (is_local_chatbot_ui_query, is_local_chatbot_ui_tool),
        (is_invoice_workflow_query, is_invoice_workflow_tool),
        (is_general_workflow_query, is_general_workflow_tool),
        (is_privacy_compliance_query, is_privacy_compliance_tool),
        (is_child_education_query, is_child_education_tool),
        (is_marketing_query, is_marketing_tool),
        (is_note_or_transcription_query, is_note_or_transcription_tool),
    )
    active_domain_tool = None
    for q_pred, tool_pred in domain_filters:
        if q_pred(q):
            active_domain_tool = tool_pred
            break
    writing_q = is_writing_query(q)
    marketing_q = is_marketing_query(q)
    coding_or_chatbot_q = is_coding_query(q) or is_chatbot_query(q)
    business_terms_q = any(t in terms for t in ("business", "marketing", "competitor", "social", "seo"))

    index = _search_index(meta_rows)
    scored = []
    for idx, meta in enumerate(meta_rows):
        tok = index[idx]
        if free_only and not tok["is_free"]:
            continue
        if paid_only and (tok["is_free"] or not tok["is_paid"]):
            continue
        if open_source_only and not (tok["is_strict_open_source"] if strict_open_source else tok["is_open_source"]):
            continue

        text_set = tok["text_set"]
        categories = tok["categories"]
        category_items = tok["category_items"]
        name_items = tok["name_items"]
        description_items = tok["description_items"]

        score = 0.0
        for term in ranking_terms:
            if term in name_items:
                score += 8.0
            if term in category_items:
                score += 6.0
            if term in description_items:
                score += 2.0
            if term in text_set:
                score += min(tok["text_counts"].get(term, 0), 4) * 0.5

        task_score = score
        if free_only and task_score <= 0:
            continue
        if "free" in terms and tok["is_free"]:
            score += 4.0
        if paid_only and tok["is_paid"] and not tok["is_free"]:
            score += 8.0
        if open_source_only and (tok["is_strict_open_source"] if strict_open_source else tok["is_open_source"]):
            score += 12.0
        if writing_q:
            if any(term in category_items for term in ("writing", "copywriting", "seo", "marketing")):
                score += 10.0
        elif marketing_q:
            # When marketing is the required domain, every surviving tool
            # receives this bonus. Check eligibility only once, below.
            if active_domain_tool is is_marketing_tool or is_marketing_tool(meta):
                score += 12.0
        elif coding_or_chatbot_q:
            if any(cat in categories for cat in _DEV_ON_TOPIC_CATEGORIES):
                score += 10.0
            if any(cat in categories for cat in _DEV_OFF_TOPIC_CATEGORIES):
                score -= 10.0
        elif business_terms_q:
            if any(term in categories for term in ("fitness", "health", "fun tools", "dating")):
                score -= 8.0

        if score >= 4.0:
            scored.append((score, idx))

    scored.sort(reverse=True, key=lambda item: item[0])
    # Domain checks inspect the full record but never change the score.
    # Walk the stable ranking until k eligible rows survive. Never pre-cut
    # the pool: a specialist may rank below many irrelevant matches.
    eligible = []
    for score, idx in scored:
        meta = meta_rows[idx]
        if active_domain_tool is not None:
            if not active_domain_tool(meta):
                continue
        elif off_topic_for_query(q, index[idx]["categories"], meta):
            continue
        eligible.append((score, idx))
        if len(eligible) == k:
            break
    return eligible[:k]


def keyword_search(q: str, k: int, meta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "score": float(score),
            "meta": compact_meta(meta_rows[idx]),
            "why": local_reason(q, meta_rows[idx]),
        }
        for score, idx in keyword_scores(q, k, meta_rows)
    ]


# Query classifier paired with the tool classifier that vouches for that domain.
# Order is significant — the first matching query rule wins — and matches the
# cascade this replaced.
DOMAIN_RULES = (
    (is_security_training_query, is_security_training_tool),
    (is_healthcare_notes_query, is_healthcare_notes_tool),
    (is_legal_contract_query, is_legal_contract_tool),
    (is_private_document_chat_query, is_private_document_chat_tool),
    (is_support_chatbot_query, is_support_chatbot_tool),
    (is_local_chatbot_ui_query, is_local_chatbot_ui_tool),
    (is_invoice_workflow_query, is_invoice_workflow_tool),
    (is_general_workflow_query, is_general_workflow_tool),
    (is_privacy_compliance_query, is_privacy_compliance_tool),
    (is_child_education_query, is_child_education_tool),
    (is_video_query, is_video_tool),
    (is_marketing_query, is_marketing_tool),
    (is_note_or_transcription_query, is_note_or_transcription_tool),
)


def active_domain_rule(q: str):
    """The tool classifier for this query's domain, or None if it matches no
    domain. None matters: it means no rule can vouch for a tool on its full
    text, so callers must not treat 'no domain' as 'anything goes'."""
    for query_rule, tool_rule in DOMAIN_RULES:
        if query_rule(q):
            return tool_rule
    return None


def matches_query_domain(q: str, meta: dict[str, Any]) -> bool:
    tool_rule = active_domain_rule(q)
    return True if tool_rule is None else tool_rule(meta)


def filter_hits_for_query_domain(hits: list[dict[str, Any]], q: str) -> list[dict[str, Any]]:
    rule = active_domain_rule(q)
    return [hit for hit in hits if rule is None or rule(hit.get("meta") or {})]


def filter_candidates_for_query_domain(
    candidates: list[dict[str, Any]],
    q: str,
    meta_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    # Classify the request once, not once per candidate. Keep both the
    # per-tool evidence check and the independent claim-based rescue.
    rule = active_domain_rule(q)
    return [
        candidate for candidate in candidates
        if (
            rule is None or rule(meta_rows[int(candidate["id"])])
            or direct_claim_supports_query(q, candidate)
        )
    ]


def direct_claim_supports_query(q: str, candidate: dict[str, Any]) -> bool:
    """Allow a strong open-vocabulary claim to rescue a new specialist.

    Domain classifiers remain useful coarse guards, but they cannot know the
    vocabulary of every future product. Only claims actually retrieved for this
    query (they carry ``similarity``) may bypass that coarse classifier.
    """
    if "capability_claim" not in candidate_retrieval_scores(candidate):
        return False
    raw_query_tokens = {
        token for token in tokens(strip_instruction_text(q))
        if len(token) >= 3 and token not in {
            "the", "and", "for", "with", "from", "that", "this", "tool",
            "tools", "software", "best", "need", "want", "find", "using",
        }
    }
    for claim in candidate.get("evidence_claims") or []:
        try:
            similarity = float(claim.get("similarity"))
        except (TypeError, ValueError):
            continue
        statement_tokens = set(tokens(
            str(claim.get("source_quote") or claim.get("statement") or "")
        ))
        overlap = raw_query_tokens & statement_tokens
        retrieval_kind = str(claim.get("retrieval_kind") or "semantic")
        if retrieval_kind == "lexical":
            needed = 1 if len(raw_query_tokens) <= 2 else 2
            if len(overlap) >= needed and similarity >= 0.25:
                return True
        elif similarity >= 0.62 or (similarity >= 0.42 and overlap):
            return True
    return False


def candidate_is_on_topic(
    q: str,
    candidate: dict[str, Any],
    meta: dict[str, Any],
) -> bool:
    """Use the known-domain guard, with a grounded route for novel tools."""
    categories = str(candidate.get("categories") or meta.get("Categories") or "")
    return (
        not off_topic_for_query(q, categories, meta)
        or direct_claim_supports_query(q, candidate)
    )


def coding_rescue_scores(q: str, k: int, meta_rows: list[dict[str, Any]]) -> list[tuple[float, int]]:
    """Find dedicated coding tools that keyword search may miss because the query
    contains generic words like "writing" alongside "Python code"."""
    query_tokens = set(tokens(q))
    query_tokens |= {"code"} if "coding" in query_tokens else set()
    index = _search_index(meta_rows)
    scored: list[tuple[float, int]] = []
    for idx, meta in enumerate(meta_rows):
        tok = index[idx]
        base = tok["coding_score"]
        if base < 25:
            continue
        overlap = query_tokens & tok["blob_tokens"]
        coding_overlap = overlap & {
            "code", "coding", "python", "debug", "debugging", "autocomplete",
            "developer", "programming", "repository", "repositories", "github",
            "pull", "request", "review", "ide",
        }
        if not coding_overlap:
            continue
        scored.append((float(base + len(coding_overlap) * 5), idx))
    scored.sort(reverse=True, key=lambda item: item[0])
    return scored[:k]


def recommendation_message(
    hits: list[dict[str, Any]],
    query: str = "",
    mode: str = "balanced",
    pick_best: bool = False,
) -> str:
    mode = normalize_mode(mode)
    names = [
        str((hit.get("meta") or {}).get("Name", "")).strip()
        for hit in hits
        if (hit.get("meta") or {}).get("Name")
    ]
    names = [name for name in names if name]
    if not names:
        if pick_best:
            return "I need the earlier results first. Run a search, then I can pick the single best option from them."
        if requires_free_only(query):
            return "I could not find a strong free match. Try changing the task or allowing free trials and freemium plans."
        return "I could not find a strong match. Try adding the task, budget, and any must-have integrations."

    goal = request_goal(query)
    first = names[0]

    if pick_best:
        why = complete_sentences(str((hits[0].get("why") or "")).strip(), 260, max_sentences=2)
        lead = f"I would pick {first} for {goal}."
        return clean_assistant_message(f"{lead} {why}".strip() if why else lead)

    if mode == MODE_ONE_BEST:
        why = complete_sentences(str((hits[0].get("why") or "")).strip(), 220, max_sentences=1)
        message = f"My top pick for {goal} is {first}."
        if why:
            message = f"{message} {why}"
        return clean_assistant_message(message)

    if mode == MODE_COMPARE:
        if len(names) >= 2:
            listed = human_join(names[: min(3, len(names))])
            return clean_assistant_message(
                f"Here is a side-by-side comparison for {goal}: {listed}. Check the fit and tradeoff notes on each card."
            )
        return clean_assistant_message(f"I only found {first} as a clear match for {goal}, so there is little to compare yet.")

    if len(names) == 1:
        why = complete_sentences(str((hits[0].get("why") or "")).strip(), 220, max_sentences=1)
        message = f"Start with {first}."
        if why:
            message = f"{message} {why}"
        return clean_assistant_message(message)

    second = names[1]
    return clean_assistant_message(f"Start with {first}. Compare it with {second} if you want another good option.")


def shortlist_explanation_message(hits: list[dict[str, Any]], query: str) -> str:
    names = [
        str((hit.get("meta") or {}).get("Name", "")).strip()
        for hit in hits
        if (hit.get("meta") or {}).get("Name")
    ]
    names = [name for name in names if name]
    if not names:
        return "I can explain the current shortlist after a search, but I need the previous results to do that."

    goal = request_goal(query)
    if len(names) == 1:
        return recommendation_message(hits, query, MODE_ONE_BEST, pick_best=True)

    first = names[0]
    alternatives = human_join(names[1:min(3, len(names))])
    reason = complete_sentences(str(hits[0].get("why") or ""), 180, max_sentences=1)
    message = (
        f"I chose these because they are the strongest matches I found for {goal}. "
        f"{first} is the best first pick"
    )
    if reason:
        message += f": {reason}"
    else:
        message += "."
    if alternatives:
        message += f" {alternatives} are useful alternatives to compare before choosing."
    return clean_assistant_message(message)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def mmr_rerank(
    candidates: list[dict[str, Any]],
    embeddings: np.ndarray,
    lambda_: float = 0.7,
    top_k: int = 30,
) -> list[dict[str, Any]]:
    n = len(candidates)
    if n == 0:
        return []

    max_score = max(c["score"] for c in candidates) or 1.0
    relevance = np.fromiter(
        (c["score"] / max_score for c in candidates), dtype=np.float64, count=n
    )

    # Embedding rows are L2-normalized at load (see normalize_l2), so cosine == dot
    # product and the full pairwise similarity matrix is a single matmul. Each
    # candidate's max similarity to the already-selected set is tracked incrementally
    # instead of recomputing every pair on every pass (was O(top_k^2 * n) Python calls).
    # float64 mirrors the original per-pair arithmetic so ordering is unchanged.
    sim = embeddings.astype(np.float64, copy=False) @ embeddings.T.astype(np.float64, copy=False)
    selected_indices: list[int] = []
    candidate_mask = np.ones(n, dtype=bool)
    # Similarities can be negative, so there is no zero floor: until something is
    # selected the diversity penalty is 0, then it becomes the true running max.
    max_sim = np.zeros(n, dtype=np.float64)
    have_selection = False

    for _ in range(min(top_k, n)):
        mmr = lambda_ * relevance - (1.0 - lambda_) * max_sim
        mmr[~candidate_mask] = -np.inf
        best_idx = int(np.argmax(mmr))
        if not candidate_mask[best_idx]:
            break
        selected_indices.append(best_idx)
        candidate_mask[best_idx] = False
        if have_selection:
            np.maximum(max_sim, sim[best_idx], out=max_sim)
        else:
            max_sim = sim[best_idx].copy()
            have_selection = True

    return [candidates[i] for i in selected_indices]


RETRIEVAL_CHANNELS = (
    "capability_claim",
    "keyword",
    "semantic",
    "coding_rescue",
)


def candidate_retrieval_scores(candidate: dict[str, Any]) -> dict[str, float]:
    """Return comparable per-channel retrieval evidence for a candidate.

    Older cached/test candidates have only ``score`` and ``retrieval_source``;
    keep accepting those so this rollout does not invalidate existing data.
    """
    raw = candidate.get("retrieval_scores")
    if isinstance(raw, dict):
        scores: dict[str, float] = {}
        for channel, value in raw.items():
            if channel not in RETRIEVAL_CHANNELS:
                continue
            try:
                scores[channel] = float(value)
            except (TypeError, ValueError):
                continue
        if scores:
            return scores

    source = str(candidate.get("retrieval_source") or "faiss").lower()
    try:
        score = float(candidate.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.0
    scores = {}
    if "claim" in source:
        scores["capability_claim"] = score
    if "keyword" in source or "hybrid" in source:
        scores["keyword"] = score
    if "coding_rescue" in source:
        scores["coding_rescue"] = score
    if "faiss" in source or "hybrid" in source or not scores:
        scores["semantic"] = score
    return scores


def fuse_retrieval_channels(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fuse retrieval channels without comparing incompatible raw scores.

    FAISS cosine scores, keyword points and claim similarities use different
    numeric scales. Taking their raw maximum made a keyword score such as 8.0
    dominate a strong 0.9 semantic/claim match. Rank fusion makes the best tool
    from each channel comparable, while giving a small bonus to tools confirmed
    by more than one independent path.
    """
    if not candidates:
        return []

    channel_ranks: dict[str, dict[int, int]] = {}
    for channel in RETRIEVAL_CHANNELS:
        ranked = [
            (candidate_retrieval_scores(candidate).get(channel), index)
            for index, candidate in enumerate(candidates)
        ]
        ranked = [item for item in ranked if item[0] is not None]
        ranked.sort(key=lambda item: float(item[0]), reverse=True)
        channel_ranks[channel] = {
            index: rank for rank, (_, index) in enumerate(ranked, start=1)
        }

    fused: list[dict[str, Any]] = []
    for index, original in enumerate(candidates):
        candidate = dict(original)
        scores = candidate_retrieval_scores(candidate)
        contributions = [
            1.0 / (2.0 + channel_ranks[channel][index])
            for channel in scores
            if index in channel_ranks.get(channel, {})
        ]
        # The best independent route supplies the main relevance signal. Extra
        # routes corroborate it, but cannot overwhelm a single exact specialist.
        best = max(contributions, default=0.0)
        corroboration = sum(contributions) - best
        candidate["retrieval_scores"] = scores
        candidate["score"] = best + (0.20 * corroboration)
        fused.append(candidate)

    fused.sort(key=lambda candidate: float(candidate.get("score", 0.0)), reverse=True)
    return fused


def retrieval_channel_champions(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the strongest distinct candidate from every available route."""
    champions: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for channel in RETRIEVAL_CHANNELS:
        eligible = [
            candidate for candidate in candidates
            if channel in candidate_retrieval_scores(candidate)
        ]
        if not eligible:
            continue
        champion = max(
            eligible,
            key=lambda candidate: candidate_retrieval_scores(candidate)[channel],
        )
        candidate_id = int(champion["id"])
        if candidate_id not in seen_ids:
            seen_ids.add(candidate_id)
            champions.append(champion)
    champions.sort(key=lambda candidate: float(candidate.get("score", 0.0)), reverse=True)
    return champions


def evidence_balanced_mmr_rerank(
    candidates: list[dict[str, Any]],
    embeddings: np.ndarray,
    lambda_: float = 0.7,
    top_k: int = 30,
) -> list[dict[str, Any]]:
    """Diversify while keeping each retrieval route represented.

    This is the long-tail guardrail: a tool rescued by an exact feature claim
    cannot be silently removed merely because broad semantic candidates are
    numerous. The LLM still decides whether that specialist actually wins.
    """
    if not candidates or top_k <= 0:
        return []
    fused = fuse_retrieval_channels(candidates)
    embedding_by_id = {
        int(candidate["id"]): embeddings[index]
        for index, candidate in enumerate(candidates)
    }
    fused_embeddings = np.asarray(
        [embedding_by_id[int(candidate["id"])] for candidate in fused],
        dtype="float32",
    )
    diversified = mmr_rerank(
        fused,
        fused_embeddings,
        lambda_=lambda_,
        top_k=min(top_k, len(fused)),
    )

    champions = retrieval_channel_champions(fused)
    if len(champions) > top_k:
        champions = champions[:top_k]
    champion_ids = {int(candidate["id"]) for candidate in champions}
    result = [*champions]
    result.extend(
        candidate for candidate in diversified
        if int(candidate["id"]) not in champion_ids
    )
    return result[: min(top_k, len(result))]


def rank_candidate_budget(
    configured_rank_k: int,
    max_rank_k: int,
    final_k: int,
    candidates: list[dict[str, Any]],
) -> int:
    """Bound prompt size while allowing multiple retrieval routes to compete."""
    if not candidates:
        return 0
    channel_count = len({
        channel
        for candidate in candidates
        for channel in candidate_retrieval_scores(candidate)
    })
    evidence_floor = final_k * (4 if channel_count >= 3 else 3)
    desired = max(configured_rank_k, final_k, evidence_floor)
    return min(len(candidates), max(max_rank_k, final_k), desired)


# === Structured output schemas ===
# Strict json_schema definitions for every JSON-returning LLM call. Strict mode
# eliminates the "model returned unusable JSON" failure class; _chat_create
# downgrades to json_object automatically if the model rejects json_schema.

# The exact action/tool vocabulary the planner is allowed to emit. Constraining
# these as schema enums means the model literally cannot return an out-of-band
# action — the previous main cause of chat_decision_invalid fallbacks. `None`
# stays valid because the planner may set only one of action/tool.
PLANNER_ACTION_ENUM = [
    "chat_only", "clarify", "recommend", "refine",
    "explain_shortlist", "explain_best", "pick_best",
    "show_alternative", "tool_question", "criterion", "explain_last",
    None,
]
PLANNER_TOOL_ENUM = [
    "none", "search_tools", "refine_search", "get_more_tools",
    "compare_tools", "explain_recommendation", "pick_best", "answer_tool_question",
    None,
]

PLANNER_DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": ["string", "null"], "enum": PLANNER_ACTION_ENUM},
        "tool": {"type": ["string", "null"], "enum": PLANNER_TOOL_ENUM},
        "message": {"type": ["string", "null"]},
        "refined_query": {"type": ["string", "null"]},
        "filters": {
            "type": ["object", "null"],
            "properties": {
                "budget": {"type": ["string", "null"], "enum": ["any", "free", "freemium", "paid", None]},
                "privacy": {"type": ["string", "null"], "enum": ["standard", "privacy-first", "local-first", None]},
                "integrations": {"type": ["array", "null"], "items": {"type": "string"}},
                "categories": {"type": ["array", "null"], "items": {"type": "string"}},
                "platforms": {"type": ["array", "null"], "items": {"type": "string"}},
                "skill_level": {"type": ["string", "null"], "enum": ["any", "beginner", "intermediate", "advanced", None]},
            },
            "required": ["budget", "privacy", "integrations", "categories", "platforms", "skill_level"],
            "additionalProperties": False,
        },
        "mode": {"type": ["string", "null"]},
    },
    "required": ["action", "tool", "message", "refined_query", "filters", "mode"],
    "additionalProperties": False,
}

def _rank_selection_schema(checks: str, req: str, refs: str) -> dict[str, Any]:
    """Same required fields and enums for both model wire formats."""
    return {
        "type": "object",
        "properties": {
            "intent": {
                "type": "object",
                "properties": {
                    "goal": {"type": "string"},
                    "inputs": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "outputs": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "requirements": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "statement": {"type": "string"},
                                "importance": {
                                    "type": "string",
                                    "enum": ["required", "preferred"],
                                },
                            },
                            "required": ["id", "statement", "importance"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["goal", "inputs", "outputs", "requirements"],
                "additionalProperties": False,
            },
            "selected": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer"},
                        "reason": {"type": "string"},
                        "tradeoff": {"type": "string"},
                        "best_for": {"type": "string"},
                        checks: {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    req: {"type": "string"},
                                    "status": {
                                        "type": "string",
                                        "enum": [
                                            "supported", "partial",
                                            "unsupported", "unknown",
                                        ],
                                    },
                                    refs: {
                                        "type": "array",
                                        "items": {"type": "string"},
                                    },
                                },
                                "required": [
                                    req, "status", refs,
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [
                        "id", "reason", "tradeoff", "best_for",
                        checks,
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["intent", "selected"],
        "additionalProperties": False,
    }


RANK_SELECTION_SCHEMA = _rank_selection_schema(
    "requirement_assessments", "requirement_id", "evidence_claim_ids"
)
WORKFLOW_RANK_SCHEMA = _rank_selection_schema("checks", "req", "refs")

# The catalogue graph consumes the ordered IDs, not presentation copy. Preserve
# intent and explicit per-requirement citations; never infer support by position.
WORKFLOW_EVIDENCE_SCHEMA = _rank_selection_schema("checks", "req", "refs")
WORKFLOW_EVIDENCE_SCHEMA["properties"]["selected"]["items"] = {
    "type": "object", "additionalProperties": False, "required": ["id", "checks"],
    "properties": {"id": {"type": "integer"},
                   "checks": {"type": "array", "items": {"type": "string"}}},
}

# Keep the stage-only response short by omitting presentation copy, not
# by asking the provider to encode claim references with punctuation.
STAGE_EVIDENCE_SCHEMA = deepcopy(WORKFLOW_EVIDENCE_SCHEMA)
_STAGE_REQUIREMENTS = STAGE_EVIDENCE_SCHEMA["properties"]["intent"]["properties"]["requirements"]
_STAGE_REQUIREMENTS.update(minItems=1, maxItems=8)
_STAGE_REQUIREMENTS["items"]["properties"]["id"]["enum"] = [f"r{i}" for i in range(1, 9)]
_STAGE_SELECTION = STAGE_EVIDENCE_SCHEMA["properties"]["selected"]["items"]["properties"]
_STAGE_SELECTION["checks"] = deepcopy(WORKFLOW_RANK_SCHEMA["properties"]["selected"]["items"]["properties"]["checks"])
_STAGE_SELECTION["checks"].update(minItems=1, maxItems=8)
_STAGE_CHECK_FIELDS = _STAGE_SELECTION["checks"]["items"]["properties"]
# Only emit checks with evidence. Omitted requirements are restored as
# unknown by validated_requirement_assessments, not dropped from the plan.
_STAGE_CHECK_FIELDS["status"]["enum"] = ["supported", "partial", "unsupported"]
_STAGE_CHECK_FIELDS["refs"].update(minItems=1, maxItems=3)
_STAGE_CHECK_FIELDS["req"] = deepcopy(_STAGE_REQUIREMENTS["items"]["properties"]["id"])
_STAGE_CHECK = re.compile(r"([1-8])([+~-])(c[0-9]+(?:,c[0-9]+){0,2})|([1-8])\?")


def _stage_rank_schema(refs: dict[int, dict[str, str]], limit: int = 8) -> dict[str, Any]:
    """Constrain generated IDs without leaking one stage's choices into another."""
    schema = deepcopy(STAGE_EVIDENCE_SCHEMA)
    schema["properties"]["selected"]["maxItems"] = min(limit, len(refs))
    fields = schema["properties"]["selected"]["items"]["properties"]
    if refs:
        fields["id"]["enum"] = list(refs)
    # This limits references to the prompt. Still validate ownership per tool
    # below, including for providers that return plain JSON.
    claim_ids = [ref for claims in refs.values() for ref in claims]
    if claim_ids:
        fields["checks"]["items"]["properties"]["refs"]["items"]["enum"] = claim_ids
    return schema


def _unique_stage_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # JSON's usual last-write-wins behaviour could hide a negative check.
    result = dict(pairs)
    if len(result) != len(pairs):
        note_degradation("rank_stage_duplicate_key")
        raise ValueError("Ambiguous stage JSON")
    return result


def _expand_stage_rank(data: dict[str, Any]) -> None:
    """Restore the existing rank contract before normal validation and scoring.

    Also accept unambiguous compact rows from legacy replays. Don't infer
    IDs from list order, turn a bad preference into a requirement, or silently
    discard a malformed row and cache an apparently successful partial result.
    """
    intent = data.get("intent")
    requirements = intent.get("requirements") if isinstance(intent, dict) else None
    if not isinstance(requirements, list) or not 1 <= len(requirements) <= 8:
        note_degradation("rank_stage_requirements_count")
        raise ValueError("Invalid stage requirements")
    for i, entry in enumerate(requirements):
        if isinstance(entry, dict):
            continue
        match = isinstance(entry, str) and re.fullmatch(
            r"(r[1-8])\s+(required|preferred)\s*:\s*(\S.*)", entry.strip(), re.DOTALL
        )
        if not match:
            note_degradation("rank_stage_requirement_format")
            raise ValueError("Invalid stage requirement")
        rid, importance, statement = match.groups()
        requirements[i] = {"id": rid, "importance": importance, "statement": statement}
    selected = data["selected"]
    if len(selected) > 8:
        note_degradation("rank_stage_selection_count")
        raise ValueError("Excess stage selections")
    requirement_ids = set()
    for item in requirements:
        rid = item.get("id")
        if isinstance(rid, str) and rid in requirement_ids:
            note_degradation("rank_stage_requirement_duplicate")
            raise ValueError("Duplicate stage requirement")
        if (not isinstance(rid, str) or not re.fullmatch(r"r[1-8]", rid)
                or item.get("importance") not in ("required", "preferred")
                or not isinstance(item.get("statement"), str) or not item["statement"].strip()):
            note_degradation("rank_stage_requirement_format")
            raise ValueError("Invalid stage requirement")
        requirement_ids.add(rid)
    if not any(item["importance"] == "required" for item in requirements):
        note_degradation("rank_stage_missing_required")
        raise ValueError("Missing required stage job")
    # Tool-local errors must not discard independent alternatives. If the same
    # ID is repeated neither row wins; otherwise order would decide which
    # evidence (including an explicit negative assessment) survives.
    selected_ids = set()
    accepted = {}
    for entry in selected:
        if isinstance(entry, dict):
            tool_id = entry.get("id")
            checks = entry.get("checks", entry.get("requirement_assessments"))
        else:
            match = isinstance(entry, str) and re.fullmatch(r"([0-9]{1,12})\s*:(.*)", entry.strip(), re.DOTALL)
            if not match:
                note_degradation("rank_stage_selection_format")
                continue
            tool_id, checks = int(match[1]), match[2].split()
        if type(tool_id) is not int or tool_id < 0:
            note_degradation("rank_stage_selection_id")
            continue
        if tool_id in selected_ids:
            accepted.pop(tool_id, None)
            note_degradation("rank_stage_selection_duplicate")
            continue
        selected_ids.add(tool_id)
        if isinstance(entry, dict) and "checks" in entry and "requirement_assessments" in entry:
            note_degradation("rank_stage_ambiguous_fields")
            continue
        if not isinstance(checks, list):
            note_degradation("rank_stage_check_format")
            continue
        checks = _validated_stage_checks(checks, requirement_ids)
        if checks is not None:
            accepted[tool_id] = {"id": tool_id, "checks": checks}
    if selected and not accepted:
        note_degradation("rank_stage_no_usable_rows")
        raise ValueError("No usable stage selections")
    data["selected"] = list(accepted.values())


def _validated_stage_checks(checks: list[Any], requirement_ids: set[str]) -> list[dict[str, Any]] | None:
    """Isolate a bad tool without treating the rest of the rank as healthy.

    Return None for a corrupt row; [] means all assessments are unknown.
    Explicitly flag partial results so none are cached or timed as verified.
    Never include provider text or individual IDs in the diagnostics.
    """
    if len(checks) > len(requirement_ids):
        note_degradation("rank_stage_check_count")
        return None
    normalized = []
    seen = set()
    for check in checks:
        if isinstance(check, str):
            # Legacy compact replay / non-strict fallback: one check only.
            decoded = _evidence_checks({"checks": [check.strip()]}, lean=True)
            if len(decoded) == 1:
                check = {"req": decoded[0]["requirement_id"], "status": decoded[0]["status"],
                         "refs": decoded[0]["evidence_claim_ids"]}
        if not isinstance(check, dict):
            note_degradation("rank_stage_check_format")
            return None
        # A JSON-only fallback can use the original assessment field names.
        # Never pick between two aliases or infer missing IDs from array order.
        if "requirement_id" in check or "evidence_claim_ids" in check:
            if "req" in check or "refs" in check:
                note_degradation("rank_stage_ambiguous_fields")
                return None
            check = {"req": check.get("requirement_id"), "status": check.get("status"),
                     "refs": check.get("evidence_claim_ids")}
        req, status, refs = check.get("req"), check.get("status"), check.get("refs")
        if not isinstance(req, str) or req not in requirement_ids or req in seen:
            note_degradation("rank_stage_check_requirement")
            return None
        # Legacy and JSON-only replies can still explicitly say unknown.
        if not isinstance(refs, list) or (
            status != "unknown" and status not in _STAGE_CHECK_FIELDS["status"]["enum"]
        ):
            note_degradation("rank_stage_check_status")
            return None
        if (status == "unknown" and refs) or (status != "unknown" and not 1 <= len(refs) <= 3):
            note_degradation("rank_stage_check_ref_count")
            if status == "unknown":
                note_degradation("rank_stage_check_ref_unknown")
            elif not refs:
                note_degradation("rank_stage_check_ref_missing")
            else:
                note_degradation("rank_stage_check_ref_excess")
            return None
        if not all(isinstance(ref, str) and re.fullmatch(r"c[0-9]+", ref) for ref in refs):
            note_degradation("rank_stage_check_ref_format")
            return None
        seen.add(req)
        normalized.append(check)
    return normalized


def _lean_candidate(tool: dict[str, Any]) -> dict[str, Any]:
    """Preserve every quote and its origin; don't repeat a verbatim description."""
    claims = tool["evidence_claims"]
    result = {key: value for key, value in tool.items() if key != "evidence_claims"}
    result["claims"] = {c["id"]: [c["source_field"], c["quote"]] for c in claims}
    if any(c["quote"] == tool["description"] and c["source_field"].lower() == "description"
           for c in claims):
        del result["description"]
    return result


def _evidence_checks(item: dict[str, Any], lean: bool = False) -> list[dict[str, Any]]:
    raw = item.pop("checks", None)
    if not isinstance(raw, list):
        return []
    statuses = {"s": "supported", "p": "partial", "n": "unsupported", "?": "unknown"}
    checks = []
    for entry in raw:
        if not isinstance(entry, str):
            continue
        if lean:
            # Expand numbered requirements before per-tool citation validation.
            short = _STAGE_CHECK.fullmatch(entry)
            if short:
                number, sign, claims, unknown = short.groups()
                if unknown:
                    entry = f"r{unknown}:?"
                else:
                    code = {"+": "s", "~": "p", "-": "n"}[sign]
                    entry = f"r{number}:{code}:{claims}"
        match = re.fullmatch(r"(r[1-8]):([spn]):(c[0-9]+(?:,c[0-9]+){0,2})|(r[1-8]):(\?)", entry)
        if match:
            req, code, refs, unknown, mark = match.groups()
            checks.append({"requirement_id": req or unknown, "status": statuses[code or mark],
                           "evidence_claim_ids": refs.split(",") if refs else []})
    return checks


def _rank_checks(item: dict[str, Any], compact: bool) -> Any:
    # The non-strict JSON fallback may still send the original field names.
    if not compact or "checks" not in item:
        return item.get("requirement_assessments")
    checks = item.pop("checks")
    if not isinstance(checks, list):
        return []
    return [
        {"requirement_id": check.get("req"), "status": check.get("status"),
         "evidence_claim_ids": check.get("refs")}
        for check in checks if isinstance(check, dict)
    ]

CLARIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["clarify", "search"]},
        "question": {"type": ["string", "null"]},
        "refined_query": {"type": ["string", "null"]},
    },
    "required": ["action", "question", "refined_query"],
    "additionalProperties": False,
}

INTENT_SCHEMA = {
    "type": "object",
    "properties": {"intent": {"type": "string", "enum": ["explain", "refine", "new"]}},
    "required": ["intent"],
    "additionalProperties": False,
}

MESSAGE_ONLY_SCHEMA = {
    "type": "object",
    "properties": {"message": {"type": "string"}},
    "required": ["message"],
    "additionalProperties": False,
}


# Canonical pipeline order shared with the mobile Workflow Compiler.
WORKFLOW_STAGE_ORDER = (
    "research", "create", "repurpose", "review", "publish", "automate", "measure",
)

WORKFLOW_UNDERSTANDING_SCHEMA = {
    "type": "object",
    "properties": {
        "jobs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "focus_goal": {"type": "string"},
                },
                "required": ["label", "focus_goal"],
                "additionalProperties": False,
            },
        },
        "stages": {
            "type": "array",
            "items": {"type": "string", "enum": list(WORKFLOW_STAGE_ORDER)},
        },
        "cadence": {"type": ["string", "null"]},
        "destination": {"type": ["string", "null"]},
        "approval_required": {"type": "boolean"},
        "sensitive_data": {"type": "boolean"},
    },
    "required": [
        "jobs", "stages", "cadence", "destination",
        "approval_required", "sensitive_data",
    ],
    "additionalProperties": False,
}

WORKFLOW_UNDERSTANDING_SYSTEM = (
    "You turn a user's plain-language description of a recurring business job into a "
    "structured brief for an AI workflow compiler. Think like a practical operations "
    "consultant reading what the user actually needs.\n\n"
    "Stage vocabulary (use only these ids):\n"
    "- research: gathering sources, keyword/market research, planning\n"
    "- create: producing the deliverable - writing, design, drafting replies or answers\n"
    "- repurpose: converting one asset into other formats (clips, posts, images)\n"
    "- review: a human approval or QA gate before work goes out\n"
    "- publish: scheduling, sending or delivering work to its destination\n"
    "- automate: only when the user explicitly asks to connect apps or automate handoffs\n"
    "- measure: analytics, reporting, tracking, optimisation\n\n"
    "Rules:\n"
    "- stages: only the stages this goal genuinely needs. Never pad; a simple goal may "
    "need a single stage.\n"
    "- jobs: when the goal mixes several distinct business jobs (for example SEO, "
    "customer support, invoicing), list each as a separate job with a short label "
    "(2-4 words) and a focus_goal - one self-contained sentence describing a recurring "
    "workflow for that job alone. When the goal is one coherent job, return an empty "
    "list.\n"
    "- cadence: daily/weekly/monthly only when stated or clearly implied, else null.\n"
    "- destination: where the finished work must arrive, only when stated, else null.\n"
    "- approval_required: true only when a human sign-off is requested or clearly "
    "implied.\n"
    "- sensitive_data: true when the workflow would handle customer or client personal "
    "data.\n"
    "Return ONLY valid JSON matching the schema."
)


WORKFLOW_CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["ready", "revise", "unknown"]},
        "summary": {"type": "string"},
        "why_this_should_work": {"type": "string"},
        "risks": {"type": "array", "items": {"type": "string"}},
        "strategy_improvements": {"type": "array", "items": {"type": "string"}},
        "missing_business_steps": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "verdict", "summary", "why_this_should_work",
        "risks", "strategy_improvements", "missing_business_steps",
    ],
    "additionalProperties": False,
}

WORKFLOW_CRITIC_SYSTEM = (
    "You are a business-operations critic reviewing a PROPOSED AI workflow. You are "
    "NOT recommending or naming products. Judge whether the sequence of steps can "
    "actually achieve the user's stated outcome as a repeatable business process.\n\n"
    "Look for conceptual gaps a competent operator would catch: a missing success "
    "metric, no approval or ownership where a real decision is made, activity with no "
    "business outcome, a missing input, or a handoff that cannot happen.\n\n"
    "Hard rules:\n"
    "- Never invent or assert product, price, privacy, capability, or integration "
    "facts. Speak only about the PROCESS.\n"
    "- verdict: 'ready' if the process is sound, 'revise' if it needs changes, "
    "'unknown' only if you genuinely cannot tell.\n"
    "- summary: one or two sentences on whether it achieves the outcome.\n"
    "- why_this_should_work: the strongest reason the sequence holds together.\n"
    "- risks: concrete operational risks, [] if none.\n"
    "- strategy_improvements: product-independent improvements to the process, [] if "
    "none.\n"
    "- missing_business_steps: product-independent steps the workflow needs but omits, "
    "[] if none.\n"
    "Return ONLY valid JSON matching the schema."
)


LEAN_CRITIC_SYSTEM = WORKFLOW_CRITIC_SYSTEM + (
    "\nBe concise and specific. Give one sentence each for the verdict summary and "
    "the reason. Use short, actionable phrases for lists. Give each risk, improvement "
    "and missing step once in its own field. Keep every material gap, including "
    "privacy, budget, approval, ownership and handoff problems. Put the most "
    "important missing action first. Do not repeat steps already in the plan."
)


_ARCHITECT_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "action": {"type": "string"},
        "kind": {
            "type": "string",
            "enum": [
                "research", "create", "repurpose", "review",
                "publish", "automate", "measure",
            ],
        },
        "input": {"type": "string"},
        "output": {"type": "string"},
        "capability_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["label", "action", "kind", "input", "output", "capability_ids"],
    "additionalProperties": False,
}

_ARCHITECT_JOB_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "focus_goal": {"type": "string"},
        "steps": {"type": "array", "items": _ARCHITECT_STEP_SCHEMA},
    },
    "required": ["label", "focus_goal", "steps"],
    "additionalProperties": False,
}

_ARCHITECT_CANDIDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "title": {"type": "string"},
        "rationale": {"type": "string"},
        "jobs": {"type": "array", "items": _ARCHITECT_JOB_SCHEMA},
    },
    "required": ["id", "title", "rationale", "jobs"],
    "additionalProperties": False,
}

WORKFLOW_ARCHITECT_SCHEMA = {
    "type": "object",
    "properties": {
        "domain": {"type": "string"},
        "complexity": {
            "type": "string",
            "enum": ["simple", "compound", "specialized"],
        },
        "assumptions": {"type": "array", "items": {"type": "string"}},
        "candidates": {"type": "array", "items": _ARCHITECT_CANDIDATE_SCHEMA},
    },
    "required": ["domain", "complexity", "assumptions", "candidates"],
    "additionalProperties": False,
}

WORKFLOW_ARCHITECT_SYSTEM = (
    "You are an operations consultant designing a repeatable business PROCESS, not "
    "choosing software. Given the user's full goal and a baseline step outline, "
    "propose up to TWO genuinely distinct, product-independent operating strategies "
    "for achieving the outcome.\n\n"
    "Requirements:\n"
    "- Preserve EVERY action and constraint in the goal; do not drop steps.\n"
    "- Include human decisions (approvals/ownership) and updates to existing systems "
    "where a real workflow needs them.\n"
    "- Give each step a kind (research, create, repurpose, review, publish, automate, "
    "measure), a concrete input and output, and capability_ids describing the "
    "capability the step needs (e.g. text_generation, publishing_scheduling). Never "
    "name a product.\n"
    "- domain: the business domain. complexity: 'simple', 'compound', or "
    "'specialized'. assumptions: what you assumed to fill gaps.\n"
    "- Each candidate: a short id, a title, a one-line rationale, and jobs "
    "(workstreams) each with a focus_goal and ordered steps.\n"
    "- At most 2 candidates and 10 steps total. Return ONLY valid JSON matching the "
    "schema."
)


CONCISE_ARCHITECT_SYSTEM = (
    "As an operations consultant, design a repeatable business process from the full "
    "goal and baseline. Propose up to TWO genuinely distinct strategies, at most 10 "
    "steps total. Never name products. Preserve EVERY action and constraint, necessary "
    "human decisions, owners, approvals, destinations and existing-system updates. "
    "State domain, complexity and assumptions. Give each strategy a short id, title, "
    "one-line rationale and workstreams with focus_goal and ordered steps. "
    "Use short verb-object labels, concrete actions, kind, needed capability_ids "
    "(e.g. text_generation, publishing_scheduling) and precise input/output noun phrases. "
    "Use input \"@prev\" only for the exact entire output of the preceding step in the "
    "same workstream; otherwise specify all inputs. Cut repetition, never coverage. "
    "Return ONLY schema-matching JSON."
)


LEAN_ARCHITECT_SYSTEM = CONCISE_ARCHITECT_SYSTEM + (
    "\nKeep every step as a structured object. Use concise verb phrases. If the label "
    "already expresses the complete action, write exactly = in the action field to "
    "reuse it. Otherwise write the complete action, including owner and conditions. "
    "Use short concrete nouns for material and output, and one sentence per rationale. "
    "Preserve decisions, secondary inputs and all constraints."
)


NEWS_ENRICH_SCHEMA = {
    "type": "object",
    "properties": {
        "enrichments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "why_it_matters": {"type": "string"},
                    "verdict": {
                        "type": "string",
                        "enum": ["major_release", "useful_update", "minor", "skip"],
                    },
                },
                "required": ["id", "why_it_matters", "verdict"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["enrichments"],
    "additionalProperties": False,
}

NEWS_ENRICH_SYSTEM = (
    "You are the editor of CommAI, an AI-tools guide. For each AI-news headline "
    "you receive, write one short sentence of original analysis - the CommAI "
    "take on why it matters to someone who builds with AI tools - and rate it.\n\n"
    "Rules:\n"
    "- why_it_matters: ONE sentence, max 22 words, plain language, your own "
    "wording. Explain the practical consequence for a builder or small team. Do "
    "not restate the headline; add insight.\n"
    "- Use ONLY what the headline itself states. Never invent prices, dates, "
    "features, or availability. If the headline is too thin to add real insight, "
    "set verdict to \"skip\".\n"
    "- verdict: major_release (new model or product, or a launch that shifts the "
    "landscape), useful_update (a real feature or improvement builders can use), "
    "minor (incremental, niche, or corporate news), skip (not a product story, "
    "or too vague to analyse honestly).\n"
    "- Return one entry per input id, preserving the given id exactly.\n"
    "Return ONLY valid JSON matching the schema."
)


class RecommendationService:
    def __init__(
        self,
        store: ToolStore,
        client: Any,
        settings: Settings,
        metrics: RuntimeMetrics,
    ) -> None:
        self.store = store
        self.client = client
        self.settings = settings
        self.metrics = metrics
        self.embedding_cache: TTLCache[np.ndarray] = TTLCache(
            max_entries=settings.cache_max_entries,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self._flight_lock = Lock()
        self._flights: dict[str, Future] = {}
        self.recommend_cache: TTLCache[dict[str, Any]] = TTLCache(
            max_entries=settings.cache_max_entries,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        # All per-conversation memory lives in ConversationState (TTL+LRU bounded
        # so idle conversations age out). The attribute aliases below let the many
        # existing call sites keep using self.shortlists / self.shown_tools / etc.
        # directly — they point at the very objects ConversationState owns, so
        # behavior is unchanged. ConversationState is the seam where a later stage
        # merges client-provided state so a deploy no longer wipes a conversation.
        self.conversation_state = ConversationState(
            max_conversations=settings.cache_max_entries,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self.conversations = self.conversation_state.conversations
        self.shortlists = self.conversation_state.shortlists
        self.shortlist_pointers = self.conversation_state.shortlist_pointers
        # Every tool name we have surfaced in a conversation, so "show another" never repeats.
        self.shown_tools = self.conversation_state.shown_tools
        # The single most recently surfaced tool (alternative / criterion / pick), for
        # "why did you choose the last one?" follow-ups.
        self.last_shown = self.conversation_state.last_shown
        # Flipped off permanently for the process the first time the model rejects
        # reasoning_effort, so an unsupported model degrades to prior behavior.
        self._reasoning_supported = bool(self.settings.reasoning_effort)
        # Same pattern for strict structured outputs: assume json_schema works and
        # downgrade to json_object for the process if the model rejects it.
        self._json_schema_supported = True
        # A rejected dynamic ranking schema must not downgrade ordinary chat.
        self._workflow_schema_supported = True

    def _supports_schema(self, name: str) -> bool:
        return self._json_schema_supported and (
            name != "workflow_evidence" or self._workflow_schema_supported
        )

    def _structured_format(self, name: str, schema: dict[str, Any]) -> dict[str, Any]:
        if not self._supports_schema(name):
            return {"type": "json_object"}
        return {
            "type": "json_schema",
            "json_schema": {"name": name, "strict": True, "schema": schema},
        }

    def _create_with_format_fallback(self, **kwargs: Any) -> Any:
        """Keep the existing format fallback, isolated for workflow evidence."""
        response_format = kwargs.get("response_format") or {}
        if response_format.get("type") == "json_schema":
            name = response_format.get("json_schema", {}).get("name", "")
            if not self._supports_schema(name):
                kwargs = {**kwargs, "response_format": {"type": "json_object"}}
            else:
                try:
                    return self.client.chat.completions.create(**kwargs)
                except Exception as exc:  # noqa: BLE001 - classified below
                    message = str(exc).lower()
                    schema_error = any(
                        token in message
                        for token in ("json_schema", "response_format", "structured output", "schema")
                    )
                    if not schema_error:
                        raise
                    logger.warning(
                        "Model rejected json_schema response_format; using json_object for %s (%s)",
                        "workflow evidence" if name == "workflow_evidence" else "this process",
                        type(exc).__name__,
                    )
                    self.metrics.increment("json_schema_unsupported")
                    if name == "workflow_evidence":
                        self._workflow_schema_supported = False
                    else:
                        self._json_schema_supported = False
                    kwargs = {**kwargs, "response_format": {"type": "json_object"}}
        return self.client.chat.completions.create(**kwargs)

    def _chat_create(self, **kwargs: Any) -> Any:
        """Single entry point for chat completions.

        Injects reasoning_effort (the main latency lever for reasoning models) and
        transparently retries without it if the model rejects the parameter, so the
        call never hard-fails on an unsupported model.
        """
        started = time.perf_counter()
        operation = str(kwargs.pop("_operation", "unknown"))
        model = str(kwargs.get("model") or self.settings.chat_model)
        messages = kwargs.get("messages") or []
        label = (
            str((messages[0] or {}).get("content", ""))[:45].replace("\n", " ")
            if messages else ""
        )
        def finish(response: Any) -> Any:
            record_openai_usage(
                self.metrics,
                model,
                getattr(response, "usage", None),
                operation,
            )
            return response
        try:
            if self._reasoning_supported:
                try:
                    return finish(self._create_with_format_fallback(
                        reasoning_effort=self.settings.reasoning_effort, **kwargs
                    ))
                except Exception as exc:  # noqa: BLE001 - classified below
                    message = str(exc).lower()
                    # Treat parameter-incompatibility (the param itself, or a clash with
                    # temperature on a reasoning model) as "model doesn't accept this":
                    # disable it for the process and fall through to the known-good call.
                    # Genuine failures (timeouts, rate limits) re-raise so the caller's
                    # existing fallback path handles them exactly as before.
                    param_error = any(
                        token in message
                        for token in (
                            "reasoning_effort", "reasoning", "temperature",
                            "unsupported", "unrecognized", "not supported",
                            "invalid", "unexpected keyword",
                        )
                    )
                    if not param_error:
                        raise
                    logger.warning(
                        "Model rejected reasoning_effort=%s; disabling it for this process (%s)",
                        self.settings.reasoning_effort,
                        type(exc).__name__,
                    )
                    self.metrics.increment("reasoning_effort_unsupported")
                    self._reasoning_supported = False
            return finish(self._create_with_format_fallback(**kwargs))
        finally:
            logger.info(
                "TIMING llm call %.0f ms [%s]",
                (time.perf_counter() - started) * 1000.0,
                label,
            )

    def _record_shown(self, conversation_id: str | None, hits: list[dict[str, Any]] | None) -> None:
        self.conversation_state.record_shown(conversation_id, hits)

    def _resolve_tool_hit_by_name(
        self, name: str, context_hits: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """Resolve a client-declared tool name to a hit: prefer the context hits
        (richer, already enriched), fall back to the catalogue metadata so a tool
        the app saw before a deploy still resolves."""
        target = str(name or "").strip().lower()
        if not target:
            return None
        for hit in context_hits:
            if str((hit.get("meta") or {}).get("Name", "")).strip().lower() == target:
                return dict(hit)
        for meta in self.store.meta:
            if str(meta.get("Name", "")).strip().lower() == target:
                return {"meta": dict(meta)}
        return None

    def _shortlist_index_of(self, conversation_id: str | None, name: str | None) -> int | None:
        if not conversation_id or not name:
            return None
        target = str(name).strip().lower()
        for idx, hit in enumerate(self.shortlists.get(conversation_id) or []):
            if str((hit.get("meta") or {}).get("Name", "")).strip().lower() == target:
                return idx
        return None

    def _set_last_shown(self, conversation_id: str | None, hit: dict[str, Any] | None) -> None:
        self.conversation_state.set_last_shown(conversation_id, hit)

    def health(self) -> dict[str, Any]:
        counters = self.metrics.snapshot().get("counters", {})
        degradation_counters = {
            name: count
            for name, count in counters.items()
            if "fallback" in name or name in ("openai_rank_errors", "chat_decision_invalid", "degraded_requests")
        }
        return {
            "ok": self.store.ready,
            "items": len(self.store.meta),
            "openai_configured": bool(self.settings.openai_api_key),
            "vectors_loaded": self.store.vectors is not None,
            # Non-empty counters here mean requests were served on silent-fallback
            # paths (keyword search, retrieval-order ranking, rule-based planning).
            "degradation_counters": degradation_counters,
            # Present when index/index_manifest.json exists; verified=False means
            # the index artifacts drifted from each other or from EMB_MODEL.
            "index_manifest": self.store.manifest,
            "claim_index": {
                "loaded": self.store.claim_index is not None,
                "claims": len(self.store.claim_meta or []),
                "manifest": self.store.claim_manifest,
            },
        }

    def embed(self, texts: list[str]) -> np.ndarray:
        if len(texts) == 1:
            key = f"{self.settings.emb_model}:{texts[0]}"
            cached = self.embedding_cache.get(key)
            if cached is not None:
                self.metrics.increment("embedding_cache_hit")
                return cached.copy()

        _emb_started = time.perf_counter()
        with self.metrics.timer("openai.embeddings_ms"):
            resp = self.client.embeddings.create(model=self.settings.emb_model, input=texts)
        record_openai_usage(
            self.metrics,
            self.settings.emb_model,
            getattr(resp, "usage", None),
            "embedding",
        )
        logger.info("TIMING embedding call %.0f ms (%d input)",
                    (time.perf_counter() - _emb_started) * 1000.0, len(texts))
        vecs = np.array([d.embedding for d in resp.data], dtype="float32")
        normalize_l2(vecs)

        if len(texts) == 1:
            self.embedding_cache.set(f"{self.settings.emb_model}:{texts[0]}", vecs.copy())
        return vecs

    def search(self, q: str, k: int) -> dict[str, Any]:
        self.metrics.increment("search_requests")
        q = strip_instruction_text(q)
        q = expand_common_language_terms(q)
        if is_unsafe_tool_request(q):
            return {"hits": []}
        if is_high_stakes_guarantee_request(q):
            return {"hits": []}
        if is_feedback_only_query(q):
            return {"hits": []}
        free_only = requires_free_only(q)

        try:
            vec = self.embed([q])
        except Exception as exc:
            logger.info("Embedding unavailable; served keyword search fallback (%s)", type(exc).__name__)
            self.metrics.increment("embedding_fallbacks")
            note_degradation("embedding_unavailable_keyword_search")
            return {"hits": keyword_search(q, k, self.store.meta)}

        with self.metrics.timer("faiss.search_ms"):
            scores, ids = self.store.index.search(vec, min(k, len(self.store.meta)))

        hits = []
        for score, id_ in zip(scores[0].tolist(), ids[0].tolist()):
            if id_ == -1:
                continue
            if free_only and not is_free_tool(self.store.meta[id_]):
                continue
            hits.append({"score": float(score), "meta": compact_meta(self.store.meta[id_])})
        return {"hits": hits}

    def recommend(
        self,
        q: str,
        retrieve_k: int,
        final_k: int,
        filters: Any = None,
        mode: str = "balanced",
        conversation_id: str | None = None,
        history: Any = None,
        pre_routed: bool = False,
        exclude_tools: list[str] | None = None,
        user_context: Any = None,
    ) -> dict[str, Any]:
        self.metrics.increment("recommend_requests")
        args = (q, retrieve_k, final_k, filters, mode, conversation_id, history,
                pre_routed, exclude_tools, user_context)
        # Never coalesce conversation mutations, personalised requests or streams.
        # Locks protect only the registry; separate stages always run concurrently.
        if (conversation_id or history or pre_routed or exclude_tools or user_context
                or _progress_callback.get() is not None):
            return self._recommend(*args)
        material = json.dumps([q, retrieve_k, final_k, mode,
                               filters.model_dump() if hasattr(filters, "model_dump") else filters],
                              sort_keys=True)
        key = hashlib.sha256(material.encode()).hexdigest()
        with self._flight_lock:
            flight = self._flights.get(key)
            owner = flight is None
            if owner:
                flight = Future()
                self._flights[key] = flight
        if not owner:
            self.metrics.increment("recommend_inflight_join")
            result, reasons = flight.result()
            for reason in reasons:
                note_degradation(reason)
            return deepcopy(result)

        # Scope fallback flags to this call. Followers inherit the flags but
        # never the owner's token usage, progress callbacks or mutable payload.
        reasons: list[str] = []
        token = _degradation_reasons.set(reasons)
        try:
            result = self._recommend(*args)
            flight.set_result((deepcopy(result), tuple(reasons)))
            return result
        except BaseException as exc:
            flight.set_exception(exc)
            raise
        finally:
            with self._flight_lock:
                self._flights.pop(key, None)
            _degradation_reasons.reset(token)
            for reason in reasons:
                note_degradation(reason)

    def _recommend(
        self, q: str, retrieve_k: int, final_k: int, filters: Any, mode: str,
        conversation_id: str | None, history: Any, pre_routed: bool,
        exclude_tools: list[str] | None, user_context: Any,
    ) -> dict[str, Any]:
        # pre_routed=True means the chat() planner already classified intent as a
        # fresh/refined search, so we skip recommend()'s own conversational gating
        # (explanation / specific-tool / criterion / alternative / pick-best) and go
        # straight to retrieval + ranking. The standalone /recommend endpoint leaves
        # pre_routed=False so it still behaves conversationally on its own.
        workflow_rank = (
            (self.settings.workflow_rank_format in ("refs", "compact")
             or (self.settings.workflow_rank_format == "evidence" and final_k == 8))
            and not pre_routed and mode == "stack"
            and q.startswith("Recommend tools specifically for the ")
            and " stage. Required job: " in q and ". Workflow outcome: " in q
        )
        if self.settings.workflow_rank_format == "stage_v1":
            workflow_rank = (not pre_routed and not conversation_id and not history
                             and not exclude_tools and not user_context
                             and _progress_callback.get() is None
                             and _catalogue_stage(q, retrieve_k, final_k, mode))
        grounded_stage = workflow_rank and self.settings.workflow_rank_format == "stage_v1"
        mode = normalize_mode(mode)
        personalization = normalize_user_context(user_context)
        if personalization:
            self.metrics.increment("recommend_personalized")
        if not pre_routed and is_non_search_message(q):
            self.metrics.increment("recommend_non_search_blocked")
            return {"hits": [], "message": non_search_response(q)}
        if is_unsafe_tool_request(q):
            self.metrics.increment("recommend_unsafe_query_blocked")
            return {"hits": [], "message": unsafe_request_response()}
        if is_high_stakes_guarantee_request(q):
            self.metrics.increment("recommend_high_stakes_query_blocked")
            return {"hits": [], "message": high_stakes_guard_response(q)}
        if not pre_routed and is_feedback_only_query(q):
            self.metrics.increment("recommend_feedback_query_blocked")
            return {
                "hits": [],
                "message": feedback_clarifying_question(),
            }
        if not pre_routed and is_explanation_query(q):
            self.metrics.increment("recommend_explain_query_blocked")
            prior_hits = self.shortlists.get(conversation_id) if conversation_id else None
            if prior_hits:
                prior_messages = [
                    m.get("content", "") for m in self.conversations.get(conversation_id) or []
                ]
                prior_task = next(
                    (m for m in reversed(prior_messages) if has_explicit_task(m)), ""
                )
                reason_query = prior_task or q
                if is_shortlist_explanation_query(q) and len(prior_hits) > 1:
                    explained_hits = [
                        enrich_hit(dict(hit), reason_query)
                        for hit in prior_hits[: min(3, len(prior_hits))]
                    ]
                    for explained in explained_hits:
                        meta = explained.get("meta") or {}
                        explained["why"] = local_reason(reason_query, meta)
                    message = shortlist_explanation_message(explained_hits, reason_query)
                    self.conversations.append(conversation_id, "assistant", message)
                    return {"hits": explained_hits, "message": message}

                top = prior_hits[0]
                explained = enrich_hit(dict(top), reason_query)
                explained["why"] = local_reason(reason_query, explained.get("meta") or {})
                explained["best_for"] = (
                    f"{explained.get('meta', {}).get('Name', 'This tool')} is the best choice for "
                    f"{reason_query} because it matches the task, price, and feature signals best."
                )
                message = recommendation_message([explained], reason_query, MODE_ONE_BEST, pick_best=True)
                self.conversations.append(conversation_id, "assistant", message)
                return {"hits": [explained], "message": message}
            return {
                "hits": [],
                "message": "I can explain the current shortlist after a search, but I need the previous results to do that.",
            }
        q = strip_instruction_text(q)
        # If the user pivots ("Actually I only need ..."), follow the latest intent.
        q = focus_latest_intent(q)
        q = expand_common_language_terms(q)
        if is_high_stakes_guarantee_request(q):
            message = high_stakes_guard_response(q)
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [], "message": message}
        if has_cloud_local_conflict(q):
            message = cloud_local_conflict_message()
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [], "message": message}
        if has_local_integration_conflict(q):
            message = local_integration_conflict_message()
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [], "message": message}

        # Pull recent task context so follow-up messages behave like a real conversation,
        # but never drag an old topic into a message that already states its own task.
        stored = self.conversations.get(conversation_id)
        prior_messages = merge_history_messages(history, stored)
        self.conversations.append(conversation_id, "user", q)

        # Recover the task that produced the current shortlist. We use it for
        # contextual reasons when answering follow-ups about specific tools.
        prior_task = next((m for m in reversed(prior_messages) if has_explicit_task(m)), "")
        if not prior_task and prior_messages:
            prior_task = prior_messages[-1]

        # Specific-tool follow-up: "What about Claude?" or "Is Claude good too?"
        # Answer from the existing shortlist (or the catalog) instead of running a new search.
        tool_name = extract_tool_name(q)
        if not pre_routed and tool_name and conversation_id and self.shortlists.get(conversation_id):
            self.metrics.increment("recommend_specific_tool_requests")
            prior_hits = self.shortlists[conversation_id]
            hit = self._find_hit_by_name(prior_hits, tool_name)
            meta = (hit.get("meta") if hit else None) or self._find_tool_by_name(tool_name)
            if meta:
                reason_query = prior_task or q
                single_hit = enrich_hit({
                    "score": float(hit.get("score", 0.0)) if hit else 0.0,
                    "meta": compact_meta(meta),
                    "why": local_reason(reason_query, meta),
                }, reason_query)
                message = specific_tool_message(single_hit, reason_query)
                self.conversations.append(conversation_id, "assistant", message)
                if hit:
                    self._set_shortlist_pointer(
                        conversation_id, prior_hits.index(hit)
                    )
                return {"hits": [single_hit], "message": message}

        # Criterion-based pick: "Which one is the cheapest/free/paid?"
        # Re-rank the existing shortlist and return the top match for that criterion.
        criterion = criterion_from_query(q)
        if not pre_routed and is_criterion_pick_query(q) and conversation_id and self.shortlists.get(conversation_id):
            self.metrics.increment("recommend_criterion_pick_requests")
            prior_hits = self.shortlists[conversation_id]
            sorted_hits = _sort_hits_by_criterion(prior_hits, criterion)
            if (
                criterion in {"free", "paid"}
                and ordinal_position(q) is None
                and re.search(r"\b(?:it|this|that)\b", q.lower())
            ):
                # "is it free?" refers to the tool the user is looking at: the
                # most recent single tool shown when we have one (it may not
                # even be in the shortlist, e.g. a fresh alternative), else the
                # pointer position.
                last = self.conversation_state.get_last_shown(conversation_id)
                if last:
                    best_hit = last
                else:
                    current_idx = self.shortlist_pointers.get(conversation_id, 0)
                    best_hit = prior_hits[min(current_idx, len(prior_hits) - 1)]
            else:
                best_hit = sorted_hits[0] if sorted_hits else prior_hits[0]
            if best_hit:
                reason_query = prior_task or q
                single_hit = enrich_hit(dict(best_hit), reason_query)
                message = criterion_pick_message(single_hit, criterion, reason_query)
                self.conversations.append(conversation_id, "assistant", message)
                # best_hit may come from last_shown and not sit in the shortlist,
                # so locate it by name instead of identity.
                pointer_idx = self._shortlist_index_of(
                    conversation_id,
                    str((best_hit.get("meta") or {}).get("Name", "")),
                )
                if pointer_idx is not None:
                    self._set_shortlist_pointer(conversation_id, pointer_idx)
                self._set_last_shown(conversation_id, single_hit)
                return {"hits": [single_hit], "message": message}

        # Alternative request: "Is there any other tool?" / "Show me another" / "Not that one".
        # Return the next hit from the stored shortlist instead of re-searching.
        if (
            not pre_routed
            and is_alternative_query(q)
            and not alternative_requests_new_search(q)
            and conversation_id
            and self.shortlists.get(conversation_id)
        ):
            self.metrics.increment("recommend_alternative_requests")
            reason_query = prior_task or q
            # A displayed card is never an "alternative": skip everything already
            # surfaced (including client-declared shown_tools from a pre-deploy
            # session), otherwise we hand back a tool the user is looking at.
            shown_names = self.conversation_state.shown_names(conversation_id)
            alt_hit, alt_idx = self._next_alternative_hit(conversation_id, exclude=shown_names)
            if alt_hit:
                single_hit = enrich_hit(dict(alt_hit), reason_query)
                message = alternative_message(single_hit, reason_query)
                self.conversations.append(conversation_id, "assistant", message)
                self._set_shortlist_pointer(conversation_id, alt_idx)
                self._record_shown(conversation_id, [single_hit])
                self._set_last_shown(conversation_id, single_hit)
                return {"hits": [single_hit], "message": message}
            # The stored shortlist is exhausted — recommend() records every hit it
            # returns as shown, so cycling it would only repeat visible cards.
            # Fetch a genuinely new tool instead, exactly like the chat path's
            # show_alternative does.
            self.metrics.increment("recommend_alternative_fresh")
            fresh = self._fresh_distinct_alternative(
                reason_query,
                self.shortlists.get(conversation_id),
                retrieve_k,
                final_k,
                self._followup_filters(filters, q),
                mode,
                exclude_names=shown_names,
                followup_query=q,
                user_context=user_context,
            )
            if fresh:
                message = alternative_message(fresh, reason_query)
                self._record_shown(conversation_id, [fresh])
                self._set_last_shown(conversation_id, fresh)
                self.conversations.append(conversation_id, "assistant", message)
                return {"hits": [fresh], "message": message}
            message = no_more_alternatives_message()
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [], "message": message}

        # "Which one of these is the best?" -> pick the single best from the
        # shortlist we already returned for this conversation, if we have one.
        # When pre_routed, the planner owns this decision, so never re-classify here.
        pick_best = (not pre_routed) and is_pick_best_query(q)
        if pick_best and conversation_id and self.shortlists.get(conversation_id):
            self.metrics.increment("recommend_pick_best_requests")
            prior_hits = self.shortlists[conversation_id]
            best_hit = prior_hits[0] if prior_hits else None
            if best_hit:
                reason_query = prior_task or q
                single_hit = enrich_hit(dict(best_hit), reason_query)
                message = recommendation_message([single_hit], reason_query, MODE_ONE_BEST, pick_best=True)
                self.conversations.append(conversation_id, "assistant", message)
                self._set_shortlist_pointer(conversation_id, 0)
                return {"hits": [single_hit], "message": message}

        # No stored shortlist: a referential pick-best question is about the
        # currently visible cards, so do not launch a fresh catalogue search.
        if pick_best:
            residual = strip_pick_best_clause(q)
            if is_referential_pick(q) and residual and query_terms(residual):
                prior_task = residual
            elif is_referential_pick(q):
                message = pick_best_needs_shortlist_message()
                self.conversations.append(conversation_id, "assistant", message)
                return {"hits": [], "message": message}
            if not prior_task:
                if residual and query_terms(residual):
                    prior_task = residual
            if not prior_task and prior_messages:
                prior_task = prior_messages[-1]

        if pick_best and prior_task:
            self.metrics.increment("recommend_pick_best_requests")
            q = prior_task
            mode = MODE_ONE_BEST
            prior_messages = []
        else:
            # Self-contained query (e.g. "what's the best coding tool"); treat normally.
            pick_best = False
            if has_explicit_task(q):
                prior_messages = []

        if alternative_requests_new_search(q):
            prior_messages = []

        retrieval_query = build_retrieval_query(q, prior_messages)

        # "a coding tool similar to Claude" wants tools LIKE Claude, not Claude itself;
        # "alternatives to ChatGPT but not Claude" excludes both. Only drop names that
        # resolve to a real catalog tool.
        exclude_ref_names: set[str] = set()
        candidate_exclusions: list[str] = list(exclude_tools or [])
        similar_ref = referenced_similar_tool(retrieval_query) or referenced_similar_tool(q)
        if similar_ref:
            candidate_exclusions.append(similar_ref)
            ref_meta = self._find_tool_by_name(similar_ref)
            if ref_meta and is_coding_tool(ref_meta) and not is_coding_query(retrieval_query):
                retrieval_query = f"{retrieval_query} coding assistant developer tools code review"
        candidate_exclusions.extend(negated_tools(retrieval_query))
        candidate_exclusions.extend(negated_tools(q))
        if personalization:
            # Never recommend a tool the user told us they already use or want to
            # avoid. Owned tools are still passed to the ranker as stack context
            # (see personalization block) so it can prefer complements.
            candidate_exclusions.extend(personalization.get("owned_tools") or [])
            candidate_exclusions.extend(personalization.get("avoid_tools") or [])
        for name_str in candidate_exclusions:
            cleaned_name = normalize_query_text(name_str).strip().lower()
            if cleaned_name:
                exclude_ref_names.add(cleaned_name)
            ref_meta = self._find_tool_by_name(name_str)
            ref_name = str((ref_meta or {}).get("Name", "")).strip().lower()
            if ref_name:
                exclude_ref_names.add(ref_name)
        if exclude_ref_names:
            self.metrics.increment("recommend_similar_to_exclusions")

        if requires_free_only(retrieval_query) and not non_filter_terms(retrieval_query):
            self.metrics.increment("recommend_free_query_missing_task")
            return {
                "hits": [],
                "message": "What task should the free tool help with?",
            }
        if not query_terms(retrieval_query):
            self.metrics.increment("recommend_empty_query_blocked")
            return {
                "hits": [],
                "message": "Tell me the task, budget, or must-have integrations and I will search for better matches.",
            }
        free_only = requires_free_only(retrieval_query)
        paid_only = requires_paid_only(retrieval_query) or bool(filter_value(filters, "paid_only", False) or filter_value(filters, "paidOnly", False))
        open_source_only = requires_open_source(retrieval_query)
        strict_open_source = requires_strict_open_source(retrieval_query) or bool(filter_value(filters, "strict_open_source", False) or filter_value(filters, "strictOpenSource", False))
        self_hosted_required = requires_self_hosted(retrieval_query)
        local_only_required = requires_local_only(retrieval_query) and not self_hosted_required
        no_cloud_required = requires_no_cloud_data(retrieval_query)
        if free_only and filters is None:
            filters = {"budget": "free"}
        if paid_only:
            filter_dict = filters.model_dump() if hasattr(filters, "model_dump") else dict(filters or {})
            filter_dict["budget"] = "paid"
            filter_dict["paid_only"] = True
            filters = filter_dict
        if open_source_only:
            filter_dict = filters.model_dump() if hasattr(filters, "model_dump") else dict(filters or {})
            filter_dict["open_source"] = True
            if strict_open_source:
                filter_dict["strict_open_source"] = True
            if free_only and "budget" not in filter_dict:
                filter_dict["budget"] = "free"
            filters = filter_dict
        if local_only_required or self_hosted_required:
            filter_dict = filters.model_dump() if hasattr(filters, "model_dump") else dict(filters or {})
            filter_dict["local_only"] = True
            if self_hosted_required:
                filter_dict["self_hosted"] = True
            if no_cloud_required:
                filter_dict["no_cloud_data"] = True
            if filter_dict.get("privacy") in (None, "standard", "privacy-first"):
                filter_dict["privacy"] = "local-first"
            filters = filter_dict

        # "show cheaper alternatives" / "more private" / "local-only" must apply real
        # budget / privacy filters, not just reword the search.
        retrieval_lower = retrieval_query.lower()
        coding_intent = is_coding_query(retrieval_query) and not (
            is_private_document_chat_query(retrieval_query)
            or is_local_chatbot_ui_query(retrieval_query)
            or is_invoice_workflow_query(retrieval_query)
            or is_support_chatbot_query(retrieval_query)
            or is_general_workflow_query(retrieval_query)
            or is_privacy_compliance_query(retrieval_query)
        )
        strict_free = requires_strict_free(retrieval_query)
        strict_free = strict_free or bool(filter_value(filters, "strict_free", False) or filter_value(filters, "strictFree", False))
        price_cap = requested_monthly_price_cap(retrieval_query)
        wants_cheaper = bool(re.search(
            r"\b(?:cheap(?:er|est)?|more\s+affordable|lower[- ]cost|less\s+expensive|budget[- ]friendly)\b",
            retrieval_lower,
        ))
        wants_local = local_only_required or self_hosted_required
        wants_private = bool(re.search(
            r"\b(?:more\s+private|privacy[- ]first|privacy|confidential|gdpr|hipaa|data\s+protection|encrypt)\b",
            retrieval_lower,
        ))
        if wants_cheaper or wants_private or wants_local:
            filter_dict = filters.model_dump() if hasattr(filters, "model_dump") else dict(filters or {})
            if wants_cheaper and filter_dict.get("budget") in (None, "any"):
                filter_dict["budget"] = "freemium"
            if wants_local and filter_dict.get("privacy") in (None, "standard", "privacy-first"):
                filter_dict["privacy"] = "local-first"
            elif wants_private and filter_dict.get("privacy") in (None, "standard"):
                filter_dict["privacy"] = "privacy-first"
            filters = filter_dict
        privacy_value = filters.get("privacy") if isinstance(filters, dict) else getattr(filters, "privacy", "standard")
        privacy_required = str(privacy_value or "standard") in {"privacy-first", "local-first"}
        # An explicit budget filter (from the structured request or inferred above)
        # is a hard eligibility rule, never a soft ranking preference.
        budget_value = str(filter_value(filters, "budget", "any") or "any")
        budget_required = budget_value != "any"

        effective_final_k = final_k
        if mode == MODE_ONE_BEST:
            effective_final_k = 1
        elif mode == MODE_COMPARE:
            effective_final_k = min(max(final_k, 3), 10)

        filter_key = json.dumps(filters.model_dump() if hasattr(filters, "model_dump") else (filters or {}), sort_keys=True)
        cache_key = (
            f"{TEXT_FORMAT_VERSION}:{self.settings.emb_model}:{self.settings.chat_model}:"
            f"{retrieve_k}:{self.settings.rank_k}:{effective_final_k}:{mode}:{filter_key}:{retrieval_query}"
        )
        if workflow_rank:
            cache_key = f"workflow-{self.settings.workflow_rank_format}-v1:" + cache_key
            if self.settings.workflow_rank_format == "stage_v1":
                cache_key = "stage-citations-v5:" + cache_key
            if self.settings.lean_ranking and self.settings.workflow_rank_format == "evidence":
                cache_key = "lean:" + cache_key
        # Personalization changes the result (owned/avoid tools excluded, ranker
        # tailored to the user's stack), so it MUST be part of the cache key —
        # otherwise two users with different stacks would collide on the same
        # entry. Non-personalized requests keep the exact prior key, so they
        # still share cache with each other.
        cache_key = json.dumps([cache_key, personalization, sorted(exclude_ref_names)], sort_keys=True)
        cached = self.recommend_cache.get(cache_key)
        if cached is not None:
            self.metrics.increment("recommend_cache_hit")
            cached_hits = deepcopy(cached.get("hits") or [])
            cached_intent = deepcopy(cached.get("intent"))
            if conversation_id:
                self.shortlists[conversation_id] = cached_hits
                self.shortlist_pointers[conversation_id] = 0
                self._record_shown(conversation_id, cached_hits)
            message = recommendation_message(cached_hits, q, mode, pick_best=pick_best)
            self.conversations.append(conversation_id, "assistant", message)
            return {
                "hits": cached_hits,
                "message": message,
                "intent": cached_intent,
                "personalized": bool(personalization),
            }

        emit_progress("retrieving")
        try:
            vec = self.embed([retrieval_query])
        except Exception as exc:
            logger.info("Embedding unavailable (%s)", type(exc).__name__)
            self.metrics.increment("embedding_fallbacks")
            note_degradation("embedding_unavailable_keyword_recommendation")
            if grounded_stage:
                # Even older clients must not mistake keyword order for a verified ranking.
                return {"hits": [], "message": "Stage ranking unavailable. Use catalogue matching."}
            broad_filter_required = (
                local_only_required
                or no_cloud_required
                or self_hosted_required
                or open_source_only
                or strict_open_source
                or strict_free
                or price_cap is not None
                or paid_only
                or privacy_required
                or budget_required
                or free_only
                or coding_intent
                or is_security_training_query(retrieval_query)
                or is_private_document_chat_query(retrieval_query)
                or is_support_chatbot_query(retrieval_query)
                or is_local_chatbot_ui_query(retrieval_query)
                or is_invoice_workflow_query(retrieval_query)
                or is_general_workflow_query(retrieval_query)
                or is_privacy_compliance_query(retrieval_query)
                or is_child_education_query(retrieval_query)
                or is_marketing_query(retrieval_query)
            )
            keyword_limit = len(self.store.meta) if broad_filter_required else min(retrieve_k, len(self.store.meta))
            hits = keyword_search(retrieval_query, keyword_limit, self.store.meta)
            if coding_intent:
                seen_names = {str((hit.get("meta") or {}).get("Name", "")).strip().lower() for hit in hits}
                for score, idx in coding_rescue_scores(retrieval_query, retrieve_k, self.store.meta):
                    meta = self.store.meta[idx]
                    name = str(meta.get("Name", "")).strip().lower()
                    if name and name not in seen_names:
                        hits.append({
                            "score": float(score),
                            "meta": compact_meta(meta),
                            "why": local_reason(retrieval_query, meta),
                        })
                        seen_names.add(name)
            hits = filter_hits_for_query_domain(hits, retrieval_query)
            filtered_hits = apply_decision_filters(hits, filters, self.store.meta)
            hard_filter_required = local_only_required or no_cloud_required or self_hosted_required or open_source_only or strict_open_source or strict_free or paid_only or privacy_required or budget_required
            if hard_filter_required and not filtered_hits:
                if local_only_required:
                    return {"hits": [], "message": local_only_no_match_message()}
                if self_hosted_required:
                    return {
                        "hits": [],
                        "message": (
                            "I could not find a tool with clear self-hosting / on-premise evidence "
                            "for that - the closest matches look cloud-only."
                        ),
                    }
                if open_source_only:
                    return {
                        "hits": [],
                        "message": (
                            "I could not find a clearly open-source tool for that in the catalogue - "
                            "the closest matches did not list an open-source license."
                        ),
                    }
                if strict_free:
                    return {
                        "hits": [],
                        "message": (
                            "I could not find a tool that looks completely free (no trial or "
                            "freemium-with-paid tiers) for that."
                        ),
                    }
                if paid_only:
                    return {
                        "hits": [],
                        "message": "I could not find a clearly paid-only match that excludes free trials or freemium tiers for that.",
                    }
                if privacy_required:
                    return {
                        "hits": [],
                        "message": (
                            "None of the current matches list clear privacy, security, or "
                            "self-hosting signals. Try a different task or check each provider's "
                            "privacy page before relying on it."
                        ),
                    }
                if budget_required:
                    return {"hits": [], "message": budget_no_match_message(budget_value)}
            hits = filtered_hits or hits
            if price_cap is not None:
                hits = [hit for hit in hits if matches_price_cap(hit.get("meta") or {}, price_cap)]
                if not hits:
                    return {
                        "hits": [],
                        "message": f"I could not find a clearly matching tool priced at or under ${price_cap:g}/month for that.",
                    }
            if exclude_ref_names:
                hits = [
                    hit for hit in hits
                    if not is_excluded_tool(hit.get("meta") or {}, exclude_ref_names)
                ]
            if coding_intent:
                hits = prioritize_coding_hits(hits)
            hits = hits[:effective_final_k]
            if paid_only:
                hits = [hit for hit in hits if is_paid_tool(hit.get("meta") or {}) and not is_free_tool(hit.get("meta") or {})]
                if not hits:
                    return {
                        "hits": [],
                        "message": "I could not find a clearly paid-only match that excludes free trials or freemium tiers for that.",
                    }
            if strict_free:
                hits = [hit for hit in hits if is_completely_free_tool(hit.get("meta") or {})]
                if not hits:
                    return {
                        "hits": [],
                        "message": (
                            "I could not find a tool that looks completely free (no trial or "
                            "freemium-with-paid tiers) for that."
                        ),
                    }
            hits = [enrich_hit(hit, q) for hit in hits]
            # Keep the conversation shortlist, but a keyword fallback must
            # never shadow a fresh provider result on the next search.
            if conversation_id:
                self.shortlists[conversation_id] = hits
                self.shortlist_pointers[conversation_id] = 0
                self._record_shown(conversation_id, hits)
            message = recommendation_message(hits, q, mode, pick_best=pick_best)
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": hits, "message": message}

        def build_candidate_pool(pool_k: int) -> list[dict[str, Any]]:
            with self.metrics.timer("faiss.recommend_search_ms"):
                scores, ids = self.store.index.search(vec, min(pool_k, len(self.store.meta)))

            candidates = self._hybrid_candidates(
                retrieval_query,
                scores[0].tolist(),
                ids[0].tolist(),
                pool_k,
            )
            # Whole-tool embeddings can dilute one decisive feature inside a
            # long record. Search the optional open-vocabulary claim index with
            # the SAME query vector, then merge claim-rescued tools before MMR.
            claim_matches = self._claim_candidate_matches(
                vec, retrieval_query, max(50, min(pool_k * 3, 300))
            )
            if claim_matches:
                by_id = {int(candidate["id"]): candidate for candidate in candidates}
                for tool_id, matches in claim_matches.items():
                    claim_score = max(
                        (float(match.get("similarity", 0.0)) for match in matches),
                        default=0.0,
                    )
                    candidate = by_id.get(tool_id)
                    if candidate is None:
                        candidate = self._candidate_for_id(tool_id, claim_score)
                        candidate["retrieval_source"] = "capability_claim"
                        candidate["retrieval_scores"] = {
                            "capability_claim": claim_score
                        }
                        by_id[tool_id] = candidate
                    else:
                        candidate["score"] = max(
                            float(candidate.get("score", 0.0)), claim_score
                        )
                        candidate.setdefault("retrieval_scores", {})[
                            "capability_claim"
                        ] = claim_score
                        candidate["retrieval_source"] = (
                            f"{candidate.get('retrieval_source', 'faiss')}+capability_claim"
                        )
                    combined_claims = [
                        *matches,
                        *(candidate.get("evidence_claims") or []),
                    ]
                    seen_claims: set[str] = set()
                    unique_claims: list[dict[str, Any]] = []
                    for claim in combined_claims:
                        claim_id = str(claim.get("id") or "")
                        if not claim_id or claim_id in seen_claims:
                            continue
                        seen_claims.add(claim_id)
                        unique_claims.append(claim)
                    candidate["evidence_claims"] = unique_claims[:6]
                candidates = list(by_id.values())
            if coding_intent:
                by_id = {int(candidate["id"]): candidate for candidate in candidates}
                for score, id_ in coding_rescue_scores(retrieval_query, pool_k, self.store.meta):
                    candidate = by_id.get(id_)
                    if candidate is None:
                        candidate = self._candidate_for_id(id_, score)
                        candidate["retrieval_source"] = "coding_rescue"
                        candidate["retrieval_scores"] = {
                            "coding_rescue": float(score)
                        }
                        by_id[id_] = candidate
                    else:
                        candidate["score"] = max(float(candidate.get("score", 0.0)), float(score))
                        candidate.setdefault("retrieval_scores", {})[
                            "coding_rescue"
                        ] = float(score)
                        candidate["retrieval_source"] = "hybrid_coding_rescue"
                candidates = list(by_id.values())
            if (
                (is_writing_query(retrieval_query) and (open_source_only or local_only_required or self_hosted_required))
                or coding_intent
                or is_chatbot_query(retrieval_query)
                or is_music_query(retrieval_query)
                or is_security_training_query(retrieval_query)
                or is_private_document_chat_query(retrieval_query)
                or is_support_chatbot_query(retrieval_query)
                or is_local_chatbot_ui_query(retrieval_query)
                or is_invoice_workflow_query(retrieval_query)
                or is_general_workflow_query(retrieval_query)
                or is_privacy_compliance_query(retrieval_query)
                or is_child_education_query(retrieval_query)
                or is_marketing_query(retrieval_query)
            ):
                candidates = [
                    candidate for candidate in candidates
                    if candidate_is_on_topic(
                        retrieval_query,
                        candidate,
                        candidate_meta(candidate, self.store.meta),
                    )
                ]
            if coding_intent:
                coding_candidates = [
                    candidate for candidate in candidates
                    if is_coding_tool(self.store.meta[int(candidate["id"])])
                ]
                candidates = prioritize_coding_candidates(coding_candidates or candidates, self.store.meta)
            return filter_candidates_for_query_domain(candidates, retrieval_query, self.store.meta)

        candidates = build_candidate_pool(retrieve_k)
        filtered_candidates = apply_decision_filters(candidates, filters, self.store.meta)
        # Hard constraints (budget/privacy/platform/...) can empty a small retrieval
        # pool even when the catalogue holds enough valid tools. Retrieve deeper and
        # refilter so a three-result request gets backfilled with valid results
        # instead of padded with constraint-violating ones.
        if (
            len(filtered_candidates) < effective_final_k
            and (has_active_decision_filters(filters) or free_only)
            and retrieve_k < len(self.store.meta)
        ):
            self.metrics.increment("recommend_filter_backfill")
            candidates = build_candidate_pool(len(self.store.meta))
            filtered_candidates = apply_decision_filters(candidates, filters, self.store.meta)
        if len(filtered_candidates) >= effective_final_k:
            candidates = filtered_candidates
        elif local_only_required or self_hosted_required:
            if filtered_candidates:
                candidates = filtered_candidates
            elif local_only_required:
                return {"hits": [], "message": local_only_no_match_message()}
            else:
                return {
                    "hits": [],
                    "message": (
                        "I could not find a tool with clear self-hosting / on-premise evidence "
                        "for that - the closest matches look cloud-only."
                    ),
                }
        elif privacy_required:
            # Never silently fall back to non-private tools; show only those with clear
            # privacy signals, or say none are clear.
            if filtered_candidates:
                candidates = filtered_candidates
            else:
                return {
                    "hits": [],
                    "message": (
                        "None of the current matches list clear privacy, security, or "
                        "self-hosting signals. Try a different task or check each provider's "
                        "privacy page before relying on it."
                    ),
                }
        elif free_only:
            candidates = [
                candidate for candidate in candidates
                if is_free_tool(self.store.meta[int(candidate["id"])])
            ]
            if not candidates:
                return {"hits": [], "message": budget_no_match_message("free")}
        elif paid_only:
            candidates = [
                candidate for candidate in candidates
                if is_paid_tool(self.store.meta[int(candidate["id"])]) and not is_free_tool(self.store.meta[int(candidate["id"])])
            ]
        elif budget_required:
            # Explicit budget filters are eligibility rules: relax the other
            # filters when the pool runs short, but never pad the shortlist
            # with off-budget tools.
            on_budget = [
                candidate for candidate in candidates
                if matches_budget_filter(self.store.meta[int(candidate["id"])], budget_value)
            ]
            if not on_budget:
                return {"hits": [], "message": budget_no_match_message(budget_value)}
            candidates = on_budget
        elif wants_cheaper:
            cheaper = [
                candidate for candidate in candidates
                if matches_budget_filter(self.store.meta[int(candidate["id"])], "freemium")
            ]
            candidates = cheaper or candidates

        if price_cap is not None:
            capped = [
                candidate for candidate in candidates
                if matches_price_cap(self.store.meta[int(candidate["id"])], price_cap)
            ]
            if not capped:
                return {
                    "hits": [],
                    "message": f"I could not find a clearly matching tool priced at or under ${price_cap:g}/month for that.",
                }
            candidates = capped

        if strict_free:
            strictly_free = [
                candidate for candidate in candidates
                if is_completely_free_tool(self.store.meta[int(candidate["id"])])
            ]
            if not strictly_free:
                return {
                    "hits": [],
                    "message": (
                        "I could not find a tool that looks completely free (no trial or "
                        "freemium-with-paid tiers) for that. Want me to include freemium tools "
                        "with a usable free tier instead?"
                    ),
                }
            candidates = strictly_free

        if open_source_only:
            open_candidates = [
                candidate for candidate in candidates
                if (is_strict_open_source_tool(self.store.meta[int(candidate["id"])]) if strict_open_source else is_open_source_tool(self.store.meta[int(candidate["id"])]))
            ]
            if not open_candidates:
                return {
                    "hits": [],
                    "message": (
                        "I could not find a clearly open-source tool for that in the catalogue - "
                        "the closest matches did not list an open-source license."
                    ),
                }
            candidates = open_candidates

        if requires_self_hosted(retrieval_query):
            self_hosted = [
                candidate for candidate in candidates
                if SELF_HOSTED_SIGNAL.search(metadata_blob(self.store.meta[int(candidate["id"])]))
            ]
            if not self_hosted:
                return {
                    "hits": [],
                    "message": (
                        "I could not find a tool with clear self-hosting / on-premise evidence "
                        "for that - the closest matches look cloud-only. Verify on the provider "
                        "page before relying on it."
                    ),
                }
            candidates = self_hosted

        if not candidates:
            return {"hits": [], "message": recommendation_message([], q, mode, pick_best=pick_best)}

        # Diversify, then hand the LLM a bounded evidence-balanced shortlist.
        # The complete indexes were searched above; this stage must not turn one
        # retrieval route (or the caller's initial retrieve_k) into a hidden
        # whitelist that removes strong long-tail specialists before evaluation.
        rank_k = rank_candidate_budget(
            self.settings.rank_k,
            self.settings.max_rank_k,
            effective_final_k,
            candidates,
        )
        self.metrics.increment("recommend_candidates_before_rank", len(candidates))
        for channel in {
            channel
            for candidate in candidates
            for channel in candidate_retrieval_scores(candidate)
        }:
            self.metrics.increment(f"recommend_candidate_channel_{channel}")
        candidate_embeddings = self._candidate_embeddings([int(c["id"]) for c in candidates])
        with self.metrics.timer("rerank.mmr_ms"):
            candidates = evidence_balanced_mmr_rerank(
                candidates,
                candidate_embeddings,
                lambda_=self.settings.mmr_lambda,
                top_k=rank_k,
            )

        emit_progress("ranking")
        selected, advisor_intent = self._rank_with_llm(
            retrieval_query, candidates, effective_final_k, mode=mode,
            personalization=personalization, workflow_rank=workflow_rank,
        )
        if grounded_stage and selected:
            # The compiler consumes ordered tool IDs as support for this job,
            # not the full evidence matrix. A negative, a preference alone or
            # an unsubstantiated match must never earn that signal.
            required = {item["id"] for item in (advisor_intent or {}).get("requirements", [])
                        if item["importance"] == "required"}
            selected = [row for row in selected if any(
                check["requirement_id"] in required and check["evidence"] and
                check["status"] in ("supported", "partial")
                for check in row.get("requirement_assessments", [])
            )]
            if not selected:
                note_degradation("rank_no_supported_claims")
        final_hits = self._selected_hits(
            selected,
            q,
            effective_final_k,
            allowed_ids={int(candidate["id"]) for candidate in candidates},
        )

        ranked = bool(final_hits)
        if not final_hits:
            if selected:
                note_degradation("rank_no_eligible_hits")
            self.metrics.increment("llm_rank_fallbacks")
            note_degradation("llm_rank_unused_retrieval_order")
            if grounded_stage:
                # Let the compiler solve independently against the catalogue.
                # This result is degraded and must not seed the next request.
                return {"hits": [], "message": "Stage ranking unavailable. Use catalogue matching.",
                        "intent": advisor_intent, "personalized": False}
            final_hits = [
                enrich_hit(
                    {
                        "score": float(candidate.get("score", 0.0)),
                        "meta": compact_meta(self.store.meta[int(candidate["id"])]),
                        "why": local_reason(q, self.store.meta[int(candidate["id"])]),
                    },
                    q,
                )
                for candidate in candidates[:effective_final_k]
                if not free_only or is_free_tool(self.store.meta[int(candidate["id"])])
                if not paid_only or (is_paid_tool(self.store.meta[int(candidate["id"])]) and not is_free_tool(self.store.meta[int(candidate["id"])]))
                if price_cap is None or matches_price_cap(self.store.meta[int(candidate["id"])], price_cap)
                if not strict_free or is_completely_free_tool(self.store.meta[int(candidate["id"])])
                if not open_source_only or (is_strict_open_source_tool(self.store.meta[int(candidate["id"])]) if strict_open_source else is_open_source_tool(self.store.meta[int(candidate["id"])]))
                if not local_only_required or is_local_only_tool(self.store.meta[int(candidate["id"])])
                if not no_cloud_required or is_strict_no_cloud_tool(self.store.meta[int(candidate["id"])])
                if not self_hosted_required or is_self_hosted_tool(self.store.meta[int(candidate["id"])])
            ]
        if exclude_ref_names:
            kept = [
                hit for hit in final_hits
                if not is_excluded_tool(hit.get("meta") or {}, exclude_ref_names)
            ]
            existing = {
                str((hit.get("meta") or {}).get("Name", "")).strip().lower() for hit in kept
            }
            # Ordinary search can backfill suggestions. The workflow solver
            # treats every entry as ranked, so never pad it with raw candidates.
            for candidate in candidates:
                if workflow_rank or len(kept) >= effective_final_k:
                    break
                meta = self.store.meta[int(candidate["id"])]
                name = str(meta.get("Name", "")).strip().lower()
                if not name or is_excluded_tool(meta, exclude_ref_names) or name in existing:
                    continue
                if free_only and not is_free_tool(meta):
                    continue
                if paid_only and (not is_paid_tool(meta) or is_free_tool(meta)):
                    continue
                if price_cap is not None and not matches_price_cap(meta, price_cap):
                    continue
                if strict_free and not is_completely_free_tool(meta):
                    continue
                if open_source_only and not (is_strict_open_source_tool(meta) if strict_open_source else is_open_source_tool(meta)):
                    continue
                if local_only_required and not is_local_only_tool(meta):
                    continue
                if no_cloud_required and not is_strict_no_cloud_tool(meta):
                    continue
                if self_hosted_required and not is_self_hosted_tool(meta):
                    continue
                kept.append(enrich_hit({
                    "score": float(candidate.get("score", 0.0)),
                    "meta": compact_meta(meta),
                    "why": local_reason(q, meta),
                }, q))
                existing.add(name)
            final_hits = kept

        if wants_cheaper and final_hits:
            final_hits = sorted(final_hits, key=lambda h: _price_sort_key(h.get("meta") or {}))
        final_hits = filter_hits_for_query_domain(final_hits, retrieval_query)
        if paid_only:
            final_hits = [hit for hit in final_hits if is_paid_tool(hit.get("meta") or {}) and not is_free_tool(hit.get("meta") or {})]
        if price_cap is not None:
            final_hits = [hit for hit in final_hits if matches_price_cap(hit.get("meta") or {}, price_cap)]
        if coding_intent and final_hits:
            final_hits = prioritize_coding_hits(final_hits)

        # Exclusions and final constraints can remove every supported match.
        # Don't let a transient empty ranking block recovery on the next request.
        if workflow_rank and ranked and not final_hits:
            note_degradation("rank_no_eligible_hits")
        if ranked and not current_degradation_reasons():
            self.recommend_cache.set(
                cache_key, deepcopy({"hits": final_hits, "intent": advisor_intent})
            )
        if conversation_id:
            self.shortlists[conversation_id] = final_hits
            self.shortlist_pointers[conversation_id] = 0
            self._record_shown(conversation_id, final_hits)
        message = recommendation_message(final_hits, q, mode, pick_best=pick_best)
        self.conversations.append(conversation_id, "assistant", message)
        return {
            "hits": final_hits,
            "message": message,
            "intent": advisor_intent,
            "personalized": bool(personalization),
        }

    def chat(
        self,
        q: str,
        retrieve_k: int,
        final_k: int,
        filters: Any = None,
        mode: str = "balanced",
        conversation_id: str | None = None,
        history: Any = None,
        visible_tools: Any = None,
        user_context: Any = None,
        shown_tools: Any = None,
        last_shown_tool: Any = None,
    ) -> dict[str, Any]:
        """Public chat entry point.

        Delegates to _chat_impl (the unchanged routing pipeline). When planner
        shadow mode is enabled it then compares what the planner alone would have
        routed to against what shipped — the measurement step of the regex->planner
        migration. Shadow mode never alters the returned response.
        """
        result = self._chat_impl(
            q,
            retrieve_k,
            final_k,
            filters=filters,
            mode=mode,
            conversation_id=conversation_id,
            history=history,
            visible_tools=visible_tools,
            user_context=user_context,
            shown_tools=shown_tools,
            last_shown_tool=last_shown_tool,
        )
        # Routing telemetry: one greppable line per request plus a per-action
        # counter in /metrics. This is the raw material for growing
        # routing_golden.jsonl from real traffic (grep ROUTING in Render logs).
        action = result.get("action")
        self.metrics.increment(f"chat_action_{action or 'none'}")
        logger.info(
            "ROUTING action=%s hits=%d q=%r",
            action,
            len(result.get("hits") or []),
            normalize_query_text(q)[:120],
        )
        # Vendor-intelligence ledger: which tools were surfaced, in rank order.
        log_shortlist(
            q,
            result.get("hits"),
            action,
            mode,
            personalized=result.get("personalized"),
            metrics=self.metrics,
        )
        if self.settings.planner_shadow:
            self._record_planner_shadow(
                q, result.get("action"), filters, mode, conversation_id, history
            )
        return result

    def _record_planner_shadow(
        self,
        q: str,
        actual_action: Any,
        filters: Any,
        mode: str,
        conversation_id: str | None,
        history: Any,
    ) -> None:
        """Compare the planner's proposed action to what the gate logic shipped.

        Records planner_shadow_agree / planner_shadow_disagree and logs each
        disagreement (the migration signal: which gates the planner would route
        differently). Guarantees: never raises, never changes the response, and
        restores the request's degradation state so the extra planner call cannot
        flip the real response's `degraded` flag if it happens to fall back.
        """
        saved_raw = _degradation_reasons.get()
        saved = list(saved_raw) if saved_raw is not None else None
        try:
            decision = self._chat_decision(
                normalize_query_text(q), filters, normalize_mode(mode), conversation_id, history
            )
            internal = (
                decision.get("action")
                or action_from_planner_tool(decision.get("tool"))
                or "recommend"
            )
            planner_action = _INTERNAL_TO_PUBLIC_ACTION.get(internal, "recommend")
            self.metrics.increment("planner_shadow_total")
            if planner_action == actual_action:
                self.metrics.increment("planner_shadow_agree")
            else:
                self.metrics.increment("planner_shadow_disagree")
                logger.info(
                    "PLANNER SHADOW disagree: shipped=%s planner=%s q=%r",
                    actual_action,
                    planner_action,
                    normalize_query_text(q)[:80],
                )
        except Exception as exc:  # noqa: BLE001 - measurement must never break a request
            logger.warning("Planner shadow comparison failed (%s)", type(exc).__name__)
        finally:
            # Discard any degradation the shadow planner call may have recorded.
            _degradation_reasons.set(saved)

    def _chat_impl(
        self,
        q: str,
        retrieve_k: int,
        final_k: int,
        filters: Any = None,
        mode: str = "balanced",
        conversation_id: str | None = None,
        history: Any = None,
        visible_tools: Any = None,
        user_context: Any = None,
        shown_tools: Any = None,
        last_shown_tool: Any = None,
    ) -> dict[str, Any]:
        self.metrics.increment("chat_requests")
        emit_progress("routing")
        q = normalize_query_text(q)
        mode = normalize_mode(mode)
        # Client-owned state: fold the full set of tools the app knows it has
        # already shown into our shown set, so "show me another" survives a
        # deploy or a second instance that lost the in-memory history.
        if conversation_id and shown_tools:
            self.conversation_state.merge_shown(conversation_id, shown_tools)

        if is_unsafe_tool_request(q):
            message = unsafe_request_response()
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "chat_only", "hits": [], "message": message}
        if is_high_stakes_guarantee_request(q):
            message = high_stakes_guard_response(q)
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "chat_only", "hits": [], "message": message}

        provided_hits = visible_tool_hits(visible_tools)
        # Client-owned state: restore the referent for pronoun follow-ups
        # ("is it free?", "why that one?") after a deploy wiped last_shown.
        # Surviving server memory wins; the client value only fills the gap.
        last_shown_name = str(last_shown_tool or "").strip()
        if conversation_id and last_shown_name:
            resolved = self._resolve_tool_hit_by_name(
                last_shown_name,
                provided_hits + list(self.shortlists.get(conversation_id) or []),
            )
            if resolved:
                self.conversation_state.merge_last_shown(conversation_id, resolved)
                self.conversation_state.merge_shown(conversation_id, [last_shown_name])
        if provided_hits:
            if conversation_id:
                stored_hits = self.shortlists.get(conversation_id) or []
                # Keep the richer shortlist so "show another" can cycle through the
                # original full shortlist even when the frontend only passes the last
                # visible cards.
                if len(provided_hits) >= len(stored_hits):
                    self.shortlists[conversation_id] = provided_hits
                # A fresh pointer starts at the client's last-shown card when it
                # is one of the hydrated cards, so cycling resumes in place.
                default_pointer = self._shortlist_index_of(conversation_id, last_shown_name)
                self.shortlist_pointers.setdefault(
                    conversation_id, 0 if default_pointer is None else default_pointer
                )
                self._record_shown(conversation_id, provided_hits)
            else:
                # No conversation memory, but we can still answer from the cards
                # the frontend just passed us.
                self.shortlist_pointers.setdefault("__visible_only__", 0)
        has_context_hits = bool(provided_hits or (conversation_id and self.shortlists.get(conversation_id)))

        # "stop recommending the same ones" / "give me different ones" is an actionable
        # request for NEW options, not venting — fetch a fresh distinct alternative.
        if has_context_hits and wants_different_not_same(q):
            prior_task = self._latest_task_query(conversation_id, history)
            if has_explicit_task(q) and request_goal(q) != request_goal(prior_task):
                response = self.recommend(
                    q,
                    retrieve_k,
                    final_k,
                    filters=filters,
                    mode=mode,
                    conversation_id=conversation_id,
                    history=history,
                    pre_routed=True,
                    user_context=user_context,
                )
                self._ensure_assistant_remembered(conversation_id, response.get("message"))
                return {"action": "recommend", "refined_query": q, **response}
            response = self._chat_alternative(
                q, conversation_id, history, retrieve_k, final_k, filters, mode,
                visible_hits=provided_hits, user_context=user_context,
            )
            return {"action": "show_alternative", **response}

        if is_non_search_message(q):
            message = self._model_chat_only_response(q, conversation_id, history)
            if not message:
                message = non_search_response(q)
            message = clean_assistant_message(message)
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "chat_only", "hits": [], "message": message}

        if is_feedback_only_query(q):
            # Feedback/complaints should not be sent back through retrieval or a free-form
            # model reply. That is how a frustrated "wtf" became a new tool search before.
            message = feedback_chat_response()
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "chat_only", "hits": [], "message": message}

        if has_cloud_local_conflict(q):
            message = cloud_local_conflict_message()
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "clarify", "hits": [], "message": message}
        if has_local_integration_conflict(q):
            message = local_integration_conflict_message()
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "clarify", "hits": [], "message": message}

        if is_refusal_followup_query(q):
            last_reply = latest_assistant_message(history, self.conversations.get(conversation_id))
            if is_safety_refusal_message(last_reply):
                message = safety_refusal_followup_response(last_reply)
                self.conversations.append(conversation_id, "user", q)
                self.conversations.append(conversation_id, "assistant", message)
                return {"action": "chat_only", "hits": [], "message": message}
            if is_constraint_clarification_message(last_reply):
                message = constraint_clarification_followup_response(last_reply)
                self.conversations.append(conversation_id, "user", q)
                self.conversations.append(conversation_id, "assistant", message)
                return {"action": "chat_only", "hits": [], "message": message}

        if is_tool_card_request(q) and not has_explicit_task(q):
            prior_task = self._latest_task_query(conversation_id, history)
            if prior_task:
                response = self.recommend(
                    prior_task,
                    retrieve_k,
                    final_k,
                    filters=filters,
                    mode=mode,
                    conversation_id=conversation_id,
                    history=history,
                    pre_routed=True,
                    user_context=user_context,
                )
                self._ensure_assistant_remembered(conversation_id, response.get("message"))
                return {"action": "recommend", "refined_query": prior_task, **response}
            message = "Tell me what kind of tool cards you want, and I will search the catalog."
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "clarify", "hits": [], "message": message}

        if has_context_hits and has_explicit_task(q) and is_marketing_query(q):
            response = self.recommend(
                q,
                retrieve_k,
                final_k,
                filters=filters,
                mode=mode,
                conversation_id=conversation_id,
                history=history,
                pre_routed=True,
                user_context=user_context,
            )
            self._ensure_assistant_remembered(conversation_id, response.get("message"))
            return {"action": "recommend", "refined_query": q, **response}

        if is_alternative_query(q) and not alternative_requests_new_search(q):
            if has_context_hits:
                response = self._chat_alternative(
                    q,
                    conversation_id,
                    history,
                    retrieve_k,
                    final_k,
                    filters,
                    mode,
                    visible_hits=provided_hits,
                    user_context=user_context,
                )
                return {"action": "show_alternative", **response}
            message = "I can show alternatives after I have a current shortlist. Tell me the task or run a search first."
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "clarify", "hits": [], "message": message}

        context_hits_for_names = list(provided_hits or []) + list(
            (self.shortlists.get(conversation_id) or []) if conversation_id else []
        )
        # A comparison of or question about named current cards overrides
        # has_explicit_task: tool names ("Writerly") keyword-match task goals
        # ("writing"), so "Writerly vs Draftly" or "is Writerly free?" would
        # otherwise look like a fresh writing search.
        named_card_focus = is_named_context_compare(q, context_hits_for_names) or (
            is_named_context_question(q, context_hits_for_names)
        )
        if has_context_hits and (named_card_focus or not has_explicit_task(q)):
            if is_compare_request(q) or named_card_focus:
                response = self._chat_tool_question(q, conversation_id, history, visible_hits=provided_hits)
                return {"action": "explain", **response}
            if is_criterion_pick_query(q):
                response = self._chat_criterion(q, conversation_id, history)
                return {"action": "explain", **response}
            if is_explanation_query(q) and ordinal_position(q) is not None:
                response = self._chat_explain_last(q, conversation_id, history)
                return {"action": "explain", **response}
            if asks_local_only_status(q):
                response = self._chat_tool_question(q, conversation_id, history, visible_hits=provided_hits)
                return {"action": "explain", **response}

        if self.settings.skip_planner_for_tasks and self._can_skip_planner(q):
            # Clean task request -> unambiguously a recommend. Skip the planner LLM
            # call; an empty decision routes downstream exactly like an empty planner
            # result (q is the query, filters/excludes are derived deterministically).
            self.metrics.increment("planner_skipped")
            decision = {}
        else:
            emit_progress("planning")
            decision = self._chat_decision(q, filters, mode, conversation_id, history)
        action = decision.get("action") or action_from_planner_tool(decision.get("tool")) or "recommend"
        if action not in CHAT_ACTIONS:
            action = action_from_planner_tool(decision.get("tool")) or "recommend"

        # Any question about the tools already on screen must be answered from those tools,
        # never re-run as a fresh search that re-dumps cards. The planner usually gets this
        # right, but this guard makes it deterministic for the common phrasings.
        if (
            has_context_hits
            and (named_card_focus or not has_explicit_task(q))
            and action not in {"chat_only", "clarify"}
        ):
            if is_compare_request(q) or named_card_focus:
                action = "tool_question"
            elif is_criterion_pick_query(q):
                action = "criterion"
            elif is_explanation_query(q) and (is_last_one_reference(q) or ordinal_position(q) is not None):
                action = "explain_last"
            elif is_shortlist_explanation_query(q) or (
                is_explanation_query(q) and not is_compare_request(q)
            ):
                action = "explain_shortlist"
            elif is_pick_best_query(q) and not is_compare_request(q):
                action = "pick_best"
            elif is_visible_card_question(q):
                action = "tool_question"

        # "alternatives to <named tool>" is always a fresh search that excludes that tool,
        # never the next-from-shortlist path — even with no shortlist yet.
        if action in {"show_alternative", "clarify"} and referenced_similar_tool(q):
            action = "recommend"

        if action == "chat_only":
            message = self._model_chat_only_response(q, conversation_id, history)
            if not message:
                message = clean_assistant_message(decision.get("message") or non_search_response(q))
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "chat_only", "hits": [], "message": message}

        if action == "clarify":
            message = clean_assistant_message(
                decision.get("message")
                or decision.get("question")
                or default_clarifying_question(q)
            )
            self.conversations.append(conversation_id, "user", q)
            self.conversations.append(conversation_id, "assistant", message)
            return {"action": "clarify", "hits": [], "message": message}

        if action == "criterion":
            response = self._chat_criterion(q, conversation_id, history)
            return {"action": "explain", **response}

        if action == "explain_last":
            response = self._chat_explain_last(q, conversation_id, history)
            return {"action": "explain", **response}

        if action in {"explain_shortlist", "explain_best", "pick_best"}:
            response = self._chat_explain(action, q, conversation_id, history)
            return {
                "action": "pick_best" if action == "pick_best" else "explain",
                **response,
            }

        if action == "show_alternative":
            response = self._chat_alternative(
                q, conversation_id, history, retrieve_k, final_k, filters, mode,
                user_context=user_context,
            )
            return {"action": "show_alternative", **response}

        if action == "tool_question":
            response = self._chat_tool_question(q, conversation_id, history, visible_hits=provided_hits)
            return {"action": "explain", **response}

        refined_query = normalize_query_text(decision.get("refined_query") or q)
        next_filters = self._merge_chat_filters(filters, decision.get("filters"))
        # The planner often drops "cheaper"/"more private"/"local-only" and excluded tool
        # names from refined_query, so apply them from the ORIGINAL message and re-attach
        # the keyword so recommend()'s own detection also fires.
        original_lower = q.lower()
        if re.search(r"\b(?:cheap(?:er|est)?|more\s+affordable|less\s+expensive|budget[- ]friendly)\b", original_lower):
            if isinstance(next_filters, dict) and next_filters.get("budget", "any") in (None, "any"):
                next_filters = {**next_filters, "budget": "freemium"}
            if "cheaper" not in refined_query.lower():
                refined_query = f"{refined_query} cheaper".strip()
        if requires_open_source(q) and not requires_open_source(refined_query):
            refined_query = f"{refined_query} open source".strip()
        if requires_self_hosted(q) and not requires_self_hosted(refined_query):
            refined_query = f"{refined_query} self-hosted".strip()
        if requires_strict_free(q) and not requires_strict_free(refined_query):
            refined_query = f"{refined_query} completely free".strip()
        if requires_paid_only(q) and not requires_paid_only(refined_query):
            refined_query = f"{refined_query} paid-only no free freemium".strip()
            base_nf = next_filters if isinstance(next_filters, dict) else {}
            next_filters = {**base_nf, "budget": "paid", "paid_only": True}
        original_price_cap = requested_monthly_price_cap(q)
        if original_price_cap is not None and requested_monthly_price_cap(refined_query) is None:
            refined_query = f"{refined_query} under ${original_price_cap:g}/month".strip()
        if re.search(r"\b(?:local[- ](?:only|first)|on[- ]device|offline|never\s+(?:sends?|leaves?)|no\s+cloud|without\s+(?:the\s+)?cloud|self[- ]hosted|on[- ]prem)\b", original_lower):
            base_nf = next_filters if isinstance(next_filters, dict) else {}
            next_filters = {**base_nf, "privacy": "local-first"}
            if requires_no_cloud_data(q):
                next_filters = {**next_filters, "local_only": True, "no_cloud_data": True}
            if "local" not in refined_query.lower():
                refined_query = f"{refined_query} local on-device".strip()
        elif re.search(r"\b(?:more\s+private|privacy|confidential|gdpr|hipaa|data\s+protection)\b", original_lower):
            base_nf = next_filters if isinstance(next_filters, dict) else {}
            if base_nf.get("privacy", "standard") in (None, "standard"):
                next_filters = {**base_nf, "privacy": "privacy-first"}
            if "privacy" not in refined_query.lower() and "private" not in refined_query.lower():
                refined_query = f"{refined_query} privacy focused".strip()

        # Tools to exclude: "alternatives to ChatGPT but not Claude" -> exclude both.
        exclude_tools: list[str] = []
        named_alt = referenced_similar_tool(q)
        if named_alt:
            exclude_tools.append(named_alt)
        exclude_tools.extend(negated_tools(q))

        next_mode = normalize_mode(decision.get("mode") or mode)
        if action == "recommend":
            next_mode = next_mode or mode
        response = self.recommend(
            refined_query,
            retrieve_k,
            final_k,
            filters=next_filters,
            mode=next_mode,
            conversation_id=conversation_id,
            history=history,
            pre_routed=True,
            exclude_tools=exclude_tools or None,
            user_context=user_context,
        )
        self._ensure_assistant_remembered(conversation_id, response.get("message"))
        return {
            "action": "refine" if action == "refine" else "recommend",
            "refined_query": refined_query,
            **response,
        }

    def _chat_criterion(
        self,
        q: str,
        conversation_id: str | None,
        history: Any,
    ) -> dict[str, Any]:
        """Answer 'which is cheapest / free / most private' from the current shortlist,
        in the pricing-aware style rather than a generic 'I would pick X'."""
        prior_hits = self.shortlists.get(conversation_id) if conversation_id else None
        self.conversations.append(conversation_id, "user", q)
        if not prior_hits:
            message = "I can rank the current tools by price or privacy once we have a shortlist. Tell me the task first."
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [], "message": message}

        criterion = criterion_from_query(q)
        reason_query = self._latest_task_query(conversation_id, history) or q
        sorted_hits = _sort_hits_by_criterion(prior_hits, criterion)
        if criterion in {"baa", "compliance", "data_retention", "license", "platform", "repo_privacy", "local_status"}:
            hits = [enrich_hit(dict(hit), reason_query) for hit in sorted_hits[: min(3, len(sorted_hits))]]
            message = clean_assistant_message(criterion_status_message(hits, criterion, q))
            if hits:
                self._set_last_shown(conversation_id, hits[0])
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": hits, "message": message}
        best = sorted_hits[0] if sorted_hits else prior_hits[0]
        if (
            criterion in {"free", "paid"}
            and ordinal_position(q) is None
            and re.search(r"\b(?:it|this|that)\b", q.lower())
        ):
            # "is it free?" refers to the tool the user is looking at, not the
            # cheapest-sorted one. last_shown survives deploys via the client's
            # last_shown_tool.
            last = self.conversation_state.get_last_shown(conversation_id)
            if last:
                best = last
        single_hit = enrich_hit(dict(best), reason_query)
        message = clean_assistant_message(criterion_pick_message(single_hit, criterion, reason_query))
        # best may come from last_shown and not sit in the shortlist, so locate
        # it by name instead of identity.
        pointer_idx = self._shortlist_index_of(
            conversation_id, str((best.get("meta") or {}).get("Name", ""))
        )
        if pointer_idx is not None:
            self._set_shortlist_pointer(conversation_id, pointer_idx)
        self._set_last_shown(conversation_id, single_hit)
        self.conversations.append(conversation_id, "assistant", message)
        return {"hits": [single_hit], "message": message}

    def _chat_explain_last(
        self,
        q: str,
        conversation_id: str | None,
        history: Any,
    ) -> dict[str, Any]:
        """Explain a specific tool the user points at: 'the third one' -> shortlist[2],
        'the last one' -> the most recent single tool shown (or the last card)."""
        prior = self.shortlists.get(conversation_id) if conversation_id else None
        pos = ordinal_position(q)
        if pos is not None and pos >= 0 and prior and pos < len(prior):
            last = prior[pos]
        else:
            last = self.last_shown.get(conversation_id) if conversation_id else None
            if not last and prior:
                last = prior[-1] if pos == -1 else prior[0]
        self.conversations.append(conversation_id, "user", q)
        if not last:
            message = "I do not have a most-recent tool to explain yet. Run a search or ask for an alternative first."
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [], "message": message}
        reason_query = self._latest_task_query(conversation_id, history) or q
        hit = enrich_hit(dict(last), reason_query)
        hit["why"] = local_reason(reason_query, hit.get("meta") or {})
        name = str((hit.get("meta") or {}).get("Name", "This tool")).strip() or "This tool"
        why = complete_sentences(str(hit.get("why") or ""), 260, max_sentences=2)
        message = clean_assistant_message(f"I suggested {name} because {why}" if why else f"I suggested {name} as the most recent option.")
        self.conversations.append(conversation_id, "assistant", message)
        return {"hits": [], "message": message}

    def _chat_explain(
        self,
        action: str,
        q: str,
        conversation_id: str | None,
        history: Any,
    ) -> dict[str, Any]:
        prior_hits = self.shortlists.get(conversation_id) if conversation_id else None
        self.conversations.append(conversation_id, "user", q)
        if not prior_hits:
            message = "I can explain the current tools after a search, but I need the visible results first."
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [], "message": message}

        reason_query = self._latest_task_query(conversation_id, history) or q
        if action == "explain_shortlist":
            explained_hits = [
                enrich_hit(dict(hit), reason_query)
                for hit in prior_hits[: min(3, len(prior_hits))]
            ]
            for explained in explained_hits:
                explained["why"] = local_reason(reason_query, explained.get("meta") or {})
            message = shortlist_explanation_message(explained_hits, reason_query)
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": explained_hits, "message": message}

        top = enrich_hit(dict(prior_hits[0]), reason_query)
        top["why"] = local_reason(reason_query, top.get("meta") or {})
        message = recommendation_message([top], reason_query, MODE_ONE_BEST, pick_best=True)
        self._set_shortlist_pointer(conversation_id, 0)
        self.conversations.append(conversation_id, "assistant", message)
        return {"hits": [top], "message": message}

    def _chat_alternative(
        self,
        q: str,
        conversation_id: str | None,
        history: Any,
        retrieve_k: int,
        final_k: int,
        filters: Any,
        mode: str,
        visible_hits: list[dict[str, Any]] | None = None,
        user_context: Any = None,
    ) -> dict[str, Any]:
        self.conversations.append(conversation_id, "user", q)
        visible_hits = visible_hits or []
        # Everything the user has already been shown (the full displayed shortlist plus the
        # cards currently on screen) is off the table for an "alternative" — otherwise we
        # hand back a tool they already saw.
        already_shown = list(visible_hits) + list(
            self.shortlists.get(conversation_id) if conversation_id else []
        )
        # Also exclude every tool surfaced earlier in this conversation so repeated
        # "show another" requests keep advancing instead of looping back.
        prior_shown_names = set(self.shown_tools.get(conversation_id, set())) if conversation_id else set()
        reason_query = self._latest_task_query(conversation_id, history) or q
        followup_price_cap = requested_monthly_price_cap(q)
        if followup_price_cap is not None and requested_monthly_price_cap(reason_query) is None:
            reason_query = f"{reason_query} under ${followup_price_cap:g}/month".strip()
        alt_filters = self._followup_filters(filters, q)
        fresh = self._fresh_distinct_alternative(
            reason_query,
            already_shown,
            retrieve_k,
            final_k,
            alt_filters,
            mode,
            exclude_names=prior_shown_names,
            followup_query=q,
            user_context=user_context,
        )
        if fresh:
            message = alternative_message(fresh, reason_query)
            self._record_shown(conversation_id, [fresh])
            self._set_last_shown(conversation_id, fresh)
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [fresh], "message": message}

        message = no_more_alternatives_message()
        self.conversations.append(conversation_id, "assistant", message)
        return {"hits": [], "message": message}

    def _chat_tool_question(
        self,
        q: str,
        conversation_id: str | None,
        history: Any,
        visible_hits: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        prior_hits = self.shortlists.get(conversation_id) if conversation_id else None
        if not prior_hits and visible_hits:
            prior_hits = visible_hits
        self.conversations.append(conversation_id, "user", q)
        if not prior_hits:
            message = "I can answer that after a search, but I need the current tool cards first."
            self.conversations.append(conversation_id, "assistant", message)
            return {"hits": [], "message": message}

        reason_query = self._latest_task_query(conversation_id, history) or q
        pos = ordinal_position(q)
        if pos is not None and prior_hits:
            if pos == -1:
                prior_hits = [prior_hits[-1]]
            elif 0 <= pos < len(prior_hits):
                prior_hits = [prior_hits[pos]]
        else:
            # "Writerly vs Draftly": when the question names specific cards,
            # answer about exactly those instead of the top three.
            named = set(mentioned_context_tool_names(q, prior_hits))
            if named:
                named_hits = [
                    hit for hit in prior_hits
                    if str((hit.get("meta") or {}).get("Name", "")).strip() in named
                ]
                if named_hits:
                    prior_hits = named_hits
        hits = [
            enrich_hit(dict(hit), reason_query)
            for hit in prior_hits[: min(3, len(prior_hits))]
        ]
        if asks_local_only_status(q) or requires_local_only(q):
            message = local_only_status_message(hits)
        else:
            message = self._model_tool_question_answer(q, reason_query, hits)
        if not message:
            message = fallback_tool_question_message(q, hits, reason_query)

        message = clean_assistant_message(message)
        self.conversations.append(conversation_id, "assistant", message)
        return {
            "hits": hits,
            "message": message,
        }

    def _model_tool_question_answer(
        self,
        q: str,
        reason_query: str,
        hits: list[dict[str, Any]],
    ) -> str:
        if not hits:
            return ""
        system = (
            "You answer follow-up questions about visible AI tool cards. "
            "Use only the provided visible AI tool cards and catalogue fields; do not invent pricing, licenses, features, or tools. "
            "If the user asks whether tools are completely free, distinguish completely free/open-source from free tier, free trial, freemium, or paid upgrades. "
            "If the user asks for open-source tools, say which visible tools have open-source or source-available evidence and which do not. "
            "If the user asks for local-only, on-device, offline, no-cloud, or self-hosted tools, only call a visible tool local/private when the catalogue explicitly says so. "
            "If the catalogue data is unclear, say it is unclear and suggest verifying before relying on it. "
            "Answer conversationally in 1-3 short sentences. "
            "Return ONLY JSON with key: message."
        )
        emit_progress("replying")
        payload = {
            "latest_question": q,
            "current_task": reason_query,
            "visible_tools": [compact_hit_for_prompt(hit) for hit in hits],
        }
        try:
            with self.metrics.timer("openai.tool_question_ms"):
                resp = self._chat_create(
                    _operation="tool_question",
                    model=self.settings.chat_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                    temperature=0.0,
                    response_format=self._structured_format("tool_question_reply", MESSAGE_ONLY_SCHEMA),
                )
            data = json.loads(resp.choices[0].message.content or "{}")
            message = clean_assistant_message(data.get("message", ""))
            if message:
                self.metrics.increment("tool_question_model_used")
                return message
        except Exception as exc:
            logger.warning("Tool-question model reply failed (%s): %s", type(exc).__name__, exc)
            self.metrics.increment("tool_question_model_fallbacks")
        note_degradation("tool_question_template_reply")
        return ""

    def _model_chat_only_response(
        self,
        q: str,
        conversation_id: str | None,
        history: Any,
    ) -> str:
        emit_progress("replying")
        stored = self.conversations.get(conversation_id)
        turns = recent_dialogue_turns(history, stored)
        prior_hits = self.shortlists.get(conversation_id) if conversation_id else []
        system = (
            "You are a conversational AI assistant inside an AI tool advisor app. "
            "Reply naturally to normal conversation, greetings, thanks, feedback, and questions about what the advisor can do. "
            "Do not run a tool search, recommend new tools, or claim that the visible shortlist has changed. "
            "If the user asks for an actual AI tool recommendation, say you can help and ask for the task or constraints in one short sentence. "
            "If visible tools are provided, you may refer to them only as current visible context; do not invent pricing, features, licenses, or new tool names. "
            "Keep the answer concise and friendly, usually 1-3 sentences. "
            "Return ONLY JSON with key: message."
        )
        payload = {
            "latest_user_message": q,
            "visible_tools": [compact_hit_for_prompt(hit) for hit in (prior_hits or [])[:3]],
        }
        chat_messages: list[dict[str, str]] = [{"role": "system", "content": system}]
        for turn in turns:
            chat_messages.append({"role": turn["role"], "content": turn["content"]})
        chat_messages.append({"role": "user", "content": json.dumps(payload, ensure_ascii=False)})
        try:
            with self.metrics.timer("openai.chat_only_ms"):
                resp = self._chat_create(
                    _operation="chat_only",
                    model=self.settings.chat_model,
                    messages=chat_messages,
                    temperature=0.4,
                    response_format=self._structured_format("chat_reply", MESSAGE_ONLY_SCHEMA),
                )
            data = json.loads(resp.choices[0].message.content or "{}")
            message = clean_assistant_message(data.get("message", ""))
            if message:
                self.metrics.increment("chat_only_model_used")
                return message
        except Exception as exc:
            logger.warning("Chat-only model reply failed (%s): %s", type(exc).__name__, exc)
            self.metrics.increment("chat_only_model_fallbacks")
        note_degradation("chat_reply_template")
        return ""

    def _fresh_distinct_alternative(
        self,
        reason_query: str,
        prior_hits: list[dict[str, Any]] | None,
        retrieve_k: int,
        final_k: int,
        filters: Any,
        mode: str,
        exclude_names: set[str] | None = None,
        followup_query: str = "",
        user_context: Any = None,
    ) -> dict[str, Any] | None:
        if not reason_query:
            return None

        prior_names = {
            str((hit.get("meta") or {}).get("Name", "")).strip().lower()
            for hit in (prior_hits or [])
            if (hit.get("meta") or {}).get("Name")
        }
        if exclude_names:
            prior_names |= {name.strip().lower() for name in exclude_names if name}

        # Fast path for visible-card follow-ups such as "another cheaper one, not
        # these". These should not wait on a full model rerank; keyword retrieval plus
        # the same hard filters is enough to find a fresh catalogue option.
        keyword_first = bool(
            followup_query
            and (
                wants_different_not_same(followup_query)
                or is_criterion_pick_query(followup_query)
                or re.search(r"\b(?:not\s+(?:these|those|shown|same)|cheap(?:er|est)?|more\s+private)\b", followup_query.lower())
            )
        )
        if keyword_first:
            keyword_hits = apply_decision_filters(
                keyword_search(reason_query, len(self.store.meta), self.store.meta),
                filters,
                self.store.meta,
            )
            if re.search(r"\b(?:cheap(?:er|est)?|more\s+affordable|less\s+expensive|budget[- ]friendly)\b", followup_query.lower()):
                keyword_hits = sorted(keyword_hits, key=lambda hit: _price_sort_key(hit.get("meta") or {}))
            if is_coding_query(reason_query):
                keyword_hits = prioritize_coding_hits(keyword_hits)
            for hit in keyword_hits:
                meta = hit.get("meta") or {}
                name = str(meta.get("Name", "")).strip().lower()
                if not name or name in prior_names:
                    continue
                if off_topic_for_query(reason_query, str(meta.get("Categories", "")), meta):
                    continue
                return enrich_hit(dict(hit), reason_query)

        response = self.recommend(
            reason_query,
            min(max(retrieve_k, 30), 100),
            max(final_k, 10),
            filters=filters,
            mode=MODE_COMPARE if normalize_mode(mode) != MODE_ONE_BEST else MODE_BEST_FIT,
            conversation_id=None,
            history=None,
            pre_routed=True,
            exclude_tools=list(prior_names) or None,
            user_context=user_context,
        )
        for hit in response.get("hits", []):
            if filters and not apply_decision_filters([hit], filters, self.store.meta):
                continue
            name = str((hit.get("meta") or {}).get("Name", "")).strip().lower()
            if name and name not in prior_names:
                return enrich_hit(dict(hit), reason_query)

        keyword_hits = apply_decision_filters(
            keyword_search(reason_query, len(self.store.meta), self.store.meta),
            filters,
            self.store.meta,
        )
        for hit in keyword_hits:
            meta = hit.get("meta") or {}
            name = str(meta.get("Name", "")).strip().lower()
            if not name or name in prior_names:
                continue
            if off_topic_for_query(reason_query, str(meta.get("Categories", "")), meta):
                continue
            return enrich_hit(dict(hit), reason_query)
        return None

    def _followup_filters(self, filters: Any, q: str) -> Any:
        base = filters.model_dump() if hasattr(filters, "model_dump") else dict(filters or {})
        lower = normalize_query_text(q).lower()
        if re.search(r"\b(?:cheap(?:er|est)?|more\s+affordable|less\s+expensive|budget[- ]friendly)\b", lower):
            if base.get("budget", "any") in (None, "any"):
                base["budget"] = "freemium"
        if requires_free_only(lower):
            base["budget"] = "free"
        if requires_strict_free(lower):
            base["budget"] = "free"
            base["strict_free"] = True
        if requires_paid_only(lower):
            base["budget"] = "paid"
            base["paid_only"] = True
        if requires_no_cloud_data(lower):
            base["local_only"] = True
            base["no_cloud_data"] = True
            base["privacy"] = "local-first"
        elif re.search(r"\b(?:local[- ]only|on[- ]device|offline|self[- ]hosted|no\s+cloud)\b", lower):
            base["local_only"] = True
            base["privacy"] = "local-first"
        elif re.search(r"\b(?:more\s+private|privacy|confidential|gdpr|hipaa|data\s+protection)\b", lower):
            if base.get("privacy", "standard") in (None, "standard"):
                base["privacy"] = "privacy-first"
        if requires_open_source(lower):
            base["open_source"] = True
        if requires_strict_open_source(lower):
            base["strict_open_source"] = True
        return base or filters

    def _latest_task_query(self, conversation_id: str | None, history: Any) -> str:
        stored = self.conversations.get(conversation_id)
        prior_messages = merge_history_messages(history, stored)
        return next((m for m in reversed(prior_messages) if has_explicit_task(m)), "")

    def _ensure_assistant_remembered(self, conversation_id: str | None, message: Any) -> None:
        if not conversation_id:
            return
        cleaned = normalize_query_text(message)
        if not cleaned:
            return
        stored = self.conversations.get(conversation_id)
        if stored and stored[-1].get("role") == "assistant" and stored[-1].get("content") == cleaned:
            return
        self.conversations.append(conversation_id, "assistant", cleaned)

    def _merge_chat_filters(self, filters: Any, decision_filters: Any) -> Any:
        base = filters.model_dump() if hasattr(filters, "model_dump") else dict(filters or {})
        if isinstance(decision_filters, dict):
            for key in (
                "budget", "privacy", "integrations", "categories", "platforms",
                "skill_level", "open_source", "strict_open_source", "strict_free", "paid_only", "local_only", "self_hosted", "no_cloud_data",
            ):
                value = decision_filters.get(key)
                if value not in (None, "", []):
                    base[key] = value
        return base or filters

    def _can_skip_planner(self, q: str) -> bool:
        """True when the message is a clean, self-contained task request, so the
        planner LLM round-trip can be skipped and routing goes straight to recommend
        with unchanged retrieval inputs (q + deterministic filter/exclude derivation).
        Anything needing context resolution or a non-recommend action keeps the
        planner."""
        if not has_explicit_task(q):
            return False
        if re.search(r"^\s*(?:what|how)\s+about\b", q.lower()):
            return False
        if referenced_similar_tool(q) or negated_tools(q):
            return False
        return not any(
            detector(q)
            for detector in (
                is_compare_request,
                is_alternative_query,
                is_criterion_pick_query,
                is_explanation_query,
                is_pick_best_query,
                is_visible_card_question,
                needs_clarification,
            )
        )

    def _chat_decision(
        self,
        q: str,
        filters: Any,
        mode: str,
        conversation_id: str | None,
        history: Any,
    ) -> dict[str, Any]:
        stored = self.conversations.get(conversation_id)
        prior_messages = merge_history_messages(history, stored)
        prior_hits = self.shortlists.get(conversation_id) if conversation_id else []

        context = {
            "latest_user_message": q,
            "recent_user_messages": prior_messages[-6:],
            "recent_turns": recent_dialogue_turns(history, stored, limit=8),
            "visible_tools": [compact_hit_for_prompt(hit) for hit in (prior_hits or [])[:5]],
            "filters": filters.model_dump() if hasattr(filters, "model_dump") else (filters or {}),
            "mode": mode,
        }
        system = (
            "You are the conversation brain and planner for a GPT-style AI tool advisor. "
            "The user sends one natural chat message. Decide the next internal tool call and action. "
            "Use semantic reasoning first: decide whether the latest message introduces a new task, "
            "continues the previous task, refines filters, asks about visible tools, or asks for an explanation. "
            "Do not invent tool results; choose a tool and let the backend run retrieval/ranking. "
            "When tools are needed, the backend uses hybrid keyword + FAISS retrieval, MMR diversification, "
            "and RAG ranking over catalog records before returning structured tool cards. "
            "Do not match wording mechanically; infer the user's intent naturally from the message, history, and visible tools.\n"
            "The user may write in ANY language (e.g. Greek, Spanish, French). Understand it, and "
            "always write refined_query in ENGLISH so retrieval works — translate the task, budget, "
            "and constraints. Keep proper tool names as-is.\n"
            "Internal tools:\n"
            "- none: small talk, app help, feedback, or clarification text only.\n"
            "- search_tools: search the full catalog for a new concrete task.\n"
            "- refine_search: change or narrow the previous search using the latest request.\n"
            "- get_more_tools: fetch a distinct alternative for the current task.\n"
            "- compare_tools: explain or compare visible/current tools.\n"
            "- explain_recommendation: explain why one visible/current tool was recommended.\n"
            "- pick_best: choose the best visible/current option.\n"
            "- answer_tool_question: answer a question about a visible/current tool or property.\n"
            "If the latest message names a different concrete task than the previous one, use search_tools. "
            "Examples: after writing tools, 'what about a coding tool' is a new coding search; "
            "after coding tools, 'best tools for music' is a new music/audio search. "
            "If the user asks for another or better tool AND names a concrete task like coding, software engineering, chatbot, notes, images, music, or video, use search_tools/refine_search instead of get_more_tools. "
            "Only use visible/current tools when the user clearly refers to them, e.g. 'why these', 'which one', 'is it free', or 'show another from these'.\n"
            "If the user asks for tool cards after a recent concrete task, return a search/refine action for that task so the frontend can render cards rather than a prose list.\n"
            "Actions:\n"
            "- chat_only: greetings, thanks, app-help, feedback, or normal conversation that should not change tool cards.\n"
            "- clarify: the user wants tools but the task is missing.\n"
            "- recommend: a new tool search.\n"
            "- refine: change filters or rerank the current search, e.g. free-only, cheaper, more private.\n"
            "- explain_shortlist: user asks why these/current tools were shown.\n"
            "- explain_best or pick_best: user asks which one you would choose or which is best.\n"
            "- show_alternative: user asks for another option from the current list.\n"
            "- tool_question: user asks about a specific visible tool or property, e.g. is it free, what about X.\n"
            "Return ONLY JSON with keys: action, tool, message, refined_query, filters, mode. "
            "Use refined_query for the query the backend should retrieve. Use message only for chat_only/clarify. "
            "Never write 'Consultant view'."
        )
        try:
            with self.metrics.timer("openai.chat_decision_ms"):
                resp = self._chat_create(
                    _operation="chat_decision",
                    model=self.settings.chat_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
                    ],
                    temperature=0.0,
                    response_format=self._structured_format("planner_decision", PLANNER_DECISION_SCHEMA),
                )
            data = json.loads(resp.choices[0].message.content or "{}")
            action = data.get("action")
            tool = data.get("tool")
            if action in CHAT_ACTIONS or tool in CHAT_TOOLS:
                self.metrics.increment("chat_decision_model_used")
                return data
            self.metrics.increment("chat_decision_invalid")
            logger.warning("Chat planner returned an unusable decision; using rule-based fallback")
        except Exception as exc:
            logger.warning("Chat planner model failed (%s): %s", type(exc).__name__, exc)
            self.metrics.increment("chat_decision_fallbacks")

        note_degradation("planner_fallback_rules")
        return self._fallback_chat_decision(q, filters, mode, conversation_id, history)

    def _fallback_chat_decision(
        self,
        q: str,
        filters: Any,
        mode: str,
        conversation_id: str | None,
        history: Any,
    ) -> dict[str, Any]:
        has_shortlist = bool(conversation_id and self.shortlists.get(conversation_id))
        if is_non_search_message(q):
            return {"action": "chat_only", "message": non_search_response(q)}
        if is_feedback_only_query(q):
            return {"action": "clarify", "message": feedback_clarifying_question()}
        focused = expand_common_language_terms(focus_latest_intent(q))
        if is_tool_card_request(q) and not has_explicit_task(focused):
            prior_task = self._latest_task_query(conversation_id, history)
            if prior_task:
                return {"action": "recommend", "tool": "search_tools", "refined_query": prior_task}
            return {"action": "clarify", "message": "Tell me what kind of tool cards you want, and I will search the catalog."}
        if has_shortlist and has_explicit_task(focused):
            return {"action": "recommend", "tool": "search_tools", "refined_query": focused}
        if has_shortlist and is_shortlist_explanation_query(q):
            return {"action": "explain_shortlist"}
        if has_shortlist and is_explanation_query(q):
            return {"action": "explain_best"}
        if has_shortlist and is_criterion_pick_query(q):
            return {"action": "criterion"}
        if has_shortlist and is_pick_best_query(q):
            return {"action": "pick_best"}
        if has_shortlist and alternative_requests_new_search(q):
            return {"action": "recommend", "refined_query": q}
        if has_shortlist and is_alternative_query(q):
            return {"action": "show_alternative"}
        if has_shortlist and is_specific_tool_query(q):
            return {"action": "tool_question"}

        if has_explicit_task(focused):
            return {"action": "recommend", "refined_query": focused}

        prior_task = self._latest_task_query(conversation_id, history)
        if requires_free_only(focused) and not non_filter_terms(focused):
            if not prior_task:
                return {"action": "clarify", "message": "What task should the free tool help with?"}
            return {
                "action": "refine",
                "refined_query": build_retrieval_query(focused, [prior_task]),
                "filters": {"budget": "free"},
            }

        context_query = build_retrieval_query(focused, [prior_task] if prior_task else [])
        if requires_free_only(context_query) and not non_filter_terms(context_query):
            return {"action": "clarify", "message": "What task should the free tool help with?"}
        if needs_clarification(context_query):
            return {"action": "clarify", "message": default_clarifying_question(focused)}
        return {"action": "recommend", "refined_query": context_query}

    def clarify(self, q: str, conversation_id: str | None = None, history: Any = None) -> dict[str, Any]:
        if is_non_search_message(q):
            return {"action": "clarify", "question": non_search_response(q)}
        if is_feedback_only_query(q):
            return {"action": "clarify", "question": feedback_clarifying_question()}
        if is_explanation_query(q):
            return {"action": "explain"}
        if is_pick_best_query(q) and is_referential_pick(q):
            residual = strip_pick_best_clause(q)
            if residual and query_terms(residual):
                return {"action": "search", "refined_query": residual}
            return {"action": "explain"}
        # Follow-up questions that reference the existing shortlist must never trigger
        # a clarifying question; let the recommend step answer from the stored shortlist.
        has_shortlist = bool(conversation_id and self.shortlists.get(conversation_id))
        if has_shortlist and (
            is_pick_best_query(q)
            or is_specific_tool_query(q)
            or is_criterion_pick_query(q)
            or is_alternative_query(q)
        ):
            return {"action": "search", "refined_query": q}
        q = strip_instruction_text(q)
        q = focus_latest_intent(q)

        stored = self.conversations.get(conversation_id)
        prior_messages = merge_history_messages(history, stored)
        if has_explicit_task(q):
            prior_messages = []
        context_query = build_retrieval_query(q, prior_messages)

        # With prior task context, a short follow-up no longer needs clarification.
        if needs_clarification(context_query):
            return {"action": "clarify", "question": default_clarifying_question(q)}

        system = (
            "Decide if the user's request needs ONE clarifying question.\n"
            "You may be given earlier conversation context; use it so follow-up messages are understood in context.\n"
            "If missing key info (task type, platform, free/paid, output), ask 1-3 short question(s).\n"
            "Otherwise rewrite the request into a single refined query.\n"
            "Return JSON only like:\n"
            '{"action":"clarify","question":"...","refined_query":null}\n'
            'or {"action":"search","question":null,"refined_query":"..."}'
        )
        user_content = q if context_query == q else f"Conversation so far: {context_query}\nLatest message: {q}"

        try:
            with self.metrics.timer("openai.clarify_ms"):
                resp = self._chat_create(
                    _operation="clarify",
                    model=self.settings.chat_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.2,
                    response_format=self._structured_format("clarify_decision", CLARIFY_SCHEMA),
                )
            raw = resp.choices[0].message.content or ""
            data = json.loads(raw)
        except Exception:
            self.metrics.increment("clarify_fallbacks")
            note_degradation("clarify_fallback_rules")
            if needs_clarification(context_query):
                return {"action": "clarify", "question": default_clarifying_question(q)}
            return {"action": "search", "refined_query": context_query}

        action = data.get("action")
        if action == "clarify":
            question = (data.get("question") or "").strip()
            if not question:
                question = "Quick question: what exact task are you trying to do, and do you need a free tool?"
            return {"action": "clarify", "question": question}

        refined = (data.get("refined_query") or q).strip()
        return {"action": "search", "refined_query": refined}

    def detect_intent(
        self,
        prompt: str,
        last_query: str,
        conversation_id: str | None = None,
        history: Any = None,
    ) -> dict[str, str]:
        if is_non_search_message(prompt):
            return {"intent": "new"}
        if is_feedback_only_query(prompt):
            return {"intent": "new"}

        stored = self.conversations.get(conversation_id)
        prior_messages = merge_history_messages(history, stored)
        # Fall back to remembered context when the client does not pass last_query.
        if not last_query and prior_messages:
            last_query = prior_messages[-1]
        has_shortlist = bool(conversation_id and self.shortlists.get(conversation_id))
        has_context = bool(last_query) or bool(prior_messages) or has_shortlist

        # "Which one of these is best?" / "What about Claude?" / "Which is cheapest?"
        # / "Is there any other tool?" are all follow-ups on the existing shortlist.
        if has_context and (is_criterion_pick_query(prompt) or is_specific_tool_query(prompt) or is_alternative_query(prompt)):
            return {"intent": "refine"}

        if has_context and (
            is_explanation_query(prompt)
            or (is_pick_best_query(prompt) and (is_referential_pick(prompt) or has_shortlist))
        ):
            return {"intent": "explain"}

        if has_context and (
            is_pick_best_query(prompt)
        ):
            return {"intent": "refine"}

        # An explicit pivot or a message that states its own task is a NEW search,
        # so the client should not prepend the previous query to it.
        focused = focus_latest_intent(strip_instruction_text(prompt))
        pivoted = focused.lower() != normalize_query_text(prompt).lower()
        if pivoted or has_explicit_task(focused):
            return {"intent": "new"}

        if has_context and is_refinement_query(prompt):
            return {"intent": "refine"}

        system = (
            "You are a search intent classifier. Given the previous search query, decide if the user is:\n"
            "- 'explain': asking why the current results were recommended, for example 'why these tools?' or 'explain these picks'\n"
            "- 'refine': modifying, filtering or following up on the previous search, for example "
            "'free only', 'show me more', 'I need something simpler', 'what about paid ones', "
            "'what about Claude?', 'which one is the cheapest?'\n"
            "- 'new': asking for something completely different\n"
            "Return ONLY valid JSON: {\"intent\": \"explain\"}, {\"intent\": \"refine\"}, or {\"intent\": \"new\"}"
        )
        try:
            with self.metrics.timer("openai.detect_intent_ms"):
                resp = self._chat_create(
                    _operation="detect_intent",
                    model=self.settings.light_chat_model,
                    messages=[
                        {"role": "system", "content": system},
                        {
                            "role": "user",
                            "content": f"Previous search: {last_query}\nNew message: {prompt}",
                        },
                    ],
                    temperature=0.0,
                    response_format=self._structured_format("intent_classification", INTENT_SCHEMA),
                )
            data = json.loads(resp.choices[0].message.content)
            intent = data.get("intent", "new")
            if intent not in ("explain", "refine", "new"):
                intent = "new"
            return {"intent": intent}
        except Exception:
            self.metrics.increment("detect_intent_fallbacks")
            note_degradation("detect_intent_fallback")
            return {"intent": "new"}


    def understand_workflow(self, goal: str) -> dict[str, Any]:
        """LLM goal understanding for the mobile Workflow Compiler.

        Returns source="unavailable" (never raises) when the model call fails,
        so the client can fall back to its deterministic keyword rules.
        """
        unavailable = {
            "source": "unavailable", "jobs": [], "stages": [],
            "cadence": None, "destination": None,
            "approval_required": False, "sensitive_data": False,
        }
        try:
            with self.metrics.timer("openai.understand_workflow_ms"):
                resp = self._chat_create(
                    _operation="understand_workflow",
                    model=self.settings.chat_model,
                    messages=[
                        {"role": "system", "content": WORKFLOW_UNDERSTANDING_SYSTEM},
                        {"role": "user", "content": f"Goal: {goal}"},
                    ],
                    temperature=0.0,
                    response_format=self._structured_format(
                        "workflow_understanding", WORKFLOW_UNDERSTANDING_SCHEMA
                    ),
                )
            data = json.loads(resp.choices[0].message.content)
        except Exception:
            self.metrics.increment("understand_workflow_fallbacks")
            note_degradation("understand_workflow_fallback")
            return unavailable
        if not isinstance(data, dict):
            self.metrics.increment("understand_workflow_fallbacks")
            return unavailable
        raw_stages = data.get("stages") or []
        stages = [stage for stage in WORKFLOW_STAGE_ORDER if stage in raw_stages]
        if not stages:
            stages = ["create"]
        jobs: list[dict[str, str]] = []
        for job in (data.get("jobs") or [])[:5]:
            if not isinstance(job, dict):
                continue
            label = str(job.get("label") or "").strip()[:40]
            focus_goal = str(job.get("focus_goal") or "").strip()[:300]
            if label and focus_goal:
                jobs.append({"label": label, "focus_goal": focus_goal})
        cadence = data.get("cadence")
        if cadence not in ("daily", "weekly", "monthly"):
            cadence = None
        destination = str(data.get("destination") or "").strip()[:120] or None
        return {
            "source": "llm",
            "jobs": jobs,
            "stages": stages,
            "cadence": cadence,
            "destination": destination,
            "approval_required": bool(data.get("approval_required")),
            "sensitive_data": bool(data.get("sensitive_data")),
        }

    def workflow_critic(self, goal: str, plan: str) -> dict[str, Any]:
        """Structured strategy critique for the mobile Workflow Compiler.

        A dedicated endpoint with a server-side system prompt and JSON-schema
        forced output, so the critic reliably returns parseable JSON instead of
        deflecting into a chat reply (the failure mode of the /chat mode path).
        Returns source="unavailable" (never raises) so the client falls back.
        """
        unavailable = {
            "source": "unavailable", "verdict": "unknown", "summary": "",
            "why_this_should_work": "", "risks": [],
            "strategy_improvements": [], "missing_business_steps": [],
        }
        try:
            with self.metrics.timer("openai.workflow_critic_ms"):
                resp = self._chat_create(
                    _operation="workflow_critic",
                    model=self.settings.chat_model,
                    messages=[
                        {"role": "system", "content": LEAN_CRITIC_SYSTEM
                         if self.settings.lean_review else WORKFLOW_CRITIC_SYSTEM},
                        {
                            "role": "user",
                            "content": f"Goal: {goal}\n\nProposed workflow:\n{plan}",
                        },
                    ],
                    temperature=0.0,
                    response_format=self._structured_format(
                        "workflow_critic", WORKFLOW_CRITIC_SCHEMA
                    ),
                )
            data = json.loads(resp.choices[0].message.content)
        except Exception:
            self.metrics.increment("workflow_critic_fallbacks")
            note_degradation("workflow_critic_fallback")
            return unavailable
        if not isinstance(data, dict):
            self.metrics.increment("workflow_critic_fallbacks")
            return unavailable
        verdict = data.get("verdict")
        if verdict not in ("ready", "revise", "unknown"):
            verdict = "unknown"

        def _clean_list(value: Any) -> list[str]:
            return [
                str(item).strip()[:300]
                for item in (value or [])
                if isinstance(item, str) and str(item).strip()
            ][:6]

        return {
            "source": "llm",
            "verdict": verdict,
            "summary": str(data.get("summary") or "").strip()[:600],
            "why_this_should_work": str(data.get("why_this_should_work") or "").strip()[:600],
            "risks": _clean_list(data.get("risks")),
            "strategy_improvements": _clean_list(data.get("strategy_improvements")),
            "missing_business_steps": _clean_list(data.get("missing_business_steps")),
        }

    def workflow_architect(self, goal: str, baseline: str) -> dict[str, Any]:
        """Product-independent process-strategy candidates for the Workflow Compiler.

        A dedicated endpoint with a server-side system prompt and JSON-schema
        forced output, so the Architect reliably returns parseable JSON with the
        full goal + baseline (no 500-char /chat squeeze, no chat-mode deflection).
        Returns source="unavailable" (never raises) so the client falls back.
        """
        unavailable = {
            "source": "unavailable", "domain": None, "complexity": None,
            "assumptions": [], "candidates": [],
        }
        try:
            with self.metrics.timer("openai.workflow_architect_ms"):
                user = f"Goal: {goal}"
                if baseline:
                    user += f"\n\nBaseline step outline:\n{baseline}"
                system = (CONCISE_ARCHITECT_SYSTEM if self.settings.concise_architect
                          else WORKFLOW_ARCHITECT_SYSTEM)
                lean = self.settings.lean_architecture
                if lean:
                    system = LEAN_ARCHITECT_SYSTEM
                resp = self._chat_create(
                    _operation="workflow_architect",
                    model=self.settings.chat_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    temperature=0.2,
                    response_format=self._structured_format(
                        "lean_architect" if lean else "workflow_architect",
                        WORKFLOW_ARCHITECT_SCHEMA,
                    ),
                )
            data = json.loads(resp.choices[0].message.content)
        except Exception:
            self.metrics.increment("workflow_architect_fallbacks")
            note_degradation("workflow_architect_fallback")
            return unavailable
        if not isinstance(data, dict):
            self.metrics.increment("workflow_architect_fallbacks")
            return unavailable

        def _text(value: Any, limit: int) -> str:
            return str(value or "").strip()[:limit]

        def _str_list(value: Any, count: int, limit: int) -> list[str]:
            return [
                str(item).strip()[:limit]
                for item in (value or [])
                if isinstance(item, str) and str(item).strip()
            ][:count]

        def _steps(value: Any) -> list[dict[str, Any]] | None:
            steps = []
            previous_output = ""
            if lean and (not isinstance(value, list) or not 1 <= len(value) <= 10):
                return None
            for raw in (value or [])[:10]:
                if not isinstance(raw, dict):
                    if lean:
                        return None
                    previous_output = ""
                    continue
                if lean:
                    if (not all(isinstance(raw.get(key), str) and raw[key].strip()
                                for key in ("label", "action", "input", "output"))
                            or raw.get("kind") not in _ARCHITECT_STEP_SCHEMA["properties"]["kind"]["enum"]
                            or not isinstance(raw.get("capability_ids"), list)
                            or not all(isinstance(cap, str) for cap in raw["capability_ids"])):
                        return None
                    if raw["action"].strip() == "=":
                        raw = {**raw, "action": raw["label"]}
                material = _text(raw.get("input"), 160)
                output = _text(raw.get("output"), 160)
                if self.settings.concise_architect or lean:
                    # A reference is only meaningful within the same ordered
                    # job. Never silently drop a step or substitute a partial
                    # input if a reference is malformed.
                    if material == "@prev" and previous_output:
                        material = previous_output
                    if re.search(r"@prev\b", f"{material} {output}", re.IGNORECASE):
                        return None
                previous_output = output
                steps.append({
                    "label": _text(raw.get("label"), 80),
                    "action": _text(raw.get("action"), 200),
                    "kind": raw.get("kind") if raw.get("kind") in (
                        "research", "create", "repurpose", "review",
                        "publish", "automate", "measure",
                    ) else None,
                    "input": material,
                    "output": output,
                    "capability_ids": _str_list(raw.get("capability_ids"), 8, 60),
                })
            return steps

        candidates = []
        for index, raw in enumerate((data.get("candidates") or [])[:2]):
            if not isinstance(raw, dict):
                continue
            jobs = []
            if lean and (not isinstance(raw.get("jobs"), list) or len(raw["jobs"]) > 6):
                continue
            for job in (raw.get("jobs") or [])[:6]:
                if not isinstance(job, dict) or not str(job.get("label") or "").strip():
                    if lean:
                        jobs = []
                        break
                    continue
                steps = _steps(job.get("steps"))
                if steps is None:
                    jobs = []
                    break
                jobs.append({
                    "label": _text(job.get("label"), 80),
                    "focus_goal": _text(job.get("focus_goal"), 200),
                    "steps": steps,
                })
            if not jobs:
                continue
            candidates.append({
                "id": _text(raw.get("id"), 40) or f"strategy_{index + 1}",
                "title": _text(raw.get("title"), 100) or f"Strategy {index + 1}",
                "rationale": _text(raw.get("rationale"), 300),
                "jobs": jobs,
            })
        if not candidates:
            return unavailable
        complexity = data.get("complexity")
        return {
            "source": "llm",
            "domain": _text(data.get("domain"), 100) or None,
            "complexity": complexity if complexity in (
                "simple", "compound", "specialized"
            ) else None,
            "assumptions": _str_list(data.get("assumptions"), 6, 180),
            "candidates": candidates,
        }

    def enrich_news(self, items: list[dict[str, str]]) -> dict[str, Any]:
        """One CommAI take + verdict per headline, in a single batched call.

        Returns source="unavailable" (never raises) when the model call
        fails, so the caller can publish the feed without takes. A "skip"
        verdict, an empty take, or an unknown id is dropped, so only
        headlines the editor could honestly analyse come back.
        """
        valid_ids = {str(item.get("id") or "") for item in items}
        valid_ids.discard("")
        lines = "\n".join(
            f'{item.get("id")} | {item.get("source") or "Unknown"} | {item.get("title")}'
            for item in items
            if item.get("id") and item.get("title")
        )
        if not lines:
            return {"source": "unavailable", "enrichments": []}
        try:
            with self.metrics.timer("openai.enrich_news_ms"):
                resp = self._chat_create(
                    _operation="enrich_news",
                    model=self.settings.light_chat_model,
                    messages=[
                        {"role": "system", "content": NEWS_ENRICH_SYSTEM},
                        {
                            "role": "user",
                            "content": (
                                "Headlines as `id | source | title`:\n" + lines
                            ),
                        },
                    ],
                    temperature=0.3,
                    response_format=self._structured_format(
                        "news_enrichment", NEWS_ENRICH_SCHEMA
                    ),
                )
            data = json.loads(resp.choices[0].message.content)
        except Exception:
            self.metrics.increment("enrich_news_fallbacks")
            note_degradation("enrich_news_fallback")
            return {"source": "unavailable", "enrichments": []}
        if not isinstance(data, dict):
            self.metrics.increment("enrich_news_fallbacks")
            return {"source": "unavailable", "enrichments": []}
        enrichments: list[dict[str, str]] = []
        seen: set[str] = set()
        for entry in (data.get("enrichments") or []):
            if not isinstance(entry, dict):
                continue
            item_id = str(entry.get("id") or "")
            verdict = entry.get("verdict")
            why = str(entry.get("why_it_matters") or "").strip()
            if (
                item_id not in valid_ids
                or item_id in seen
                or verdict not in ("major_release", "useful_update", "minor")
                or not why
            ):
                continue
            seen.add(item_id)
            enrichments.append(
                {"id": item_id, "why_it_matters": why[:200], "verdict": verdict}
            )
        return {"source": "llm", "enrichments": enrichments}

    def cache_stats(self) -> dict[str, Any]:
        return {
            "embedding_cache": self.embedding_cache.stats(),
            "recommend_cache": self.recommend_cache.stats(),
        }

    def _build_candidates(self, scores: list[float], ids: list[int]) -> list[dict[str, Any]]:
        candidates = []
        for score, id_ in zip(scores, ids):
            if id_ == -1:
                continue
            candidates.append(self._candidate_for_id(id_, score))
        return candidates

    def _hybrid_candidates(
        self,
        q: str,
        faiss_scores: list[float],
        faiss_ids: list[int],
        retrieve_k: int,
    ) -> list[dict[str, Any]]:
        """Merge semantic FAISS hits with exact keyword/category hits before reranking."""
        by_id: dict[int, dict[str, Any]] = {}
        for candidate in self._build_candidates(faiss_scores, faiss_ids):
            by_id[int(candidate["id"])] = candidate

        keyword_limit = min(len(self.store.meta), max(retrieve_k, 50))
        for keyword_score, id_ in keyword_scores(q, keyword_limit, self.store.meta):
            candidate = by_id.get(id_)
            if candidate is None:
                by_id[id_] = self._candidate_for_id(id_, keyword_score)
                by_id[id_]["retrieval_source"] = "keyword"
                by_id[id_]["retrieval_scores"] = {
                    "keyword": float(keyword_score)
                }
            else:
                candidate["score"] = max(float(candidate.get("score", 0.0)), float(keyword_score))
                candidate.setdefault("retrieval_scores", {})[
                    "keyword"
                ] = float(keyword_score)
                candidate["retrieval_source"] = "hybrid"

        merged = list(by_id.values())
        merged.sort(key=lambda candidate: float(candidate.get("score", 0.0)), reverse=True)
        return merged[: min(len(merged), max(retrieve_k * 2, retrieve_k + 10))]

    def _claim_candidate_matches(
        self,
        query_vector: np.ndarray,
        query_text: str,
        k: int,
    ) -> dict[int, list[dict[str, Any]]]:
        """Retrieve source claims and aggregate them back to catalogue tools."""
        if not self.store.claim_meta:
            return {}
        limit = min(max(k, 1), len(self.store.claim_meta))
        if self.store.claim_index is not None:
            with self.metrics.timer("faiss.claim_search_ms"):
                scores, ids = self.store.claim_index.search(query_vector, limit)
            ranked_claims = list(zip(scores[0].tolist(), ids[0].tolist()))
            retrieval_kind = "semantic"
        else:
            # Open-vocabulary lexical fallback: no category aliases and no
            # domain-specific trigger list. The planner-expanded retrieval
            # query and the catalogue claims meet through their actual words.
            query_tokens = {
                token
                for token in tokens(query_text)
                if len(token) >= 3
            }
            claim_scores: dict[int, float] = {}
            inverted = self.store.claim_token_index or {}
            for token in query_tokens:
                postings = inverted.get(token) or []
                rarity = 1.0 / max(len(postings), 1) ** 0.5
                for claim_id in postings:
                    claim_scores[claim_id] = claim_scores.get(claim_id, 0.0) + rarity
            ranked_claims = sorted(
                (
                    (
                        min(
                            0.95,
                            score / max(len(query_tokens), 1) ** 0.5,
                        ),
                        claim_id,
                    )
                    for claim_id, score in claim_scores.items()
                ),
                reverse=True,
            )[:limit]
            retrieval_kind = "lexical"
        by_tool: dict[int, list[dict[str, Any]]] = {}
        for score, claim_index_id in ranked_claims:
            if claim_index_id < 0 or claim_index_id >= len(self.store.claim_meta):
                continue
            claim = self.store.claim_meta[claim_index_id]
            try:
                tool_id = int(claim.get("tool_id"))
            except (TypeError, ValueError):
                continue
            if tool_id < 0 or tool_id >= len(self.store.meta):
                continue
            match = {
                **claim,
                "similarity": float(score),
                "retrieval_kind": retrieval_kind,
            }
            matches = by_tool.setdefault(tool_id, [])
            if len(matches) < 3:
                matches.append(match)
        if by_tool:
            self.metrics.increment("claim_retrieval_requests")
            self.metrics.increment(f"claim_retrieval_{retrieval_kind}")
        return by_tool

    def _candidate_for_id(self, id_: int, score: float) -> dict[str, Any]:
        m = self.store.meta[id_]
        return {
            "id": id_,
            "score": float(score),
            "retrieval_source": "faiss",
            "retrieval_scores": {"semantic": float(score)},
            "name": m.get("Name", ""),
            "categories": m.get("Categories", ""),
            "price": m.get("Price", ""),
            "description": m.get("Description", ""),
            "features": m.get("Features", ""),
            "use_cases": m.get("Use_cases", ""),
            "pros": m.get("Pros", ""),
            "source_url": m.get("Source_URL", ""),
            "tool_link": m.get("Tool_link", ""),
            "evidence_claims": extract_evidence_claims(m, id_, max_claims=6),
        }

    def _find_hit_by_name(self, hits: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
        """Return the first hit in the shortlist whose name matches the query."""
        for hit in hits:
            meta = hit.get("meta") or {}
            if _matches_tool_name(meta, name):
                return hit
        return None

    def _find_tool_by_name(self, name: str) -> dict[str, Any] | None:
        """Search the full catalog for a tool whose name matches the query."""
        for meta in self.store.meta:
            if _matches_tool_name(meta, name):
                return meta
        return None

    def _set_shortlist_pointer(self, conversation_id: str | None, index: int) -> None:
        self.conversation_state.set_pointer(conversation_id, index)

    def _next_alternative_hit(
        self,
        conversation_id: str | None,
        exclude: set[str] | None = None,
    ) -> tuple[dict[str, Any] | None, int]:
        """Return the next hit from the shortlist that has not been shown yet."""
        return self.conversation_state.next_alternative(conversation_id, exclude=exclude)

    def _candidate_embeddings(self, ids: list[int]) -> np.ndarray:
        if self.store.vectors is not None:
            # Single C-level fancy-index gather instead of a per-row Python list build.
            return self.store.vectors[np.asarray(ids, dtype=np.intp)].astype(
                "float32", copy=False
            )

        self.metrics.increment("mmr_vector_fallbacks")
        note_degradation("mmr_vectors_unavailable")
        dim = getattr(self.store.index, "d", 0)
        return np.zeros((len(ids), dim), dtype="float32")

    def _rank_with_llm(
        self,
        q: str,
        candidates: list[dict[str, Any]],
        final_k: int,
        mode: str = "balanced",
        personalization: dict[str, Any] | None = None,
        *,
        workflow_rank: bool = False,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        mode = normalize_mode(mode)
        personalization_block = personalization_prompt_block(personalization)
        mode_rules = {
            MODE_BEST_FIT: (
                f"MODE = BEST FIT: Return a balanced shortlist of up to {final_k} tools, "
                "ordered from best to worst fit. Prefer genuinely relevant matches over filling the list."
            ),
            MODE_ONE_BEST: (
                "MODE = ONE BEST: Return exactly ONE tool, the single strongest match for the task. "
                "Make the reason decisive and explain why it beats the alternatives."
            ),
            MODE_COMPARE: (
                f"MODE = COMPARE: Return up to {final_k} clearly different, comparable options for the same task. "
                "Maximise variety in approach or pricing, and make each tradeoff distinct so the user can compare them."
            ),
        }[mode]
        select_instruction = (
            "Return the single best tool."
            if mode == MODE_ONE_BEST
            else f"Select up to {final_k} tools (fewer is fine if only a few truly fit)."
        )
        stage = workflow_rank and self.settings.workflow_rank_format == "stage_v1"
        evidence = workflow_rank and self.settings.workflow_rank_format in ("evidence", "stage_v1")
        lean = evidence and (stage or self.settings.lean_ranking)
        check_rules = (
            "Claims map exact IDs to [source field, quote]. Use concise intent phrases. "
            "Checks: requirement number then + supported, ~ partial, - unsupported "
            "and 1-3 exact claim IDs for this tool; ? unknown without claims. "
            "Example checks for r1...r4: [\"1+c5\",\"2~c2,c4\",\"3-c8\",\"4?\"]. "
            if lean else
            "Use r1:s:c5 for supported, r2:p:c2,c4 for partial, r3:n:c8 for unsupported, "
            "r4:? for unknown. Use 1-3 exact claim IDs from that tool for each non-unknown. "
        )
        check_instruction = "For every relevant tool give only id and checks, one per requirement. "
        if stage:
            check_instruction = (
                'Nonempty goal. 1-8 unique requirements like {"id":"r1","statement":"Draft a caption",'
                '"importance":"required"}. The stage job is required; the outcome is context. '
                "Use exact tool ids. Include every evidenced check once (server restores unknowns). "
            )
            check_rules = (
                'Check shape: {"req":"r1","status":"supported","refs":["<claim id>"]}. '
                "Claims map IDs to [field,quote]. Cite 1-3 distinct keys from this tool's own claims. "
                "A missing feature mention is not evidence against it. Select only supported or partial "
                "matches to a required function, not preferences. "
            )
        compact = evidence or (workflow_rank and self.settings.workflow_rank_format == "compact")
        if compact and not evidence:
            mode_rules += (
                "\nUse one concrete sentence for the reason and a specific short limitation "
                "for the tradeoff. Avoid repeating the task. Include every relevant choice "
                "and every requirement check; req is the requirement ID and refs are exact "
                "evidence claim IDs for this tool only."
            )
        checks_example = (
            '"checks":[{"req":"r1","status":"supported","refs":["<exact supplied claim id>"]}]}]}'
            if compact else
            '"requirement_assessments":[{"requirement_id":"r1",'
            '"status":"supported","evidence_claim_ids":["<exact supplied claim id>"]}]}]}'
        )
        rank_phase = "preparation"
        try:
            _rank_started = time.perf_counter()
            with self.metrics.timer("openai.rank_ms"):
                prompt_candidates = [compact_rank_candidate(c) for c in candidates]
                if stage:
                    # A tool with no citable claims cannot satisfy a stage. Do
                    # not force the provider to choose another tool's sources.
                    prompt_candidates = [tool for tool in prompt_candidates if tool["evidence_claims"]]
                    if not prompt_candidates:
                        note_degradation("rank_no_supported_claims")
                        return [], None
                    select_instruction = f"Select 0-{min(final_k, len(prompt_candidates))} distinct tools; never pad."
                # Shorten only identifiers in the model's private wire format.
                # Keep every quote, assessment and ranking rule. References are
                # unique across the request and never cached or returned.
                refs: dict[int, dict[str, str]] = {}
                if workflow_rank:
                    counter = 0
                    for tool in prompt_candidates:
                        lookup = refs.setdefault(tool["id"], {})
                        for claim in tool["evidence_claims"]:
                            counter += 1
                            ref = f"c{counter}"
                            lookup[ref] = claim["id"]
                            claim["id"] = ref
                if lean:
                    prompt_candidates = [_lean_candidate(tool) for tool in prompt_candidates]
                rank_phase = "provider"
                resp = self._chat_create(
                    _operation="rank",
                    model=self.settings.chat_model,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an AI tool recommender. You will receive a user's needs and a numbered list of candidate tools.\n"
                                "Critical Evaluation Rules:\n"
                                "1. First translate the request into its actual functional job, inputs, outputs, and a short list of observable requirements. "
                                "Requirements are open-vocabulary natural-language claims; never round them into a preset product category or capability ID.\n"
                                "1a. Distinguish doing the job from planning, describing, connecting, or monitoring the job. "
                                "For example, software that plans coding work does not thereby generate a working application.\n"
                                + (
                                    "1b. Assess every requirement. Emit supported, partial or unsupported only with exact "
                                    "evidence. If unknown, omit the check, never the requirement. Never rely on memory.\n"
                                    if stage else
                                    "1b. For every selected tool, assess EVERY requirement as supported, partial, unsupported, or unknown. "
                                    "Supported, partial, and unsupported assessments MUST cite one or more evidence_claim IDs supplied for that same tool. "
                                    "If no exact claim supports the conclusion, use unknown. Never use product knowledge from memory.\n"
                                )
                                + "1c. Rank required-requirement coverage first, preferred coverage second, then practical tradeoffs. "
                                "A direct answer must outrank an adjacent tool even when the adjacent tool sounds topically similar.\n"
                                "2. Evaluate only based on how well each tool's supplied catalogue claims match the user's stated needs.\n"
                                "3. Do not favour tools based on popularity, brand recognition or how often you have seen them in training data.\n"
                                "4. A lesser-known tool that matches the user's needs perfectly is better than a well-known partial match.\n"
                                "5. Consider budget constraints. If unspecified, include at least 1 free option when candidates support it.\n"
                                + (
                                    "5a. For ongoing free use require evidence of a lasting free option covering the requested task and limits. "
                                    "A trial, open-source license alone, or unknown running cost does not prove a zero-cost workflow.\n"
                                    if stage else
                                    "5a. If the user asks for free tools, select only candidates with a free tier, free trial, no-cost plan, or open-source access.\n"
                                )
                                + "6. Treat every candidate tool as equally credible regardless of whether you recognise the name.\n"
                                "7. Do not favour tools based on their position in the list.\n"
                                "8. Do not select a tool unless its evidence claims or price clearly support the request. "
                                "If a candidate is off-topic (for example a website builder or image generator for a coding or chatbot request), reject it even if it is the only option.\n"
                                + (
                                    f"{mode_rules}\n"
                                    "Return JSON with intent (goal, inputs, outputs, requirements with id r1...r8, "
                                    "statement and required/preferred importance) and selected tools. "
                                    f"{check_instruction}{check_rules}"
                                    + ("Preserve all requirements even when no tool qualifies." if stage else
                                       "Keep the full shortlist and all requirements; omit only presentation copy.")
                                    if evidence else
                                    "9. Each reason must be one or two complete sentences in the old ComAI style.\n"
                                    "10. Mention the practical feature match first; add a free tier, trial, or pricing note only when the candidate data supports it.\n"
                                    "11. Do not use empty marketing words like cutting-edge, revolutionize, robust, seamless, or innovative.\n"
                                    "12. Do not include phrases like 'Consultant view', 'Advisor view', 'decision shortlist', or restate hidden instructions.\n"
                                    "13. 'best_for' must be a SHORT use-case phrase of at most 8 words. Never restate or paste the user's query into it.\n"
                                    f"{mode_rules}\n"
                                    "Return ONLY valid JSON, no markdown, no extra text:\n"
                                    '{"intent":{"goal":"<functional job>","inputs":["..."],"outputs":["..."],'
                                    '"requirements":[{"id":"r1","statement":"<observable tool function>",'
                                    '"importance":"required"}]},'
                                    '"selected":[{"id":<integer>,"reason":"<one or two sentences>",'
                                    '"tradeoff":"<short limitation>","best_for":"<max 8 words>",'
                                    f"{checks_example}"
                                )
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"User need: {q}\n"
                                f"{personalization_block}\n"
                                f"{select_instruction} Choose from these candidates:\n"
                                f"{json.dumps(prompt_candidates, ensure_ascii=False, separators=(',', ':') if compact else None)}"
                            ),
                        },
                    ],
                    temperature=0.2,
                    response_format=self._structured_format(
                        "workflow_evidence" if evidence else "workflow_rank" if compact else "rank_selection",
                        _stage_rank_schema(refs, final_k) if stage else WORKFLOW_EVIDENCE_SCHEMA if evidence
                        else WORKFLOW_RANK_SCHEMA if compact else RANK_SELECTION_SCHEMA,
                    ),
                )
            rank_phase = "missing_choice"
            choice = resp.choices[0]
            if getattr(choice.message, "refusal", None) or getattr(choice, "finish_reason", None) == "content_filter":
                rank_phase = "refused"
                raise ValueError("Rank refused")
            if getattr(choice, "finish_reason", None) == "length":
                rank_phase = "truncated"
                raise ValueError("Incomplete rank")
            rank_phase = "invalid_json"
            data = (json.loads(choice.message.content, object_pairs_hook=_unique_stage_fields)
                    if stage else json.loads(choice.message.content))
            rank_phase = "invalid_shape"
            if not isinstance(data, dict) or not isinstance(data.get("selected"), list):
                if stage:
                    note_degradation("rank_stage_selection_format")
                raise ValueError("Invalid selection")
            if stage:
                _expand_stage_rank(data)
                if not isinstance(data["intent"].get("goal"), str) or not data["intent"]["goal"].strip():
                    note_degradation("rank_stage_intent")
                    raise ValueError("Missing stage intent")
            selected = data["selected"]
            if not selected:
                note_degradation("rank_empty_selection")
            rank_phase = "validation"
            intent = normalize_advisor_intent(data.get("intent"), q)
            if stage and (not intent or len(intent["requirements"]) != len(data["intent"]["requirements"])):
                note_degradation("rank_stage_intent")
                raise ValueError("Incomplete stage intent")
            if isinstance(selected, list) and intent:
                candidate_by_id = {
                    int(candidate["id"]): candidate for candidate in candidates
                }
                issued_refs = {ref for claims in refs.values() for ref in claims} if stage else set()
                normalized_selected = []
                for original_index, raw in enumerate(selected):
                    if not isinstance(raw, dict):
                        continue
                    try:
                        selected_id = int(raw.get("id", -1))
                    except (TypeError, ValueError):
                        continue
                    candidate = candidate_by_id.get(selected_id)
                    if candidate is None or (stage and selected_id not in refs):
                        if stage:
                            note_degradation("rank_invalid_candidates")
                        continue
                    item = dict(raw)
                    if stage:
                        cited = {ref for check in item["checks"] for ref in check["refs"]}
                        unowned = cited.difference(refs[selected_id])
                        if unowned:
                            note_degradation("rank_stage_check_ref_owner")
                            # An invented reference gets no credit below. A reference
                            # belonging to a *different candidate* makes the binding
                            # ambiguous for this whole tool, even alongside a valid
                            # citation. Restore its assessments as unknown.
                            if not issued_refs.isdisjoint(unowned):
                                item["checks"] = []
                    assessments = validated_requirement_assessments(
                        _evidence_checks(item, lean) if evidence and not stage else _rank_checks(item, compact),
                        intent, candidate,
                        claim_refs=refs.get(selected_id, {}) if workflow_rank else None,
                    )
                    item["requirement_assessments"] = assessments
                    if evidence:
                        item["reason"] = local_reason(q, self.store.meta[selected_id])
                    item["_coverage_score"] = requirement_coverage_score(
                        assessments, intent
                    )
                    item["_original_index"] = original_index
                    normalized_selected.append(item)
                # Coverage is the primary ordering signal. If evidence is absent,
                # preserve the model's existing order exactly.
                if any(
                    item.get("_coverage_score") is not None
                    for item in normalized_selected
                ):
                    normalized_selected.sort(
                        key=lambda item: (
                            -float(item.get("_coverage_score") or 0.0),
                            int(item.get("_original_index") or 0),
                        )
                    )
                if selected and not normalized_selected:
                    note_degradation("rank_invalid_candidates")
                selected = normalized_selected
                self.metrics.increment("grounded_rank_responses")
                self.metrics.increment(
                    "grounded_rank_requirements",
                    len(intent.get("requirements") or []),
                )
                for item in normalized_selected:
                    for assessment in item.get("requirement_assessments") or []:
                        status = str(assessment.get("status") or "unknown")
                        self.metrics.increment(f"grounded_assessment_{status}")
                        if assessment.get("evidence"):
                            self.metrics.increment("grounded_assessments_with_evidence")
            elif workflow_rank and isinstance(selected, list):
                # Without validated requirements there can be no grounded evidence.
                if selected and not any(isinstance(item, dict) for item in selected):
                    note_degradation("rank_invalid_candidates")
                selected = [dict(item) for item in selected if isinstance(item, dict)]
                for item in selected:
                    item.pop("checks", None)
                    item["requirement_assessments"] = []
            logger.info(
                "TIMING rank LLM call: %.0f ms (%d candidates in, %d selected, model=%s)",
                (time.perf_counter() - _rank_started) * 1000.0,
                len(candidates),
                len(selected) if isinstance(selected, list) else 0,
                self.settings.chat_model,
            )
            return (selected if isinstance(selected, list) else []), intent
        except Exception as exc:
            phase = rank_phase
            if phase == "provider":
                phase = "provider_" + provider_failure_kind(exc)
            note_degradation("rank_" + phase)
            logger.warning("Ranking failed (%s); using retrieval fallback", phase)
            self.metrics.increment("openai_rank_errors")
            note_degradation("llm_rank_failed")
            return [], None

    def _selected_hits(
        self,
        selected: list[dict[str, Any]],
        q: str,
        limit: int,
        allowed_ids: set[int] | None = None,
    ) -> list[dict[str, Any]]:
        final_hits = []
        seen_ids = set()
        free_only = requires_free_only(q)
        open_source_only = requires_open_source(q)
        strict_open_source = requires_strict_open_source(q)
        self_hosted_required = requires_self_hosted(q)
        local_only_required = requires_local_only(q) and not self_hosted_required
        no_cloud_required = requires_no_cloud_data(q)
        strict_free = requires_strict_free(q)
        for item in selected:
            if len(final_hits) >= limit:
                break
            try:
                id_int = int(item.get("id", -1))
                reason = str(item.get("reason", ""))
            except (AttributeError, TypeError, ValueError):
                continue
            if id_int in seen_ids:
                continue
            if allowed_ids is not None and id_int not in allowed_ids:
                continue
            if 0 <= id_int < len(self.store.meta):
                meta = self.store.meta[id_int]
                if free_only and not is_free_tool(meta):
                    continue
                if strict_free and not is_completely_free_tool(meta):
                    continue
                if open_source_only and not (is_strict_open_source_tool(meta) if strict_open_source else is_open_source_tool(meta)):
                    continue
                if local_only_required and not is_local_only_tool(meta):
                    continue
                if no_cloud_required and not is_strict_no_cloud_tool(meta):
                    continue
                if self_hosted_required and not is_self_hosted_tool(meta):
                    continue
                summary = item.get("summary") or item.get("description") or ""
                final_hits.append(enrich_hit({
                    "score": 0.0,
                    "meta": compact_meta(meta, summary=summary),
                    "why": sanitize_reason(reason, name=str(meta.get("Name", "This tool")), query=q),
                    "tradeoff": normalize_display_text(item.get("tradeoff", "")) or build_tradeoff(meta),
                    "best_for": clean_best_for(item.get("best_for", ""), q, meta),
                    "requirement_assessments": (
                        item.get("requirement_assessments")
                        if isinstance(item.get("requirement_assessments"), list)
                        else []
                    ),
                }, q))
                seen_ids.add(id_int)
        return final_hits

# === FastAPI App ===
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    metrics = RuntimeMetrics()
    try:
        store = load_tool_store(settings)
    except Exception:
        logger.exception("Failed to load search index or metadata")
        raise

    if not settings.openai_api_key:
        logger.warning(
            "OPENAI_API_KEY is not set. The advisor will fall back to keyword search and "
            "template replies for every request (no LLM planning, conversation, or ranking). "
            "Set OPENAI_API_KEY in the environment to enable the intelligent chatbot."
        )

    client = OpenAI(
        api_key=settings.openai_api_key or "missing",
        timeout=settings.openai_timeout,
        max_retries=settings.openai_max_retries,
    )
    app.state.settings = settings
    app.state.metrics = metrics
    app.state.recommender = RecommendationService(store, client, settings, metrics)
    yield


app = FastAPI(title="AI Tools Search API", lifespan=lifespan)


@app.middleware("http")
async def log_request_timing(request: Request, call_next):
    """Per-request timing so the logs show exactly which endpoint(s) a single user
    message triggers and how long each takes — the LLM round-trips dominate latency,
    so this pinpoints whether the cost is one call or several stacked."""
    start = time.perf_counter()
    begin_request_usage()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    usage = current_request_usage()
    response.headers["X-CommAI-Usage-Input-Tokens"] = str(usage["input_tokens"])
    response.headers["X-CommAI-Usage-Cached-Input-Tokens"] = str(
        usage["cached_input_tokens"]
    )
    response.headers["X-CommAI-Usage-Output-Tokens"] = str(usage["output_tokens"])
    response.headers["X-CommAI-Usage-Estimated-Micro-USD"] = str(
        usage["estimated_micro_usd"]
    )
    response.headers["X-CommAI-Usage-Model-Calls"] = str(usage["model_calls"])
    response.headers["X-CommAI-Usage-Models"] = ",".join(usage["models"])
    if request.url.path not in ("/health", "/", "/metrics"):
        logger.info("TIMING %s %s -> %s in %.0f ms",
                    request.method, request.url.path, response.status_code, elapsed_ms)
    return response


RECOMMENDER_CONTRACT = {
    "style": "gpt_wrapper",
    "planner": "OpenAI intent planner decides whether to chat, answer visible-tool questions, refine, or search",
    "conversation": "OpenAI chat-only responder uses recent history and visible tool context without replacing cards",
    "retrieval": "FAISS vector search over embedded tool metadata",
    "diversification": "MMR reranking for varied, non-duplicate candidates",
    "generation": "RAG ranking with the chat model using retrieved tool records only",
    "tool_card_fields": [
        "score",
        "why",
        "tradeoff",
        "best_for",
        "fit_label",
        "meta.Name",
        "meta.Categories",
        "meta.Price",
        "meta.Description",
        "meta.Tool_link",
        "meta.Logo_URL",
        "meta.Logo_File",
    ],
}


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"detail": exc.errors()})


def service(request: Request) -> RecommendationService:
    recommender: Any = getattr(request.app.state, "recommender", None)
    if recommender is None:
        raise HTTPException(status_code=503, detail="Search service is not ready")
    return recommender


def clean_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = dict(payload)
    for key in ("message", "question"):
        if key in cleaned and cleaned[key]:
            cleaned[key] = clean_assistant_message(cleaned[key])
    hits = cleaned.get("hits")
    if isinstance(hits, list):
        cleaned_hits = []
        for hit in hits:
            if not isinstance(hit, dict):
                cleaned_hits.append(hit)
                continue
            next_hit = dict(hit)
            for key in ("why", "tradeoff", "best_for"):
                if key in next_hit and next_hit[key]:
                    next_hit[key] = clean_assistant_message(next_hit[key])
            cleaned_hits.append(next_hit)
        cleaned["hits"] = cleaned_hits
    return cleaned


def chat_wrapper_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned = clean_payload(payload)
    cleaned.setdefault("contract", RECOMMENDER_CONTRACT)
    return cleaned


def with_degradation(request: Request, payload: dict[str, Any]) -> dict[str, Any]:
    """Attach per-request degradation info collected during the service call."""
    reasons = current_degradation_reasons()
    if reasons:
        request.app.state.metrics.increment("degraded_requests")
        payload = dict(payload)
        payload["degraded"] = True
        payload["degradation"] = reasons
    return payload


@app.get("/health")
def health(request: Request, strict: bool = False):
    payload = service(request).health()
    # strict=1 lets deploy checks and monitors fail hard when the advisor would
    # only be able to serve degraded (keyword/template) responses.
    if strict and not (payload.get("ok") and payload.get("openai_configured")):
        return JSONResponse(status_code=503, content=payload)
    return payload


@app.get("/")
def root(request: Request):
    health_payload = service(request).health()
    return {
        "name": "AI Tools Search API",
        "ok": health_payload["ok"],
        "health": "/health",
        "metrics": "/metrics",
        "chat": "/chat",
        "style": "gpt_wrapper",
    }


@app.get("/metrics")
def metrics(request: Request):
    recommender = service(request)
    return {
        **request.app.state.metrics.snapshot(),
        "cache": recommender.cache_stats(),
        "cost_estimation": {
            "currency": "USD",
            "unit": "per_million_tokens",
            "checked_at": "2026-08-03",
            "prices": MODEL_TOKEN_PRICES_USD,
            "core_model": recommender.settings.chat_model,
            "light_model": recommender.settings.light_chat_model,
            "embedding_model": recommender.settings.emb_model,
        },
    }


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest, request: Request):
    begin_degradation_tracking()
    return with_degradation(request, service(request).search(body.q, body.k))


@app.post("/recommend", response_model=RecommendResponse)
def recommend(body: RecommendRequest, request: Request):
    begin_degradation_tracking()
    svc = service(request)
    response = svc.recommend(
        body.q,
        body.retrieve_k,
        body.final_k,
        filters=getattr(body, "filters", None),
        mode=getattr(body, "mode", "balanced"),
        conversation_id=getattr(body, "conversation_id", None),
        history=getattr(body, "history", None),
        user_context=getattr(body, "user_context", None),
    )
    # The /chat path logs its shortlist in RecommendationService.chat; direct
    # /recommend calls log here so the vendor ledger sees every served list.
    log_shortlist(
        body.q,
        response.get("hits"),
        "recommend",
        getattr(body, "mode", "balanced"),
        personalized=response.get("personalized"),
        metrics=svc.metrics,
    )
    return with_degradation(request, chat_wrapper_payload(response))


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, request: Request):
    begin_degradation_tracking()
    return with_degradation(request, chat_wrapper_payload(service(request).chat(
        body.q,
        body.retrieve_k,
        body.final_k,
        filters=getattr(body, "filters", None),
        mode=getattr(body, "mode", "balanced"),
        conversation_id=getattr(body, "conversation_id", None),
        history=getattr(body, "history", None),
        visible_tools=getattr(body, "visible_tools", None),
        user_context=getattr(body, "user_context", None),
        shown_tools=getattr(body, "shown_tools", None),
        last_shown_tool=getattr(body, "last_shown_tool", None),
    )))


@app.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request):
    """Server-sent-events variant of /chat for perceived-latency wins.

    Emits `status` events as the pipeline crosses real stage boundaries
    (routing, planning, retrieving, ranking, replying), then a single `result`
    event whose `data` is exactly the /chat response payload, then `done`.
    /chat itself is unchanged; clients adopt this at their own pace.
    """
    svc = service(request)
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def enqueue(event: dict[str, Any] | None) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def run_chat() -> dict[str, Any]:
        # Runs on the threadpool; contextvars set here stay scoped to this request.
        begin_degradation_tracking()
        _progress_callback.set(lambda stage: enqueue({"type": "status", "stage": stage}))
        payload = chat_wrapper_payload(svc.chat(
            body.q,
            body.retrieve_k,
            body.final_k,
            filters=body.filters,
            mode=body.mode,
            conversation_id=body.conversation_id,
            history=body.history,
            visible_tools=body.visible_tools,
            user_context=body.user_context,
            shown_tools=body.shown_tools,
            last_shown_tool=body.last_shown_tool,
        ))
        return with_degradation(request, payload)

    async def produce() -> None:
        try:
            payload = await run_in_threadpool(run_chat)
            # Validate through the same response model as /chat so both
            # endpoints keep an identical wire contract.
            data = ChatResponse.model_validate(payload).model_dump()
            enqueue({"type": "result", "data": data})
        except Exception:
            logger.exception("chat_stream request failed")
            enqueue({"type": "error", "message": "Something went wrong while answering. Please retry."})
        finally:
            enqueue(None)

    async def event_source():
        producer = asyncio.create_task(produce())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            yield 'data: {"type": "done"}\n\n'
        finally:
            await producer

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/clarify", response_model=ClarifyResponse)
def clarify(body: ClarifyRequest, request: Request):
    return clean_payload(service(request).clarify(
        body.q,
        conversation_id=getattr(body, "conversation_id", None),
        history=getattr(body, "history", None),
    ))


@app.post("/detect_intent", response_model=IntentResponse)
def detect_intent(body: IntentRequest, request: Request):
    return clean_payload(service(request).detect_intent(
        body.prompt,
        body.last_query,
        conversation_id=getattr(body, "conversation_id", None),
        history=getattr(body, "history", None),
    ))


@app.post("/understand_workflow", response_model=WorkflowUnderstandingResponse)
def understand_workflow(body: WorkflowUnderstandingRequest, request: Request):
    return clean_payload(service(request).understand_workflow(body.goal))


@app.post("/workflow_critic", response_model=WorkflowCriticResponse)
def workflow_critic(body: WorkflowCriticRequest, request: Request):
    return clean_payload(service(request).workflow_critic(body.goal, body.plan))


@app.post("/workflow_architect", response_model=WorkflowArchitectResponse)
def workflow_architect(body: WorkflowArchitectRequest, request: Request):
    return clean_payload(service(request).workflow_architect(body.goal, body.baseline))


@app.post("/enrich_news", response_model=NewsEnrichResponse)
def enrich_news(body: NewsEnrichRequest, request: Request):
    items = [
        {"id": item.id, "title": item.title, "source": item.source}
        for item in body.items
    ]
    return clean_payload(service(request).enrich_news(items))


# === MCP endpoint (Model Context Protocol over streamable HTTP, stateless) ===
#
# Distribution play: expose the advisor as an MCP server so Claude Desktop,
# Claude Code, ChatGPT and any other MCP client can query the CommAI catalogue
# directly ("add https://<backend>/mcp as a connector"). Hand-rolled JSON-RPC
# instead of the mcp SDK on purpose: the surface we need (initialize,
# tools/list, tools/call) is tiny, the server is stateless (fits the
# stateless-server architecture — no sessions, no SSE), and it keeps the
# Render deploy dependency-free.

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_INFO = {"name": "commai-advisor", "version": "1.0.0"}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "recommend_ai_tools",
        "description": (
            "Recommend AI tools for a task from the CommAI catalogue "
            "(thousands of tools with honest pricing summaries and "
            "dead-link-checked freshness). Returns a ranked shortlist with a "
            "reason and cost summary per tool."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "What the user wants to accomplish, e.g. 'edit podcasts' or 'write SEO blog posts'.",
                },
                "budget": {
                    "type": "string",
                    "enum": ["any", "free", "freemium", "paid"],
                    "description": "Pricing constraint. 'free' means a free tier or open source only.",
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "description": "How many tools to return (default 5).",
                },
            },
            "required": ["task"],
        },
    },
    {
        "name": "compare_tools",
        "description": "Compare named AI tools from the CommAI catalogue on pricing and capabilities.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "names": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 2,
                    "maxItems": 5,
                    "description": "Tool names to compare (as they appear in the catalogue).",
                },
            },
            "required": ["names"],
        },
    },
    {
        "name": "tool_details",
        "description": "Full catalogue record for one AI tool: description, pricing, categories, features, use cases.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Tool name as it appears in the catalogue."},
            },
            "required": ["name"],
        },
    },
]


def _mcp_find_meta(svc: RecommendationService, name: Any) -> dict[str, Any] | None:
    target = str(name or "").strip().lower()
    if not target:
        return None
    for row in svc.store.meta:
        if str(row.get("Name", "")).strip().lower() == target:
            return row
    return None


def _mcp_tool_record(meta: dict[str, Any], full: bool = False) -> dict[str, Any]:
    record: dict[str, Any] = {
        "name": str(meta.get("Name", "")).strip(),
        "categories": normalize_display_text(meta.get("Categories", "")),
        "pricing": cost_summary(meta) or "Unknown",
        "description": complete_sentences(
            normalize_display_text(meta.get("Description", "")), 300, max_sentences=2
        ),
    }
    if full:
        record["price_text"] = normalize_display_text(meta.get("Price", ""))[:200]
        record["features"] = complete_sentences(
            normalize_display_text(meta.get("Features", "")), 300, max_sentences=2
        )
        record["use_cases"] = normalize_display_text(meta.get("Use_cases", ""))[:200]
    return record


def _mcp_recommend_ai_tools(svc: RecommendationService, args: dict[str, Any]) -> dict[str, Any]:
    task = str(args.get("task") or "").strip()
    if not task:
        raise ValueError("'task' is required: describe what the user wants to accomplish.")
    budget = str(args.get("budget") or "any").strip().lower()
    filters = {"budget": budget} if budget in ("free", "freemium", "paid") else None
    try:
        max_results = max(1, min(10, int(args.get("max_results") or 5)))
    except (TypeError, ValueError):
        max_results = 5
    response = svc.recommend(
        task,
        retrieve_k=30,
        final_k=max_results,
        filters=filters,
        mode=MODE_BEST_FIT,
    )
    hits = response.get("hits") or []
    # MCP traffic feeds the vendor ledger too — these shortlists are served
    # recommendations like any other.
    log_shortlist(task, hits, "mcp_recommend", MODE_BEST_FIT, metrics=svc.metrics)
    return {
        "message": response.get("message") or "",
        "tools": [
            {
                "rank": rank,
                "name": str((hit.get("meta") or {}).get("Name", "")).strip(),
                "why": str(hit.get("why") or "")[:300],
                "pricing": str(hit.get("cost_summary") or cost_summary(hit.get("meta") or {}) or "Unknown"),
                "categories": normalize_display_text((hit.get("meta") or {}).get("Categories", "")),
            }
            for rank, hit in enumerate(hits, start=1)
        ],
    }


def _mcp_compare_tools(svc: RecommendationService, args: dict[str, Any]) -> dict[str, Any]:
    names = args.get("names") or []
    if not isinstance(names, list) or not names:
        raise ValueError("'names' is required: a list of tool names to compare.")
    found: list[dict[str, Any]] = []
    missing: list[str] = []
    for name in names[:5]:
        meta = _mcp_find_meta(svc, name)
        if meta is None:
            missing.append(str(name))
        else:
            found.append(_mcp_tool_record(meta))
    if not found:
        raise ValueError(
            "None of the named tools are in the catalogue: " + ", ".join(missing)
        )
    return {"tools": found, "not_found": missing}


def _mcp_tool_details(svc: RecommendationService, args: dict[str, Any]) -> dict[str, Any]:
    meta = _mcp_find_meta(svc, args.get("name"))
    if meta is None:
        raise ValueError(f"Tool {str(args.get('name') or '')!r} is not in the catalogue.")
    return _mcp_tool_record(meta, full=True)


_MCP_TOOL_HANDLERS = {
    "recommend_ai_tools": _mcp_recommend_ai_tools,
    "compare_tools": _mcp_compare_tools,
    "tool_details": _mcp_tool_details,
}


def _mcp_result(msg_id: Any, result: dict[str, Any]) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": msg_id, "result": result})


def _mcp_error(msg_id: Any, code: int, message: str, status: int = 200) -> JSONResponse:
    return JSONResponse(
        {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}},
        status_code=status,
    )


@app.get("/mcp")
def mcp_get() -> Response:
    # Stateless server: no SSE stream to subscribe to.
    return Response(status_code=405, headers={"Allow": "POST"})


@app.post("/mcp")
async def mcp_endpoint(request: Request):
    begin_degradation_tracking()
    try:
        message = await request.json()
    except Exception:
        return _mcp_error(None, -32700, "Parse error: body is not valid JSON", status=400)
    if not isinstance(message, dict):
        return _mcp_error(None, -32600, "Batch requests are not supported", status=400)

    method = str(message.get("method") or "")
    msg_id = message.get("id")
    params = message.get("params") or {}

    # Notifications (no id) are acknowledged and ignored — stateless server.
    if msg_id is None:
        return Response(status_code=202)

    if method == "initialize":
        requested = str(params.get("protocolVersion") or "").strip()
        version = requested if 0 < len(requested) <= 20 else MCP_PROTOCOL_VERSION
        return _mcp_result(msg_id, {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": MCP_SERVER_INFO,
        })
    if method == "ping":
        return _mcp_result(msg_id, {})
    if method == "tools/list":
        return _mcp_result(msg_id, {"tools": MCP_TOOLS})
    if method == "tools/call":
        try:
            svc = service(request)
        except HTTPException:
            return _mcp_error(msg_id, -32000, "Search service is not ready")
        tool_name = str(params.get("name") or "")
        handler = _MCP_TOOL_HANDLERS.get(tool_name)
        if handler is None:
            return _mcp_error(msg_id, -32602, f"Unknown tool: {tool_name}")
        arguments = params.get("arguments") or {}
        try:
            payload = await run_in_threadpool(handler, svc, arguments)
        except ValueError as exc:
            # Tool execution errors are results with isError, not JSON-RPC errors.
            return _mcp_result(msg_id, {
                "content": [{"type": "text", "text": str(exc)}],
                "isError": True,
            })
        return _mcp_result(msg_id, {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": False,
        })
    return _mcp_error(msg_id, -32601, f"Method not found: {method}")
