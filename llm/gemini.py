# llm/gemini.py - Gemini API-specific implementation
# Uses shared utilities from llm.utils

from __future__ import annotations

import os
import random
import time
import threading
from time import monotonic as _mono
from typing import List, Dict, Any, Optional

# Import ALL shared utilities
from llm import utils
from llm import quota

# Config
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")

GEMINI_RPM = int(os.getenv("GEMINI_RPM", "10"))
GEMINI_TPM = int(os.getenv("GEMINI_TPM", "180000"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "5"))
GEMINI_BACKOFF_BASE_SEC = float(os.getenv("GEMINI_BACKOFF_BASE_SEC", "10"))
GEMINI_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "8192"))

# Running totals for the current process; batch code reads snapshots per paper.
USAGE = quota.UsageCounter()
_MODEL_NAME = DEFAULT_MODEL


def _model_name() -> str:
    return _MODEL_NAME

try:
    import google.generativeai as genai
except Exception as e:
    raise RuntimeError("Missing dependency: pip install google-generativeai") from e

# Initialize with API key if available (can be updated via reload)
# Always reconfigure to ensure we use the latest API key (important for reloads)
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    _model = genai.GenerativeModel(DEFAULT_MODEL)
else:
    # Model will be initialized lazily in _gemini_complete when API key is available
    _model = None

_RATE_LOCK = threading.Lock()
_MIN_INTERVAL = 60.0 / GEMINI_RPM if GEMINI_RPM > 0 else 0.0
_WINDOW_START = _mono()
_TOKENS_USED = 0


# ========== Gemini-specific Rate limiting ==========
def _approx_tokens(s: str) -> int:
    """Approximate token count for Gemini."""
    return int(len(s) / 4) if s else 0


def _rpm_gate():
    """Rate limit by requests per minute."""
    if _MIN_INTERVAL <= 0:
        return
    with _RATE_LOCK:
        last = getattr(_rpm_gate, "_last", 0.0)
        now = _mono()
        wait = (last + _MIN_INTERVAL) - now
        if wait > 0:
            time.sleep(wait)
            now = _mono()
        _rpm_gate._last = now


def _tpm_gate(estimated_tokens: int):
    """Rate limit by tokens per minute."""
    global _WINDOW_START, _TOKENS_USED
    if GEMINI_TPM <= 0:
        return
    now = _mono()
    elapsed = now - _WINDOW_START
    if elapsed >= 60.0:
        _WINDOW_START = now
        _TOKENS_USED = 0
    if _TOKENS_USED + estimated_tokens > GEMINI_TPM:
        sleep_for = max(0.0, 60.0 - elapsed)
        if sleep_for > 0:
            print(f"[gemini] TPM cap reached; sleeping {sleep_for:.1f}s…", flush=True)
            time.sleep(sleep_for)
        _WINDOW_START = _mono()
        _TOKENS_USED = 0
    _TOKENS_USED += max(0, estimated_tokens)


# ========== Gemini API wrapper ==========
if "_gemini_complete" not in globals():
    def _gemini_complete(prompt: str, max_output_tokens: int = 8192) -> str:
        """Gemini API completion call with rate limiting."""
        # Ensure model is initialized (in case API key was set after import)
        global _model
        if _model is None:
            current_key = os.getenv("GEMINI_API_KEY")
            if not current_key:
                raise RuntimeError("GEMINI_API_KEY not set. Put it in your environment or .env, or provide via frontend.")
            genai.configure(api_key=current_key)
            _model = genai.GenerativeModel(DEFAULT_MODEL)
        
        attempt = 0
        while True:
            try:
                _rpm_gate()
            except Exception:
                pass
            try:
                _tpm_gate(_approx_tokens(prompt))
            except Exception:
                pass

            try:
                resp = _model.generate_content(
                    [prompt],
                    generation_config={
                        "max_output_tokens": max_output_tokens,
                        "temperature": 0.0,
                    },
                )
                break
            except Exception as e:
                # Daily cap: retrying won't help until the quota resets.
                if quota.is_daily_quota_error(e):
                    raise quota.QuotaExhaustedError(
                        f"Gemini daily quota exhausted for model '{_model_name()}'. "
                        f"Finished papers are kept; resume after the quota resets "
                        f"(midnight Pacific) or move the API project to a paid tier. "
                        f"Details: {e}"
                    ) from e
                # Per-minute cap or server hiccup: wait and retry.
                if (quota.is_rate_limit_error(e) or quota.is_transient_error(e)) and attempt < GEMINI_MAX_RETRIES:
                    attempt += 1
                    delay = quota.retry_delay_seconds(e)
                    if delay is None:
                        delay = min(GEMINI_BACKOFF_BASE_SEC * (2 ** (attempt - 1)), 120.0)
                    delay += random.uniform(0, 1.0)  # jitter
                    USAGE.add(retries=1)
                    print(f"[gemini] {type(e).__name__}; retry {attempt}/{GEMINI_MAX_RETRIES} "
                          f"in {delay:.1f}s", flush=True)
                    time.sleep(delay)
                    continue
                raise

        # Usage accounting (real counts from the API, not estimates)
        in_tok = out_tok = 0
        um = getattr(resp, "usage_metadata", None)
        if um is not None:
            in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(um, "candidates_token_count", 0) or 0)

        # Detect truncated output: a cut-off JSON array silently becomes 0 features.
        truncated = 0
        cand = getattr(resp, "candidates", None) or []
        if cand:
            fr = getattr(cand[0], "finish_reason", None)
            fr_name = getattr(fr, "name", str(fr))
            if fr_name == "MAX_TOKENS" or fr == 2:
                truncated = 1
                print(f"[gemini] WARNING: output hit max_output_tokens={max_output_tokens}; "
                      f"JSON may be cut off and features lost. Raise GEMINI_MAX_OUTPUT_TOKENS "
                      f"or use smaller chunks.", flush=True)
        USAGE.add(calls=1, input_tokens=in_tok, output_tokens=out_tok, truncated_outputs=truncated)

        # resp.text raises ValueError (not AttributeError) when there are no parts,
        # e.g. a safety block, so it must be wrapped.
        try:
            text = resp.text
        except Exception:
            text = ""
        if not text and cand:
            try:
                text = cand[0].content.parts[0].text
            except Exception:
                text = ""
        return text or ""


def run_on_paper(paper_text: str, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    Single-call, multi-chunk extraction using the analyst prompt.
    Uses shared utilities from llm.utils for all processing logic.
    """
    meta = meta or {}
    
    # If custom prompt provided from frontend, use it (temporarily override)
    custom_prompt = meta.get("analyst_prompt")
    if custom_prompt:
        from llm.prompts import PROMPTS
        original_prompt = PROMPTS.analyst_prompt
        PROMPTS.analyst_prompt = custom_prompt
    
    # Handle API key from meta (frontend) or env (backup) - ensure it's set before use
    api_key_from_meta = meta.get("api_key")
    api_key_from_env = os.getenv("GEMINI_API_KEY")
    api_key = api_key_from_meta or api_key_from_env
    
    if not api_key or not api_key.strip():
        raise RuntimeError(
            f"GEMINI_API_KEY not set. Provide it in meta['api_key'] (from frontend) or set GEMINI_API_KEY environment variable. "
            f"Received: meta['api_key']={repr(api_key_from_meta)}, env={repr(api_key_from_env)}"
        )
    
    # Strip whitespace
    api_key = api_key.strip()
    
    # Update environment and reconfigure with the API key (frontend takes priority)
    os.environ["GEMINI_API_KEY"] = api_key
    genai.configure(api_key=api_key)
    
    # Reinitialize model with current API key and model name
    global _model
    model_name = meta.get("model_name") or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    if model_name != DEFAULT_MODEL:
        os.environ["GEMINI_MODEL"] = model_name
    # Recreate model with current API key and model name
    global _MODEL_NAME
    _MODEL_NAME = model_name
    _model = genai.GenerativeModel(model_name)
    
    pmid = meta.get("pmid")
    pmcid = meta.get("pmcid")
    text_norm = utils.normalize_ws(paper_text or "")

    scan_candidates = utils.scan_text_candidates(text_norm)

    # Chunk parameters
    chunk_chars = int(meta.get("chunk_chars") or 100_000)
    overlap_chars = int(meta.get("overlap_chars") or 2_000)
    max_chunks = int(meta.get("max_chunks") or 4)

    chunks = list(utils.chunk_text(text_norm, max_chars=chunk_chars, overlap=overlap_chars))
    chunks_total = len(chunks)
    if chunks_total > max_chunks:
        # Previously silent: the tail of long papers was never sent to the model.
        print(f"[gemini] WARNING: PMID {pmid}: paper split into {chunks_total} chunks but "
              f"max_chunks={max_chunks}; only the first {max_chunks} are analyzed. "
              f"Pass max_chunks in meta to cover the full text.", flush=True)
    chunks = chunks[:max_chunks] if chunks else [text_norm]
    usage_before = USAGE.snapshot()

    all_features: List[Any] = []
    raw_llm_responses: List[Any] = []  # Store truly raw LLM outputs before normalization
    
    # Check if we should capture raw responses
    def _is_truthy(value) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return False
    
    capture_raw = meta.get("debug_raw") or _is_truthy(os.getenv("SAVE_RAW_LLM"))
    
    # Process each chunk
    for idx, ch in enumerate(chunks, 1):
        prompt2 = utils.pass2_prompt(
            ch, target_token="", pmid=pmid, pmcid=pmcid, 
            token_type="paper", scan_candidates=scan_candidates
        )
        raw2 = _gemini_complete(prompt2, max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS)
        j2 = utils.safe_json_value(raw2)
        
        # Store raw response before any normalization
        if capture_raw:
            raw_llm_responses.append({
                "chunk": idx,
                "total_chunks": len(chunks),
                "raw_response": raw2,  # Raw string from LLM
                "parsed_json": j2  # Parsed JSON (but not normalized)
            })

        if isinstance(j2, dict) and isinstance(j2.get("sequence_features"), list):
            feats = j2["sequence_features"]
        elif isinstance(j2, list):
            feats = j2
        else:
            feats = []

        print(f"[DEBUG] chunk {idx}/{len(chunks)} feature_count:", len(feats))
        
        normalized: List[Any] = []
        for feat in feats:
            if isinstance(feat, dict):
                norm = utils.normalize_prompt_feature(feat)
                if norm:
                    normalized.append(norm)
        
        all_features.extend(normalized)

    # Deduplicate at JSON-schema level
    def _k(f):
        if not isinstance(f, dict):
            return ("", "", "", "", "")
        feat = f.get("feature") or {}
        positions = feat.get("residue_positions") or []
        pos0 = positions[0] if positions else {}
        return (
            (f.get("virus") or "").lower(),
            (f.get("protein") or "").lower(),
            (feat.get("name_or_label") or "").lower(),
            (feat.get("type") or "").lower(),
            f"{pos0.get('start')}-{pos0.get('end')}",
        )
    
    seen = set()
    uniq = []
    for f in all_features:
        k = _k(f)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(f)

    # Return raw normalized output (no filtering/cleaning)
    raw = {
        "paper": {
            "pmid": pmid, 
            "pmcid": pmcid, 
            "title": meta.get("title"),
            "virus_candidates": [], 
            "protein_candidates": []
        },
        "sequence_features": uniq,  # Normalized but not filtered
        "scan_candidates": scan_candidates,
        "llm_usage": _usage_delta(usage_before, USAGE.snapshot(), chunks_total, len(chunks)),
    }

    # Include raw LLM responses if debug mode is enabled
    if capture_raw and raw_llm_responses:
        raw["_raw_llm_responses"] = raw_llm_responses
    
    return raw


def _usage_delta(before: dict, after: dict, chunks_total: int, chunks_analyzed: int) -> dict:
    d = {k: after[k] - before.get(k, 0) for k in after}
    d["model"] = _model_name()
    d["chunks_total"] = chunks_total
    d["chunks_analyzed"] = chunks_analyzed
    return d


# Re-export clean_and_ground from utils for backward compatibility
clean_and_ground = utils.clean_and_ground


__all__ = [
    "run_on_paper",
    "clean_and_ground",
    "DEFAULT_MODEL",
    "USAGE",
]
