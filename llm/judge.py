# llm/judge.py - LLM-as-a-Judge verification system
# Verifies extraction quality using structured checklist

from __future__ import annotations

import json
from typing import Dict, Any, Optional, List

from llm import utils
from llm.prompts import PROMPTS


def verify_extraction(
    feature: Dict[str, Any],
    paper_text: str,
    meta: Dict[str, Any],
    custom_prompt: Optional[str] = None
) -> Dict[str, Any]:
    """
    Verify a single extracted feature using LLM judge.

    Args:
        feature: Extracted feature dict with mutation, protein, effect, evidence_quotes
        paper_text: Full paper text for context
        meta: LLM config (model_choice, api_key, etc.)
        custom_prompt: Optional custom judge prompt (overrides default)

    Returns:
        {
            "original_feature": {...},
            "verification": {
                "feature_accuracy": {"score": 8, "reasoning": "..."},
                "context_correctness": {"score": 9, "reasoning": "..."},
                "completeness": {"score": 7, "reasoning": "..."},
                "overall_score": 0.80,
                "verdict": "PASS",
                "feedback": "...",
                "issues_found": [...]
            },
            "adjusted_confidence": 0.75
        }
    """
    # Extract relevant info from feature (handle both new schema and legacy schema)
    virus = feature.get("virus") or "Unknown"
    protein = feature.get("protein") or "Unknown"
    
    # New schema: feature.name_or_label, legacy: mutation or target_token
    feat_obj = feature.get("feature", {})
    if isinstance(feat_obj, dict):
        mutation = feat_obj.get("name_or_label") or "Unknown"
    else:
        mutation = feature.get("mutation") or feature.get("target_token") or "Unknown"
    
    # New schema: effect_or_function.description, legacy: effect_summary
    eff_obj = feature.get("effect_or_function", {})
    if isinstance(eff_obj, dict):
        effect = eff_obj.get("description") or "Unknown"
    else:
        effect = feature.get("effect_summary") or "Unknown"
    
    # New schema: evidence_snippet (string), legacy: evidence_quotes (list)
    quote = feature.get("evidence_snippet") or ""
    if not quote:
        quotes = feature.get("evidence_quotes") or []
        quote = quotes[0] if quotes else "No quote available"

    # Get context window around the quote
    paper_excerpt = utils.token_context_windows(
        paper_text,
        quote,
        left=1200,
        right=1200,
        max_windows=1,
        max_total_chars=3000
    )

    # Build judge prompt
    prompt_template = custom_prompt if custom_prompt else PROMPTS.judge_prompt
    prompt = prompt_template.format(
        paper_excerpt=paper_excerpt,
        virus=virus,
        protein=protein,
        mutation=mutation,
        effect=effect,
        quote=quote
    )

    # Call LLM judge
    response_text = _call_judge_llm(prompt, meta)

    # Parse JSON response
    verification = _parse_judge_response(response_text)

    # Calculate adjusted confidence (handle both new schema and legacy schema)
    # New schema: confidence.score_0_to_1, legacy: confidence (float)
    conf_obj = feature.get("confidence", {})
    if isinstance(conf_obj, dict):
        original_confidence = conf_obj.get("score_0_to_1", 0.5)
    elif isinstance(conf_obj, (int, float)):
        original_confidence = float(conf_obj)
    else:
        original_confidence = 0.5
    
    overall_score = verification.get("overall_score", 0.0)
    adjusted_confidence = original_confidence * overall_score

    return {
        "original_feature": feature,
        "verification": verification,
        "adjusted_confidence": adjusted_confidence
    }


def verify_all_features(
    result: Dict[str, Any],
    paper_text: str,
    meta: Dict[str, Any],
    custom_prompt: Optional[str] = None
) -> Dict[str, Any]:
    """
    Verify all features in a paper result.

    Args:
        result: Result dict with "paper" and "sequence_features"
        paper_text: Full paper text
        meta: LLM config
        custom_prompt: Optional custom judge prompt

    Returns:
        Result dict with verification added to each feature
    """
    features = result.get("sequence_features", [])
    verified_features = []

    for feature in features:
        verified = verify_extraction(feature, paper_text, meta, custom_prompt)

        # Merge verification back into feature
        feature["judge_verification"] = verified["verification"]
        feature["confidence"] = verified["adjusted_confidence"]
        verified_features.append(feature)

    result["sequence_features"] = verified_features
    return result


def batch_verify(
    batch_results: List[Dict[str, Any]],
    paper_texts: Dict[str, str],
    meta: Dict[str, Any],
    custom_prompt: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Verify all features across multiple papers.

    Args:
        batch_results: List of result dicts
        paper_texts: Dict mapping pmid -> paper text
        meta: LLM config
        custom_prompt: Optional custom judge prompt

    Returns:
        List of results with verification added
    """
    verified_batch = []

    for result in batch_results:
        pmid = result.get("paper", {}).get("pmid")
        paper_text = paper_texts.get(pmid, "")

        if paper_text:
            verified_result = verify_all_features(result, paper_text, meta, custom_prompt)
            verified_batch.append(verified_result)
        else:
            # No paper text available, skip verification
            verified_batch.append(result)

    return verified_batch


def _call_judge_llm(prompt: str, meta: Dict[str, Any]) -> str:
    """
    Call the appropriate LLM backend for judge verification.
    Routes based on meta['model_choice'].
    """
    model_choice = meta.get("model_choice", "Gemini (Google)")

    # Route to appropriate backend
    if "Gemini" in model_choice:
        return _call_gemini(prompt, meta)
    elif "GPT-4o" in model_choice or "OpenAI" in model_choice:
        return _call_openai(prompt, meta)
    elif "Claude" in model_choice or "Anthropic" in model_choice:
        return _call_anthropic(prompt, meta)
    elif "Llama" in model_choice or "Groq" in model_choice:
        return _call_groq(prompt, meta)
    elif "Custom" in model_choice:
        return _call_custom(prompt, meta)
    else:
        # Default to Gemini
        return _call_gemini(prompt, meta)


def _call_gemini(prompt: str, meta: Dict[str, Any]) -> str:
    """Call Gemini API for judge verification."""
    import os
    import google.generativeai as genai

    api_key = meta.get("api_key") or os.getenv("GEMINI_API_KEY")
    model_name = meta.get("model_name", "gemini-2.5-flash-lite")

    if not api_key:
        raise ValueError("No Gemini API key provided")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    response = model.generate_content(
        prompt,
        generation_config={"temperature": 0, "max_output_tokens": 2048}
    )

    return response.text


def _call_openai(prompt: str, meta: Dict[str, Any]) -> str:
    """Call OpenAI API for judge verification."""
    import os
    from openai import OpenAI

    api_key = meta.get("api_key") or os.getenv("OPENAI_API_KEY")
    model_name = meta.get("model_name", "gpt-4o-mini")

    if not api_key:
        raise ValueError("No OpenAI API key provided")

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=2048
    )

    return response.choices[0].message.content


def _call_anthropic(prompt: str, meta: Dict[str, Any]) -> str:
    """Call Anthropic API for judge verification."""
    import os
    from anthropic import Anthropic

    api_key = meta.get("api_key") or os.getenv("ANTHROPIC_API_KEY")
    model_name = meta.get("model_name", "claude-3-5-sonnet-20241022")

    if not api_key:
        raise ValueError("No Anthropic API key provided")

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model_name,
        max_tokens=2048,
        temperature=0,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.content[0].text


def _call_groq(prompt: str, meta: Dict[str, Any]) -> str:
    """Call Groq API for judge verification."""
    import os
    import requests

    api_key = meta.get("api_key") or os.getenv("GROQ_API_KEY")
    model_name = meta.get("model_name", "llama-3.3-70b-versatile")

    if not api_key:
        raise ValueError("No Groq API key provided")

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 2048
        },
        timeout=60
    )

    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def _call_custom(prompt: str, meta: Dict[str, Any]) -> str:
    """Call custom LLM endpoint for judge verification."""
    import requests

    api_key = meta.get("api_key", "")
    api_url = meta.get("api_url")
    model_name = meta.get("model_name", "custom-model")
    extra_headers = meta.get("extra_headers", {})

    if not api_url:
        raise ValueError("No custom API URL provided")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    headers.update(extra_headers)

    response = requests.post(
        api_url,
        headers=headers,
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 2048
        },
        timeout=meta.get("timeout", 60)
    )

    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


def _parse_judge_response(response_text: str) -> Dict[str, Any]:
    """
    Parse judge LLM response into structured verification result.

    Returns default scores if parsing fails.
    """
    # Try to parse JSON
    parsed = utils.safe_json_value(response_text)

    if not parsed or not isinstance(parsed, dict):
        # Return default/failed verification
        return {
            "feature_accuracy": {"score": 0, "reasoning": "Failed to parse judge response"},
            "context_correctness": {"score": 0, "reasoning": "Failed to parse judge response"},
            "completeness": {"score": 0, "reasoning": "Failed to parse judge response"},
            "overall_score": 0.0,
            "verdict": "FAIL",
            "feedback": "Judge verification failed - could not parse response",
            "issues_found": ["Parse error"]
        }

    # Extract scores with defaults
    feature_acc = parsed.get("feature_accuracy", {})
    context_correct = parsed.get("context_correctness", {})
    completeness = parsed.get("completeness", {})

    feature_score = feature_acc.get("score", 0) if isinstance(feature_acc, dict) else 0
    context_score = context_correct.get("score", 0) if isinstance(context_correct, dict) else 0
    completeness_score = completeness.get("score", 0) if isinstance(completeness, dict) else 0

    # Calculate overall score (matches prompt formula)
    overall_score = (feature_score * 0.40 + context_score * 0.40 + completeness_score * 0.20) / 10.0

    # Determine verdict
    if overall_score >= 0.70:
        verdict = "PASS"
    elif overall_score >= 0.50:
        verdict = "WARN"
    else:
        verdict = "FAIL"

    return {
        "feature_accuracy": feature_acc,
        "context_correctness": context_correct,
        "completeness": completeness,
        "overall_score": round(overall_score, 2),
        "verdict": verdict,
        "feedback": parsed.get("feedback", ""),
        "issues_found": parsed.get("issues_found", [])
    }


def get_verification_stats(batch_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calculate statistics from judge verification results.

    Returns:
        {
            "total_features": int,
            "passed": int,
            "warned": int,
            "failed": int,
            "avg_overall_score": float,
            "avg_feature_accuracy": float,
            "avg_context_correctness": float,
            "avg_completeness": float
        }
    """
    total = 0
    passed = 0
    warned = 0
    failed = 0

    overall_scores = []
    feature_scores = []
    context_scores = []
    completeness_scores = []

    for result in batch_results:
        features = result.get("sequence_features", [])
        for feature in features:
            verification = feature.get("judge_verification")
            if not verification:
                continue

            total += 1
            verdict = verification.get("verdict", "FAIL")

            if verdict == "PASS":
                passed += 1
            elif verdict == "WARN":
                warned += 1
            else:
                failed += 1

            overall_scores.append(verification.get("overall_score", 0.0))

            feature_acc = verification.get("feature_accuracy", {})
            if isinstance(feature_acc, dict):
                feature_scores.append(feature_acc.get("score", 0) / 10.0)

            context_correct = verification.get("context_correctness", {})
            if isinstance(context_correct, dict):
                context_scores.append(context_correct.get("score", 0) / 10.0)

            completeness = verification.get("completeness", {})
            if isinstance(completeness, dict):
                completeness_scores.append(completeness.get("score", 0) / 10.0)

    return {
        "total_features": total,
        "passed": passed,
        "warned": warned,
        "failed": failed,
        "avg_overall_score": round(sum(overall_scores) / len(overall_scores), 2) if overall_scores else 0.0,
        "avg_feature_accuracy": round(sum(feature_scores) / len(feature_scores), 2) if feature_scores else 0.0,
        "avg_context_correctness": round(sum(context_scores) / len(context_scores), 2) if context_scores else 0.0,
        "avg_completeness": round(sum(completeness_scores) / len(completeness_scores), 2) if completeness_scores else 0.0
    }


__all__ = [
    "verify_extraction",
    "verify_all_features",
    "batch_verify",
    "get_verification_stats"
]
