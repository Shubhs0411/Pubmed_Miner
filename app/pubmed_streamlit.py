# Enhanced app.py - Simplified UI
from __future__ import annotations

import os, json, io, zipfile
import re
from datetime import date, datetime
from pathlib import Path
import calendar
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from typing import Dict, Optional
from llm.prompts import PROMPTS


from services.pmc import get_last_fetch_source
from services.pubmed import (
    esearch_reviews, esearch_all, esummary, parse_pubdate_interval, overlaps
)
from pipeline.batch_analyze import fetch_all_fulltexts, analyze_texts
from pipeline.simple_csv import raw_to_csv
from llm.quota import QuotaExhaustedError

# Import prompts for editing
from llm.prompts import PROMPTS

# Import natural language query converter
from llm.utils import natural_query_to_pubmed_query


def _persist(key, value):
    st.session_state[key] = value
    return value


def is_simple_disease_query(query: str) -> bool:
    """Check if query is just a virus name (no boolean operators)."""
    query_lower = query.lower().strip()
    # Check for common boolean operators
    boolean_indicators = [" and ", " or ", " not ", "[title]", "[text word]", "[mesh]", "(", ")"]
    return not any(indicator in query_lower for indicator in boolean_indicators)


def construct_full_query(virus_name: str) -> str:
    """Construct full PubMed query from virus name."""
    # Standard text word terms
    text_word_terms = [
        "active site",
        "interaction",
        "disease",
        "mutation",
        "virulence",
        "activity",
        "assembly",
        "binding",
        "replication",
        "infectivity",
        "viral synthesis"
    ]
    
    # Build OR clause for text words
    text_word_clause = " OR ".join([f"({term}[Text Word])" for term in text_word_terms])
    
    # Construct full query
    full_query = f"(({virus_name}[Title]) AND (protein)) AND (({text_word_clause}))"
    
    return full_query


def extract_disease_from_boolean_query(query: str) -> Optional[str]:
    """Extract virus name from boolean query by looking for [Title] tag."""
    # Look for pattern like "Virus Name[Title]" or "(Virus Name[Title])"
    match = re.search(r'\(?([^[\(]+)\[Title\]', query, re.IGNORECASE)
    if match:
        virus_name = match.group(1).strip()
        # Clean up parentheses and extra spaces
        virus_name = virus_name.strip('()').strip()
        return virus_name
    return None


def extract_disease_from_natural_language(query: str) -> Optional[str]:
    """Extract virus name from natural language query using pattern matching."""
    query_lower = query.lower()
    
    # Common virus/disease patterns (case-insensitive)
    disease_patterns = [
        r'\b(influenza\s+a|influenza\s+b|influenza\s+c)\b',
        r'\b(dengue\s+virus?|dengue)\b',
        r'\b(chikungunya|chikungunya\s+virus?)\b',
        r'\b(sars-cov-2|sars\s+cov\s*2|covid-19|covid19)\b',
        r'\b(ebola\s+virus?|ebola)\b',
        r'\b(zika\s+virus?|zika)\b',
        r'\b(west\s+nile\s+virus?|west\s+nile)\b',
        r'\b(yellow\s+fever\s+virus?|yellow\s+fever)\b',
        r'\b(japanese\s+encephalitis|japanese\s+encephalitis\s+virus?)\b',
        r'\b(hepatitis\s+a|hepatitis\s+b|hepatitis\s+c)\b',
        r'\b(hiv|human\s+immunodeficiency\s+virus?)\b',
        r'\b(hsv|herpes\s+simplex\s+virus?)\b',
        r'\b(cmv|cytomegalovirus)\b',
        r'\b(rsv|respiratory\s+syncytial\s+virus?)\b',
    ]
    
    for pattern in disease_patterns:
        match = re.search(pattern, query_lower, re.IGNORECASE)
        if match:
            virus_name = match.group(1).strip()
            # Capitalize properly
            if 'influenza' in virus_name.lower():
                if 'a' in virus_name.lower():
                    return "Influenza A"
                elif 'b' in virus_name.lower():
                    return "Influenza B"
                elif 'c' in virus_name.lower():
                    return "Influenza C"
            # For others, capitalize first letter of each word
            return ' '.join(word.capitalize() for word in virus_name.split())
    
    # Fallback: Try to extract first capitalized noun phrase
    # Look for patterns like "dengue virus", "influenza protein", etc.
    words = query.split()
    capitalized_words = []
    for word in words:
        if word and word[0].isupper():
            capitalized_words.append(word)
        elif capitalized_words:
            break
    
    if capitalized_words:
        return ' '.join(capitalized_words)
    
    return None


def sanitize_filename(name: str) -> str:
    """Sanitize virus name for use in filename."""
    # Convert to lowercase
    name = name.lower()
    # Replace spaces with underscores
    name = name.replace(" ", "_")
    # Remove special characters, keep only alphanumeric and underscores
    name = re.sub(r'[^a-z0-9_]', '', name)
    # Remove multiple consecutive underscores
    name = re.sub(r'_+', '_', name)
    # Remove leading/trailing underscores
    name = name.strip('_')
    return name


def ensure_output_dir() -> str:
    """Ensure output directory exists and return its path."""
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    return str(output_dir)


def generate_output_filename(virus_name: Optional[str] = None, for_download: bool = False) -> str:
    """Generate output filename: output/virus_LLM_findings_timestamp.csv
    
    Args:
        virus_name: Name of the virus
        for_download: If True, return just filename (for Streamlit download). If False, return full path.
    """
    output_dir = ensure_output_dir()
    
    if virus_name:
        sanitized = sanitize_filename(virus_name)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{sanitized}_LLM_findings_{timestamp}.csv"
    else:
        # Fallback to default
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"output_LLM_findings_{timestamp}.csv"
    
    if for_download:
        return filename  # Just filename for download button
    else:
        return str(Path(output_dir) / filename)  # Full path for saving


def main():
    load_dotenv()
    st.set_page_config(page_title="PubMed Miner", layout="wide")
    st.title("🧬 PubMed Miner")
    st.caption("Search PubMed, extract features with LLM, and download results.")

    # ===== Sidebar Configuration =====
    with st.sidebar:
        # NCBI Configuration
        st.header("🔬 NCBI Configuration")
        ncbi_api_key = st.text_input(
            "NCBI API Key",
            value=os.getenv("NCBI_API_KEY", ""),
            type="password",
            help="Get from: https://www.ncbi.nlm.nih.gov/account/settings/"
        )
        if ncbi_api_key:
            ncbi_api_key = ncbi_api_key.strip()
            os.environ["NCBI_API_KEY"] = ncbi_api_key
        
        st.divider()
        
        # LLM Configuration
        st.header("🤖 LLM Configuration")
        
        model_choice = st.selectbox(
            "Select LLM Model",
            [
                "Gemini (Google)",
                "GPT-4o (OpenAI)",
                "Claude (Anthropic)",
                "Llama (Groq)",
                "Custom (Hackathon)",
            ],
            index=0,
        )
        
        # API Key input based on selection
        api_key_env_var = None
        api_key = ""
        model_name = ""
        custom_api_url = os.getenv("CUSTOM_LLM_URL", "")
        custom_timeout = int(os.getenv("CUSTOM_LLM_TIMEOUT", "60"))
        custom_headers_dict: Dict[str, str] = {}
        
        if "Gemini" in model_choice:
            api_key_env_var = "GEMINI_API_KEY"
            api_key = st.text_input(
                "Gemini API Key",
                value=os.getenv("GEMINI_API_KEY", ""),
                type="password",
            )
            model_name = st.text_input(
                "Model Name",
                value=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"),
                help="e.g., gemini-2.5-flash-lite, gemini-2.5-flash"
            )
        elif "GPT-4o" in model_choice:
            api_key_env_var = "OPENAI_API_KEY"
            api_key = st.text_input(
                "OpenAI API Key",
                value=os.getenv("OPENAI_API_KEY", ""),
                type="password",
            )
            model_name = st.text_input(
                "Model Name",
                value=os.getenv("OPENAI_MODEL", "gpt-4o"),
            )
        elif "Claude" in model_choice:
            api_key_env_var = "ANTHROPIC_API_KEY"
            api_key = st.text_input(
                "Anthropic API Key",
                value=os.getenv("ANTHROPIC_API_KEY", ""),
                type="password",
            )
            model_name = st.text_input(
                "Model Name",
                value=os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
            )
        elif "Llama" in model_choice or "Groq" in model_choice:
            api_key_env_var = "GROQ_API_KEY"
            api_key = st.text_input(
                "Groq API Key",
                value=os.getenv("GROQ_API_KEY", ""),
                type="password",
            )
            model_name = st.selectbox(
                "Model Name",
                ["llama-3.1-70b-versatile", "llama-3.1-8b-instant", "mixtral-8x7b-32768"],
                index=0,
            )
        elif "Custom" in model_choice:
            custom_api_url = st.text_input(
                "API URL",
                value=custom_api_url,
                help="Full endpoint URL (e.g., https://api.example.com/v1/chat/completions)"
            )
            api_key = st.text_input(
                "API Key (optional)",
                value=os.getenv("CUSTOM_LLM_API_KEY", ""),
                type="password",
            )
            api_key_env_var = "CUSTOM_LLM_API_KEY"
            custom_headers_json = st.text_area(
                "Extra HTTP headers (JSON)",
                value=os.getenv("CUSTOM_LLM_HEADERS", ""),
                help="Optional: JSON object of additional headers"
            )
            if custom_headers_json.strip():
                try:
                    custom_headers_dict = json.loads(custom_headers_json.strip())
                except Exception:
                    st.error("Invalid JSON for headers")
                    custom_headers_dict = {}
            custom_timeout = st.number_input(
                "Request timeout (seconds)",
                min_value=5,
                max_value=600,
                value=custom_timeout,
            )
            model_name = st.text_input("Model Name", value="custom")
        
        if api_key:
            api_key = api_key.strip()
            if api_key_env_var:
                os.environ[api_key_env_var] = api_key

    # ===== Section 1: Search PubMed =====
    st.header("Section 1: Search PubMed")
    
    # Query input tabs
    query_tab1, query_tab2, query_tab3 = st.tabs(["✨ Natural Language", "⚙️ PubMed Query", "🦠 Virus Name"])
    
    with query_tab1:
        nl_query = st.text_area(
            "Enter your research question",
            height=100,
            placeholder="Example: Find papers about dengue virus mutations that affect E protein binding",
            key="nl_query_input"
        )
        
        if st.button("🪄 Convert to PubMed Query", type="primary"):
            if not nl_query.strip():
                st.warning("Please enter a natural language query first.")
            else:
                api_key_check = api_key.strip() if api_key else ""
                if not api_key_check and "Custom" not in model_choice:
                    st.error(f"Please enter your {model_choice} API key in the sidebar first!")
                else:
                    try:
                        with st.spinner("Converting query..."):
                            llm_meta = {
                                "model_choice": model_choice,
                                "model_name": model_name,
                                "api_key": api_key,
                            }
                            if "Custom" in model_choice:
                                if not custom_api_url:
                                    st.error("Please provide the Custom LLM API URL in the sidebar first!")
                                    st.stop()
                                llm_meta["api_url"] = custom_api_url
                                llm_meta["timeout"] = custom_timeout
                                if custom_headers_dict:
                                    llm_meta["extra_headers"] = custom_headers_dict
                            
                            converted_query = natural_query_to_pubmed_query(nl_query.strip(), llm_meta)
                            st.session_state["converted_query"] = converted_query
                            st.session_state["query_to_search"] = converted_query
                            st.session_state["query_type"] = "natural"
                            st.success("✅ Query converted successfully!")
                    except Exception as e:
                        st.error(f"Error converting query: {str(e)}")
    
    with query_tab2:
        manual_query = st.text_area(
            "Enter PubMed Boolean Query",
            height=100,
            placeholder='e.g., dengue[MeSH Terms] AND mutation[Text Word]',
            key="manual_query_input"
        )
        if manual_query.strip():
            st.session_state["query_to_search"] = manual_query.strip()
            st.session_state["query_type"] = "boolean"
    
    with query_tab3:
        virus_name = st.text_input(
            "Enter Virus Name",
            placeholder="e.g., Influenza A, Dengue, SARS-CoV-2",
            key="virus_name_input",
            help="Enter just the virus name. The full query will be automatically constructed."
        )
        if virus_name.strip():
            constructed_query = construct_full_query(virus_name.strip())
            st.session_state["query_to_search"] = constructed_query
            st.session_state["virus_name"] = virus_name.strip()
            st.session_state["query_type"] = "disease"
    
    # Display current query
    query = st.session_state.get("query_to_search", "")
    if query:
        st.info(f"**Current Query:** `{query}`")
    
    # Search parameters
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        mindate = st.text_input("Start Date (MM/YYYY)", value="01/2005", placeholder="MM/YYYY")
    with col2:
        maxdate = st.text_input("End Date (MM/YYYY)", value="12/2025", placeholder="MM/YYYY")
    with col3:
        sort = st.selectbox("Sort", ["relevance", "pub+date"], index=0)
    with col4:
        cap = st.slider("Max Papers", 0, 500, 100, 100)
    
    reviews_only = st.checkbox("🔍 Restrict to Review articles only", value=True)
    
    if st.button("🔎 Search PubMed", type="primary", disabled=(not query or not query.strip())):
        if not query.strip():
            st.warning("Please enter a query first.")
        else:
            # Extract virus name for filename generation
            virus_name = st.session_state.get("virus_name")
            if not virus_name:
                query_type = st.session_state.get("query_type", "unknown")
                if query_type == "boolean":
                    virus_name = extract_disease_from_boolean_query(query)
                elif query_type == "natural":
                    virus_name = extract_disease_from_natural_language(st.session_state.get("nl_query_input", ""))
                else:
                    # Try both methods
                    virus_name = extract_disease_from_boolean_query(query)
                    if not virus_name:
                        virus_name = extract_disease_from_natural_language(query)
            
            # Store virus name for later use
            if virus_name:
                st.session_state["extracted_virus_name"] = virus_name
                st.info(f"📝 Detected virus: **{virus_name}**")
            
            try:
                min_parts = mindate.strip().split("/")
                max_parts = maxdate.strip().split("/")
                
                if len(min_parts) != 2 or len(max_parts) != 2:
                    st.error("Invalid date format. Please use MM/YYYY")
                    st.stop()
                
                mindate_formatted = f"{min_parts[1]}/{min_parts[0]}"
                maxdate_formatted = f"{max_parts[1]}/{max_parts[0]}"
                
                start_date = date(int(min_parts[1]), int(min_parts[0]), 1)
                end_year, end_month = int(max_parts[1]), int(max_parts[0])
                last_day = calendar.monthrange(end_year, end_month)[1]
                end_date = date(end_year, end_month, last_day)
                
                with st.spinner("Searching PubMed..."):
                    if reviews_only:
                        pmids = esearch_reviews(query.strip(), mindate=mindate_formatted, maxdate=maxdate_formatted, sort=sort, cap=cap)
                    else:
                        pmids = esearch_all(query.strip(), mindate=mindate_formatted, maxdate=maxdate_formatted, sort=sort, cap=cap)
                    
                    if not pmids:
                        st.warning("No results found for your query.")
                        for k in ["hits_df", "hits_pmids", "selected_pmids"]:
                            if k in st.session_state:
                                del st.session_state[k]
                    else:
                        st.info(f"Found {len(pmids)} PMIDs. Fetching metadata...")
                        sums = esummary(pmids)
                        
                        rows = []
                        for pid in pmids:
                            meta = sums.get(pid, {})
                            pubdate_raw = meta.get("pubdate") or ""
                            if overlaps(parse_pubdate_interval(pubdate_raw), (start_date, end_date)):
                                rows.append({
                                    "PMID": str(pid),
                                    "Title": meta.get("title") or "",
                                    "Journal": meta.get("source") or "",
                                    "PubDate": pubdate_raw,
                                })
                        
                        df_hits = pd.DataFrame(rows)
                        if df_hits.empty:
                            st.warning("Found results, but none match your date range.")
                            for k in ["hits_df", "hits_pmids", "selected_pmids"]:
                                if k in st.session_state:
                                    del st.session_state[k]
                        else:
                            df_hits["PMID"] = df_hits["PMID"].astype(str)
                            _persist("hits_df", df_hits.to_dict("records"))
                            _persist("hits_pmids", df_hits["PMID"].tolist())
                            st.session_state["selected_pmids"] = []
                            st.success(f"✅ Found {len(df_hits)} results.")
            
            except Exception as e:
                st.error(f"Error searching PubMed: {str(e)}")
    
    # Display results
    if st.session_state.get("hits_df"):
        st.markdown("### Results")
        df_hits = pd.DataFrame(st.session_state["hits_df"])
        st.dataframe(df_hits, use_container_width=True)
        st.download_button(
            "⬇️ Download Results (.csv)", 
            data=df_hits.to_csv(index=False).encode("utf-8"), 
            file_name="pubmed_results.csv", 
            mime="text/csv"
        )

    # ===== Section 2: Select PMIDs =====
    st.divider()
    st.header("Section 2: Select PMIDs")
    
    if st.session_state.get("hits_pmids"):
        pmid_options = [str(x) for x in st.session_state.get("hits_pmids", [])]
        
        if "selected_pmids" not in st.session_state:
            st.session_state["selected_pmids"] = []
        
        # Select all checkbox
        select_all = st.checkbox("Select All", value=False, key="select_all_hits")
        if select_all:
            st.session_state["selected_pmids"] = pmid_options.copy()
        elif not select_all and len(st.session_state["selected_pmids"]) == len(pmid_options):
            st.session_state["selected_pmids"] = []
        
        # Multi-select
        selected = st.multiselect(
            "Choose PMIDs to extract", 
            options=pmid_options,
            default=[p for p in st.session_state["selected_pmids"] if p in pmid_options], 
            key="pmid_multiselect"
        )
        st.session_state["selected_pmids"] = selected
        
        st.info(f"**Selected:** {len(selected)} of {len(pmid_options)} PMIDs")
        
        if selected:
            st.download_button(
                "⬇️ Download Selected PMIDs (.txt)", 
                data="\n".join(selected).encode("utf-8"), 
                file_name="selected_pmids.txt", 
                mime="text/plain"
            )
    else:
        st.info("Search PubMed first to see available PMIDs.")

    # ===== Section 3: Run LLM Extraction =====
    st.divider()
    st.header("Section 3: Run LLM Extraction")
    
    # Editable prompt
    with st.expander("📝 Edit Extraction Prompt", expanded=False):
        current_prompt = PROMPTS.analyst_prompt
        edited_prompt = st.text_area(
            "Full Prompt",
            value=current_prompt,
            height=400,
            help="Edit the complete prompt. Keep the {TEXT} placeholder at the end.",
            key="prompt_editor"
        )
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 Save Prompt"):
                PROMPTS.analyst_prompt = edited_prompt
                st.success("✅ Prompt updated!")
        with col2:
            if st.button("🔄 Reset to Default"):
                from llm.prompts import AnalystPrompts
                default_prompts = AnalystPrompts()
                PROMPTS.analyst_prompt = default_prompts.analyst_prompt
                st.success("✅ Reset to default.")
                st.rerun()
    
    # Run LLM button
    selected_pmids = st.session_state.get("selected_pmids", [])
    resume_previous = st.checkbox(
        "Resume previous run (skip papers already analyzed)",
        value=False,
        help="Use after a run stopped on the daily LLM quota. Finished papers are kept; only the rest are sent to the model.",
    )
    run_llm = st.button("🚀 Run LLM", type="primary", disabled=(len(selected_pmids) == 0))
    
    if run_llm:
        pmids = [str(x) for x in selected_pmids]
        
        if not pmids:
            st.warning("No PMIDs selected. Please select PMIDs in Section 2.")
            st.stop()
        
        # Resume: keep papers that already finished in an earlier run (e.g. one that
        # stopped on the daily Gemini quota) and only analyze the rest.
        if not resume_previous:
            st.session_state["batch_results"] = {}
            st.session_state["llm_log"] = []
        
        # Validate API key
        api_key = api_key.strip() if api_key else ""
        if not api_key and "Custom" not in model_choice:
            st.error(f"Please enter your {model_choice} API key in the sidebar!")
            st.stop()
        if "Custom" in model_choice and not custom_api_url:
            st.error("Please provide the Custom LLM API URL in the sidebar.")
            st.stop()
        
        st.info(f"Using **{model_choice}** (model: `{model_name}`)")
        
        # Fetch full texts
        with st.spinner(f"Fetching PMC full texts for {len(pmids)} PMIDs…"):
            papers = fetch_all_fulltexts(pmids, delay_ms=150)
            _persist("batch_papers", papers)
        
        # Count results
        fetched = [pid for pid, info in papers.items() if info.get("status") == "ok"]
        no_pmc = [pid for pid, info in papers.items() if info.get("status") == "no_pmc_fulltext"]
        errors = [pid for pid, info in papers.items() if info.get("status") == "error"]
        
        st.success(f"PMC texts: ✅ {len(fetched)} fetched | ⚠️ {len(no_pmc)} no PMC | ❌ {len(errors)} errors")
        
        if len(fetched) == 0:
            st.warning("No papers with full text available. Cannot proceed with extraction.")
            st.stop()
        
        ok_pmids_this_run = fetched
        
        # LLM extraction
        llm_log = st.session_state.get("llm_log", [])
        batch_results = st.session_state.get("batch_results", {})
        
        prog = st.progress(0, text="Starting LLM extraction…")
        log_box = st.empty()
        
        llm_meta = {
            "model_choice": model_choice,
            "model_name": model_name,
            "api_key": api_key,
            "analyst_prompt": PROMPTS.analyst_prompt,
        }
        
        if "Custom" in model_choice:
            llm_meta["api_url"] = custom_api_url
            llm_meta["timeout"] = custom_timeout
            if custom_headers_dict:
                llm_meta["extra_headers"] = custom_headers_dict
            if custom_api_url and ("/v1" in custom_api_url or "/openai" in custom_api_url.lower()):
                llm_meta["openai_compatible"] = True
        
        total = len(ok_pmids_this_run)
        
        quota_stopped_at = None
        for i, pmid in enumerate(ok_pmids_this_run, start=1):
            title = papers[pmid].get("title") or ""
            pmcid = papers[pmid].get("pmcid") or ""
            if resume_previous and batch_results.get(pmid, {}).get("status") == "ok":
                llm_log.append(f"[{i}/{total}] PMID {pmid} already analyzed, skipping")
                _persist("llm_log", llm_log)
                prog.progress(int(i * 100 / total), text=f"Progress: {i}/{total}")
                continue
            log_line = f"[{i}/{total}] Analyzing PMID {pmid} ({pmcid}) – {title[:60]}"
            llm_log.append(log_line)
            _persist("llm_log", llm_log)
            log_box.code("\n".join(llm_log[-10:]), language="text")
            
            try:
                single_dict = analyze_texts(
                    {pmid: papers[pmid]},
                    chunk_chars=16000, 
                    overlap_chars=500,
                    delay_ms=400, 
                    min_confidence=0.0, 
                    require_mut_quote=False,  # No filtering
                    llm_meta=llm_meta,
                )
                
                batch_results.update(single_dict)
                _persist("batch_results", batch_results)
                usage = (single_dict.get(pmid, {}).get("result") or {}).get("llm_usage")
                if usage:
                    llm_log.append(
                        f"   ↳ {usage.get('calls', 0)} calls, "
                        f"{usage.get('input_tokens', 0):,} in / {usage.get('output_tokens', 0):,} out tokens"
                        + (f", {usage['retries']} retries" if usage.get("retries") else "")
                        + (f", {usage['truncated_outputs']} truncated outputs" if usage.get("truncated_outputs") else "")
                    )
                    _persist("llm_log", llm_log)
                        
            except QuotaExhaustedError as e:
                # Daily cap hit: every remaining paper would fail the same way.
                quota_stopped_at = i
                remaining = ok_pmids_this_run[i - 1:]
                for rp in remaining:
                    batch_results[rp] = {
                        "status": "pending_quota",
                        "pmcid": papers[rp].get("pmcid"),
                        "title": papers[rp].get("title"),
                        "error": "Not analyzed: daily LLM quota exhausted",
                    }
                _persist("batch_results", batch_results)
                llm_log.append(f"   ↳ STOPPED: daily quota exhausted at PMID {pmid}. "
                               f"{len(remaining)} paper(s) left for resume.")
                _persist("llm_log", llm_log)
                log_box.code("\n".join(llm_log[-10:]), language="text")
                st.error(f"Daily LLM quota exhausted after {i - 1} of {total} papers. "
                         f"Results so far are kept and exportable. Tick 'Resume previous run' "
                         f"after the quota resets to finish the remaining {len(remaining)}.\n\n{e}")
                break
            except Exception as e:
                err_line = f"   ↳ ERROR on PMID {pmid}: {e}"
                llm_log.append(err_line)
                _persist("llm_log", llm_log)
                log_box.code("\n".join(llm_log[-10:]), language="text")
            
            prog.progress(int(i * 100 / total), text=f"Progress: {i}/{total}")
        
        if quota_stopped_at is None:
            st.success("✅ LLM extraction complete!")
    
    # CSV Export section (always visible if results exist, updates when filter toggle changes)
    if st.session_state.get("batch_results"):
        st.markdown("### CSV Export")
        
        apply_filters = st.checkbox(
            "Apply Filters", 
            value=True,
            help="When enabled: Skip rows with feature name but no position, and skip empty rows. When disabled: Show all rows.",
            key="csv_filter_toggle"
        )
        
        # Convert to CSV and display (updates when toggle changes)
        csv_df = raw_to_csv(
            st.session_state.get("batch_results", {}), 
            apply_filters=apply_filters,
            papers=st.session_state.get("batch_papers")  # For quote expansion
        )
        
        if not csv_df.empty:
            st.dataframe(csv_df, use_container_width=True)
            st.info(f"Showing {len(csv_df)} rows ({'filtered' if apply_filters else 'unfiltered'})")
            
            # Generate filenames based on disease name
            disease_name = st.session_state.get("disease_name") or st.session_state.get("extracted_disease_name")
            csv_filepath = generate_output_filename(disease_name, for_download=False)
            csv_filename = generate_output_filename(disease_name, for_download=True)
            json_filepath = csv_filepath.replace(".csv", ".json")
            json_filename = csv_filename.replace(".csv", ".json")
            
            # Save CSV to output folder
            csv_df.to_csv(csv_filepath, index=False)
            st.success(f"💾 CSV saved to: `{csv_filepath}`")
            
            # Save JSON to output folder
            with open(json_filepath, 'w', encoding='utf-8') as f:
                json.dump(st.session_state["batch_results"], f, ensure_ascii=True, indent=2)
            st.success(f"💾 JSON saved to: `{json_filepath}`")
            
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    "⬇️ Download CSV (.csv)", 
                    data=csv_df.to_csv(index=False).encode("utf-8"), 
                    file_name=csv_filename, 
                    mime="text/csv"
                )
            with col2:
                st.download_button(
                    "⬇️ Download Raw JSON (.json)", 
                    data=json.dumps(st.session_state["batch_results"], ensure_ascii=True, indent=2).encode("utf-8"), 
                    file_name=json_filename, 
                    mime="application/json"
                )
        else:
            st.info("No features extracted.")
            virus_name = st.session_state.get("virus_name") or st.session_state.get("extracted_virus_name")
            json_filepath = generate_output_filename(virus_name, for_download=False).replace(".csv", ".json")
            json_filename = generate_output_filename(virus_name, for_download=True).replace(".csv", ".json")
            
            # Save JSON to output folder even if no CSV
            with open(json_filepath, 'w', encoding='utf-8') as f:
                json.dump(st.session_state["batch_results"], f, ensure_ascii=True, indent=2)
            st.success(f"💾 JSON saved to: `{json_filepath}`")
            
            st.download_button(
                "⬇️ Download Raw JSON (.json)", 
                data=json.dumps(st.session_state["batch_results"], ensure_ascii=True, indent=2).encode("utf-8"), 
                file_name=json_filename, 
                mime="application/json"
            )
    
    # Section 4: Validation (Optional)
    st.markdown("---")
    st.markdown("### Section 4: Validation (Optional)")
    
    uploaded_file = st.file_uploader(
        "Upload Ground Truth CSV",
        type=["csv"],
        help="Upload a CSV file with ground truth data. Quotes will be matched against LLM output."
    )
    
    if uploaded_file is not None and st.session_state.get("batch_results"):
        try:
            # Read ground truth CSV
            gt_df = pd.read_csv(uploaded_file)
            
            # Check if required columns exist
            required_cols = ["pmid", "quote"]
            if not all(col in gt_df.columns for col in required_cols):
                st.error(f"Ground truth CSV must contain columns: {', '.join(required_cols)}")
            else:
                # Extract LLM quotes from batch_results
                llm_quotes = []
                for pmid, entry in st.session_state.get("batch_results", {}).items():
                    if entry.get("status") != "ok":
                        continue
                    result = entry.get("result", {})
                    features = result.get("sequence_features", [])
                    for feat in features:
                        if not isinstance(feat, dict):
                            continue
                        quote = (feat.get("evidence_snippet") or "").strip()
                        if quote:
                            llm_quotes.append({
                                "pmid": pmid,
                                "quote": quote,
                                "virus": (feat.get("virus") or "").strip(),
                                "protein": (feat.get("protein") or "").strip(),
                            })
                
                if not llm_quotes:
                    st.info("No quotes found in LLM output.")
                else:
                    # Simple quote matching using text similarity
                    from difflib import SequenceMatcher
                    
                    matches = []
                    matched_gt_quotes = set()
                    
                    for _, gt_row in gt_df.iterrows():
                        gt_pmid = str(gt_row.get("pmid", "")).strip()
                        gt_quote = str(gt_row.get("quote", "")).strip()
                        
                        if not gt_quote:
                            continue
                        
                        # Find best matching LLM quote for this ground truth quote
                        best_match = None
                        best_score = 0.0
                        
                        for llm_item in llm_quotes:
                            # Only match if PMID matches (if available in GT)
                            if gt_pmid and str(llm_item["pmid"]) != gt_pmid:
                                continue
                            
                            llm_quote = llm_item["quote"]
                            # Calculate similarity
                            similarity = SequenceMatcher(None, gt_quote.lower(), llm_quote.lower()).ratio()
                            
                            if similarity > best_score:
                                best_score = similarity
                                best_match = {
                                    "gt_quote": gt_quote,  # From uploaded CSV (ground truth)
                                    "llm_quote": llm_quote,  # From LLM extraction
                                    "similarity": similarity,
                                    "pmid": llm_item["pmid"],
                                    "virus": llm_item.get("virus", ""),
                                    "protein": llm_item.get("protein", ""),
                                }
                        
                        if best_match and best_score > 0.3:  # Threshold for matching
                            matches.append(best_match)
                            matched_gt_quotes.add(gt_quote)
                    
                    # Find unmatched ground truth quotes
                    unmatched = []
                    for _, gt_row in gt_df.iterrows():
                        gt_quote = str(gt_row.get("quote", "")).strip()
                        if gt_quote and gt_quote not in matched_gt_quotes:
                            unmatched.append({
                                "quote": gt_quote,
                                "pmid": str(gt_row.get("pmid", "")).strip(),
                            })
                    
                    # Display results - compact format
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Matched", len(matches))
                        if matches:
                            for i, match in enumerate(matches[:5], 1):  # Show max 5 matches
                                st.caption(f"**{i}.** {match['gt_quote'][:80]}...")
                                st.caption(f"   → {match['llm_quote'][:80]}... ({match['similarity']:.0%})")
                            if len(matches) > 5:
                                st.caption(f"... and {len(matches) - 5} more")
                    
                    with col2:
                        st.metric("Unmatched", len(unmatched))
                        if unmatched:
                            for i, item in enumerate(unmatched[:5], 1):  # Show max 5 unmatched
                                st.caption(f"**{i}.** {item['quote'][:100]}...")
                            if len(unmatched) > 5:
                                st.caption(f"... and {len(unmatched) - 5} more")
                    
                    if not matches and not unmatched:
                        st.info("No quotes found in ground truth file.")
                        
        except Exception as e:
            st.error(f"Error processing ground truth file: {e}")
    elif uploaded_file is not None:
        st.warning("Please run LLM extraction first to compare with ground truth.")
    
    # Section 5: LLM Judge Verification
    st.markdown("---")
    st.markdown("### Section 5: LLM Judge Verification")

    if st.session_state.get("batch_results"):
        available_pmids = list(st.session_state["batch_results"].keys())
        
        selected_pmids_for_judge = st.multiselect(
            "Select papers to verify",
            options=available_pmids,
            default=available_pmids,
            help="Select which papers to run judge verification on"
        )
        
        # Editable prompt (same style as Section 3)
        with st.expander("📝 Edit Judge Prompt", expanded=False):
            current_prompt = st.session_state.get("judge_prompt_override") or PROMPTS.judge_prompt
            edited_prompt = st.text_area(
                "Full Prompt",
                value=current_prompt,
                height=400,
                help="Customize verification questions. Variables: {paper_excerpt}, {virus}, {protein}, {mutation}, {effect}, {quote}",
                key="judge_prompt_editor"
            )
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("💾 Save Prompt", key="save_judge_prompt"):
                    st.session_state["judge_prompt_override"] = edited_prompt
                    st.success("✅ Prompt updated!")
            with col2:
                if st.button("🔄 Reset to Default", key="reset_judge_prompt"):
                    st.session_state["judge_prompt_override"] = None
                    st.success("✅ Reset to default.")
                    st.rerun()
        
        # Run Verification button (at the end)
        run_judge_btn = st.button("🔍 Run Verification", type="primary")

        # Run judge verification
        if run_judge_btn:
            if not selected_pmids_for_judge:
                st.warning("Please select at least one paper to verify.")
                st.stop()
            else:
                try:
                    from llm import judge

                    # Get custom prompt if set
                    custom_judge_prompt = st.session_state.get("judge_prompt_override")

                    # Helper function to filter features (same logic as CSV filtering)
                    def filter_features(features):
                        """Filter features using same logic as CSV export."""
                        filtered = []
                        for feat in features:
                            if not isinstance(feat, dict):
                                continue
                            
                            feature_obj = feat.get("feature", {})
                            feature_name = (feature_obj.get("name_or_label") or "").strip()
                            quote = (feat.get("evidence_snippet") or "").strip()
                            
                            # Extract position
                            start_pos = None
                            end_pos = None
                            single_pos = None
                            
                            residue_positions = feature_obj.get("residue_positions", [])
                            if residue_positions and isinstance(residue_positions, list) and len(residue_positions) > 0:
                                first_pos = residue_positions[0]
                                if isinstance(first_pos, dict):
                                    try:
                                        start_pos = int(first_pos.get("start")) if first_pos.get("start") is not None else None
                                        end_pos = int(first_pos.get("end")) if first_pos.get("end") is not None else None
                                    except (ValueError, TypeError):
                                        pass
                            
                            if start_pos is None and end_pos is None:
                                specific_residues = feature_obj.get("specific_residues", [])
                                if specific_residues and isinstance(specific_residues, list) and len(specific_residues) > 0:
                                    first_res = specific_residues[0]
                                    if isinstance(first_res, dict):
                                        try:
                                            single_pos = int(first_res.get("position")) if first_res.get("position") is not None else None
                                            if single_pos is not None:
                                                start_pos = single_pos
                                                end_pos = single_pos
                                        except (ValueError, TypeError):
                                            pass
                            
                            # Skip if has feature name but NO position
                            if feature_name and start_pos is None and end_pos is None and single_pos is None:
                                continue
                            
                            # Skip if has NO feature name AND NO position AND NO quote (empty row)
                            if not feature_name and start_pos is None and end_pos is None and single_pos is None and not quote:
                                continue
                            
                            # Keep if has position (even without feature name)
                            filtered.append(feat)
                        
                        return filtered

                    # Prepare LLM config for judge
                    judge_meta = {
                        "model_choice": model_choice,
                        "model_name": model_name,
                        "api_key": api_key,
                        "api_url": custom_api_url if "Custom" in model_choice else None,
                        "extra_headers": custom_headers_dict if "Custom" in model_choice else {},
                        "timeout": custom_timeout if "Custom" in model_choice else 60
                    }

                    # Run verification
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    verified_results = {}
                    total = len(selected_pmids_for_judge)

                    for idx, pmid in enumerate(selected_pmids_for_judge):
                        status_text.text(f"Verifying {pmid}... ({idx + 1}/{total})")

                        entry = st.session_state["batch_results"][pmid]
                        if entry.get("status") != "ok":
                            verified_results[pmid] = entry
                            continue

                        result = entry["result"].copy()
                        features = result.get("sequence_features", [])
                        
                        # Filter features before judge verification
                        filtered_features = filter_features(features)
                        result["sequence_features"] = filtered_features
                        
                        # Get paper text from batch_papers
                        batch_papers = st.session_state.get("batch_papers", {})
                        paper_info = batch_papers.get(pmid, {})
                        paper_text = paper_info.get("text", "")

                        # Verify filtered features only
                        verified_result = judge.verify_all_features(
                            result,
                            paper_text,
                            judge_meta,
                            custom_judge_prompt
                        )

                        verified_results[pmid] = {
                            "status": "ok",
                            "result": verified_result,
                            "paper_text": paper_text
                        }

                        progress_bar.progress((idx + 1) / total)

                    # Store verified results
                    st.session_state["verified_results"] = verified_results

                    status_text.empty()
                    progress_bar.empty()
                    st.success("✅ Judge verification complete!")

                except Exception as e:
                    st.error(f"Error running judge verification: {e}")
                    import traceback
                    st.code(traceback.format_exc())

        # Display verification results
        if st.session_state.get("verified_results"):
            st.markdown("---")
            st.markdown("#### Verification Results")

            from llm import judge

            # Calculate statistics
            verified_batch = list(st.session_state["verified_results"].values())
            verified_batch = [v["result"] for v in verified_batch if v.get("status") == "ok"]

            if verified_batch:
                stats = judge.get_verification_stats(verified_batch)

                # Display metrics
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Total Features", stats["total_features"])
                with col2:
                    st.metric("✅ Passed", stats["passed"],
                             delta=f"{stats['passed'] / max(stats['total_features'], 1) * 100:.0f}%")
                with col3:
                    st.metric("⚠️ Warned", stats["warned"],
                             delta=f"{stats['warned'] / max(stats['total_features'], 1) * 100:.0f}%")
                with col4:
                    st.metric("❌ Failed", stats["failed"],
                             delta=f"{stats['failed'] / max(stats['total_features'], 1) * 100:.0f}%")

                # Show detailed results (collapsed by default)
                with st.expander("📋 View Detailed Results", expanded=False):
                    for pmid, entry in st.session_state["verified_results"].items():
                        if entry.get("status") != "ok":
                            continue

                        result = entry["result"]
                        features = result.get("sequence_features", [])

                        st.markdown(f"**PMID: {pmid}**")

                        for idx, feature in enumerate(features, 1):
                            verification = feature.get("judge_verification")
                            if not verification:
                                continue

                            verdict = verification.get("verdict", "UNKNOWN")
                            verdict_icon = {"PASS": "✅", "WARN": "⚠️", "FAIL": "❌"}.get(verdict, "❓")

                            # Handle both new schema and legacy schema
                            feat_obj = feature.get("feature", {})
                            if isinstance(feat_obj, dict):
                                mutation = feat_obj.get("name_or_label", "Unknown")
                            else:
                                mutation = feature.get("mutation") or feature.get("target_token", "Unknown")
                            protein = feature.get("protein", "Unknown")

                            with st.container():
                                st.markdown(f"{verdict_icon} **Feature {idx}: {mutation}** ({protein})")
                                st.caption(f"Overall Score: {verification.get('overall_score', 0):.2f} | Verdict: {verdict}")

                                # Show feedback
                                feedback = verification.get("feedback", "")
                                if feedback:
                                    st.info(feedback)

                                # Show issues if any
                                issues = verification.get("issues_found", [])
                                if issues:
                                    st.warning("Issues: " + ", ".join(issues))

                                st.markdown("---")
    else:
        st.info("Run LLM extraction first (Section 3) before using judge verification.")



if __name__ == "__main__":
    main()
