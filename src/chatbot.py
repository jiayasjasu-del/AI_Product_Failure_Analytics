"""
chatbot.py
----------
Feature 1: Live Dataset Query Engine & Multi-Provider LLM Integration.

Design:
  - `answer_locally(df, question)` runs deterministic pandas pattern-matching
    against the loaded DataFrame FIRST. If it confidently matches a known
    question shape, it returns a 100%-accurate structural answer with no LLM call.
  - If no local pattern matches, `route_query()` falls back to whichever LLM
    provider has a valid key in st.session_state. If none is configured, it
    returns a structured template response instead of crashing or hallucinating.
  - `test_connection()` pings each provider with a minimal request to verify
    the key works, catching and labeling every failure mode distinctly.
"""

from __future__ import annotations

import re
import pandas as pd


# ----------------------------------------------------------------------
# LOCAL PATTERN-MATCHING QUERY ENGINE
# ----------------------------------------------------------------------
def answer_locally(df: pd.DataFrame, question: str) -> str | None:
    """
    Try to answer `question` directly from the DataFrame using pattern matching.
    Returns a formatted string answer, or None if no local pattern matched
    (signaling the caller to fall back to an LLM or template response).
    """
    if df is None or df.empty:
        return None
    q = question.lower().strip()

    try:
        # --- Highest failure rate by brand ---
        if re.search(r"(highest|most|top).*(failure).*(brand)", q) or re.search(r"brand.*(most|highest).*fail", q):
            counts = df["Brand"].value_counts()
            top = counts.idxmax()
            return (f"**{top}** has the highest number of reported failures in this dataset, "
                    f"with **{int(counts.max())}** recorded incidents out of {len(df)} total records.")

        # --- Highest failure rate by category ---
        if re.search(r"(highest|most|top).*(failure).*(categor|product)", q):
            counts = df["Product_Category"].value_counts()
            top = counts.idxmax()
            return (f"**{top}** is the product category with the most reported failures — "
                    f"**{int(counts.max())}** incidents ({counts.max()/len(df)*100:.1f}% of all records).")

        # --- Average repair cost overall ---
        if re.search(r"average.*(repair cost|cost)", q) and not re.search(r"by|per|group|brand|categor", q):
            avg = df["Repair_Cost_USD"].mean()
            return f"The average repair cost across all {len(df)} records is **${avg:,.2f}**."

        # --- Average repair cost sliced by group (brand/category) ---
        if re.search(r"average.*(repair cost|cost)", q) and re.search(r"brand", q):
            grp = df.groupby("Brand")["Repair_Cost_USD"].mean().sort_values(ascending=False)
            lines = "\n".join([f"- {b}: ${v:,.2f}" for b, v in grp.items()])
            return f"**Average repair cost by Brand:**\n{lines}"

        if re.search(r"average.*(repair cost|cost)", q) and re.search(r"categor", q):
            grp = df.groupby("Product_Category")["Repair_Cost_USD"].mean().sort_values(ascending=False)
            lines = "\n".join([f"- {c}: ${v:,.2f}" for c, v in grp.items()])
            return f"**Average repair cost by Product Category:**\n{lines}"

        # --- Most common failure modes / problem types ---
        if re.search(r"(most common|top).*(failure mode|problem|issue)", q):
            counts = df["Failure_Mode"].value_counts().head(5)
            lines = "\n".join([f"- {m}: {int(c)} cases" for m, c in counts.items()])
            return f"**Most common failure modes:**\n{lines}"

        # --- Highest / lowest rated products ---
        if re.search(r"(highest|best).*(rat)", q):
            grp = df.groupby("Product_Category")["Customer_Rating"].mean().sort_values(ascending=False)
            top = grp.index[0]
            return f"**{top}** has the highest average customer rating at **{grp.iloc[0]:.2f}/5.0**."

        if re.search(r"(lowest|worst).*(rat)", q):
            grp = df.groupby("Product_Category")["Customer_Rating"].mean().sort_values(ascending=True)
            bottom = grp.index[0]
            return f"**{bottom}** has the lowest average customer rating at **{grp.iloc[0]:.2f}/5.0**."

        # --- Warranty coverage rate ---
        if re.search(r"warranty.*(rate|percent|coverage|%)", q):
            rate = df["Warranty_Covered"].mean() * 100
            return f"**{rate:.1f}%** of records in this dataset are currently under warranty coverage."

        # --- Total records / dataset size ---
        if re.search(r"(how many|total).*(record|row|entr)", q):
            return f"This dataset contains **{len(df):,}** records."

        # --- Total financial risk ---
        if re.search(r"(total).*(cost|risk|financial)", q):
            return f"Total financial exposure from repair costs is **${df['Repair_Cost_USD'].sum():,.2f}**."

    except Exception:
        # Any parsing/aggregation failure silently falls through to the LLM/template path
        return None

    return None  # no local pattern matched


# ----------------------------------------------------------------------
# TEMPLATE FALLBACK (used when no API key is configured and no local match)
# ----------------------------------------------------------------------
def template_fallback_response(question: str) -> str:
    return (
        "I couldn't match that to a direct dataset query, and no AI provider key is "
        "currently configured in **🔑 API Settings**.\n\n"
        "Here's how I can help right now:\n"
        "- Ask about **highest failure rates** by brand or category\n"
        "- Ask for **average repair cost** overall or by group\n"
        "- Ask for the **most common failure modes**\n"
        "- Ask which products have the **highest or lowest ratings**\n"
        "- Ask about the **warranty coverage rate**\n\n"
        "Or add an API key (OpenAI, Gemini, or Claude) in API Settings for open-ended AI answers."
    )


# ----------------------------------------------------------------------
# MULTI-PROVIDER LLM INTEGRATION
# ----------------------------------------------------------------------
def _build_context_prompt(df: pd.DataFrame, question: str) -> str:
    """Compact dataset context so the LLM can reason about it without huge token cost."""
    try:
        summary = (
            f"Dataset has {len(df)} records. Columns: {', '.join(df.columns)}. "
            f"Brands: {', '.join(df['Brand'].unique()[:10])}. "
            f"Categories: {', '.join(df['Product_Category'].unique()[:10])}. "
            f"Avg repair cost: ${df['Repair_Cost_USD'].mean():.2f}. "
            f"Warranty coverage rate: {df['Warranty_Covered'].mean()*100:.1f}%."
        )
    except Exception:
        summary = "Dataset summary unavailable."
    return (
        "You are a data analyst assistant embedded in a product failure & warranty "
        "analytics dashboard. Answer concisely and reference figures when possible.\n\n"
        f"Dataset context: {summary}\n\nUser question: {question}"
    )


def call_openai(api_key: str, prompt: str, model: str = "gpt-4o-mini") -> tuple[bool, str]:
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=500,
        )
        return True, resp.choices[0].message.content.strip()
    except Exception as e:
        return False, f"OpenAI request failed: {e}"


def call_gemini(api_key: str, prompt: str, model: str = "gemini-3.5-flash") -> tuple[bool, str]:
    """
    Google has been retiring/blocking Gemini model IDs on a fast, sometimes-early
    cadence (2.0, then 1.5/1.0, then 2.5 for new keys — all within months of each
    other in 2026). To keep this app working through future churn without needing
    another code fix, we try the requested model first, then fall back through a
    short list of other currently-known-good model IDs before giving up.
    """
    fallback_models = [model, "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-2.5-flash"]
    # De-duplicate while preserving order
    seen = set()
    fallback_models = [m for m in fallback_models if not (m in seen or seen.add(m))]

    last_error = "Unknown error."
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
    except Exception as e:
        return False, f"Gemini request failed: {e}"

    for candidate in fallback_models:
        try:
            gmodel = genai.GenerativeModel(candidate)
            resp = gmodel.generate_content(prompt)
            return True, resp.text.strip()
        except Exception as e:
            last_error = str(e)
            continue  # try the next model in the fallback chain

    return False, (
        f"Gemini request failed on all known model IDs ({', '.join(fallback_models)}). "
        f"Last error: {last_error}. Google may have renamed or retired these models — "
        f"check https://ai.google.dev/gemini-api/docs/models for the current list."
    )


def call_claude(api_key: str, prompt: str, model: str = "claude-haiku-4-5-20251001") -> tuple[bool, str]:
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        resp = client.messages.create(
            model=model,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )
        return True, resp.content[0].text.strip()
    except Exception as e:
        return False, f"Claude request failed: {e}"


def test_connection(provider: str, api_key: str) -> tuple[bool, str]:
    """Lightweight ping to verify an API key works, without crashing the UI on failure."""
    if not api_key or not api_key.strip():
        return False, "No API key provided."
    ping_prompt = "Reply with the single word: OK"
    try:
        if provider == "OpenAI":
            ok, msg = call_openai(api_key, ping_prompt)
        elif provider == "Gemini":
            ok, msg = call_gemini(api_key, ping_prompt)
        elif provider == "Claude":
            ok, msg = call_claude(api_key, ping_prompt)
        else:
            return False, f"Unknown provider: {provider}"
        if ok:
            return True, "Connected successfully."
        return False, msg
    except Exception as e:
        return False, f"Unexpected error testing {provider}: {e}"


def route_query(df: pd.DataFrame, question: str, session_state: dict) -> str:
    """
    Master router for Feature 1:
      1. Try local pattern matching (instant, 100% accurate on structural questions).
      2. If no match, try whichever configured LLM provider has a valid key.
      3. If no provider configured, return a structured template fallback.
    """
    local_answer = answer_locally(df, question)
    if local_answer is not None:
        return f"📊 *(Answered instantly from your dataset)*\n\n{local_answer}"

    prompt = _build_context_prompt(df, question)

    provider_order = [
        ("OpenAI", session_state.get("openai_key", "")),
        ("Gemini", session_state.get("gemini_key", "")),
        ("Claude", session_state.get("claude_key", "")),
    ]

    for provider, key in provider_order:
        if key and key.strip():
            if provider == "OpenAI":
                ok, msg = call_openai(key, prompt)
            elif provider == "Gemini":
                ok, msg = call_gemini(key, prompt)
            else:
                ok, msg = call_claude(key, prompt)
            if ok:
                return f"🤖 *(Answered via {provider})*\n\n{msg}"
            # If this provider failed, try the next configured one rather than giving up.
            continue

    return template_fallback_response(question)