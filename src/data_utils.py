"""
data_utils.py
--------------
Data ingestion, sanitization, and executive PDF report generation for the
AI Product Failure & Warranty Analytics Platform.

Every public function is defensive: it never raises an uncaught exception
back to the Streamlit layer. Bad input degrades gracefully (NaN, defaults,
or skipped rows) rather than crashing the app.
"""

from __future__ import annotations

import io
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

# reportlab is used for the zero-crash PDF export engine (Feature 4)
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
)

REQUIRED_COLUMNS = [
    "Failure_ID", "Brand", "Product_Category", "Usage_Age_Months",
    "Failure_Mode", "Repair_Cost_USD", "Customer_Rating", "Warranty_Status",
]

# ----------------------------------------------------------------------
# Warranty status normalization map
# ----------------------------------------------------------------------
_WARRANTY_TRUE_TOKENS = {"yes", "under warranty", "covered", "true", "1", "y"}
_WARRANTY_FALSE_TOKENS = {"no", "expired", "voided", "void", "false", "0", "n"}


def _normalize_warranty_value(value) -> int | None:
    """Map a single messy Warranty_Status value to a binary flag (1/0) or None if unknown."""
    try:
        if pd.isna(value):
            return None
        # Booleans and numerics
        if isinstance(value, bool):
            return 1 if value else 0
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value in (0, 1):
                return int(value)
            return None
        text = str(value).strip().lower()
        if text in _WARRANTY_TRUE_TOKENS:
            return 1
        if text in _WARRANTY_FALSE_TOKENS:
            return 0
        return None
    except Exception:
        return None


def load_dataframe(uploaded_file) -> tuple[pd.DataFrame | None, str]:
    """
    Attempt to read an uploaded CSV/Excel file into a DataFrame.
    Returns (dataframe_or_None, message).
    Never raises — any failure is captured and reported as a message string.
    """
    if uploaded_file is None:
        return None, "No file provided."
    try:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded_file)
        else:
            return None, f"Unsupported file type: {name}. Please upload a CSV or Excel file."
        if df.empty:
            return None, "Uploaded file contains no rows."
        return df, f"Loaded {len(df)} rows from {uploaded_file.name}."
    except Exception as e:
        return None, f"Failed to read file: {e}"


def load_sample_dataset(path: str = "data/sample_dataset.csv") -> pd.DataFrame:
    """Fallback loader for the bundled synthetic dataset."""
    try:
        return pd.read_csv(path)
    except Exception:
        # Absolute last resort: build a tiny in-memory dataset so the app never crashes.
        return pd.DataFrame({
            "Failure_ID": [f"FAIL-{i:05d}" for i in range(1, 21)],
            "Brand": np.random.choice(["Apple", "Samsung", "Sony", "Dell"], 20),
            "Product_Category": np.random.choice(["Smartphone", "Laptop", "Tablet"], 20),
            "Usage_Age_Months": np.random.randint(1, 40, 20),
            "Failure_Mode": np.random.choice(["Battery Degradation", "Screen Damage", "Overheating"], 20),
            "Repair_Cost_USD": np.round(np.random.uniform(20, 400, 20), 2),
            "Customer_Rating": np.round(np.random.uniform(1, 5, 20), 1),
            "Warranty_Status": np.random.choice(["Yes", "No"], 20),
        })


def sanitize_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Core sanitization engine. Applies:
      - Column presence check / soft column creation for missing expected columns
      - Warranty_Status -> Warranty_Covered (1/0) + Warranty_Label (readable tag)
      - Missing Failure_ID generation (fallback sequential IDs)
      - Numeric coercion + median imputation for Repair_Cost_USD and Customer_Rating
      - Safe type coercion for Usage_Age_Months

    Returns (clean_df, list_of_notes) where notes describe what was repaired,
    useful for a transparency panel in the UI.
    """
    notes: list[str] = []
    df = raw_df.copy()

    # Ensure all expected columns exist; create empty ones if missing so downstream
    # code never KeyErrors.
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
            notes.append(f"Column '{col}' was missing and has been created as empty.")

    # --- Failure_ID repair ---
    missing_id_mask = df["Failure_ID"].isna() | (df["Failure_ID"].astype(str).str.strip() == "")
    n_missing_ids = int(missing_id_mask.sum())
    if n_missing_ids > 0:
        fallback_ids = [f"AUTO-{i:06d}" for i in range(1, n_missing_ids + 1)]
        df.loc[missing_id_mask, "Failure_ID"] = fallback_ids
        notes.append(f"Generated {n_missing_ids} fallback Failure_ID values for missing entries.")

    # --- Warranty_Status normalization ---
    df["Warranty_Covered"] = df["Warranty_Status"].apply(_normalize_warranty_value)
    n_unknown_warranty = int(df["Warranty_Covered"].isna().sum())
    if n_unknown_warranty > 0:
        # Default unknown/unparseable values to "Expired" (0) — conservative assumption,
        # clearly disclosed to the user.
        df["Warranty_Covered"] = df["Warranty_Covered"].fillna(0)
        notes.append(
            f"{n_unknown_warranty} Warranty_Status values were unrecognized and defaulted to 'Expired'."
        )
    df["Warranty_Covered"] = df["Warranty_Covered"].astype(int)
    df["Warranty_Label"] = df["Warranty_Covered"].map({1: "Under Warranty", 0: "Expired/Void"})

    # --- Numeric coercion + median imputation ---
    for col in ["Repair_Cost_USD", "Customer_Rating", "Usage_Age_Months"]:
        original = df[col]
        coerced = pd.to_numeric(original, errors="coerce")
        n_bad = int(coerced.isna().sum() - original.isna().sum()) if original.isna().sum() else int(coerced.isna().sum())
        n_missing_before = int(coerced.isna().sum())
        if n_missing_before > 0:
            median_val = coerced.median()
            if pd.isna(median_val):
                median_val = 0.0
            coerced = coerced.fillna(median_val)
            notes.append(
                f"Imputed {n_missing_before} missing/invalid '{col}' values with the median ({median_val:.2f})."
            )
        df[col] = coerced

    # Clip nonsensical negative values
    for col in ["Repair_Cost_USD", "Usage_Age_Months"]:
        neg_mask = df[col] < 0
        if neg_mask.any():
            df.loc[neg_mask, col] = df[col].median()
            notes.append(f"Corrected {int(neg_mask.sum())} negative values in '{col}'.")

    # Clip rating to plausible 1-5 scale
    out_of_range = (df["Customer_Rating"] < 1) | (df["Customer_Rating"] > 5)
    if out_of_range.any():
        df.loc[out_of_range, "Customer_Rating"] = df["Customer_Rating"].clip(1, 5)
        notes.append(f"Clipped {int(out_of_range.sum())} out-of-range Customer_Rating values to a 1-5 scale.")

    # --- Categorical safety net ---
    for col in ["Brand", "Product_Category", "Failure_Mode"]:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df.loc[df[col] == "", col] = "Unknown"

    if not notes:
        notes.append("Dataset was already clean — no repairs were necessary.")

    return df, notes


def dataset_summary(df: pd.DataFrame) -> dict:
    """Compute headline KPI figures used across the Executive Overview and PDF report."""
    try:
        total_records = len(df)
        total_cost = float(df["Repair_Cost_USD"].sum())
        avg_cost = float(df["Repair_Cost_USD"].mean()) if total_records else 0.0
        avg_rating = float(df["Customer_Rating"].mean()) if total_records else 0.0
        warranty_ratio = float(df["Warranty_Covered"].mean() * 100) if total_records else 0.0
        top_category = (
            df["Product_Category"].value_counts().idxmax() if total_records else "N/A"
        )
        top_failure_mode = (
            df["Failure_Mode"].value_counts().idxmax() if total_records else "N/A"
        )
        return {
            "total_records": total_records,
            "total_cost": total_cost,
            "avg_cost": avg_cost,
            "avg_rating": avg_rating,
            "warranty_ratio": warranty_ratio,
            "top_category": top_category,
            "top_failure_mode": top_failure_mode,
        }
    except Exception:
        return {
            "total_records": 0, "total_cost": 0.0, "avg_cost": 0.0, "avg_rating": 0.0,
            "warranty_ratio": 0.0, "top_category": "N/A", "top_failure_mode": "N/A",
        }


def generate_executive_pdf(df: pd.DataFrame) -> bytes:
    """
    Build a single-page executive summary PDF using reportlab.
    Wrapped end-to-end in a try/except so a malformed dataset can never crash
    the download button — a minimal fallback PDF is returned instead.
    """
    buffer = io.BytesIO()
    try:
        summary = dataset_summary(df)
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "TitleStyle", parent=styles["Title"], textColor=colors.HexColor("#1E222D"),
            fontSize=20, spaceAfter=6,
        )
        subtitle_style = ParagraphStyle(
            "Subtitle", parent=styles["Normal"], textColor=colors.HexColor("#6366F1"),
            fontSize=11, spaceAfter=14,
        )
        section_style = ParagraphStyle(
            "Section", parent=styles["Heading2"], textColor=colors.HexColor("#0E1117"),
            spaceBefore=14, spaceAfter=8,
        )
        body_style = styles["BodyText"]

        doc = SimpleDocTemplate(
            buffer, pagesize=letter,
            topMargin=0.6 * inch, bottomMargin=0.6 * inch,
            leftMargin=0.7 * inch, rightMargin=0.7 * inch,
        )
        elements = []
        elements.append(Paragraph("AI Product Failure & Warranty Analytics", title_style))
        elements.append(Paragraph(
            f"Executive Summary Report &bull; Generated {datetime.now().strftime('%B %d, %Y %H:%M')}",
            subtitle_style,
        ))
        elements.append(HRFlowable(width="100%", color=colors.HexColor("#00D4FF"), thickness=1.2))
        elements.append(Spacer(1, 14))

        elements.append(Paragraph("Key Performance Indicators", section_style))
        kpi_data = [
            ["Metric", "Value"],
            ["Total Records Analyzed", f"{summary['total_records']:,}"],
            ["Total Financial Risk (Repair Cost)", f"${summary['total_cost']:,.2f}"],
            ["Average Repair Cost", f"${summary['avg_cost']:,.2f}"],
            ["Average Customer Rating", f"{summary['avg_rating']:.2f} / 5.0"],
            ["Warranty Coverage Rate", f"{summary['warranty_ratio']:.1f}%"],
            ["Top Failing Product Category", summary["top_category"]],
            ["Most Common Failure Mode", summary["top_failure_mode"]],
        ]
        kpi_table = Table(kpi_data, colWidths=[3.2 * inch, 3.0 * inch])
        kpi_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E222D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F6FA")]),
            ("FONTSIZE", (0, 0), (-1, -1), 9.5),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        elements.append(kpi_table)
        elements.append(Spacer(1, 18))

        elements.append(Paragraph("Strategic Takeaways", section_style))
        takeaways = [
            f"Focus quality engineering resources on '{summary['top_category']}' — "
            "it accounts for the largest share of reported failures in this dataset.",
            f"'{summary['top_failure_mode']}' is the leading failure mechanism; consider a "
            "root-cause engineering review or supplier audit for this component class.",
            f"Warranty coverage stands at {summary['warranty_ratio']:.1f}%. If this trends low, "
            "review claim-approval friction and communicate warranty terms more clearly at point of sale.",
            f"Total exposed repair cost of ${summary['total_cost']:,.2f} represents the current "
            "financial footprint of tracked failures — use this as a baseline for cost-reduction initiatives.",
        ]
        for t in takeaways:
            elements.append(Paragraph(f"&bull; {t}", body_style))
            elements.append(Spacer(1, 6))

        elements.append(Spacer(1, 16))
        elements.append(HRFlowable(width="100%", color=colors.HexColor("#CCCCCC"), thickness=0.6))
        elements.append(Paragraph(
            "Generated automatically by the AI Product Failure & Warranty Analytics Platform.",
            ParagraphStyle("Footer", parent=styles["Normal"], fontSize=8, textColor=colors.grey, spaceBefore=6),
        ))

        doc.build(elements)
        buffer.seek(0)
        return buffer.getvalue()

    except Exception:
        # Zero-crash fallback: minimal valid PDF with the error trace suppressed from the user.
        try:
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(buffer, pagesize=letter)
            styles = getSampleStyleSheet()
            doc.build([
                Paragraph("AI Product Failure & Warranty Analytics — Report", styles["Title"]),
                Paragraph("A minimal report was generated because the full report "
                          "could not be built from the current dataset state.", styles["BodyText"]),
            ])
            buffer.seek(0)
            return buffer.getvalue()
        except Exception:
            # Absolute last resort — return empty bytes rather than raising.
            return b""
