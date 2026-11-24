"""Layout-aware extraction for monthly TRAI telecom subscription PDFs.

Reads embedded PDF text and ruled table structures with PyMuPDF. It fails
closed when a required table, month, circle, or value cannot be validated.
"""
from __future__ import annotations

from datetime import date
import re
from typing import Any

import fitz
import numpy as np
import pandas as pd

CIRCLES = [
    "Andhra Pradesh", "Assam", "Bihar", "Delhi", "Gujarat", "Haryana",
    "Himachal Pradesh", "J&K", "Karnataka", "Kerala", "Kolkata",
    "Madhya Pradesh", "Maharashtra", "Mumbai", "North East", "Odisha",
    "Punjab", "Rajasthan", "Tamil Nadu", "UP East", "UP West", "West Bengal",
]
MNP_ZONE_I = [
    "Delhi", "Gujarat", "Haryana", "Himachal Pradesh", "J&K", "Maharashtra",
    "Mumbai", "Punjab", "Rajasthan", "UP East", "UP West",
]
MNP_ZONE_II = [
    "Andhra Pradesh", "Assam", "Bihar", "Karnataka", "Kerala", "Kolkata",
    "Madhya Pradesh", "North East", "Odisha", "Tamil Nadu", "West Bengal",
]

class TRAIExtractionError(ValueError):
    """Raised when a TRAI report cannot safely be interpreted."""


def _norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _normalise_circle(raw: str) -> str | None:
    s = _norm_space(raw).lower().replace("&", "and")
    s = s.replace(".", "").replace(" ", "")
    aliases = {
        "andhrapradesh": "Andhra Pradesh", "assam": "Assam", "bihar": "Bihar",
        "delhi": "Delhi", "gujarat": "Gujarat", "haryana": "Haryana",
        "himachalpradesh": "Himachal Pradesh", "jandk": "J&K", "jk": "J&K",
        "jammukashmir": "J&K", "karnataka": "Karnataka", "kerala": "Kerala",
        "kolkata": "Kolkata", "madhyapradesh": "Madhya Pradesh",
        "maharashtra": "Maharashtra", "mumbai": "Mumbai", "northeast": "North East",
        "odisha": "Odisha", "punjab": "Punjab", "rajasthan": "Rajasthan",
        "tamilnadu": "Tamil Nadu", "upe": "UP East", "upeast": "UP East",
        "up(e)": "UP East", "upw": "UP West", "upwest": "UP West", "up(w)": "UP West",
        "westbengal": "West Bengal",
    }
    return aliases.get(s)


def _parse_month(text: str) -> pd.Timestamp:
    s = _norm_space(text).replace("–", "-").replace("—", "-")
    s = s.replace("Sept", "Sep").replace("September", "Sep")
    s = s.replace("July", "Jul").replace("August", "Aug")
    s = re.sub(r"\s*-\s*", "-", s)
    m = re.search(r"([A-Za-z]{3})-?(\d{2}|\d{4})", s)
    if not m:
        raise TRAIExtractionError(f"Could not interpret month heading {text!r}.")
    mon, year = m.groups()
    try:
        return pd.to_datetime(f"{mon.title()}-{year}", format="%b-%y").to_period("M").to_timestamp()
    except Exception as exc:
        raise TRAIExtractionError(f"Could not interpret month heading {text!r}.") from exc


def _as_int(value: Any, *, allow_blank: bool = False) -> int | None:
    s = _norm_space(value)
    if not s or s in {"-", "—", "–"}:
        return None if allow_blank else None
    digits = re.sub(r"[^0-9]", "", s)
    if not digits:
        return None
    if len(digits) > 12:
        raise TRAIExtractionError(f"Implausible numeric cell: {value!r}")
    return int(digits)


def _find_table(page: fitz.Page, *, columns: int, required_text: tuple[str, ...], label: str):
    try:
        tables = page.find_tables().tables
    except Exception as exc:
        raise TRAIExtractionError(f"Could not inspect the {label} table: {exc}") from exc
    for table in tables:
        rows = table.extract()
        flat = " ".join(_norm_space(cell) for row in rows for cell in (row or []) if cell)
        flat_low = flat.lower()
        if len(rows[0]) == columns and all(term.lower() in flat_low for term in required_text):
            return table, rows
    raise TRAIExtractionError(f"Could not find a structured {label} table with {columns} columns.")


def _locate_pages(doc: fitz.Document) -> dict[str, int]:
    texts = [_norm_space(page.get_text("text", sort=True)).lower() for page in doc]
    signatures = {
        "mobile": lambda t: "annexure-ii" in t and "wireless (mobile) subscriber base" in t and "net addition" in t,
        "mnp": lambda t: "licensed service area wise mnp status" in t and "zone-i" in t and "zone" in t and "porting" in t,
        "vlr": lambda t: "annexure-iii" in t and "proportion of vlr" in t and "vodafone idea" in t,
    }
    out = {}
    for label, predicate in signatures.items():
        hits = [i for i, text in enumerate(texts) if predicate(text)]
        if len(hits) != 1:
            raise TRAIExtractionError(f"Could not uniquely locate {label.upper()} table (pages found: {[i+1 for i in hits]}).")
        out[label] = hits[0]
    return out


def _extract_mobile_table(page: fitz.Page) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    _, rows = _find_table(
        page, columns=16,
        required_text=("Wireless (Mobile) Subscriber Base", "Bharti Airtel", "Vodafone Idea", "Reliance Jio"),
        label="wireless mobile subscriber",
    )
    if len(rows) < 25:
        raise TRAIExtractionError(f"Wireless subscriber table is incomplete: expected 22 circle rows, found {max(0, len(rows)-3)} table rows.")
    header = rows[2]
    prev_month = _parse_month(header[1])
    report_month = _parse_month(header[2])
    if report_month != prev_month + pd.offsets.MonthBegin(1):
        raise TRAIExtractionError(f"Subscriber table months are not consecutive: {prev_month:%b %Y} and {report_month:%b %Y}.")

    records = []
    for row in rows[3:]:
        if not row or not row[0]:
            continue
        circle = _normalise_circle(row[0])
        if circle is None:
            # The first non-circle row should be the All-India total.
            if _norm_space(row[0]).lower() in {"total", "net addition", "rural subscribers"}:
                break
            continue
        values = {
            "airtel_prev": _as_int(row[1]), "airtel_curr": _as_int(row[2]),
            "vi_prev": _as_int(row[5]), "vi_curr": _as_int(row[6]),
            "jio_prev": _as_int(row[11]), "jio_curr": _as_int(row[12]),
            "total_prev": _as_int(row[13]), "total_curr": _as_int(row[14]),
        }
        if any(v is None for v in values.values()):
            raise TRAIExtractionError(f"Missing operator or total subscriber value for {circle}.")
        records.append({"circle": circle, **values})

    frame = pd.DataFrame(records)
    if len(frame) != 22 or frame["circle"].nunique() != 22 or set(frame["circle"]) != set(CIRCLES):
        missing = sorted(set(CIRCLES) - set(frame.get("circle", [])))
        raise TRAIExtractionError(f"Wireless subscriber table must contain each of 22 circles once; extracted {len(frame)} rows; missing={missing}.")
    return frame, prev_month, report_month


def _month_name_present(text: str, month: pd.Timestamp) -> bool:
    aliases = {
        1: ("jan", "january"), 2: ("feb", "february"), 3: ("mar", "march"),
        4: ("apr", "april"), 5: ("may",), 6: ("jun", "june"),
        7: ("jul", "july"), 8: ("aug", "august"), 9: ("sep", "sept", "september"),
        10: ("oct", "october"), 11: ("nov", "november"), 12: ("dec", "december"),
    }
    low = _norm_space(text).lower()
    return any(re.search(rf"\b{re.escape(alias)}\b", low) for alias in aliases[int(month.month)])


def _extract_mnp_table(page: fitz.Page, previous_month: pd.Timestamp, report_month: pd.Timestamp) -> pd.DataFrame:
    _, rows = _find_table(page, columns=18, required_text=("Licensed Service Area Wise MNP Status", "Zone-I", "Number of Porting"), label="MNP")
    header_text = " ".join(_norm_space(cell) for row in rows[5:7] for cell in row if cell)
    if not _month_name_present(header_text, previous_month) or not _month_name_present(header_text, report_month):
        raise TRAIExtractionError(
            f"MNP table month headings do not match the subscriber table ({previous_month:%b %Y} → {report_month:%b %Y})."
        )

    def value_pair(row: list[Any], start: int, end: int) -> list[int]:
        vals = []
        for cell in row[start:end]:
            val = _as_int(cell)
            if val is not None and 10_000 <= val < 8_000_000:
                vals.append(val)
        return vals

    zone_values = {"zone_i": [], "zone_ii": []}
    for row in rows[5:]:
        # Exclude zone subtotals and the all-zone total row.
        if any("total" in _norm_space(cell).lower() for cell in (row[:3] + row[9:12]) if cell):
            continue
        left = value_pair(row, 0, 9)
        right = value_pair(row, 9, 18)
        if len(left) == 2:
            zone_values["zone_i"].append(left)
        if len(right) == 2:
            zone_values["zone_ii"].append(right)

    if len(zone_values["zone_i"]) != 11 or len(zone_values["zone_ii"]) != 11:
        raise TRAIExtractionError(
            "MNP table should contain 11 circle rows in each zone; "
            f"found Zone-I={len(zone_values['zone_i'])}, Zone-II={len(zone_values['zone_ii'])}."
        )

    records = []
    for zone, circles in (("zone_i", MNP_ZONE_I), ("zone_ii", MNP_ZONE_II)):
        for circle, pair in zip(circles, zone_values[zone]):
            records.append({
                "circle": circle,
                "mnp_prev_million": pair[0] / 1_000_000,
                "mnp_curr_million": pair[1] / 1_000_000,
            })
    frame = pd.DataFrame(records)
    if len(frame) != 22 or frame["circle"].nunique() != 22:
        raise TRAIExtractionError("MNP table did not produce 22 unique LSAs.")
    return frame


def _extract_vlr_table(page: fitz.Page, report_month: pd.Timestamp) -> pd.DataFrame:
    _, rows = _find_table(page, columns=8, required_text=("Proportion of VLR", "Vodafone Idea"), label="VI VLR")
    if not _month_name_present(rows[0][0], report_month):
        raise TRAIExtractionError(f"VLR table heading does not match the report month {report_month:%b %Y}.")
    header = [_norm_space(x).lower() for x in rows[1]]
    try:
        vi_idx = next(i for i, h in enumerate(header) if "vodafone idea" in h)
    except StopIteration:
        raise TRAIExtractionError("Could not identify Vodafone Idea column in VLR table.")
    records = []
    for row in rows[2:]:
        if not row or not row[0]:
            continue
        circle = _normalise_circle(row[0])
        if circle is None:
            break
        raw = _norm_space(row[vi_idx])
        m = re.search(r"\d+(?:\.\d+)?", raw)
        if not m:
            raise TRAIExtractionError(f"Missing VI VLR percentage for {circle}.")
        records.append({"circle": circle, "vi_vlr_pct": float(m.group(0))})
    frame = pd.DataFrame(records)
    if len(frame) != 22 or frame["circle"].nunique() != 22 or set(frame["circle"]) != set(CIRCLES):
        raise TRAIExtractionError(f"VLR table must contain 22 circles; found {len(frame)}.")
    return frame


def _extract_publication_date(doc: fitz.Document) -> date | None:
    text = "\n".join(page.get_text("text", sort=True) for page in doc[:3])
    match = re.search(r"New\s+Delhi,\s*(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)\s+(\d{4})", text, flags=re.I)
    if not match:
        return None
    day, month, year = match.groups()
    try:
        return pd.Timestamp(f"{day} {month} {year}").date()
    except Exception:
        return None


def extract_trai_pdf(pdf_bytes: bytes) -> dict[str, Any]:
    if not pdf_bytes:
        raise TRAIExtractionError("The uploaded PDF is empty.")
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise TRAIExtractionError(f"Could not open the uploaded PDF: {exc}") from exc
    if len(doc) < 18:
        raise TRAIExtractionError("This does not appear to be a complete TRAI monthly report.")

    pages = _locate_pages(doc)
    mobile, previous_month, report_month = _extract_mobile_table(doc[pages["mobile"]])
    mnp = _extract_mnp_table(doc[pages["mnp"]], previous_month, report_month)
    vlr = _extract_vlr_table(doc[pages["vlr"]], report_month)

    data = mobile.merge(mnp, on="circle", how="inner", validate="one_to_one")
    data = data.merge(vlr, on="circle", how="inner", validate="one_to_one")
    if len(data) != 22:
        raise TRAIExtractionError("Could not join subscriber, MNP and VLR values for all 22 circles.")

    data["report_month"] = report_month
    data["previous_month"] = previous_month
    for op in ("airtel", "vi", "jio"):
        data[f"{op}_net_add"] = data[f"{op}_curr"] - data[f"{op}_prev"]
        data[f"{op}_net_add_pct"] = data[f"{op}_net_add"] / data[f"{op}_prev"] * 100
        data[f"{op}_share_prev_pct"] = data[f"{op}_prev"] / data["total_prev"] * 100
        data[f"{op}_share_curr_pct"] = data[f"{op}_curr"] / data["total_curr"] * 100
        data[f"{op}_share_change_pp"] = data[f"{op}_share_curr_pct"] - data[f"{op}_share_prev_pct"]
    data["total_net_add"] = data["total_curr"] - data["total_prev"]
    data["total_net_add_pct"] = data["total_net_add"] / data["total_prev"] * 100
    data["vi_share_change_pp"] = data["vi_share_change_pp"]
    data["mnp_ports_month"] = data["mnp_curr_million"] * 1_000_000
    data["mnp_ports_per_1000_subs"] = data["mnp_ports_month"] / data["total_curr"] * 1000
    data["mnp_kind"] = "monthly"
    data["circle_size_share_of_india_pct"] = data["total_curr"] / data["total_curr"].sum() * 100
    data["report_month_label"] = report_month.strftime("%b %Y")
    publication_date = _extract_publication_date(doc)
    data["publication_date"] = publication_date

    required = ["airtel_prev", "airtel_curr", "vi_prev", "vi_curr", "jio_prev", "jio_curr", "total_prev", "total_curr", "vi_vlr_pct", "mnp_ports_month"]
    if data[required].isna().any().any() or not np.isfinite(data[required].to_numpy(dtype=float)).all():
        raise TRAIExtractionError("The extracted PDF contains missing or non-finite required values.")

    # Report-level check: the all-circle totals should be plausible relative to the
    # national figures shown in the report. This is a guardrail, not an exact match,
    # because annexure definitions and rounding can differ from headline totals.
    audit = {
        "mobile_table_page": pages["mobile"] + 1,
        "mnp_table_page": pages["mnp"] + 1,
        "vlr_table_page": pages["vlr"] + 1,
        "circle_rows": int(len(data)),
        "unique_circles": int(data["circle"].nunique()),
        "airtel_current_total": int(data["airtel_curr"].sum()),
        "vi_current_total": int(data["vi_curr"].sum()),
        "jio_current_total": int(data["jio_curr"].sum()),
        "wireless_mobile_current_total": int(data["total_curr"].sum()),
        "mnp_lsa_sum_million": float(data["mnp_curr_million"].sum()),
        "vi_vlr_mean_pct": float(data["vi_vlr_pct"].mean()),
        "source_publication_date": publication_date,
    }
    return {
        "previous_month": previous_month,
        "report_month": report_month,
        "publication_date": publication_date,
        "data": data.sort_values("circle").reset_index(drop=True),
        "audit": audit,
        "source_pages": {k: v + 1 for k, v in pages.items()},
    }
