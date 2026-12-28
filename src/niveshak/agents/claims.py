# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

"""Rule-based verification of directional claims in LLM text against computed technical facts.

The numeric guard catches invented figures; this catches wrong *directions* (e.g. calling a falling
200-DMA "rising"), the error type seen in the TradingAgents head-to-head."""

from __future__ import annotations

import re

_MA = r"\b(50|200)\s?-?\s?(?:day|dma|sma)\b"
_NEG = re.compile(r"\b(not|no longer|yet to|isn't|hasn't|without|fails? to|never)\b(?:\W+\w+){0,3}\W*$", re.I)
_UP = {"rising", "upward-sloping", "turned up", "turning up", "sloping up"}
_DIR_BEFORE = re.compile(rf"\b(rising|falling|declining|upward-sloping|downward-sloping)\s+(?:[\w-]+\s+){{0,3}}?{_MA}", re.I)
_DIR_AFTER = re.compile(rf"{_MA}[^.;]{{0,30}}?\b(?:is|was|has been|remains|still|now)?\s*"
                        rf"(rising|falling|declining|turned up|turning up|sloping up|sloping down)\b", re.I)
_LEVEL = re.compile(rf"\b(above|below)\s+(?:(?:its|the|both|a|rising|falling|declining|flat|key|major|supplied)\s+){{0,3}}"
                    rf"(?:50-?\s+and\s+)?{_MA}", re.I)
_STAGE = re.compile(r"\b(?:is|in|remains|entered|enters|now)\s+(?:a\s+|an\s+|the\s+)?(?:early\s+)?stage\s?([1-4])\b", re.I)
# Statements about the index/sector, or conditional/plan language, are not claims about the stock's current state.
_OTHER_SUBJECT = re.compile(r"\b(nifty|index|sector|market regime|benchmark|peers?)\b", re.I)
_CONDITIONAL = re.compile(r"\b(would|if|unless|until|once|after|wait(?:ing)? for|could|may|might|whether|trigger|"
                          r"stop|invalidat\w*|reclaim\w*|returns? to|upgrade|downgrade|treat|watch|monitor|risk signal|"
                          r"a (?:move|close|break|fall|drop) (?:above|below))\b", re.I)
# P/E vs the company's own history: "13th percentile" is cheap; calling it a valuation concern inverts the fact.
# Split on sentence-level contrast boundaries (not bare commas, which break parentheticals like "P/E, at 13th pct, is rich").
_CLAUSE = re.compile(r"[;:]|\b(?:while|but|although|whereas|though|yet|however)\b", re.I)
_OWN_HIST = re.compile(r"\b(percentile|own (?:five|5|ten|10)[- ]year|own history|historical|its history|own range)\b", re.I)
_PE_TERM = re.compile(r"\b(p/?e|valuation|multiple|price[- ]to[- ]earnings)\b", re.I)
_RICH = re.compile(r"\b(expensive|rich(?:ly)?|premium|stretched|elevated|concern\w*|demanding|overvalued|high end)\b", re.I)
_CHEAP = re.compile(r"\b(cheap|inexpensive|discount(?:ed)?|undervalued|attractive|low end|bargain)\b", re.I)
_PEER_REL = re.compile(r"\b(?:peer|relative|sector)\s+(?:discount|premium)\b|\b(?:discount|premium)\s+(?:to|versus|vs\.?|against)"
                       r"\s+(?:its\s+|the\s+)?(?:peers?|sector|industry)\b", re.I)
_DCF_PHRASE = re.compile(r"\b(?:reverse[- ]?dcf|dcf)\b[^.;]{0,60}?\b(demanding|expensive|rich|stretched|elevated|overvalued)\b",
                         re.I)
_RS = re.compile(r"\b(outperform\w*|underperform\w*)\b[^.;]{0,30}\b(nifty|benchmark|broader market|the market|index)\b", re.I)
_SECTOR_SUBJ = re.compile(
    r"\b(sector|industry|peers?|index|capital goods|financial services|information technology|healthcare|pharma|"
    r"automobile|auto|fmcg|consumer|metals|mining|realty|real estate|power|oil|gas|energy|telecom\w*|construction|"
    r"chemicals|textiles|services|banking|banks)\b|\bIT\b",
)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;!?])\s+|\n+", text) if s.strip()]


def _negated(sentence: str, start: int) -> bool:
    return bool(_NEG.search(sentence[max(0, start - 40) : start]))


def check_facts(facts: dict) -> dict:
    """Metrics the contradiction checker needs: technical metrics, P/E percentile, and industry name."""
    tm = dict(facts["technical"].metrics)
    tm["pe_percentile_5y"] = facts["fundamental"].metrics.get("pe_percentile_5y") if "fundamental" in facts else None
    tm["industry"] = facts["macro_news"].metrics.get("industry") if "macro_news" in facts else None
    return tm


def contradictions(texts: list[str], tm: dict) -> list[str]:
    """Return human-readable contradictions between ``texts`` and technical/valuation metrics ``tm``."""
    price, slope, stage, mrs = tm.get("price"), tm.get("sma200_slope_pct_month"), tm.get("trend_stage"), tm.get("mansfield_rs")
    level = {"50": tm.get("sma50"), "200": tm.get("sma200")}
    pe_pct = tm.get("pe_percentile_5y")
    industry = (tm.get("industry") or "").strip()
    out: list[str] = []
    for text in texts:
        for s in _sentences(text):
            quote = s[:160]
            if _CONDITIONAL.search(s):
                continue
            about_other = bool(_OTHER_SUBJECT.search(s))
            for m in _LEVEL.finditer(s):
                ma = level.get(m.group(2))
                # "the 200-day SMA remains below the 50-day" compares two averages, not the price
                head = s[: m.start()]
                ma_subject = re.search(_MA, head, re.I) and not re.search(r"\b(price|close|stock|shares?)\b", head, re.I)
                if about_other or ma_subject or price is None or ma is None or _negated(s, m.start()):
                    continue
                if (m.group(1).lower() == "above") != (price > ma):
                    out.append(f"'{quote}': price {price} is {'above' if price > ma else 'below'} the {m.group(2)}-DMA {ma}")
            if slope is not None and not about_other:
                found = [(m.group(1), m.group(2), m.start()) for m in _DIR_BEFORE.finditer(s)]
                found += [(m.group(2), m.group(1), m.start(2)) for m in _DIR_AFTER.finditer(s)]
                # "rising 50- and 200-day averages": the direction word applies to both averages
                found += [(m.group(1), "200", m.start()) for m in re.finditer(
                    r"\b(rising|falling|declining)\s+50\s?-?\s?(?:day|dma|sma)?\s+and\s+200\s?-?\s?(?:day|dma|sma)\b", s, re.I)]
                for word, which, pos in found:
                    if which != "200" or _negated(s, pos):
                        continue
                    up = word.lower() in _UP
                    if up and slope <= 0:
                        out.append(f"'{quote}': the 200-DMA is not rising (slope {slope}%/month)")
                    elif not up and slope > 0:
                        out.append(f"'{quote}': the 200-DMA is rising (slope +{slope}%/month)")
            if stage and not about_other:
                claimed = {int(g) for g in _STAGE.findall(s)}
                if claimed and stage not in claimed and not re.search(r"stage\s?\d\s?(->|→|to)", s, re.I):
                    out.append(f"'{quote}': trend stage is {stage}")
            if mrs is not None:
                for m in _RS.finditer(s):
                    prefix = s[max(0, m.start() - 60) : m.start()]
                    is_sector_subj = bool(
                        _SECTOR_SUBJ.search(prefix)
                        or (industry and industry.lower() in prefix.lower())
                        or re.search(r"\b(?:sector|industry|peers?)\b", prefix, re.I)
                    )
                    if _negated(s, m.start()) or is_sector_subj:
                        continue
                    if m.group(1).lower().startswith("out") != (mrs > 0):
                        out.append(f"'{quote}': Mansfield RS vs Nifty 500 is {mrs:+}")
            if pe_pct is not None:
                for clause in _CLAUSE.split(s):
                    if not (clause and _OWN_HIST.search(clause) and _PE_TERM.search(clause)):
                        continue
                    if re.search(r"\b(peers?|sector|dcf|implied|reverse)\b", clause, re.I) and not re.search(
                        r"\bpercentile|historical\b", clause, re.I
                    ):
                        continue
                    cleaned = _DCF_PHRASE.sub(" ", _PEER_REL.sub(" ", clause))
                    rich, cheap = _RICH.search(cleaned), _CHEAP.search(cleaned)
                    if rich and pe_pct < 35 and not _negated(cleaned, rich.start()) and not cheap:
                        out.append(f"'{quote}': P/E is at the {pe_pct:.0f}th percentile of its own history (cheap, not rich)")
                    elif cheap and pe_pct > 65 and not _negated(cleaned, cheap.start()) and not rich:
                        out.append(f"'{quote}': P/E is at the {pe_pct:.0f}th percentile of its own history (rich, not cheap)")
    return list(dict.fromkeys(out))
