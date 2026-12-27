"""
Screener — orchestrates the full pipeline for one or all tickers.

Pipeline per ticker:
  1. Load annual financials + market data from DB
  2. Apply manual overrides
  3. Run normalizer
  4. Run quality score
  5. Run valuation
  6. Determine signal
  7. Persist calculated scores to DB
  8. Return result dict ready for the dashboard
"""

import logging
import time
from datetime import datetime
from typing import Optional

from . import db
from . import data_quality
from . import dubbelingen
from . import exit_regels
from . import groei_profiel
from . import moat_profile
from .normalizer import normalize_all, historical_median_multiple
from .quality_score import quality_score as calc_quality
from .valuation import combined_fair_value, implied_growth_pct

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Signal logic
# ---------------------------------------------------------------------------

def determine_signal(
    price: float,
    combined_fv: float,
    quality: float,
    config: dict,
) -> dict:
    """
    Returns {"signal": str, "margin_of_safety": float, "price_vs_fv_pct": float}
    Price en combined_fv in dezelfde native currency.
    """
    sig_cfg  = config.get("signals", {})
    strong_buy_pct     = sig_cfg.get("strong_buy_pct", 60) / 100.0
    buy_pct            = sig_cfg.get("buy_pct",        75) / 100.0
    hold_upper_pct     = sig_cfg.get("hold_upper_pct", 115) / 100.0
    sell_pct           = sig_cfg.get("sell_pct",       130) / 100.0
    sell_pct_compounder = sig_cfg.get("sell_pct_high_quality", 175) / 100.0
    min_quality        = config.get("screening", {}).get("min_quality_score", 7)

    price_vs_fv = price / combined_fv             # < 1 = undervalued
    mos = (1 - price_vs_fv) * 100                 # positive = discount, negative = premium

    # Compounders (quality ≥ 9) krijgen hogere SELL-drempel: ze mogen meer
    # boven de FV noteren omdat ze hun waardering blijven ingroeien.
    effective_sell_pct = sell_pct_compounder if quality >= 9 else sell_pct

    # SELL betekent hier uitsluitend "te duur ten opzichte van de fair value".
    #
    # Eerder stond hier `if quality < sell_quality_floor: signal = "SELL"`, waardoor
    # elk aandeel met een kwaliteitsscore onder de zes een verkoopsignaal kreeg —
    # ongeacht de prijs. Dat gold voor 72,5% van de portefeuille en verklaarde vrijwel
    # de hele scheve verdeling. Umicore noteerde onder zijn eigen fair value en stond
    # tóch op SELL: een kwaliteitsoordeel met een waarderingsetiket erop.
    #
    # Kwaliteit blijft wél bepalen of iets een KOOPsignaal mag heten — een koopadvies
    # op een zwak bedrijf is niets waard. Een goedkoop maar middelmatig bedrijf komt nu
    # in HOLD terecht: niet te duur, maar ook geen kandidaat om jaren vast te houden.
    if quality >= 8 and price_vs_fv <= strong_buy_pct:
        signal = "STRONG BUY"
    elif quality >= min_quality and price_vs_fv <= buy_pct:
        signal = "BUY"
    elif price_vs_fv <= hold_upper_pct:
        signal = "HOLD"
    elif price_vs_fv > effective_sell_pct:
        signal = "SELL"
    else:
        signal = "HOLD"   # boven hold_upper maar onder sell-drempel: cautious hold

    return {
        "signal":          signal,
        "margin_of_safety": round(mos, 1),
        "price_vs_fv_pct": round(price_vs_fv * 100, 1),
    }


# ---------------------------------------------------------------------------
# Helper calculations
# ---------------------------------------------------------------------------

def _relative_pct(current, median) -> Optional[float]:
    """Return % deviation of current from median. Negative = cheaper than history."""
    if current is None or median is None or median == 0:
        return None
    return round((current - median) / abs(median) * 100, 1)


def _calc_hist_relative(hist_mult: list[dict], market_data: dict, iqr_mult: float) -> dict:
    """Compare current EV/EBITDA, P/E, P/B to own historical medians."""
    med_eveb = historical_median_multiple(hist_mult, "ev_ebitda", iqr_mult)
    med_pe   = historical_median_multiple(hist_mult, "pe_ratio",  iqr_mult)
    med_pb   = historical_median_multiple(hist_mult, "pb_ratio",  iqr_mult)

    import math

    def _finite(v):
        """Vervang Infinity/NaN door None — browsers kunnen dit niet parsen als JSON."""
        return None if (v is not None and isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v

    mkt = market_data or {}
    curr_eveb = _finite(mkt.get("ev_ebitda_ttm"))
    curr_pe   = _finite(mkt.get("pe_ttm"))
    curr_pb   = _finite(mkt.get("pb_ratio"))

    return {
        "ev_ebitda_pct":     _relative_pct(curr_eveb, med_eveb),
        "pe_pct":            _relative_pct(curr_pe,   med_pe),
        "pb_pct":            _relative_pct(curr_pb,   med_pb),
        "median_ev_ebitda":  med_eveb,
        "median_pe":         med_pe,
        "median_pb":         med_pb,
        "current_ev_ebitda": curr_eveb,
        "current_pe":        curr_pe,
        "current_pb":        curr_pb,
        "years_available":   len(hist_mult),
    }


def _calc_eigen_ankers(hist_mult: list[dict], jaarrijen: list[dict], iqr_mult: float) -> dict:
    """Wat het aandeel waard is als de markt weer zijn eigen gebruikelijke prijs betaalt.

    Twee bedragen per aandeel, in de valuta van de koers:
      waarde_pe        = eigen mediane K/W x winst per aandeel van het laatste boekjaar
      waarde_ev_ebitda = (eigen mediane EV/EBITDA x EBITDA + nettokas) / aandelen

    Waarom niet `ev_ebitda_pct` uit `_calc_hist_relative`: die zet de lopende
    EV/EBITDA van Yahoo tegen een historie die wij uit de jaarcijfers rekenen, en
    dat zijn twee definities. Bij Moncler gaf Yahoo 10,8 waar de jaarcijfers 7,6
    geven (27 december 2026), en bij een notering in een andere valuta dan de
    rapportage deelt Yahoo de ene munt door de andere. Hier komen mediaan en
    grondslag uit dezelfde bron.

    Een bedrag en geen percentage, zodat de lezer het tegen de verse koers kan
    zetten; de koers verandert elke avond, dit alleen bij nieuwe jaarcijfers.

    Ontbreekt een gegeven, dan is het anker None. Een ontbrekende nettokas telt
    dus niet als nul: dat zou schuld wegpoetsen.
    """
    rij = jaarrijen[0] if jaarrijen else {}
    uit: dict = {"waarde_pe": None, "waarde_ev_ebitda": None}

    med_pe = historical_median_multiple(hist_mult, "pe_ratio", iqr_mult)
    wpa = rij.get("eps_diluted")
    if med_pe and wpa and wpa > 0:
        uit["waarde_pe"] = round(med_pe * wpa, 4)

    med_ev = historical_median_multiple(hist_mult, "ev_ebitda", iqr_mult)
    ebitda, nettokas = rij.get("ebitda"), rij.get("net_cash")
    aandelen = rij.get("shares_outstanding")
    if med_ev and ebitda and ebitda > 0 and nettokas is not None and aandelen and aandelen > 0:
        waarde = (med_ev * ebitda + nettokas) / aandelen
        if waarde > 0:
            uit["waarde_ev_ebitda"] = round(waarde, 4)
    return uit


def _calc_accruals(rows: list[dict]) -> Optional[float]:
    """
    Accruals ratio = (net_income - operating_cf) / total_assets.
    Averaged over up to 5 most recent years. Returned as percentage.
    Negative = earnings backed by real cash (good). Positive = accrual-based earnings (warning).
    """
    ratios = []
    for row in rows[:5]:  # rows already sorted desc; max 5
        ni  = row.get("net_income")
        ocf = row.get("operating_cf")
        ta  = row.get("total_assets")
        if ni is not None and ocf is not None and ta and ta != 0:
            ratios.append((ni - ocf) / ta)
    if not ratios:
        return None
    return round(sum(ratios) / len(ratios) * 100, 2)


# Een ticker die afgekeurd wordt of geen cijfers heeft moet ook een oud groeioordeel
# kwijtraken; `upsert_scores` schrijft alleen wat meegegeven wordt.
_GROEI_GRIJS = {"groei_niveau": "grijs", "groei_score": None, "groei_profiel": None,
                # Hetzelfde geldt voor het moat-oordeel: zonder bruikbare cijfers
                # hoort er geen oud groen te blijven staan.
                "moat_niveau": "grijs", "moat_roic_mediaan": None}


_DUBBEL_KAART: dict = {"tot": 0.0, "kaart": {}}
_DUBBEL_TTL_S = 3600


def dubbel_soort_van(ticker: str) -> Optional[str]:
    """'aandelenklasse' als de ticker een tweede klasse van een bedrijf is, anders None.

    Verwatering is bij een klasse niet te meten (het aantal aandelen telt maar één
    klasse). De kaart wordt per uur ververst: `dubbelingen.vind` kijkt naar het
    hele universum en hoort niet per ticker te draaien.
    """
    nu = time.monotonic()
    if nu > _DUBBEL_KAART["tot"]:
        try:
            _DUBBEL_KAART["kaart"] = dubbelingen.vind(db.get_all_stocks())
        except Exception:
            log.exception("Dubbelingen bepalen mislukt; groeiprofiel zonder klassecontrole")
            _DUBBEL_KAART["kaart"] = {}
        _DUBBEL_KAART["tot"] = nu + _DUBBEL_TTL_S
    return (_DUBBEL_KAART["kaart"].get(ticker) or {}).get("dubbel_soort")


def _omzetvenster(annual_rows: list[dict], years: int = 3) -> list[dict]:
    """De jaarrijen waarover de omzetgroei loopt: de laatste `years`+1 met omzet.

    Apart, zodat de groei en de breukcontrole over precies dezelfde jaren gaan.
    Een definitiewissel van vóór het venster doet voor de groei niet ter zake.
    """
    rijen = [r for r in annual_rows
             if r.get("fiscal_year") and r.get("revenue") and r["revenue"] > 0]
    rijen.sort(key=lambda r: r["fiscal_year"])
    return rijen[-(years + 1):]


def _calc_revenue_cagr(annual_rows: list[dict], years: int = 3) -> Optional[float]:
    """CAGR van omzet over de laatste `years` jaar. Negatief = omzetkrimp.

    None bij een definitiewissel in die jaren (`exit_regels.omzetbreuk`). Adyen
    stond daardoor op 33% krimp terwijl het ~19% per jaar groeide; de
    Groeiers-tab, de 🌱-markering en de value-trap-waarschuwing lazen dat getal
    allemaal. Liever geen getal dan een getal dat het tegendeel zegt.
    """
    venster = _omzetvenster(annual_rows, years)
    if len(venster) < 2:
        return None
    if exit_regels.omzetbreuk(venster):
        return None
    oldest, newest = venster[0], venster[-1]
    n_years = newest["fiscal_year"] - oldest["fiscal_year"]
    if n_years <= 0:
        return None
    return (newest["revenue"] / oldest["revenue"]) ** (1 / n_years) - 1


# ---------------------------------------------------------------------------
# Per-ticker pipeline
# ---------------------------------------------------------------------------

def run_ticker(ticker: str, config: dict, persist: bool = True) -> dict:
    """
    Run the full calculation pipeline for one ticker.
    Returns a result dict (also persisted to calculated_scores table).

    Deze functie belt Yahoo NIET — alle invoer komt uit de database. Dat maakt
    hem herbruikbaar als zuivere herberekening: na een wijziging in config.yaml
    (sectorprofielen, signaaldrempels, gewichten) draai je hem opnieuw over de
    opgeslagen cijfers en heb je het effect meteen in plaats van pas als de
    nachtelijke ronde is langsgeweest. Zie /api/scores/recompute.

    `persist=False` rekent alles door maar schrijft niets weg — de proefdraai
    van dat endpoint.
    """
    warnings: list[str] = []

    ttm_rows    = db.get_financials(ticker, "ttm")
    market_data = db.get_market_data(ticker)
    stock_info  = db.get_stock(ticker)
    hist_mult   = db.get_historical_multiples(ticker)

    if not stock_info:
        return {"ticker": ticker, "error": "Not found in database", "signal": "N/A"}

    sector   = stock_info.get("sector") or "Default"
    currency = stock_info.get("currency") or "EUR"

    # Load overrides early so we can synthesize rows for manually-entered years
    overrides = db.get_overrides(ticker)

    # Jaren die alleen als handmatige invoer bestaan krijgen hier hun rij.
    annual_rows, override_only_years = db.jaarrijen_met_overrides(ticker)
    if override_only_years:
        warnings.append(
            f"Jaarcijfers voor {', '.join(f'FY{y}' for y in override_only_years)} zijn uitsluitend handmatig ingevoerd — "
            f"geen Yahoo Finance-data beschikbaar."
        )

    # Minimum data check
    min_years = config.get("screening", {}).get("required_years", 3)
    if len(annual_rows) < min_years:
        warnings.append(
            f"Only {len(annual_rows)} year(s) of data — minimum {min_years} required for reliable scoring."
        )

    # Controle op verouderde jaarcijfers (bijv. FY2024 terwijl het 2026 is).
    # De regel zelf staat in data_quality zodat de waarschuwing hier en het
    # gele/rode label op het dashboard niet uit elkaar kunnen lopen.
    if annual_rows:
        latest_fy = annual_rows[0].get("fiscal_year") or 0
        achterstand = data_quality.boekjaar_achterstand(latest_fy)
        if achterstand:
            warnings.append(
                f"Jaarcijfers lopen {achterstand} jaar achter: nieuwste is FY{latest_fy}, "
                f"verwacht FY{data_quality.verwacht_boekjaar()}. De koers is van vandaag, "
                f"de winstbasis niet — lees de waardering met dat in het hoofd."
            )

    # Data freshness check: waarschuw als laatste fetch > 90 dagen geleden is
    if annual_rows:
        fetched_date_str = annual_rows[0].get("fetched_date")
        if fetched_date_str:
            try:
                fetched_dt = datetime.fromisoformat(fetched_date_str[:10])
                days_old = (datetime.utcnow() - fetched_dt).days
                if days_old > 90:
                    warnings.append(
                        f"Jaarcijfers zijn {days_old} dagen oud — overweeg een Refresh om recentere data op te halen."
                    )
            except (ValueError, TypeError):
                pass

    # Revenue-trend check: waarschuw bij structureel dalende omzet (value trap indicator)
    rev_cagr = _calc_revenue_cagr(annual_rows)
    # Zegt de groei niets door een definitiewissel, zeg dat dan op de
    # aandeelpagina — anders verdwijnt de 🌱 zonder dat iemand weet waarom.
    breuk = exit_regels.omzetbreuk(_omzetvenster(annual_rows))
    if breuk:
        warnings.append(f"Omzetgroei niet berekend. {breuk}")
    if rev_cagr is not None and rev_cagr < -0.02:
        warnings.append(
            f"Omzetkrimp: 3-jaars CAGR = {rev_cagr * 100:.1f}% — mogelijke value trap. Controleer concurrentiepositie."
        )

    if not annual_rows:
        db.upsert_scores(
            ticker,
            signal="INSUFFICIENT DATA",
            warnings=warnings,
            last_calculated=datetime.utcnow().isoformat(),
            **_GROEI_GRIJS,
        )
        return {"ticker": ticker, "signal": "INSUFFICIENT DATA", "warnings": warnings}

    # Data-kwaliteit gate: als de evaluator 'bad' of 'missing' zegt, berekenen
    # we géén FV/signaal — garbage in, garbage out.
    dq = db.get_data_quality(ticker) or {}
    dq_status = dq.get("data_status")
    if dq_status in ("bad", "missing"):
        for issue in (dq.get("issues") or [])[:3]:
            warnings.append(f"[data] {issue}")
        db.upsert_scores(
            ticker,
            signal="INSUFFICIENT DATA",
            warnings=warnings,
            revenue_cagr=rev_cagr,
            last_calculated=datetime.utcnow().isoformat(),
            **_GROEI_GRIJS,
        )
        return {
            "ticker": ticker,
            "signal": "INSUFFICIENT DATA",
            "warnings": warnings,
            "data_status": dq_status,
        }

    # Waarschuw als er overrides zijn voor een jaar waarvoor Yahoo Finance nu ook data heeft
    annual_years = {row.get("fiscal_year") for row in annual_rows if row.get("fiscal_year") not in override_only_years}
    override_years_with_data = {ov_yr for (_, ov_yr) in overrides if ov_yr in annual_years}
    for ov_yr in sorted(override_years_with_data):
        warnings.append(
            f"FY{ov_yr} heeft handmatige overrides én Yahoo Finance-data — "
            f"controleer of de overrides nog kloppen en verwijder ze indien Yahoo Finance nu de juiste cijfers heeft."
        )

    # De overrides zijn al toegepast door db.jaarrijen_met_overrides() hierboven.

    # Prepend TTM row (fiscal_year=0) as "year 0" if available and more recent than latest annual
    ttm_row = ttm_rows[0] if ttm_rows else None
    if ttm_row and annual_rows and (annual_rows[0].get("fiscal_year") or 0) < datetime.utcnow().year:
        calc_rows = [ttm_row] + annual_rows
    else:
        calc_rows = annual_rows

    # Normalize
    iqr_mult  = config.get("valuation", {}).get("outlier_iqr_multiplier", 3.0)
    normalized = normalize_all(calc_rows, iqr_mult)

    # Extra quality indicators
    hist_relative  = _calc_hist_relative(hist_mult, market_data, iqr_mult)
    # Over de jaarrijen, niet over `calc_rows`: de historische multiples horen
    # bij volledige boekjaren, dus de grondslag ook.
    hist_relative.update(_calc_eigen_ankers(hist_mult, annual_rows, iqr_mult))
    accruals_ratio = _calc_accruals(calc_rows)

    # Quality score
    q_result  = calc_quality(calc_rows, normalized)
    q_total   = q_result["total"]
    warnings += q_result.get("warnings", [])

    # Groeiprofiel: over de jaarrijen, niet over calc_rows — de TTM-rij is geen
    # boekjaar. De F-score is dezelfde als die van de kwaliteitsscore.
    groei = groei_profiel.bouw_profiel(
        annual_rows, sector=sector, piotroski=q_result.get("piotroski"),
        data_status=dq_status,
        groei_drempel=config.get("screening", {}).get("growth_lossmaker_cagr", 0.15),
        omzetbreuk=breuk, dubbel_soort=dubbel_soort_van(ticker),
    )

    # Moat-profiel: alleen het niveau en de mediaan gaan de database in, zodat
    # lijsten erop kunnen rangschikken. Over de jaarrijen (met overrides), zonder
    # koershistorie — die voedt alleen de cyclusregel in de toelichting op de
    # aandeelpagina en verandert het niveau niet.
    moat = moat_profile.bouw_profiel(annual_rows)

    min_quality = config.get("screening", {}).get("min_quality_score", 7)
    below_threshold = q_total < min_quality

    # Valuation
    fv_result = combined_fair_value(
        normalized, hist_mult, calc_rows, sector, config
    )

    # Signals (alles in native currency van het aandeel)
    price        = (market_data or {}).get("price")
    combined_fv  = fv_result.get("combined_fv")
    signal_data  = {}

    # De omgekeerde som: welke groei zit er in de huidige koers ingebakken.
    # Staat los van de FV-gate — ook (juist) zinvol als het model "te duur"
    # roept, want dan is de vraag of de ingeprijsde groei haalbaar is.
    implied_growth = implied_growth_pct(normalized, sector, config, price)

    if price and combined_fv and combined_fv > 0:
        signal_data = determine_signal(price, combined_fv, q_total, config)

        # FV-plausibiliteitsgate: een combined_fv die meer dan 10× afwijkt van
        # de prijs duidt vrijwel altijd op een schaal/eenheid/data-bug
        # (GBp vs GBP, financials in vreemde currency, fout aantal shares).
        # In plaats van een misleidend STRONG BUY / SELL signaal te tonen,
        # markeren we het expliciet als INSUFFICIENT DATA zodat de gebruiker
        # ziet dat er iets scheef zit in de pipeline.
        fv_price_ratio = combined_fv / price
        if fv_price_ratio < 0.1 or fv_price_ratio > 10.0:
            warnings.append(
                f"FV-plausibiliteit: combined_fv={combined_fv:.2f} vs price={price:.2f} — "
                f"factor {fv_price_ratio:.2f}x buiten range [0.1, 10]. Vermoedelijke "
                f"schaal/eenheid/data-bug; signaal opgeschort tot diagnose."
            )
            signal_data = {
                "signal":           "INSUFFICIENT DATA",
                "margin_of_safety": signal_data.get("margin_of_safety"),
                "price_vs_fv_pct":  signal_data.get("price_vs_fv_pct"),
            }
    else:
        # combined_fv=None met <2 valide methodes → expliciet INSUFFICIENT DATA
        # zodat dashboard het consistent toont met de FV-plausibiliteitsgate.
        # Overige gevallen (geen price, geen FV wegens andere reden) blijven N/A.
        methods_used = fv_result.get("fv_methods_used") or 0
        if price and not combined_fv and methods_used < 2:
            signal_data = {
                "signal":           "INSUFFICIENT DATA",
                "margin_of_safety": None,
                "price_vs_fv_pct":  None,
            }
            warnings.append(
                f"Onvoldoende valide FV-methodes ({methods_used}/3) — "
                f"combined_fv niet berekend; zie fv_methods_dropped voor redenen."
            )
        else:
            signal_data = {
                "signal":           "N/A",
                "margin_of_safety": None,
                "price_vs_fv_pct":  None,
            }
            if not price:
                warnings.append("Current price unavailable — signal cannot be calculated.")
            if not combined_fv:
                warnings.append("Fair value could not be calculated — check financial data.")

    # FV-confidence waarschuwing: grote disagreement tussen methodes = minder betrouwbare FV
    fv_conf = fv_result.get("fv_confidence")
    fv_spread = fv_result.get("fv_spread_pct")
    if combined_fv and fv_conf == "low" and fv_spread is not None:
        warnings.append(
            f"FV-confidence LAAG: methodes (multiples/Graham/perpetuity) verschillen {fv_spread:.0f}% — "
            f"interpreteer combined_fv met voorzichtigheid."
        )
    if combined_fv and (fv_result.get("fv_methods_dropped") or []):
        dropped = ", ".join(fv_result["fv_methods_dropped"])
        warnings.append(f"FV-sanity filter heeft methode(s) verworpen: {dropped} (te sterk afwijkend).")

    # Market cap (native, puur informatief — geen filter meer want currencies zijn mixed)
    mc_native = (market_data or {}).get("market_cap")

    result = {
        "ticker":           ticker,
        "name":             stock_info.get("name"),
        "sector":           sector,
        "market":           stock_info.get("market"),
        "currency":         currency,
        # Market data (native currency)
        "price":            price,
        "market_cap":       mc_native,
        "market_cap_m":     (mc_native / 1e6) if mc_native else None,
        # Fair values (native currency)
        "combined_fv":      combined_fv,
        "conservative_fv":  fv_result.get("conservative_fv"),
        "base_fv":          fv_result.get("base_fv"),
        "optimistic_fv":    fv_result.get("optimistic_fv"),
        "multiples_fv":     fv_result.get("multiples_fv"),
        "graham_fv":        fv_result.get("graham_fv"),
        "perpetuity_fv":    fv_result.get("perpetuity_fv"),
        # FV robustness (Fase 4)
        "fv_confidence":    fv_result.get("fv_confidence"),
        "fv_spread_pct":    fv_result.get("fv_spread_pct"),
        "fv_methods_used":  fv_result.get("fv_methods_used"),
        # Quality
        "quality_score":    q_total,
        "quality_breakdown": q_result.get("breakdown"),
        "piotroski_score":  q_result.get("piotroski", {}).get("score"),
        "piotroski_breakdown": q_result.get("piotroski", {}).get("criteria"),
        # Tussenwaarden voor de methodepagina: welke getallen leidden tot welk
        # oordeel. Worden niet opgeslagen — `upsert_scores` neemt alleen de
        # expliciet benoemde kolommen — maar reizen wel mee naar /api/trace.
        "quality_detail":      q_result.get("detail"),
        "piotroski_waarden":   q_result.get("piotroski", {}).get("waarden"),
        "fv_detail":           fv_result.get("detail"),
        # De rijen waarover werkelijk gerekend is — inclusief de TTM-rij als
        # "boekjaar 0". De methodepagina moet exact deze rijen normaliseren,
        # anders toont hij een berekening die niet is uitgevoerd. Dat gebeurde:
        # bij ASML gaf de trace een genormaliseerde WPA van 19,92 terwijl de
        # motor met 20,59 rekende, omdat de trace de TTM-rij oversloeg.
        "calc_rows":           calc_rows,
        # Normalized metrics
        "normalized_eps":        normalized.get("normalized_eps"),
        "normalized_ebitda":     normalized.get("normalized_ebitda"),
        "normalized_fcf":        normalized.get("normalized_fcf"),
        "normalized_owner_earn": normalized.get("normalized_owner_earnings"),
        # Signal
        **signal_data,
        # Debug/diagnose (Fase 1 — plausibiliteitsgate)
        "fv_price_ratio":  round(combined_fv / price, 3) if (combined_fv and price) else None,
        "fv_methods_dropped": fv_result.get("fv_methods_dropped") or [],
        "revenue_cagr":    rev_cagr,
        "implied_growth":  implied_growth,
        # Extra indicators
        "hist_relative":   hist_relative,
        "accruals_ratio":  accruals_ratio,
        "groei_niveau":    groei["niveau"],
        "groei_score":     groei["score"],
        "groei_profiel":   groei,
        "moat_niveau":     moat["niveau"],
        "moat_roic_mediaan": moat.get("roic_mediaan"),
        # Meta
        "below_quality_threshold": below_threshold,
        "warnings":         warnings,
        "last_calculated":  datetime.utcnow().isoformat(),
    }

    if not persist:
        return result

    # Persist
    db.upsert_scores(
        ticker,
        quality_score=q_total,
        quality_breakdown=q_result.get("breakdown"),
        piotroski_score=result["piotroski_score"],
        piotroski_breakdown=result["piotroski_breakdown"],
        normalized_eps=result["normalized_eps"],
        normalized_ebitda=result["normalized_ebitda"],
        normalized_fcf=result["normalized_fcf"],
        normalized_owner_earn=result["normalized_owner_earn"],
        multiples_fv=result["multiples_fv"],
        graham_fv=result["graham_fv"],
        perpetuity_fv=result["perpetuity_fv"],
        combined_fv=combined_fv,
        conservative_fv=result["conservative_fv"],
        base_fv=result["base_fv"],
        optimistic_fv=result["optimistic_fv"],
        fv_confidence=result["fv_confidence"],
        fv_spread_pct=result["fv_spread_pct"],
        fv_methods_used=result["fv_methods_used"],
        fv_methods_dropped=result["fv_methods_dropped"],
        revenue_cagr=rev_cagr,
        implied_growth=implied_growth,
        signal=result["signal"],
        margin_of_safety=result.get("margin_of_safety"),
        warnings=warnings,
        last_calculated=result["last_calculated"],
        hist_relative=hist_relative,
        accruals_ratio=accruals_ratio,
        groei_niveau=groei["niveau"],
        groei_score=groei["score"],
        groei_profiel=groei_profiel.compact(groei),
        moat_niveau=moat["niveau"],
        moat_roic_mediaan=moat.get("roic_mediaan"),
    )

    return result


# ---------------------------------------------------------------------------
# Bulk screener
# ---------------------------------------------------------------------------

def run_all(config: dict, progress_cb=None) -> list[dict]:
    """
    Run pipeline for all active tickers. Returns list of result dicts.
    Stocks below quality threshold are included but flagged.
    """
    tickers = [s["ticker"] for s in db.get_all_stocks()]
    results = []
    total = len(tickers)

    for idx, ticker in enumerate(tickers):
        if progress_cb:
            progress_cb(ticker, idx, total)
        try:
            r = run_ticker(ticker, config)
            results.append(r)
        except Exception as e:
            log.exception("Pipeline error for %s", ticker)
            results.append({
                "ticker": ticker,
                "signal": "ERROR",
                "warnings": [str(e)],
                "error": str(e),
            })

    # Sort by margin of safety descending (biggest discount first)
    results.sort(
        key=lambda x: x.get("margin_of_safety") or -999,
        reverse=True,
    )
    return results
