"""
Refresh-motor v2.

Vervangt het model waarin een externe cron per ticker een HTTP-call deed. Drie
redenen waarom dat model niet betrouwbaar was:

1. De rotatie sorteerde op de laatste *geslaagde* fetch, waardoor tickers die
   niets opleveren de wachtrij permanent blokkeerden.
2. Een storing bij Yahoo liet honderden tickers tegelijk falen; elke failure
   telde individueel mee richting auto-suspend, dus één slechte avond kon een
   groot deel van de universe onzichtbaar maken.
3. Koersen werden per ticker opgehaald (~4s elk), wat bij 900+ tickers niet
   binnen een nacht paste — laat staan bij de 3.000 die het doel is.

Deze module haalt koersen in bulk op (honderden per call), rouleert de trage
fundamentals in batches, en telt failures op batch-niveau zodat een storing
nooit tot massa-suspensies leidt.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf

from . import data_fetcher, db, screener

log = logging.getLogger(__name__)

# Aantal tickers per yf.download-call. Yahoo accepteert er meer, maar bij grote
# chunks is één rate-limit-fout duurder: dan mislukt de hele chunk.
PRICE_CHUNK_SIZE = 200

# Prijsafwijking waarboven we een aandelensplitsing vermoeden in plaats van een
# koersbeweging. Onder deze grens slaan we gewoon op; erboven weigeren we de
# prijs en halen we de ticker volledig opnieuw op (inclusief shares en EPS).
SPLIT_SUSPECT_RATIO = 0.40

# Boven dit aandeel mislukte fetches in één batch gaan we uit van een storing
# aan de kant van Yahoo in plaats van problemen met de tickers zelf.
STORM_THRESHOLD = 0.25


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_config() -> dict:
    """Lees config.yaml. Lokaal geïmporteerd om een cirkelimport met app.py te vermijden."""
    import yaml
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


# ---------------------------------------------------------------------------
# Koersen (snel, in bulk)
# ---------------------------------------------------------------------------

def _extract_last_close(frame: pd.DataFrame, ticker: str, multi: bool) -> float | None:
    """Haal de laatste niet-lege slotkoers uit een yf.download-resultaat."""
    try:
        series = frame[ticker]["Close"] if multi else frame["Close"]
    except (KeyError, TypeError):
        return None
    series = series.dropna()
    if series.empty:
        return None
    value = float(series.iloc[-1])
    return value if value > 0 else None


def _closes_uit_frame(frame: pd.DataFrame, ticker: str, multi: bool) -> list[tuple[str, str, float]]:
    """Alle slotkoersen van één ticker uit een yf.download-resultaat, klaar
    voor `db.insert_price_history`. Lege dagen (beursvakanties) vallen weg."""
    try:
        series = frame[ticker]["Close"] if multi else frame["Close"]
    except (KeyError, TypeError):
        return []
    series = series.dropna()
    if series.empty:
        return []

    # Zelfde pence-correctie als bij de actuele koers: zonder deling staat er
    # een reeks in het archief die een factor 100 afwijkt van de cijfers.
    deler = 100.0 if ticker.endswith(".L") else 1.0
    rijen = []
    for stamp, value in series.items():
        try:
            close = float(value) / deler
        except (TypeError, ValueError):
            continue
        if close <= 0:
            continue
        rijen.append((ticker, stamp.strftime("%Y-%m-%d"), close))
    return rijen


def backfill_price_history(tickers: list[str], period: str = "5y") -> dict:
    """
    Haal de koershistorie op die Yahoo *nu* nog heeft en leg die vast.

    Alleen vooruit archiveren is niet genoeg: op het moment dat Yahoo ermee
    stopt ben je alles van vóór vandaag kwijt, terwijl het nu nog gewoon op te
    halen is. Deze functie is bedoeld om eenmalig per ticker te draaien.

    Returns {"tickers_ok": n, "rows": n, "failed": [ticker], "chunks_failed": n}
    """
    result = {"tickers_ok": 0, "rows": 0, "failed": [], "chunks_failed": 0}
    if not tickers:
        return result

    # Kleinere chunks dan bij de dagelijkse ronde: vijf jaar dagkoersen voor 200
    # tickers is een fors antwoord om in één keer in het geheugen te houden.
    chunk_size = 50
    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start:start + chunk_size]
        try:
            frame = data_fetcher._yf_retry(
                lambda: yf.download(
                    tickers=" ".join(chunk),
                    period=period,
                    interval="1d",
                    group_by="ticker",
                    threads=False,
                    progress=False,
                    auto_adjust=False,
                ),
                label=f"backfill chunk {start // chunk_size + 1}",
                attempts=3,
            )
        except Exception:
            log.exception("Backfill-chunk mislukt (%d tickers)", len(chunk))
            result["chunks_failed"] += 1
            result["failed"].extend(chunk)
            continue

        if frame is None or frame.empty:
            result["chunks_failed"] += 1
            result["failed"].extend(chunk)
            continue

        multi = isinstance(frame.columns, pd.MultiIndex)
        for ticker in chunk:
            rijen = _closes_uit_frame(frame, ticker, multi)
            if not rijen:
                result["failed"].append(ticker)
                continue
            try:
                result["rows"] += db.insert_price_history(rijen)
                result["tickers_ok"] += 1
            except Exception:
                log.exception("Opslaan backfill mislukt voor %s", ticker)
                result["failed"].append(ticker)

    return result


def refresh_prices_bulk(tickers: list[str], config: dict | None = None) -> dict:
    """
    Werk de koersen van alle meegegeven tickers bij via bulk-downloads.

    Returns {"ok": int, "failed": [ticker], "split_suspects": [ticker],
             "chunks_failed": int}
    """
    result = {"ok": 0, "failed": [], "split_suspects": [], "chunks_failed": 0,
              "history_rows": 0}
    if not tickers:
        return result

    # Bestaande prijzen vooraf ophalen: nodig voor de split-guard, en de oude
    # bedrijfswaarde om die mee te laten bewegen (zie hieronder bij fields).
    _vorige_md = db.get_all_market_data()
    previous = {t: (md or {}).get("price") for t, md in _vorige_md.items()}
    previous_ev = {t: (md or {}).get("enterprise_value") for t, md in _vorige_md.items()}
    shares = db.get_latest_shares_outstanding()
    eps = db.get_latest_eps_ttm()

    for start in range(0, len(tickers), PRICE_CHUNK_SIZE):
        chunk = tickers[start:start + PRICE_CHUNK_SIZE]
        try:
            frame = data_fetcher._yf_retry(
                lambda: yf.download(
                    tickers=" ".join(chunk),
                    period="5d",
                    interval="1d",
                    group_by="ticker",
                    threads=False,
                    progress=False,
                    auto_adjust=False,
                ),
                label=f"bulk-prijzen chunk {start // PRICE_CHUNK_SIZE + 1}",
                attempts=3,
            )
        except Exception:
            log.exception("Bulk-prijschunk mislukt (%d tickers)", len(chunk))
            result["chunks_failed"] += 1
            result["failed"].extend(chunk)
            continue

        if frame is None or frame.empty:
            result["chunks_failed"] += 1
            result["failed"].extend(chunk)
            continue

        multi = isinstance(frame.columns, pd.MultiIndex)

        # De download bevat vijf handelsdagen; die leggen we allemaal vast. Zo
        # vult een ronde meteen de gaten van een paar gemiste dagen op, in
        # plaats van alleen vandaag te bewaren.
        archief: list[tuple[str, str, float]] = []
        for ticker in chunk:
            archief.extend(_closes_uit_frame(frame, ticker, multi))
        if archief:
            try:
                result["history_rows"] += db.insert_price_history(archief)
            except Exception:
                log.exception("Wegschrijven koershistorie mislukt (%d rijen)", len(archief))

        for ticker in chunk:
            price = _extract_last_close(frame, ticker, multi)
            if price is None:
                result["failed"].append(ticker)
                continue

            # Yahoo geeft Londense koersen in pence terwijl de cijfers in ponden
            # staan; zonder deling is de koers 100x te hoog en lijkt elk UK-aandeel
            # peperduur. Zelfde regel als in data_fetcher.fetch_ticker.
            if ticker.endswith(".L"):
                price = price / 100.0

            old = previous.get(ticker)
            if old and old > 0 and abs(price - old) / old > SPLIT_SUSPECT_RATIO:
                # Waarschijnlijk een split of een herdenominatie: de koers is dan
                # niet vergelijkbaar met de opgeslagen shares/EPS. Prijs niet
                # opslaan, maar de ticker volledig opnieuw ophalen.
                result["split_suspects"].append(ticker)
                continue

            fields = {"price": price, "last_updated": _now_iso()}
            n_shares = shares.get(ticker)
            if n_shares:
                fields["market_cap"] = price * n_shares

                # Laat de bedrijfswaarde met de koers meebewegen. Deze ronde
                # verving alleen `market_cap`, terwijl `enterprise_value` bleef
                # staan tot de volgende jaarcijferronde — en die is er pas na
                # gemiddeld elf dagen. De EV-consistentiecheck in data_quality
                # legde dus een verse beurswaarde naast een oude EV en zag een
                # koersbeweging aan voor een datafout.
                #
                # EV = eigen vermogen tegen beurswaarde + nettoschuld, dus bij
                # ongewijzigde schuld beweegt hij één op één mee met de koers.
                # We tellen het verschil erbij op in plaats van EV opnieuw uit
                # mcap + nettoschuld te berekenen: dat laatste zou de check
                # tegen zijn eigen uitkomst laten toetsen en hem daarmee
                # betekenisloos maken. Yahoo's eigen getal blijft het anker;
                # het wordt alleen naar vandaag bijgewerkt.
                oude_prijs = previous.get(ticker)
                oude_ev = previous_ev.get(ticker)
                if oude_ev and oude_prijs and oude_prijs > 0:
                    fields["enterprise_value"] = oude_ev + n_shares * (price - oude_prijs)

            per_share = eps.get(ticker)
            if per_share and per_share > 0:
                fields["pe_ttm"] = price / per_share

            try:
                db.upsert_market_data(ticker, **fields)
                result["ok"] += 1
            except Exception:
                log.exception("Opslaan koers mislukt voor %s", ticker)
                result["failed"].append(ticker)

    # Vermoedelijke splits volledig opnieuw ophalen zodat koers, shares en EPS
    # weer bij elkaar horen.
    cfg = config if config is not None else _load_config()
    for ticker in result["split_suspects"]:
        try:
            data_fetcher.fetch_and_store(ticker)
            screener.run_ticker(ticker, cfg)
        except Exception:
            log.exception("Her-fetch na split-vermoeden mislukt voor %s", ticker)

    return result


def probe_tickers(candidates: list[str]) -> dict:
    """
    Test of Yahoo een koers kent voor elk kandidaat-symbool. Schrijft niets.

    Beurslijsten geven het symbool van de beurs zélf, en dat is niet altijd het
    symbool dat Yahoo gebruikt (Balder noteert op Nasdaq als "BALD B", bij Yahoo
    als FAST-B.ST). Zonder deze test belandt zo'n symbool als permanente
    "GEEN DATA"-regel in het dashboard — precies de rommel die in fase 0 is
    opgeruimd. Alleen wat hier een koers oplevert is de moeite van importeren waard.

    Returns {"resolved": [ticker], "unresolved": [ticker], "chunks_failed": int}
    """
    result = {"resolved": [], "unresolved": [], "chunks_failed": 0}
    if not candidates:
        return result

    for start in range(0, len(candidates), PRICE_CHUNK_SIZE):
        chunk = candidates[start:start + PRICE_CHUNK_SIZE]
        try:
            frame = data_fetcher._yf_retry(
                lambda: yf.download(
                    tickers=" ".join(chunk),
                    period="5d",
                    interval="1d",
                    group_by="ticker",
                    threads=False,
                    progress=False,
                    auto_adjust=False,
                ),
                label=f"probe chunk {start // PRICE_CHUNK_SIZE + 1}",
                attempts=3,
            )
        except Exception:
            log.exception("Probe-chunk mislukt (%d tickers)", len(chunk))
            result["chunks_failed"] += 1
            continue

        if frame is None or frame.empty:
            result["chunks_failed"] += 1
            continue

        multi = isinstance(frame.columns, pd.MultiIndex)
        for ticker in chunk:
            if _extract_last_close(frame, ticker, multi) is None:
                result["unresolved"].append(ticker)
            else:
                result["resolved"].append(ticker)

    # Een mislukte chunk zegt niets over de tickers erin: die blijven onbekend
    # in plaats van dat we ze onterecht als onvindbaar bestempelen.
    return result


# ---------------------------------------------------------------------------
# Fundamentals (traag, in rotatie)
# ---------------------------------------------------------------------------

def refresh_fundamentals_batch(limit: int = 100, config: dict | None = None) -> dict:
    """
    Ververs de `limit` langst niet-geprobeerde tickers.

    Failures worden pas ná afloop van de batch geteld: als meer dan een kwart
    van de batch faalt gaan we uit van een storing bij Yahoo en laten we alle
    tellers ongemoeid. Anders zou één slechte avond honderden tickers richting
    auto-suspend duwen.
    """
    tickers = db.get_refresh_queue(limit)
    outcome = {
        "attempted": len(tickers),
        "ok": 0,
        "failed": [],
        "empty": [],
        "insufficient": 0,
        "storm_detected": False,
    }
    if not tickers:
        return outcome

    cfg = config if config is not None else _load_config()
    for ticker in tickers:
        try:
            # count_failure=False: de teller gaat pas omhoog als na afloop blijkt
            # dat dit géén storm was.
            data_fetcher.fetch_and_store(ticker, count_failure=False)
            # Een fetch die netjes voltooit maar niets oplevert is óók een
            # mislukking. Zonder dit onderscheid blijven delisted tickers eeuwig
            # meedraaien in de rotatie: ze gooien geen fout, dus niets merkt op
            # dat er structureel niets binnenkomt.
            if db.count_annual_rows(ticker) == 0:
                outcome["empty"].append(ticker)
            calc = screener.run_ticker(ticker, cfg)
            if (calc or {}).get("signal") == "INSUFFICIENT DATA":
                outcome["insufficient"] += 1
            outcome["ok"] += 1
        except Exception as exc:
            log.warning("Refresh mislukt voor %s: %s", ticker, exc)
            outcome["failed"].append(ticker)

    # Lege opbrengst telt mee voor de storm-detectie: valt Yahoo uit, dan levert
    # alles niets op en mag er niemand gestraft worden.
    unproductive = outcome["failed"] + outcome["empty"]
    failure_rate = len(unproductive) / len(tickers)
    if failure_rate > STORM_THRESHOLD:
        outcome["storm_detected"] = True
        # Wélke tickers niets opleverden, erbij. Zonder dat is een storm niet te
        # onderscheiden van een greep die toevallig veel bekende lege tickers
        # bevatte, en dan blijft de vraag hangen of de drempel deugt.
        #
        # De aanleiding: op 2026-08-23 sloeg dit aan bij 69 lege van 250 (27,6%),
        # terwijl het lege-percentage over het hele universum 4,0% is (166 van
        # 4.123). Zo'n concentratie hoort niet toevallig te ontstaan, en zonder
        # de namen viel niet vast te stellen wat er dan wél gebeurde.
        db.log_activity("storm_detected", None, "warning", {
            "failure_rate": round(failure_rate, 3),
            "attempted": len(tickers),
            "failed": len(outcome["failed"]),
            "empty": len(outcome["empty"]),
            "voorbeeld_leeg": outcome["empty"][:20],
            "voorbeeld_mislukt": outcome["failed"][:10],
            "note": "Tellers niet opgehoogd — dit lijkt een storing bij de bron.",
        })
        log.warning("Storm gedetecteerd (%.0f%% zonder opbrengst) — failure-tellers ongemoeid gelaten",
                    failure_rate * 100)
    else:
        for ticker in unproductive:
            db.bump_failure_counter(ticker)

    return outcome


# ---------------------------------------------------------------------------
# Suspend-beleid
# ---------------------------------------------------------------------------

# Een ticker mag pas op non-actief als er structureel niets binnenkomt: meerdere
# mislukte pogingen, gespreid over weken, en geen enkel jaarcijfer in de database.
#
# De drempels stonden aanvankelijk op 10 pogingen / 30 dagen. Dat leek streng maar
# pakte anders uit dan bedoeld: elke ticker krijgt maar eens per elf dagen een
# beurt (250 per nacht over ~2.760 tickers; bij de oude 100 over ~900 was het er
# negen), dus tien pogingen duurt maanden en het archief werd pas na een half
# jaar bereikt. Voor symbolen
# waar Yahoo letterlijk "possibly delisted" op teruggeeft is dat onnodig lang, en
# ze slokken al die tijd rotatiecapaciteit op.
#
# De echte bescherming tegen massa-suspensies zit niet in deze drempels maar in de
# storm-guard: bij een storing worden de tellers helemaal niet opgehoogd. Daarom
# kunnen deze getallen omlaag zonder het risico terug te halen dat in april speelde.
# Tijd is de maat, niet het aantal pogingen. Een drempel op pogingen schaalt mee
# met de omvang van de universe: bij 909 tickers en 100 per nacht kwam elke ticker
# elke negen dagen aan de beurt, bij 2.812 nog maar eens per 28 dagen. Dezelfde
# "drie mislukkingen" betekende daardoor eerst vier weken en later drie maanden,
# en de archivering kwam stil te liggen zonder dat er iets veranderd was.
#
# Het aantal pogingen blijft er als ondergrens naast staan, zodat één enkele
# hapering vlak voor de dertigste dag niet meteen tot suspenderen leidt.
# Vanaf welke leeftijd de verversing stilstaat in plaats van gewoon tussen twee
# rondes te zitten. Gemeten op 2026-11-28 bij een gezond systeem: koersen 13,0
# uur oud, jaarcijfers 4,4 uur.
#
# De koersronde loopt elke avond rond 19:00, dus vlak ervoor is 24 uur normaal.
# 30 geeft daar zes uur marge op, genoeg voor een late ronde en de overgang naar
# wintertijd. Jaarcijfers draaien 's nachts; op 48 uur slaat één gemiste nacht
# de volgende nacht alarm.
#
# `scheduler_alive` doet hier bewust **niet** mee. Die eist een tik binnen een
# half uur, en sinds 2026-11-07 staat de machine juist de meeste tijd uit; vlak
# na het wekken kan de tik nog niet geschreven zijn. Als alarm zou hij vrijwel
# altijd afgaan.
KOERSEN_STIL_UREN = 30
JAARCIJFERS_STIL_UREN = 48

def stilstand(price_age: float | None, fund_age: float | None) -> list[str]:
    """Waarom de verversing stilstaat, of een lege lijst als alles loopt."""
    redenen = []
    if price_age is None:
        redenen.append("nog geen koersronde gedraaid")
    elif price_age > KOERSEN_STIL_UREN:
        redenen.append(f"koersen {price_age:.0f} uur oud "
                       f"(grens {KOERSEN_STIL_UREN})")
    if fund_age is None:
        redenen.append("nog geen jaarcijferronde gedraaid")
    elif fund_age > JAARCIJFERS_STIL_UREN:
        redenen.append(f"jaarcijfers {fund_age:.0f} uur oud "
                       f"(grens {JAARCIJFERS_STIL_UREN})")
    return redenen


SUSPEND_MIN_DAYS = 30
SUSPEND_MIN_FAILURES = 2
DELISTED_AFTER_DAYS = 45


def maybe_auto_suspend(ticker: str) -> bool:
    """Suspendeer een ticker alleen als hij aan alle drie de voorwaarden voldoet:
    hij faalt al minstens een maand, is meer dan eens geprobeerd, en er staat geen
    enkel jaarcijfer in de database.
    """
    dq = db.get_data_quality(ticker) or {}
    if (dq.get("consecutive_failures") or 0) < SUSPEND_MIN_FAILURES:
        return False

    first = dq.get("first_failure_at")
    if not first:
        return False
    try:
        first_dt = datetime.fromisoformat(first)
        if first_dt.tzinfo is None:
            first_dt = first_dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    if datetime.now(timezone.utc) - first_dt < timedelta(days=SUSPEND_MIN_DAYS):
        return False

    # Hebben we al bruikbare cijfers, dan is een reeks mislukte fetches geen
    # reden om de ticker te verbergen — de oude cijfers blijven waardevol.
    if db.count_annual_rows(ticker) > 0:
        return False

    db.upsert_stock(
        ticker,
        active=0,
        auto_suspended_at=_now_iso(),
        auto_suspend_reason=(
            f"{dq.get('consecutive_failures')} mislukte pogingen sinds {first[:10]}, "
            "geen enkel jaarcijfer beschikbaar"
        ),
    )
    db.log_activity("auto_suspend", ticker, "warning", {
        "consecutive_failures": dq.get("consecutive_failures"),
        "first_failure_at": first,
    })
    return True


def weekly_reprobe(limit: int = 20, config: dict | None = None) -> dict:
    """
    Geef gesuspendeerde tickers periodiek een nieuwe kans.

    Zonder dit blijft een ticker die tijdelijk onbereikbaar was voorgoed weg —
    precies de stille data-verdwijning die dit project moest oplossen.
    """
    tickers = db.get_reprobe_candidates(limit)
    outcome = {"attempted": len(tickers), "reactivated": [], "delisted": []}
    cfg = config if config is not None else _load_config()

    for ticker in tickers:
        recovered = False
        try:
            data_fetcher.fetch_and_store(ticker, count_failure=False)
            recovered = db.count_annual_rows(ticker) > 0
        except Exception as exc:
            log.info("Re-probe zonder resultaat voor %s: %s", ticker, exc)

        if recovered:
            db.upsert_stock(ticker, active=1, auto_suspended_at=None, auto_suspend_reason=None)
            db.reset_failure_counter(ticker)
            try:
                screener.run_ticker(ticker, cfg)
            except Exception:
                log.exception("Herberekening na re-probe mislukt voor %s", ticker)
            db.log_activity("reactivated", ticker, "ok", {"via": "weekly_reprobe"})
            outcome["reactivated"].append(ticker)
            continue

        # Al heel lang stil en nog steeds niets: waarschijnlijk van de beurs.
        # We gooien niets weg — de ticker blijft zichtbaar in het beheerscherm.
        stock = db.get_stock(ticker) or {}
        suspended_at = stock.get("auto_suspended_at")
        if suspended_at and not stock.get("presumed_delisted_at"):
            try:
                since = datetime.fromisoformat(suspended_at)
                if since.tzinfo is None:
                    since = since.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if datetime.now(timezone.utc) - since > timedelta(days=DELISTED_AFTER_DAYS):
                db.upsert_stock(ticker, presumed_delisted_at=_now_iso())
                db.log_activity("presumed_delisted", ticker, "warning", {
                    "suspended_since": suspended_at,
                })
                outcome["delisted"].append(ticker)

    return outcome
