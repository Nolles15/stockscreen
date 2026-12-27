"""Wat de koers al weet: twee manieren om een analyse naast de koers te leggen.

Beide komen uit de twee boeken achter de analyses en rekenen niets nieuws uit.
Ze gebruiken alleen getallen die het rapport al geeft (de EPV, de drie
scenario's, de kansgewogen waarde) en zetten ze naast de koers:

1. **De koers in twee stukken.** De EPV is de waarde van het bedrijf zoals het
   nu is, als het nooit meer groeit. Wat de koers daarboven vraagt, betaal je
   voor groei. Zo zegt het getal waar je voor betaalt, niet alleen hoeveel.
   (Mauboussin en Rappaport: lees eerst wat er in de koers zit.)

2. **De koers op de scenariolijn.** Waar staat de koers tussen het
   pessimistische, het basis- en het optimistische scenario? Onder het
   pessimistische betekent: de markt is somberder dan het somberste wat het
   rapport bedacht. Dat is een kans, of het lage scenario is niet laag genoeg.
   Boven het optimistische: de markt betaalt meer dan het rapport in het beste
   geval waard vindt.

Ontbreekt een getal, dan valt dat deel weg. Raden hoort hier niet.
"""
from __future__ import annotations

# Twee scenariolabels die dichter dan dit bij elkaar staan (in procent van de
# lijn) zouden over elkaar heen vallen; de tweede schuift dan een regel omhoog.
_LABEL_AFSTAND_PCT = 16.0

_NAMEN = (("pessimistisch", "Pessimistisch"),
          ("basis", "Basis"),
          ("optimistisch", "Optimistisch"))


def _getal(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if x > 0 else None


def twee_stukken(koers: float | None, epv: float | None) -> dict | None:
    """Splits de koers in 'het bedrijf zoals het nu is' en 'groei'.

    Ligt de EPV op of boven de koers, dan zit er geen groei in de koers: je
    betaalt minder dan wat het bedrijf zonder groei al waard is.
    """
    koers, epv = _getal(koers), _getal(epv)
    if koers is None or epv is None:
        return None
    if epv >= koers:
        return {
            "geval": "geen_groei",
            "nu": epv,
            "toekomst": 0.0,
            "pct_nu": 100.0,
            "pct_toekomst": 0.0,
            "onder_nu_pct": round((1 - koers / epv) * 100, 1),
        }
    toekomst = koers - epv
    return {
        "geval": "groei",
        "nu": epv,
        "toekomst": toekomst,
        "pct_nu": round(epv / koers * 100, 1),
        "pct_toekomst": round(toekomst / koers * 100, 1),
        "onder_nu_pct": None,
    }


def _positie(koers: float, laag: float, basis: float, hoog: float) -> str:
    if koers < laag:
        return "onder_laag"
    if koers < basis:
        return "laag_basis"
    if koers <= hoog:
        return "basis_hoog"
    return "boven_hoog"


def scenariolijn(koers: float | None, scenarios: dict | None,
                 kansen: dict | None = None,
                 kansgewogen: float | None = None) -> dict | None:
    """Plaats de koers tussen de drie scenario's van het rapport.

    Geeft per punt een positie in procent van de lijn, zodat het sjabloon
    alleen nog hoeft te tekenen. De lijn loopt van iets onder het laagste tot
    iets boven het hoogste getal, de koers meegerekend.
    """
    koers = _getal(koers)
    scenarios = scenarios or {}
    waarden = {k: _getal(scenarios.get(k)) for k, _ in _NAMEN}
    if koers is None or any(v is None for v in waarden.values()):
        return None
    laag, basis, hoog = (waarden[k] for k, _ in _NAMEN)
    if not laag <= basis <= hoog:
        # Een rapport met door elkaar gelopen scenario's is geen lijn; liever
        # niets tonen dan een plaatje dat iets anders zegt dan het rapport.
        return None

    kansgewogen = _getal(kansgewogen)
    onder = min(laag, koers)
    boven = max(hoog, koers)
    marge = (boven - onder) * 0.08 or boven * 0.05
    lo, hi = onder - marge, boven + marge

    def pos(x: float) -> float:
        return round((x - lo) / (hi - lo) * 100, 1)

    kansen = kansen or {}
    punten = []
    vorige_pos = None
    vorige_rij = 0
    for sleutel, label in _NAMEN:
        p = pos(waarden[sleutel])
        rij = 0
        if vorige_pos is not None and p - vorige_pos < _LABEL_AFSTAND_PCT:
            rij = 1 - vorige_rij
        punten.append({
            "sleutel": sleutel,
            "label": label,
            "waarde": waarden[sleutel],
            "kans": kansen.get(sleutel),
            "pos": p,
            "rij": rij,
        })
        vorige_pos, vorige_rij = p, rij

    return {
        "koers": koers,
        "koers_pos": pos(koers),
        "punten": punten,
        "kansgewogen": kansgewogen,
        "kansgewogen_pos": pos(kansgewogen) if kansgewogen else None,
        "kansgewogen_vs_koers_pct": (round((kansgewogen / koers - 1) * 100, 1)
                                     if kansgewogen else None),
        "positie": _positie(koers, laag, basis, hoog),
        "laag": laag,
        "hoog": hoog,
    }


def lees(analyse: dict) -> dict | None:
    """Beide blokken voor een analyse, op de actuele koers als die er is.

    De EPV en de scenario's horen bij de peildatum van het rapport; de koers
    van vandaag is wat ertegenover staat als je de pagina nu leest. Is er geen
    actuele koers, dan geldt de koers op de peildatum, en dat staat erbij.
    """
    koers = _getal(analyse.get("nu_koers"))
    bron = "nu"
    if koers is None:
        koers = _getal(analyse.get("koers_getal"))
        bron = "peildatum"
    if koers is None:
        return None

    stukken = twee_stukken(koers, analyse.get("epv"))
    lijn = scenariolijn(koers, analyse.get("scenarios"),
                        analyse.get("scenario_kansen"),
                        analyse.get("fair_value_kansgewogen"))
    if stukken is None and lijn is None:
        return None
    return {"koers": koers, "bron": bron, "stukken": stukken, "lijn": lijn}
