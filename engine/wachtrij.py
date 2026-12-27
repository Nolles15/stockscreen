"""
wachtrij.py — welk bedrijf verdient als volgende een tussencheck?

Waarom dit bestaat. De site heeft één doel: bepalen wat er als volgende
onderzocht wordt. Het tabblad Kansen deed dat maar half. Op 13 november 2026
waren van de twintig Kansen er vijftien al onderzocht en twee een tweede
notering van een bedrijf dat er al stond: de lijst leverde drie tot vijf nieuwe
namen. Bovendien rangschikt Kansen op korting tegen de eigen historie, en dat
zet per constructie krimpende bedrijven bovenaan (mediane "korting" +20% bij
krimp tegen −20% bij snelle groei) en laat sterke bedrijven die zelden goedkoop
zijn nooit bovenkomen. Zie docs/REVIEW-2026-11-eindrapport.md.

De wachtrij heeft daarom twee sporen (besluit Janco, 13 november 2026):

  1. Goedkope kwaliteit — fatsoenlijk bedrijf, flinke korting op de modelwaarde.
  2. Compounders tegen een redelijke prijs — sterk bedrijf dat groeit, waar de
     koers minder groei inprijst dan het bedrijf de afgelopen jaren liet zien.
     Hier speelt de fair value van het model geen rol.

Drie regels gelden voor beide sporen:

  - Een oordeel (tussencheck of analyse) van minder dan een jaar oud haalt het
    bedrijf uit de wachtrij. Daarna mag het terugkomen.
  - Eén regel per bedrijf: van meerdere noteringen blijft de hoogst geplaatste.
  - Krimpers staan onderaan spoor 1, gemarkeerd. Niet weggefilterd.

Het moat-profiel weegt in beide sporen mee (13 november 2026). Uit de eigen
analyses: vijf aandelen waren goedkoop maar zwak op concurrentiepositie, en alle
vijf werden HOLD. Goedkoop met een rode moat is dus de bekendste bron van
missers. In spoor 1 krijgt een rode moat daarom dezelfde behandeling als krimp:
onderaan, gemarkeerd. In spoor 2 hoort een rode moat per definitie niet thuis —
een compounder is juist een bedrijf waarvan het rendement standhoudt — en staat
groen boven geel. Zonder dit stonden er een bouwer, een goudmijn en een
luchtvaartmaatschappij tussen de compounders.

Dure compounders staan onderaan spoor 2 (27 december 2026). Dat spoor toetste
nergens de prijs, en op de dag van de bouw waren zes van de tien bovenste namen
duur tegen zowel het model als hun eigen historie, waaronder NEXT en Puuilo, die
er met de hand uit moesten. De toets volgt de vier-ankertoets uit de skill
`tussencheck`: duur is een aandeel pas als het model én de eigen historie dat
zeggen. Het model alleen beslist niet, want dat vindt compounders per constructie
te duur. Het koersdoel van analisten wordt getoond maar stemt niet mee: het ligt
bijna altijd boven de koers en scheidt dus niets. Spoor 1 kent de markering niet,
want daar is een korting op de modelwaarde al de toegangseis.

De eigen historie krijgt de groei sinds het boekjaareinde mee. De oude multiples
zijn gemeten op de dag dat een boekjaar eindigde, maar vandaag is de laatste
jaarwinst al maanden oud, en Yahoo heeft voor halfjaarrapporteurs niets versers.
Zonder die correctie heet een groeier duur puur omdat zijn boekjaar in januari
eindigt.

Het blijft een zeef. In de wachtrij staan betekent "de moeite van een
tussencheck waard", niet "koopwaardig".

Puur op meegegeven rijen, geen database of netwerk — zoals `selectie`.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional

Rij = dict[str, Any]

# --- Gedeelde regels ---------------------------------------------------------
OORDEEL_GELDIG_DAGEN = 365     # jonger dan dit: al onderzocht, niet in de wachtrij
KRIMP_GRENS = -0.02            # omzetgroei per jaar; zelfde grens als exit_regels
PER_SPOOR = 10
KRIMPERS_ONDERAAN = 3          # hooguit zoveel gemarkeerde regels onder spoor 1

# Een ontbrekend moat-niveau (nog niet berekend, of grijs door te weinig jaren)
# telt als "de cijfers zeggen het niet": niet uitsluiten, niet voortrekken.
MOAT_RANG = {"groen": 0, "geel": 1, "grijs": 1, None: 1}

# Voor banken en verzekeraars meet de kwaliteitsscore niets (de pagina toont daar
# "n.v.t.") en zijn de kasstroommaten betekenisloos. Ze staan in geen van beide
# sporen; dat is een bekende blinde vlek, geen oordeel over de sector.
BUITEN_BEREIK_SECTOREN = ("Financial Services",)

# --- Spoor 1: goedkope kwaliteit --------------------------------------------
GOEDKOOP_MIN_KWALITEIT = 6.0
GOEDKOOP_MIN_KORTING = 20.0    # procent onder de modelwaarde

# --- Spoor 2: compounders ----------------------------------------------------
COMPOUNDER_MIN_KWALITEIT = 8.0
COMPOUNDER_MIN_GROEI = 0.03    # omzetgroei per jaar: het bedrijf moet groeien
# Gerealiseerde groei boven dit niveau telt niet verder mee. Zonder deze kap
# winnen overnamegedreven sprongen (+40% per jaar) het van gestage groeiers,
# terwijl juist die sprongen het minst zeggen over wat houdbaar is.
COMPOUNDER_GROEI_KAP = 0.15
# De koers moet minder groei inprijzen dan het bedrijf (afgekapt) liet zien, met
# deze marge in procentpunten.
COMPOUNDER_MIN_MARGE = 1.0

# --- Prijsankers -------------------------------------------------------------
# De velden die de aanroeper per rij moet meegeven naast de dashboardrij.
ANKERVELDEN = ("waarde_pe", "waarde_ev_ebitda", "analyst_target_raw", "analyst_n",
               "boekjaar_einde")
# Zoveel procent moet de eigen historie minstens onder de koers liggen voordat
# hij "duur" zegt. Daarbinnen is het verschil kleiner dan de ruis in een mediaan
# over vier of vijf jaar.
DUUR_MARGE = 5.0
# Onder dit aantal jaren is een eigen mediaan geen gewoonte maar een momentopname.
ANKER_MIN_JAREN = 3
# Verder dan dit trekken we de jaarwinst niet door; daarna is het gokken.
ANKER_MAX_JAREN_OUD = 1.5

REGELS = {
    "duur_marge": DUUR_MARGE,
    "oordeel_geldig_dagen": OORDEEL_GELDIG_DAGEN,
    "krimp_grens": KRIMP_GRENS,
    "per_spoor": PER_SPOOR,
    "krimpers_onderaan": KRIMPERS_ONDERAAN,
    "goedkoop_min_kwaliteit": GOEDKOOP_MIN_KWALITEIT,
    "goedkoop_min_korting": GOEDKOOP_MIN_KORTING,
    "compounder_min_kwaliteit": COMPOUNDER_MIN_KWALITEIT,
    "compounder_min_groei": COMPOUNDER_MIN_GROEI,
    "compounder_groei_kap": COMPOUNDER_GROEI_KAP,
    "compounder_min_marge": COMPOUNDER_MIN_MARGE,
}


# ---------------------------------------------------------------------------
# Regels per rij
# ---------------------------------------------------------------------------

def dagen_sinds_oordeel(rij: Rij, vandaag: date) -> Optional[int]:
    """Hoe oud het oordeel op deze rij is; None als er geen (leesbaar) oordeel is."""
    datum = (rij.get("oordeel") or {}).get("datum")
    if not datum:
        return None
    try:
        return (vandaag - date.fromisoformat(str(datum)[:10])).days
    except ValueError:
        return None


def al_onderzocht(rij: Rij, vandaag: date) -> bool:
    """Ligt er een oordeel van minder dan een jaar oud?

    Een oordeel zonder leesbare datum telt als recent: liever een bedrijf een
    keer te weinig tonen dan een onderzocht bedrijf opnieuw aanbieden.
    """
    if not rij.get("oordeel"):
        return False
    dagen = dagen_sinds_oordeel(rij, vandaag)
    return dagen is None or dagen < OORDEEL_GELDIG_DAGEN


def is_krimper(rij: Rij) -> bool:
    groei = rij.get("revenue_cagr")
    return groei is not None and groei < KRIMP_GRENS


def moat_rood(rij: Rij) -> bool:
    return rij.get("moat_niveau") == "rood"


def kanttekening(rij: Rij) -> bool:
    """Goedkoop met een reden: krimpende omzet of een rode moat."""
    return is_krimper(rij) or moat_rood(rij)


def beoordeelbaar(rij: Rij) -> bool:
    """De datapoort: dezelfde eisen als de rangscore, plus een vers boekjaar."""
    return (rij.get("data_status") in ("ok", "warning")
            and rij.get("signal") not in (None, "INSUFFICIENT DATA", "N/A")
            and rij.get("quality_score") is not None
            and not (rij.get("fy_lag") or 0)
            and rij.get("sector") not in BUITEN_BEREIK_SECTOREN)


def groeimarge(rij: Rij) -> Optional[float]:
    """Gerealiseerde omzetgroei (afgekapt) min ingeprijsde groei, in procentpunten.

    Positief: de koers rekent op minder groei dan het bedrijf de afgelopen drie
    jaar liet zien. De ingeprijsde groei komt uit de genormaliseerde kasstroom
    (mediaan van vijf jaar), die bij een groeier achterloopt; de marge valt
    daardoor eerder te laag dan te hoog uit.
    """
    groei, ingeprijsd = rij.get("revenue_cagr"), rij.get("implied_growth")
    if groei is None or ingeprijsd is None:
        return None
    return round(100.0 * min(groei, COMPOUNDER_GROEI_KAP) - ingeprijsd, 1)


def _ruimte(waarde: Optional[float], koers: Optional[float]) -> Optional[int]:
    """Hoeveel procent `waarde` boven (+) of onder (-) de koers ligt."""
    if not waarde or not koers or waarde <= 0 or koers <= 0:
        return None
    return round(100.0 * (waarde / koers - 1.0))


def _groei_sinds_boekjaar(rij: Rij, vandaag: date) -> Optional[float]:
    """Factor waarmee de laatste jaarwinst sinds het boekjaareinde gegroeid zal zijn.

    Op de omzetgroei, met dezelfde kap als de groeimarge. Krimp telt niet mee:
    dit is een correctie in het voordeel van het aandeel, geen voorspelling.
    None als het boekjaareinde onbekend is.
    """
    einde = rij.get("boekjaar_einde")
    try:
        einde = einde if isinstance(einde, date) else date.fromisoformat(str(einde)[:10])
    except ValueError:
        return None
    jaren = min(max((vandaag - einde).days / 365.25, 0.0), ANKER_MAX_JAREN_OUD)
    groei = min(max(rij.get("revenue_cagr") or 0.0, 0.0), COMPOUNDER_GROEI_KAP)
    return (1.0 + groei) ** jaren


def prijsankers(rij: Rij, vandaag: Optional[date] = None) -> dict[str, Any]:
    """De koers langs vier ankers, in procenten ruimte. None = anker ontbreekt."""
    koers = rij.get("price")
    jaren = (rij.get("hist_relative") or {}).get("years_available") or 0
    factor = _groei_sinds_boekjaar(rij, vandaag or date.today())

    def eigen(veld: str) -> Optional[int]:
        waarde = rij.get(veld)
        if jaren < ANKER_MIN_JAREN or factor is None or waarde is None:
            return None
        return _ruimte(waarde * factor, koers)

    return {
        "model": _ruimte(rij.get("combined_fv"), koers),
        "eigen_kw": eigen("waarde_pe"),
        "eigen_ev": eigen("waarde_ev_ebitda"),
        "analisten": _ruimte(rij.get("analyst_target_raw"), koers),
        "analisten_n": rij.get("analyst_n"),
    }


def is_duur(rij: Rij, vandaag: Optional[date] = None) -> bool:
    """Zeggen het model én elk beschikbaar anker uit de eigen historie: te duur?

    Zonder eigen historie valt er niets te bevestigen en is het antwoord nee: een
    ontbrekend cijfer mag een bedrijf niet naar onderen duwen.
    """
    a = prijsankers(rij, vandaag)
    eigen = [a[k] for k in ("eigen_kw", "eigen_ev") if a[k] is not None]
    return (bool(eigen) and a["model"] is not None and a["model"] < 0
            and all(e <= -DUUR_MARGE for e in eigen))


def _past_goedkoop(rij: Rij) -> bool:
    return ((rij.get("quality_score") or 0) >= GOEDKOOP_MIN_KWALITEIT
            and (rij.get("margin_of_safety") or -999) >= GOEDKOOP_MIN_KORTING
            and rij.get("rank_score") is not None)


def _past_compounder(rij: Rij) -> bool:
    marge = groeimarge(rij)
    return ((rij.get("quality_score") or 0) >= COMPOUNDER_MIN_KWALITEIT
            and (rij.get("revenue_cagr") or 0) >= COMPOUNDER_MIN_GROEI
            and marge is not None and marge >= COMPOUNDER_MIN_MARGE
            and not moat_rood(rij))


# ---------------------------------------------------------------------------
# Eén regel per bedrijf
# ---------------------------------------------------------------------------

def _bedrijf(rij: Rij) -> frozenset:
    return frozenset([rij.get("ticker")] + list(rij.get("dubbel_van") or []))


def een_per_bedrijf(rijen: list[Rij]) -> tuple[list[Rij], int]:
    """Houd per bedrijf de eerste (hoogst geplaatste) notering. Volgorde blijft."""
    gezien: set = set()
    uit, weg = [], 0
    for r in rijen:
        groep = _bedrijf(r)
        if groep & gezien:
            weg += 1
            continue
        gezien |= groep
        uit.append(r)
    return uit, weg


# ---------------------------------------------------------------------------
# Het geheel
# ---------------------------------------------------------------------------

def _regel(rij: Rij, spoor: str, waarom: str, vandaag: date) -> Rij:
    """Een kopie met de wachtrijvelden erbij; de rij in de cache blijft ongemoeid.

    De ruwe ankervelden gaan er weer uit: `prijsankers` zegt hetzelfde, leesbaar.
    """
    kaal = {k: v for k, v in rij.items() if k not in ANKERVELDEN}
    return {**kaal, "wachtrij_spoor": spoor, "wachtrij_waarom": waarom,
            "wachtrij_krimper": is_krimper(rij), "wachtrij_moat_rood": moat_rood(rij),
            "wachtrij_duur": spoor == "compounder" and is_duur(rij, vandaag),
            "prijsankers": prijsankers(rij, vandaag), "groeimarge": groeimarge(rij)}


def _waarom_goedkoop(r: Rij) -> str:
    tekst = (f"Kwaliteit {r.get('quality_score'):g}/10 · "
             f"{r.get('margin_of_safety'):.0f}% onder de modelwaarde")
    if is_krimper(r):
        tekst += f" · omzet krimpt {100 * r['revenue_cagr']:.0f}% per jaar"
    if moat_rood(r):
        tekst += " · moat-profiel rood"
    return tekst


def _waarom_compounder(r: Rij, vandaag: date) -> str:
    tekst = (f"Kwaliteit {r.get('quality_score'):g}/10 · omzet "
             f"+{100 * r['revenue_cagr']:.0f}% per jaar · koers prijst "
             f"{r.get('implied_growth'):+.1f}% in")
    if is_duur(r, vandaag):
        tekst += " · duur tegen het model en de eigen historie"
    return tekst


def _met_gezakte_duren(compounders: list[Rij], vandaag: date) -> tuple[list[Rij], int]:
    """De eerste PER_SPOOR betaalbare compounders, met daaronder de dure die zakten.

    Elke dure die zonder deze regel hoger had gestaan dan de laatst getoonde
    betaalbare, blijft zichtbaar. Zo zie je wat de regel deed; een lijst waar
    dingen ongemerkt uit verdwijnen ga je wantrouwen. Geeft ook het totaal aan
    dure kandidaten terug.
    """
    duur = [r for r in compounders if is_duur(r, vandaag)]
    betaalbaar = [r for r in compounders if not is_duur(r, vandaag)][:PER_SPOOR]
    if len(betaalbaar) < PER_SPOOR:
        gezakt = duur[:PER_SPOOR]
    else:
        gezakt = [r for r in compounders[:compounders.index(betaalbaar[-1])]
                  if is_duur(r, vandaag)]
    return betaalbaar + gezakt, len(duur)


def bouw(rijen: list[Rij], vandaag: Optional[date] = None) -> dict:
    """De wachtrij in twee sporen, met de telling van wat er afviel en waarom."""
    vandaag = vandaag or date.today()

    basis = [r for r in rijen if beoordeelbaar(r)]
    onderzocht = [r for r in basis if al_onderzocht(r, vandaag)]
    vrij = [r for r in basis if not al_onderzocht(r, vandaag)]

    # Spoor 1: op de bestaande rangscore (korting, kwaliteit, vertrouwen).
    goedkoop = sorted((r for r in vrij if _past_goedkoop(r)),
                      key=lambda r: -r["rank_score"])
    goedkoop, dubbel_1 = een_per_bedrijf(goedkoop)
    gezond = [r for r in goedkoop if not kanttekening(r)]
    krimpers = [r for r in goedkoop if kanttekening(r)]

    spoor_1 = ([_regel(r, "goedkoop", _waarom_goedkoop(r), vandaag) for r in gezond[:PER_SPOOR]]
               + [_regel(r, "goedkoop", _waarom_goedkoop(r), vandaag)
                  for r in krimpers[:KRIMPERS_ONDERAAN]])

    # Spoor 2: wie al in spoor 1 past hoort daar; geen bedrijf in beide lijsten.
    al_in_1 = set()
    for r in goedkoop:
        al_in_1 |= _bedrijf(r)
    compounders = sorted(
        (r for r in vrij if _past_compounder(r) and not (_bedrijf(r) & al_in_1)),
        key=lambda r: (MOAT_RANG.get(r.get("moat_niveau"), 1),
                       -(groeimarge(r) or 0), -(r.get("quality_score") or 0)))
    compounders, dubbel_2 = een_per_bedrijf(compounders)
    getoond, n_duur = _met_gezakte_duren(compounders, vandaag)
    spoor_2 = [_regel(r, "compounder", _waarom_compounder(r, vandaag), vandaag) for r in getoond]

    return {
        "sporen": [
            {"code": "goedkoop", "titel": "Goedkope kwaliteit",
             "rijen": spoor_1, "kandidaten": len(gezond), "krimpers": len(krimpers), "duur": 0},
            {"code": "compounder", "titel": "Compounders tegen een redelijke prijs",
             "rijen": spoor_2, "kandidaten": len(compounders) - n_duur, "krimpers": 0,
             "duur": n_duur},
        ],
        "tellingen": {
            "beoordeelbaar": len(basis),
            "al_onderzocht": len(onderzocht),
            "tweede_noteringen": dubbel_1 + dubbel_2,
            # Zolang dit gelijk is aan `beoordeelbaar` is het moat-niveau nog
            # niet berekend (eerste ronde na de deploy) en doet het niet mee.
            "zonder_moat": sum(1 for r in basis if not r.get("moat_niveau")),
            # Idem voor de ankers uit de eigen historie: die vullen zich pas bij
            # de eerste herberekening na de deploy.
            "zonder_ankers": sum(1 for r in basis if not r.get("waarde_pe")
                                 and not r.get("waarde_ev_ebitda")),
        },
        "regels": REGELS,
        "peildatum": vandaag.isoformat(),
    }
