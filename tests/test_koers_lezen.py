"""Wat de koers al weet: de koers in twee stukken en de koers op de scenariolijn.

Bewaakt drie dingen:

1. **De rekensom klopt en rekent niets bij.** Het blok gebruikt alleen de EPV,
   de scenario's en de kansgewogen waarde uit het rapport. Nu plus groei is de
   koers, en de posities op de lijn volgen de volgorde van de getallen.
2. **Een ontbrekend getal laat het deel weg.** Geen EPV, geen balk. Scenario's
   die door elkaar lopen, geen lijn. Raden is erger dan zwijgen.
3. **De pagina zegt het in woorden.** Accenture staat onder zijn pessimistische
   scenario; dat is het belangrijkste feit van dat rapport en het hoort er in
   gewone taal te staan.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import analyses as analyses_mod
from engine import koers_lezen as K

SCEN = {"pessimistisch": 80.0, "basis": 100.0, "optimistisch": 130.0}


def test_twee_stukken_tellen_op_tot_de_koers():
    s = K.twee_stukken(170.0, 68.0)
    assert s["geval"] == "groei"
    assert abs(s["nu"] + s["toekomst"] - 170.0) < 1e-9
    assert abs(s["pct_nu"] + s["pct_toekomst"] - 100.0) < 0.2
    assert s["pct_toekomst"] == 60.0


def test_epv_boven_de_koers_betekent_geen_groei_in_de_koers():
    s = K.twee_stukken(28.0, 41.0)
    assert s["geval"] == "geen_groei"
    assert s["toekomst"] == 0.0
    assert s["onder_nu_pct"] == 31.7


def test_zonder_epv_of_koers_geen_balk():
    assert K.twee_stukken(None, 50.0) is None
    assert K.twee_stukken(50.0, None) is None
    assert K.twee_stukken(50.0, 0) is None, "een EPV van nul is geen bodem"


def test_positie_op_de_lijn():
    assert K.scenariolijn(70, SCEN)["positie"] == "onder_laag"
    assert K.scenariolijn(90, SCEN)["positie"] == "laag_basis"
    assert K.scenariolijn(100, SCEN)["positie"] == "basis_hoog"
    assert K.scenariolijn(120, SCEN)["positie"] == "basis_hoog"
    assert K.scenariolijn(140, SCEN)["positie"] == "boven_hoog"


def test_posities_volgen_de_getallen_en_blijven_binnen_de_lijn():
    for koers in (40, 90, 200):
        l = K.scenariolijn(koers, SCEN, kansgewogen=101)
        posities = [p["pos"] for p in l["punten"]]
        assert posities == sorted(posities)
        for p in posities + [l["koers_pos"], l["kansgewogen_pos"]]:
            assert 0 < p < 100


def test_dicht_bij_elkaar_liggende_labels_wijken_uit():
    l = K.scenariolijn(31.38, {"pessimistisch": 30.03, "basis": 53.2, "optimistisch": 58.34})
    rijen = [p["rij"] for p in l["punten"]]
    assert rijen[1] != rijen[2], "basis en optimistisch liggen te dicht bij elkaar voor één regel"


def test_door_elkaar_gelopen_of_onvolledige_scenarios_geven_geen_lijn():
    assert K.scenariolijn(100, {"pessimistisch": 120, "basis": 100, "optimistisch": 130}) is None
    assert K.scenariolijn(100, {"basis": 100, "optimistisch": 130}) is None
    assert K.scenariolijn(100, {}) is None


def test_actuele_koers_gaat_voor_de_peildatum():
    a = {"koers_getal": 100.0, "nu_koers": 90.0, "epv": 60.0, "scenarios": SCEN}
    assert K.lees(a)["bron"] == "nu"
    assert K.lees(a)["koers"] == 90.0
    a["nu_koers"] = None
    assert K.lees(a)["bron"] == "peildatum"


def test_kansen_uit_de_samenvatting():
    acn = analyses_mod.get_analyse("ACN")
    assert acn["scenario_kansen"] == {"pessimistisch": 30.0, "basis": 50.0, "optimistisch": 20.0}


def test_elk_rapport_met_scenarios_geeft_een_lijn():
    """Een rapport met een scenariotabel hoort ook een lijn op te leveren."""
    for samenvatting in analyses_mod.get_all_summaries():
        a = analyses_mod.get_analyse(samenvatting["ticker"])
        if len(a["scenarios"]) == 3:
            assert K.lees(a)["lijn"] is not None, a["ticker"]


LEESBLOKKEN_V11 = """
- **Wat de koers al weet:** Van de 171 dollar betaal je rond 151 voor het bedrijf zoals het nu is (de EPV) en rond 20 voor groei.
- **Waar wij afwijken:** Iedereen weet dat AI het aantal uren raakt. De koers neemt aan dat de kasstroom krimpt.
- **De knop:** De omzetgroei. Een procentpunt groei meer of minder is rond 30 dollar per aandeel.
- **Scenario's in gewone woorden:** De koers ligt onder het pessimistische scenario.
  - Pessimistisch: AI halveert het aantal uren per opdracht.
  - Basis: nieuwe AI-opdrachten vullen het verlies aan.
  - Optimistisch: Accenture wordt de bouwer van AI bij grote klanten.
"""


def test_rapport_met_de_leesblokken_van_methodiek_v11_wordt_nog_goed_gelezen(tmp_path):
    """De methodiek (v1.1, 9 dec 2026) zet vier extra bullets in de samenvatting.

    De site leest de samenvatting op labels (Oordeel, Fair value, EPV, Upside)
    en zoekt de scenariotabel op zijn kop. De nieuwe bullets mogen daar niets
    aan veranderen. Ze staan tussen de reverse DCF en de grootste kans, zoals
    in TEMPLATE.md.
    """
    bron = os.path.join(analyses_mod.ANALYSES_DIR, "ACN.md")
    tekst = open(bron, encoding="utf-8").read()
    anker = "- **Grootste kans:**"
    assert tekst.count(anker) == 1
    nieuw = tmp_path / "ACN.md"
    nieuw.write_text(tekst.replace(anker, LEESBLOKKEN_V11.strip() + "\n" + anker),
                     encoding="utf-8")

    oud = analyses_mod._parse_bestand(bron)
    met = analyses_mod._parse_bestand(str(nieuw))
    for veld in ("oordeel", "fair_value_getal", "fair_value_kansgewogen", "epv",
                 "upside", "scenarios", "scenario_kansen", "score", "koers_getal"):
        assert met[veld] == oud[veld], veld
    assert [s["nr"] for s in met["secties"]] == list(range(1, 16))


def test_accenture_staat_onder_zijn_pessimistische_scenario():
    from tests.test_analyses import _app
    html = _app({}).test_client().get("/analyses/ACN").get_data(as_text=True)
    assert "Wat de koers al weet" in html
    assert "onder het pessimistische scenario" in html
    assert "USD 151,42" in html, "het bedrijf zoals het nu is (EPV)"
    assert "12% van de koers" in html, "het deel dat groei is"
