# Research: WKL — Wolters Kluwer N.V.

> **Stage 1 output van cowork.** Claude Code neemt het over voor JSON-injectie, validator en deploy.
> Methode: `research/METHODE.md`. Structuur: `research/TEMPLATE.md`.
> Versie 3.0 (peildatum 2026-12-08, koers €93,30) is een update van versie 2.0 (2026-07-02, koers €57,56).
> Nieuw verwerkt: halfjaarcijfers 2026, negenmaandsupdate 2026, cyberincident van 29 november 2026,
> nieuwe rente, ERP en koers, en de cascade-leesregel voor de scorekaart (vastgesteld na ACN, aug 2026).
> De historie 2015-2025 is ongewijzigd overgenomen uit versie 2.0.

---

## Bronnen-inventaris (Stap 0.5)

```
Jaar 2025 — HOOG
  Bron: Wolters Kluwer 2025 Full-Year Report persbericht (25-02-2026), GlobeNewswire
  URL:  https://www.globenewswire.com/news-release/2026/02/25/3244280/0/en/Wolters-Kluwer-2025-Full-Year-Report.html
  Daadwerkelijk geopend: ja (volledig gelezen)
  Cijfers overgenomen: omzet 6.125, organische groei +6%, adjusted operating profit 1.687
                       (marge 27,5%), IFRS operating profit 1.735, IFRS nettowinst 1.308,
                       adjusted net profit 1.225, diluted adjusted EPS 5,29, diluted IFRS EPS 5,64,
                       gewogen gem. verwaterde aandelen 231,8 mln, ultimo 226,2 mln,
                       CFO 1.668, capex 303, adjusted FCF 1.348, dividend 2,52,
                       buyback 1.100 (8,6 mln à €128,45), nettoschuld 4.024, bruto schuld 4.972,
                       net-debt/EBITDA 2,0x, eigen vermogen 798, totale activa 9.584,
                       goodwill 4.787, ROIC 18,0%, divisie- en regiosplitsing, guidance 2026,
                       adjusted EBITDA 2.007, IFRS EBITDA 2.212, adj. net financing costs 86,
                       benchmark tax rate 23,6%, M&A 2025 (RASi 386, Brightflag 436, Libra ≤90,
                       FRR-divestment netto 399, boekwinst 232)
  Cijfers NIET overgenomen: SBC apart (niet in persbericht), current ratio (geen volledige
                       balansdetaillering in persbericht), omzet per regio in € absoluut

Jaar 2024 — HOOG
  Bron: Wolters Kluwer 2024 Full-Year Report persbericht (26-02-2025), GlobeNewswire
  URL:  https://www.globenewswire.com/news-release/2025/02/26/3032585/0/en/Wolters-Kluwer-2024-Full-Year-Report.html
  Daadwerkelijk geopend: ja (volledig gelezen)
  Cijfers overgenomen: omzet 5.916 (+6% org), adj OP 1.600 (marge 27,1%), IFRS OP 1.441,
                       IFRS nettowinst 1.079, adj net profit 1.185, diluted adj EPS 4,97,
                       diluted IFRS EPS 4,52, verwaterde aandelen 238,4 mln, CFO 1.654,
                       capex 313, adj FCF 1.276, dividend 2,33 (totaal 545), buyback 1.000
                       (6,7 mln à €149,23), nettoschuld 3.134, bruto schuld 4.090, ND/EBITDA 1,6x,
                       eigen vermogen 1.545, totale activa 9.498, goodwill 4.710, ROIC 18,1%,
                       adj EBITDA 1.930, IFRS EBITDA 1.920, divisies, regio (NA 64%/EU 28%/RoW 8%)
  Cijfers NIET overgenomen: SBC apart, current ratio

Jaar 2023 — HOOG
  Bron: vergelijkende kolom in Wolters Kluwer 2024 Full-Year Report (zelfde URL als 2024)
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: omzet 5.584 (+6% org), adj OP 1.476 (26,4%), IFRS OP 1.323,
                       IFRS nettowinst 1.007, adj net profit 1.119, diluted adj EPS 4,55,
                       diluted IFRS EPS 4,09, verwaterde aandelen 246,0 mln, CFO 1.545,
                       capex 323, adj FCF 1.164, dividend 2,08 (totaal 500), buyback 1.000
                       (8,7 mln à €114,44), nettoschuld 2.612, bruto schuld 3.749, ND/EBITDA 1,5x,
                       eigen vermogen 1.749, totale activa 9.094, goodwill 4.322, ROIC 16,8%,
                       adj EBITDA 1.775, IFRS EBITDA 1.768
  Cijfers NIET overgenomen: SBC apart, current ratio

Jaren 2021 en 2022 — HOOG
  Bron: Wolters Kluwer 2022 Full-Year Report persbericht (22-02-2023), GlobeNewswire
  URL:  https://www.globenewswire.com/en/news-release/2023/02/22/2612844/0/en/Wolters-Kluwer-2022-Full-Year-Report.html
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: 2022: omzet 5.453 (+6% org), adj OP 1.424 (26,1%), IFRS OP 1.333,
                       IFRS NW 1.027, adj NP 1.059, adj EPS 4,14, IFRS EPS 4,01, aandelen 255,8,
                       CFO 1.582, capex 295, adj FCF 1.220, DPS 1,81, buyback 1.000
                       (10,1 mln à €98,75), nettoschuld 2.253, ND/EBITDA 1,3x, ROIC 15,5%.
                       2021: omzet 4.771 (+6% org), adj OP 1.205 (25,3%), IFRS OP 1.012,
                       IFRS NW 728, adj NP 885, adj EPS 3,38, IFRS EPS 2,78, aandelen 261,8,
                       CFO 1.292, capex 239, adj FCF 1.010, buyback 410, nettoschuld 2.131,
                       ND/EBITDA 1,4x, ROIC 13,7%
  Cijfers NIET overgenomen: DPS 2021 (zie aggregator-regel), balansdetail (EV/activa in EUR)

Jaren 2019 en 2020 — HOOG
  Bron: Wolters Kluwer 2020 Full-Year Report persbericht (24-02-2021), GlobeNewswire
  URL:  https://www.globenewswire.com/news-release/2021/02/24/2181083/0/en/Wolters-Kluwer-2020-Full-Year-Report.html
  Aanvullend: Wolters Kluwer 2019 Full-Year Report (26-02-2020),
  URL:  https://www.globenewswire.com/news-release/2020/02/26/1990636/0/en/Wolters-Kluwer-2019-Full-Year-Report.html
  Daadwerkelijk geopend: ja (beide)
  Cijfers overgenomen: 2020: omzet 4.603 (+2% org), adj OP 1.124 (24,4%), IFRS OP 972,
                       IFRS NW 721, adj NP 835, adj EPS 3,13, IFRS EPS 2,70, aandelen 266,6,
                       CFO 1.197, capex 231, adj FCF 907, DPS 1,36, buyback 350 (5,1 mln à €68,41),
                       nettoschuld 2.383, ND/EBITDA 1,7x, ROIC 12,3%.
                       2019: omzet 4.612 (+4% org), adj OP 1.089 (23,6%), IFRS OP 908,
                       IFRS NW 669, adj NP 790, adj EPS 2,90, IFRS EPS 2,46, aandelen 272,2,
                       CFO 1.102, capex 226, adj FCF 807, DPS 1,18, buyback 350 (5,5 mln à €63,80),
                       nettoschuld 2.199, ND/EBITDA 1,6x, ROIC 11,8%
  Cijfers NIET overgenomen: eigen vermogen in EUR (niet in persbericht opgenomen)

Jaren 2017 en 2018 — HOOG
  Bron: Wolters Kluwer 2018 Full-Year Report persbericht (20-02-2019), GlobeNewswire
  URL:  https://www.globenewswire.com/news-release/2019/02/20/1738056/0/en/Wolters-Kluwer-2018-Full-Year-Report.html
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: 2018: omzet 4.260 (+4% org), adj OP 980 (23,0%), IFRS OP 961,
                       IFRS NW 657, adj NP 683, adj EPS 2,45, IFRS EPS 2,35, aandelen 278,8,
                       CFO 934, capex 214, adj FCF 762, DPS 0,98, buyback 550 (11,5 mln),
                       nettoschuld 1.994 (pre-IFRS 16; IFRS16-restated 2.249, ND/EBITDA 1,8x),
                       ROIC 10,9% (restated 10,6%).
                       2017 (IFRS 15-restated): omzet 4.368 (+3% org, IAS 18-basis), adj OP 970
                       (22,2%), IFRS OP 830, IFRS NW 637, adj NP 639, adj EPS 2,22, IFRS EPS 2,21,
                       aandelen 287,7, CFO 940, capex 210, adj FCF 746, DPS 0,85, buyback 302,
                       nettoschuld 2.069, ND/EBITDA 1,8x, ROIC 10,0%
  Cijfers NIET overgenomen: eigen vermogen in EUR

Jaren 2015 en 2016 — HOOG
  Bron: Wolters Kluwer 2016 Full-Year Report persbericht (22-02-2017), GlobeNewswire
  URL:  https://www.globenewswire.com/news-release/2017/02/22/926171/0/en/Wolters-Kluwer-2016-Full-Year-Report.html
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: 2016: omzet 4.297 (+3% org), adj OP 950 (22,1%), IFRS OP 766,
                       IFRS NW 490, adj NP 618, adj EPS 2,10, IFRS EPS 1,66, CFO 927, capex 224,
                       adj FCF 708, DPS 0,79, buyback 200 (5,8 mln), nettoschuld 1.927,
                       ND/EBITDA 1,7x, ROIC 9,8%.
                       2015: omzet 4.208 (+3% org), adj OP 902 (21,4%), IFRS OP 667, IFRS NW 423,
                       adj NP 583, adj EPS 1,96, IFRS EPS 1,42, CFO 843, adj FCF 647, DPS 0,75,
                       nettoschuld 1.788, ROIC 9,3%
  Cijfers NIET overgenomen: verwaterde aandelen 2015/2016 (persbericht noemt alleen
                       procentuele daling), capex 2015 in € (alleen "4,5% van omzet"),
                       buyback-bedrag 2015 (alleen anti-dilutieprogramma)

Q1/H1 2026 — HOOG (context, geen jaartabel)
  Bron: Wolters Kluwer First-Quarter 2026 Trading Update (06-05-2026), GlobeNewswire
  URL:  https://www.globenewswire.com/news-release/2026/05/06/3288504/0/en/wolters-kluwer-first-quarter-2026-trading-update.html
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: organische groei Q1 +5% (recurring 85% van omzet, +7%; cloud 23%, +14%),
                       adj OP +11% CC, nettoschuld 31-03-2026 3.788 (ND/EBITDA 1,9x),
                       aandelen uitstaand 224,5 mln, buyback 2026 tot 500 (164 gedaan per 4 mei,
                       2,3 mln à €71,71), guidance herbevestigd, kalender (HY 5-8-2026, 9M 4-11-2026)

H1 2026 — HOOG (TTM-rij en kapitaalstructuur)
  Bron: Wolters Kluwer 2026 Half-Year Report (05-08-2026), GlobeNewswire
  URL:  https://www.globenewswire.com/news-release/2026/08/05/3339046/0/en/Wolters-Kluwer-2026-Half-Year-Report.html
  Daadwerkelijk geopend: ja (eerste 100.000 tekens; de toelichtingen per aandeel achteraan niet)
  Cijfers overgenomen: omzet 3.033 (H1'25 3.052; +4% CC, +5% org.), recurring 85% (+7% org.),
                       cloud 24% (+14% org.), adj. OP 893 (865), marge 29,4% (28,4%), adj. NP 637 (631),
                       dil. adj. EPS 2,83 (2,70), IFRS OP 820 (765), IFRS NW 580 (553), IFRS EPS 2,57 (2,36),
                       CFO 694 (670), netto capex 143 (147), adj. FCF 533 (505), betaalde winstbelasting
                       220 (192), benchmark tax 23,8%, adj. financieringslasten 56 (38), nettoschuld 4.024,
                       ND/EBITDA 2,0x, ROIC 18,2%, bruto schuld 5.548, beschikbare kas 1.211, aandelen
                       uitstaand 223,2 mln, gew. verwaterd 225,3 mln, interimdividend 1,01, buyback H1 215,
                       divisiecijfers H1, guidance 2026 incl. alle onderliggende aannames, obligatie
                       €500 mln 3,625% (22-06-2026), vervroegde aflossing obligatie sep-2026 (02-07-2026),
                       overname Marosa (EV €112 mln), AI-adoptiecijfers
  Cijfers NIET overgenomen: balanstotaal en eigen vermogen per 30-06 (niet in het geopende deel)

9M 2026 — HOOG (context, geen jaartabel)
  Bron: Wolters Kluwer 2026 Nine-Month Trading Update (04-11-2026), via Ritzau/GlobeNewswire
  URL:  https://via.ritzau.dk/pressemeddelelse/15269032/wolters-kluwer-nv
        (zelfde bericht op https://www.wolterskluwer.com/en/news/wolters-kluwer-2026-nine-month-trading-update)
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: organische groei 9M 6% (H1 5%), recurring 85% (+7%), cloud 24% (+15%), print 4%
                       (-100 bp op groepsgroei), adj. OP +10% CC, adj. FCF +3% CC, nettoschuld 4.070
                       (30-09), ND/EBITDA 2,0x, dividend betaald 9M 547, netto acquisities 145, FX -2%
                       (€/$ 1,16), divisie- en regiogroei, intrekking 7,8 mln eigen aandelen (18-09),
                       uitstaand 222,4 mln (30-09), buyback 2026 264 t/m 03-11, mandaat 2027 tot €75 mln,
                       verkoop Duitse consumentenfiscaal-activiteit (€40 mln), guidance herbevestigd,
                       financiële kalender 2027
  Cijfers NIET overgenomen: absolute omzet en winst 9M (niet gepubliceerd in een trading update)

Q4 2026 tot peildatum — HOOG (beursmeldingen)
  Bron: Share buyback transaction details 26-11 t/m 02-12-2026 (03-12-2026)
  URL:  https://www.wolterskluwer.com/en/news/share-buyback-transaction-details-november-26-december-2-2026
  Cijfers overgenomen: cumulatief 2026: 4.018.152 aandelen voor €275,6 mln, gem. €68,59
  Cyberincident (29-11-2026): bedrijfsverklaring zoals weergegeven door De Belegger en Cybernews;
  de claim van DireWolf (17,92 TB) via Lawyers Weekly / Accountants Daily (zie sectie 13)

AGGREGATOR-bronnen (aanvullend, expliciet gelabeld):
  - StockAnalysis.com (https://stockanalysis.com/quote/ams/WKL/statistics/ en /financials/):
    koers/marktkap-snapshot, aandelen 223,88 mln, institutioneel eigendom 57,2%, insiders 0,25%,
    beta 5j 0,15, EBITDA 2021 1.485 / 2022 1.799 (EUR), eigen vermogen 2021 2.417 / 2022 2.310
    (EUR), DPS 2021 1,57, consensus 3j omzet +4,4%/EPS +9,0%, koersdoel ~€103-104
  - MacroTrends WTKWY (USD, ADR — alleen ter indicatie eigen vermogen/activa 2015-2020, NIET
    in EUR-tabellen opgenomen): https://www.macrotrends.net/stocks/charts/WTKWY/wolters-kluwer/
  - Trading Economics (NL 10-jaars rente 3,30%, 08-12-2026; was 3,03% op 02-07-2026):
    https://tradingeconomics.com/netherlands/government-bond-yield
  - Damodaran implied ERP 4,62% per 01-12-2026 (homepage, "Trailing 12 month, with adjusted payout"):
    https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm
    Europa-betas jan 2026 (betaEurope.xls, in versie 2.0 geopend en uitgelezen: Information Services
    levered beta 0,82, unlevered cash-corrected 0,44; volgende update januari 2027):
    https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datacurrent.html
  - Koers 08-12-2026 €93,30 (slot, De Belegger, artikel cyberincident); kruiscontrole InvestSmart/
    Morningstar-data: slot 04-12 €91,94, slot 07-12 €92,50:
    https://www.debelegger.nl/post/wolters-kluwer-onderzoekt-cyberincident-datadiefstal-18-terabyte
    https://www.investsmart.com.au/security/ams/wkl/wolters-kluwer/share-price
  - StockAnalysis statistieken (stand 23-10-2026): koersdoel gemiddeld €91,22 (16 analisten, Buy),
    consensusgroei 3 jaar omzet 4,61% en EPS 9,08%, beta 5j 0,18, institutioneel 56,25%, insiders 0,25%
  - Trivano (analistenadviezen per bank, jul-okt 2026): https://www.trivano.com/aandeel/wolters-kluwer.508-55.beleggingsadvies
  - Hargreaves Lansdown director deals (insidertransacties feb 2026, volumes en koersen):
    https://www.hl.co.uk/shares/shares-search-results/w/wolters-kluwer-cva-eur0.12-5671519/director-deals
  - InsiderScreener (insider-transacties, met gemarkeerde parsingfouten):
    https://www.insiderscreener.com/en/company/wolters-kluwer-nv
  - Morningstar (moat-downgrade naar Narrow):
    https://www.morningstar.com/stocks/downgrading-wolters-kluwer-thomson-reuters-moats-narrow-ai-disruption-potential
  - TipRanks / MarketScreener (analistenconsensus): https://www.tipranks.com/stocks/nl:wkl/forecast

Zelf-check uitgevoerd: elk numeriek cel in de tabellen hieronder is traceerbaar naar een van
bovenstaande geopende bronnen. Cellen zonder bron staan op "—" en zijn genoteerd in sectie 13
onder ontbrekende data.
```

**Bronnen-inventaris-conclusie:** alle elf jaren 2015-2025 zijn gedekt met HOOG-bronnen (officiële full-year persberichten met IFRS-cijfers, elk daadwerkelijk geopend). Aggregators zijn alleen gebruikt voor aanvullende context (marktdata, consensus, beta, enkele balansdetails 2021-2022) en zijn overal expliciet gelabeld. Daarmee is de dekking wezenlijk beter dan in de vorige versie van deze analyse (die 2015-2019 leeg liet). Resterende gaten: SBC per jaar, current/quick ratio, eigen vermogen 2015-2020 in EUR — genoteerd in sectie 13.

---

## Metadata
- **Ticker (bare):** WKL
- **Yahoo symbol:** WKL.AS
- **Exchange:** AEX (Euronext Amsterdam)
- **Sector (GICS-achtig):** Industrie / Professionele diensten (Information Services)
- **Industrie:** Professionele informatie, software en services (health, tax, legal, finance, compliance)
- **Land:** Nederland (Alphen aan den Rijn)
- **Peildatum analyse:** 2026-12-08
- **Koers op peildatum:** 93,30
- **Valuta:** EUR
- **Marktkapitalisatie:** EUR 20,8 mld
- **Marktkap in mln (lokale valuta):** 20750
- **Free float pct:** ~99% (insiders 0,25%; geen controlerende aandeelhouder)
- **Indexlidmaatschap:** AEX, Stoxx Europe 600
- **Domein:** wolterskluwer.com

---

## 1. Executive summary

- **Kernthese:** Wolters Kluwer verkoopt vakinformatie en software aan artsen, accountants, juristen en compliance-afdelingen, waar fouten duur zijn. Bijna 85% van de omzet is terugkerend en de organische groei ligt al jaren rond 6%. In 2025 en begin 2026 halveerde de koers op de angst dat generatieve AI dit werk overneemt. Sinds juli is de koers met ruim 60% hersteld: de halfjaarcijfers en de negenmaandsupdate lieten geen AI-schade zien, de groei versnelde in het derde kwartaal en de eigen AI-producten worden breed afgenomen (UpToDate Expert AI bij meer dan 95% van de grote Amerikaanse zorgklanten). Het aandeel is daarmee geen extreem koopje meer; de markt rekent nu met bescheiden groei in plaats van met krimp. De open vraag blijft of AI de prijsmacht op lange termijn aantast. Daarbij komt sinds eind november een onopgehelderd cyberincident.
- **Oordeel** (enum): **HOLD**
- **Fair value basis** (lokale valuta): 139,67
- **Fair value kansgewogen**: 124,64
- **EPV per aandeel** (Earnings Power Value, zonder groeipremie): 52,71
- **Upside pct**: 49,7
- **Fair value scenarios**:

| Scenario | Fair value | Upside % | FCF groei % | WACC % | Kans % |
|---|---|---|---|---|---|
| Pessimistisch | 50,67 | -45,7 | -2,0 | 8,17 | 30 |
| Basis | 139,67 | 49,7 | 5,0 | 7,17 | 50 |
| Optimistisch | 198,00 | 112,2 | 7,5 | 6,67 | 20 |

- **Reverse-DCF impliciete groei pct**: 1,3 (constante groei van de vrije kasstroom over tien jaar en in de eindwaarde, bij WACC 7,17% en kasstromen halverwege het jaar; in juli was dit -2%)
- **Grootste kans:** De eigen AI-producten slaan aan (UpToDate Expert AI, agentische modules in CCH Axcess, 17.000 Libra-licenties) en kunnen de prijs per klant verhogen, waardoor de groei boven de 6% uitkomt.
- **Grootste risico:** Generatieve AI drukt op termijn de prijzen en het aantal gebruikers per klant, terwijl het cyberincident van november het vertrouwen in de omgang met gevoelige klantdata kan schaden.
- **IPO-correctie van toepassing?** Nee (genoteerd sinds 1987).
- **Wat is er veranderd sinds versie 2.0 (juli 2026):** de koers steeg van €57,56 naar €93,30; de risicovrije rente steeg van 3,03% naar 3,30% en de ERP van 4,23% naar 4,62%, waardoor de WACC in het basisscenario steeg van 6,37% naar 7,17%; de basis-fair-value daalde daardoor van €170 naar €139,67; de scorekaart staat op 32/45 (was 31). Het oordeel blijft HOLD, maar om een andere reden: in juli zat het in de rubric-telling (met de cascade-leesregel van augustus was het toen 33 en KOOP geweest), nu in de waardering (PEG 1,90).

---

## 2. Bedrijfsprofiel

- **Beschrijving:** Wolters Kluwer levert vakinformatie, software en diensten aan professionals die geen fouten mogen maken: artsen en verpleegkundigen (klinische beslisondersteuning via UpToDate), accountants en fiscalisten (CCH Axcess, TeamMate), juristen en bedrijfsjuristen (Kluwer/Legisway, Brightflag), banken en verzekeraars (OneSumX, Wiz-producten voor compliance) en corporate-afdelingen (CT Corporation voor entity management, Enablon en TeamMate voor risk en ESG). Het bedrijf zit aan het eind van de waardeketen van kennis: het combineert geredigeerde, geverifieerde domeincontent met workflowsoftware die diep in de dagelijkse processen van de klant is geïntegreerd. Het probleem dat WKL oplost is regulatoire en professionele complexiteit: wetten, jurisprudentie, medische literatuur en boekhoudregels veranderen continu, en professionals hebben gevalideerde, actuele en aansprakelijkheidsbestendige antwoorden nodig. De omzet komt voor 83% uit terugkerende bronnen — abonnementen, cloudsoftware (21% van de omzet in 2025, +15% organisch) en onderhoudscontracten — aangevuld met transactionele omzet en een krimpend printsegment. Het unieke ten opzichte van generieke software- of contentaanbieders is de combinatie van beide: content zonder software is vervangbaar, software zonder gezaghebbende content ook, maar de integratie van de twee in gecertificeerde workflows is dat veel minder.
- **Geschiedenis:** De wortels gaan terug tot 1836, toen Jan-Berend Wolters in Groningen een schoolboekenuitgeverij begon; Æbele Kluwer startte zijn uitgeverij in 1889 in Deventer. Na een reeks fusies in het Nederlandse uitgeefwezen (Wolters-Noordhoff 1968, ICU 1972, Wolters-Samsom 1983) ontstond Wolters Kluwer in 1987, toen Kluwer fuseerde met Wolters-Samsom om een vijandige overname door Elsevier af te weren; het gecombineerde bedrijf werd genoteerd aan de Amsterdamse beurs. In de jaren negentig groeide het via acquisities uit tot een internationale juridisch-fiscale uitgever (o.a. CCH in de VS, 1995). Begin jaren 2000 volgde onder de in 2003 aangetreden CEO Nancy McKinstry de strategische pivot die het huidige bedrijf definieert: van print naar digitaal en van content naar geïntegreerde software. Print daalde van de meerderheid van de omzet naar een marginaal restsegment; digitale producten en diensten vormen nu ruim 90%. Grote mijlpalen waren de uitbouw van UpToDate in gezondheidszorg, CCH Axcess als cloudplatform voor accountants, en de verkoop van niet-kernactiviteiten (onderwijsuitgeverijen, transportmedia). De financiële crisis van 2008-2009 en de coronapandemie (organische groei zakte in 2020 slechts naar +2%) toonden de defensieve aard van het abonnementsmodel. Recente jaren: versnelling van cloudmigratie, overnames in compliance en legal software (Isabel Group 2024; RASi, Brightflag en Libra in 2025, samen circa €900 mln), verkoop van Finance, Risk & Regulatory Reporting (FRR, 2025, netto €399 mln met €232 mln boekwinst), en in februari 2026 de leiderschapswissel: Stacey Caywood volgde Nancy McKinstry op na 23 jaar CEO-schap. In 2025-2026 halveerde de beurskoers op AI-disruptievrees — de scherpste derating sinds de dotcom-periode, terwijl de operationele resultaten op koers bleven. Na de halfjaarcijfers van augustus 2026 en de negenmaandsupdate van november herstelde de koers van circa €57 naar boven de €90. In november 2026 vierde het bedrijf 190 jaar bestaan met de openingsgong op Euronext Amsterdam; eind november volgde een cyberincident waarbij een criminele groep claimt bijna 18 terabyte aan gegevens te hebben buitgemaakt (in onderzoek).
- **Bedrijfsmodel:** WKL verdient geld met abonnementen op digitale informatieproducten en software (recurring, 83% van omzet in 2025), aangevuld met transactionele diensten (bijvoorbeeld incorporations bij CT Corporation), licenties on-premise, implementatiediensten en een krimpende printtak. Cloudsoftware is de groeimotor: 21% van de omzet, +15% organisch. Prijszetting is per gebruiker of per module met jaarlijkse indexatie; retentie is hoog omdat producten in de kernprocessen van klanten zitten (een accountantskantoor stapt niet zomaar over van CCH Axcess, een ziekenhuis niet van UpToDate). De vijf divisies (2025-omzet): Health (€1.596 mln, 26%), Tax & Accounting (€1.660 mln, 27%), Financial & Corporate Compliance (€1.239 mln, 20%), Legal & Regulatory (€1.005 mln, 16%) en Corporate Performance & ESG (€625 mln, 10%). De marges verschillen sterk per divisie: T&A en FCC ruim 35%, L&R 18%, CP&ESG 7,5% (nog in investeringsfase).
- **IPO-context:** Wolters Kluwer is sinds de fusie van 1987 genoteerd aan (de voorloper van) Euronext Amsterdam — een beursleeftijd van bijna veertig jaar. Er is dus geen recente IPO, geen lock-up-problematiek en geen pre-IPO-financial-engineering-risico. De kapitaalstructuur is in de afgelopen tien jaar bewust geoptimaliseerd richting aandeelhoudersrendement: het aantal uitstaande aandelen daalde van circa 288 mln (gewogen verwaterd, 2017) naar 224,5 mln (maart 2026) door jaarlijkse inkoopprogramma's, terwijl de nettoschuld beheerst bleef (1,3x-2,0x EBITDA).
- **Klantprofiel:** Vrijwel volledig B2B en B2P (business-to-professional): ziekenhuizen, artsen, accountants- en belastingadvieskantoren (van Big Four tot mkb-kantoren), advocatenkantoren, bedrijfsjuridische afdelingen, banken, verzekeraars en corporates. De klantenbase is zeer gefragmenteerd — honderdduizenden instellingen en kantoren wereldwijd — waardoor geen enkele klant materieel is voor de omzet. Retentie op recurring omzet is structureel hoog (het persbericht 2025 meldt recurring groei van +7% organisch, boven de groepsgroei, wat op lage churn duidt). De klantconcentratie is daarmee een sterk punt: WKL heeft geen top-10-klantenrisico zoals veel enterprise-softwarebedrijven.
- **Oprichtingsjaar**: 1836 (J.B. Wolters; huidige vennootschap door fusie 1987)
- **IPO-datum**: 1987 (notering na fusie Wolters-Samsom/Kluwer; geen klassieke IPO)
- **IPO-koers** (lokale valuta): — (niet verifieerbaar binnen deze run; 1987-fusienotering)
- **Personeel** (FTE): ~21.100 (bedrijfsprofiel onder de halfjaar- en negenmaandsberichten 2026: "approximately 21,100 people"; in versie 2.0 stond ~21.900 volgens de about-us-pagina)
- **Landen actief**: 40+ landen, klanten in 180+ landen (bedrijfsopgave about-us; zelfde voorbehoud)
- **Klantconcentratie**: Geen materiële klantconcentratie; honderdduizenden professionele klanten, grootste klanten zijn Big Four-kantoren en grote ziekenhuisketens maar geen enkele klant is individueel materieel (geen concentratie-disclosure in persberichten — wat op zichzelf al aangeeft dat er geen meldingsplichtige concentratie is).

### Geografische spreiding (omzet)
| Regio | Omzet % | Valuta-exposure |
|---|---|---|
| Noord-Amerika | 63 | USD |
| Europa | 29 | EUR (deels GBP) |
| Azië-Pacific & rest van wereld | 8 | divers |

**Toelichting geografie:** De dominantie van Noord-Amerika (63% van de omzet in 2025) maakt WKL in de kern een dollarbedrijf met een euronotering: een verzwakkende dollar drukt de gerapporteerde cijfers fors. Dat was in Q1 2026 direct zichtbaar — de omzet daalde 3% gerapporteerd bij +4% in constante valuta, puur door een euro/dollar-beweging van 1,05 naar 1,17. De guidance 2026 hanteert €/$ 1,175 voor de marge en 1,13 voor de FCF. Kosten vallen deels in dezelfde valuta (natural hedge via Amerikaanse organisatie), maar de translatie-exposure op winst en waardering blijft de grootste valutafactor. Bron: FY2025- en Q1 2026-persberichten. Update december 2026: over de eerste negen maanden van 2026 kwam 63% van de omzet uit Noord-Amerika (+5% organisch), 29% uit Europa (+7%) en 8% uit Azië-Pacific en de rest van de wereld (+7%). Valuta kostte 2 procentpunt omzetgroei bij een gemiddelde koers van €/$ 1,16. Het bedrijf rekent voor: elke dollarcent beweging in de jaargemiddelde koers verandert de verwaterde aangepaste winst per aandeel met circa 4,5 eurocent, in tegengestelde richting.

### Segmenten
| Naam | Omzet % | Beschrijving |
|---|---|---|
| Tax & Accounting | 27 | Software en content voor accountants en fiscalisten (CCH Axcess, TeamMate); adj. marge 35,2%; kern van de cloudmigratie en het meest winstgevende groeisegment. |
| Health | 26 | Klinische beslisondersteuning (UpToDate), medische literatuur en drug information voor ziekenhuizen en zorgverleners; adj. marge 32,1%; defensief en sticky. |
| Financial & Corporate Compliance | 20 | Compliance-oplossingen voor banken, verzekeraars en corporates (CT Corporation, Wiz, Isabel); adj. marge 35,2%; deels transactioneel (incorporations). |
| Legal & Regulatory | 16 | Juridische informatie en legal-tech (Kluwer, Legisway, Brightflag) voor advocatuur en bedrijfsjuristen; adj. marge 18,2%; meest blootgesteld aan AI-substitutievrees. |
| Corporate Performance & ESG | 10 | EHS/ESG-, audit- en performance-software (Enablon, TeamMate+, CCH Tagetik); adj. marge 7,5%; investeringsfase met hoogste groeipotentieel. |

Update H1 2026 (omzet, organische groei, aangepaste marge; tussen haakjes de marge H1 2025): Health 774, +5%, 34,1% (33,0%); Tax & Accounting 847, +6%, 36,3% (36,8%); Financial & Corporate Compliance 569, +4%, 39,3% (33,3%, hoger door verkoop van FRR); Legal & Regulatory 523, +5%, 19,9% (20,1%); Corporate Performance & ESG 320, +7%, 9,7% (6,0%). Over negen maanden groeide Tax & Accounting Noord-Amerika nog 5% organisch tegen 7% een jaar eerder, door krimp in print en uitbestede dienstverlening; dat is het enige deelsegment met een duidelijke vertraging.

### Aandeelhouders (top 5)
| Naam | Belang % | Type (oprichter / PE / institutioneel / retail) |
|---|---|---|
| Institutionele beleggers (totaal) | 57,2 | institutioneel (StockAnalysis, AGGREGATOR) |
| Insiders (bestuur en commissarissen) | 0,25 | management |
| — individuele top-5 houders niet verifieerbaar binnen deze run | — | — |

- **Institutioneel eigendomstrend:** Stabiel tot licht dalend in de crash; het institutioneel eigendom van 57,2% (StockAnalysis, juni 2026) is normaal voor een AEX-hoofdfonds zonder controlerende aandeelhouder. Een substantiëlere trendanalyse (13F-achtige reeks) was binnen deze run niet uit een geverifieerde bron beschikbaar; de vorige piek-naar-dal-beweging suggereert dat momentum- en kwaliteitsfondsen zijn uitgestapt terwijl value-beleggers instappen, maar dat is interpretatie, geen gemeten feit.

---

## 3. Financieel — historische data (10 jaar + TTM)

Alle bedragen in EUR mln tenzij anders vermeld. "Adj." = benchmark-cijfers zoals door WKL gerapporteerd (non-IFRS); IFRS-cijfers staan er telkens naast. Bronnen per jaar: zie bronnen-inventaris en sectie 13. WKL rapporteert geen brutowinst-regel; die kolom is daarom weggelaten in plaats van geschat.

### Resultatenrekening

| Jaar | Omzet | Org. groei % | Adj. op. winst | Adj. marge % | IFRS op. winst | IFRS nettowinst | Adj. nettowinst | Adj. EPS (dil.) | IFRS EPS (dil.) | Aandelen mln (gew. dil.) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 4.208 | +3 | 902 | 21,4 | 667 | 423 | 583 | 1,96 | 1,42 | — |
| 2016 | 4.297 | +3 | 950 | 22,1 | 766 | 490 | 618 | 2,10 | 1,66 | — |
| 2017 | 4.368 | +3 | 970 | 22,2 | 830 | 637 | 639 | 2,22 | 2,21 | 287,7 |
| 2018 | 4.260 | +4 | 980 | 23,0 | 961 | 657 | 683 | 2,45 | 2,35 | 278,8 |
| 2019 | 4.612 | +4 | 1.089 | 23,6 | 908 | 669 | 790 | 2,90 | 2,46 | 272,2 |
| 2020 | 4.603 | +2 | 1.124 | 24,4 | 972 | 721 | 835 | 3,13 | 2,70 | 266,6 |
| 2021 | 4.771 | +6 | 1.205 | 25,3 | 1.012 | 728 | 885 | 3,38 | 2,78 | 261,8 |
| 2022 | 5.453 | +6 | 1.424 | 26,1 | 1.333 | 1.027 | 1.059 | 4,14 | 4,01 | 255,8 |
| 2023 | 5.584 | +6 | 1.476 | 26,4 | 1.323 | 1.007 | 1.119 | 4,55 | 4,09 | 246,0 |
| 2024 | 5.916 | +6 | 1.600 | 27,1 | 1.441 | 1.079 | 1.185 | 4,97 | 4,52 | 238,4 |
| 2025 | 6.125 | +6 | 1.687 | 27,5 | 1.735 | 1.308 | 1.225 | 5,29 | 5,64 | 231,8 |
| TTM t/m H1'26 | 6.106 | +5 (H1) | 1.715 | 28,1 | 1.790 | 1.335 | 1.231 | 5,42 | 5,85 | 225,3 (H1, gew. dil.) |
| 9M'26 | — (+4% CC, +2% gerapp.) | +6 | — (+10% CC) | — | — | — | — | — | — | 222,4 (uitstaand 30-09) |

TTM t/m H1 2026 = FY2025 − H1 2025 + H1 2026, alle drie HOOG (FY2025- en H1 2026-persberichten); de aangepaste marge van 28,1% ligt boven de jaarguidance van circa 28,0% omdat de uitgaven aan productontwikkeling naar het vierde kwartaal schuiven. EBITDA waar beschikbaar: 2021: 1.485 (AGGREGATOR) | 2022: 1.799 (AGGREGATOR) | 2023: 1.775 adj. / 1.768 IFRS | 2024: 1.930 adj. / 1.920 IFRS | 2025: 2.007 adj. / 2.212 IFRS (incl. FRR-boekwinst). Kanttekeningen: 2017 IFRS 15-restated; 2018 pre-IFRS 16 (restated: omzet 4.259, adj. OP 986); 2024-marge bevat eenmalige pensioenbate van €27 mln (excl. 26,6%); 2025 IFRS-cijfers bevatten €232 mln boekwinst op FRR-divestment.

- **Toelichting resultaten:** Het patroon over tien jaar is een schoolvoorbeeld van een kwaliteitscompounder in transitie: de omzet groeide bescheiden met 3,8% per jaar (CAGR 2015-2025, deels gedrukt door desinvesteringen en print-krimp), maar de organische groei versnelde van +3% naar een stabiele +6% vanaf 2021, en de aangepaste operationele marge steeg elf jaar op rij, van 21,4% naar 27,5% — ruim 600 basispunten. Die combinatie van bescheiden groei, structurele marge-expansie en agressieve aandeleninkoop (van ~288 mln naar ~225 mln aandelen) leverde een aangepaste EPS-CAGR van 10,4% op. Er zijn geen verliesjaren, geen omzetimplosies en zelfs in coronajaar 2020 bleef de organische groei positief (+2%). De kwaliteit van de groei is bovendien verbeterd: cloudsoftware groeit 14-15% en recurring omzet groeit boven het groepsgemiddelde. De uitschieter in IFRS-cijfers 2025 (nettowinst €1.308 mln) komt door de eenmalige FRR-boekwinst en zegt niets over de onderliggende trend; de aangepaste reeks is de betere maatstaf voor verdienkracht.
- **Omzet-CAGR (2015-2025):** 3,8% (gerapporteerd, incl. FX en portfolio-effecten); organisch de laatste vijf jaar consistent +6%.

### Kasstromen

| Jaar | CFO | Capex | Adj. FCF | FCF/aandeel | FCF-marge % | FCF-groei % | FCF-conversie %* | SBC | Dividend cash | Aandeleninkoop |
|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 843 | — | 647 | — | 15,4 | — | 111 | — | — | — |
| 2016 | 927 | 224 | 708 | — | 16,5 | +9,4 | 115 | — | 223 | 200 |
| 2017 | 940 | 210 | 746 | 2,59 | 17,1 | +5,4 | 117 | — | — | 302 |
| 2018 | 934 | 214 | 762 | 2,73 | 17,9 | +2,1 | 112 | — | 277 | 550 |
| 2019 | 1.102 | 226 | 807 | 2,96 | 17,5 | +5,9 | 102 | — | 280 | 350 |
| 2020 | 1.197 | 231 | 907 | 3,40 | 19,7 | +12,4 | 109 | — | 334 | 350 |
| 2021 | 1.292 | 239 | 1.010 | 3,86 | 21,2 | +11,4 | 114 | — | 373 | 410 |
| 2022 | 1.582 | 295 | 1.220 | 4,77 | 22,4 | +20,8 | 115 | — | 424 | 1.000 |
| 2023 | 1.545 | 323 | 1.164 | 4,73 | 20,8 | -4,6 | 104 | — | 500 | 1.000 |
| 2024 | 1.654 | 313 | 1.276 | 5,35 | 21,6 | +9,6 | 108 | — | 545 | 1.000 |
| 2025 | 1.668 | 303 | 1.348 | 5,82 | 22,0 | +5,6 | 110 | — | ~570** | 1.100 |
| TTM t/m H1'26 | 1.692 | 299 | 1.376 | 6,11 | 22,5 | — | 112 | — | — | 806 |

\* FCF-conversie = adjusted FCF / adjusted nettowinst (beide zoals gerapporteerd). \** Dividend 2025: €2,52 per aandeel voorgesteld; cash-uitbetaling deels in 2026 (finaal €1,59 betaald 17 juni 2026). SBC wordt in de persberichten niet apart vermeld — zie sectie 13, ontbrekende data.

- **Update 2026:** in H1 steeg de aangepaste vrije kasstroom 14% in constante valuta naar €533 mln, maar over negen maanden nog maar 3%. De jaarguidance is €1.300-1.350 mln (in constante valuta tegen €/$ 1,13) bij een kasconversie van 95-100% (2025: 103%), door hogere investeringen en een kleinere instroom uit werkkapitaal. 2026 wordt dus een jaar met een vlakke vrije kasstroom, terwijl de winst per aandeel hoog enkelcijferig groeit.
- **Toelichting kasstromen:** De vrije kasstroom is over tien jaar meer dan verdubbeld, van €647 mln naar €1.348 mln (CAGR 7,6%), met een FCF-marge die opliep van 15,4% naar 22,0% — het bewijs dat de softwaretransitie niet alleen boekhoudkundige marges maar ook echte cash oplevert. De FCF-conversie ligt structureel boven 100% van de aangepaste nettowinst (102-117%), een kenmerk van het abonnementsmodel: klanten betalen vooruit, waardoor het werkkapitaal negatief is en groei cash genereert in plaats van absorbeert. De enige daling in de reeks (2023, -4,6%) had een timing-oorzaak in werkkapitaal en hogere capex (5,8% van omzet), geen structurele; 2024 en 2025 herstelden direct. Capex is bescheiden (5,0-5,8% van omzet) en verschuift naar productontwikkeling. De kasstroom werd vrijwel volledig teruggegeven: sinds 2022 jaarlijks €1,0-1,1 mld buybacks plus een groeiend dividend. Kanttekening bij de buyback-timing: de inkopen van 2022-2024 gebeurden tegen €98-149 per aandeel, fors boven de huidige koers — achteraf dure inkopen (zie H5).

### Balans-ratio's (10 jaar)

| Jaar | Nettoschuld | Bruto schuld | Nettoschuld/EBITDA | Eigen vermogen | Totale activa | Goodwill | ROIC % (gerapporteerd) |
|---|---|---|---|---|---|---|---|
| 2015 | 1.788 | — | — | — | — | — | 9,3 |
| 2016 | 1.927 | — | 1,7 | — | — | — | 9,8 |
| 2017 | 2.069 | — | 1,8 | — | — | — | 10,0 |
| 2018 | 1.994 (2.249 na IFRS 16) | — | 1,7 (1,8) | — | — | — | 10,9 (10,6) |
| 2019 | 2.199 | — | 1,6 | — | — | — | 11,8 |
| 2020 | 2.383 | — | 1,7 | — | — | — | 12,3 |
| 2021 | 2.131 | — | 1,4 | 2.417 (AGGR.) | 9.028 (AGGR.) | — | 13,7 |
| 2022 | 2.253 | — | 1,3 | 2.310 (AGGR.) | 9.510 (AGGR.) | — | 15,5 |
| 2023 | 2.612 | 3.749 | 1,5 | 1.749 | 9.094 | 4.322 | 16,8 |
| 2024 | 3.134 | 4.090 | 1,6 | 1.545 | 9.498 | 4.710 | 18,1 |
| 2025 | 4.024 | 4.972 | 2,0 | 798 | 9.584 | 4.787 | 18,0 |
| Q1'26 | 3.788 | — | 1,9 | — | — | — | — |
| H1'26 | 4.024 | 5.548 | 2,0 | — | — | — | 18,2 (12 mnd) |
| 30-09-26 | 4.070 | — | 2,0 | — | — | — | — |

Eigen vermogen en totale activa 2015-2020 zijn in de geopende persberichten niet in EUR opgenomen; MacroTrends heeft alleen USD-waarden voor het ADR (niet in de tabel opgenomen om valutavermenging te voorkomen — zie sectie 13). Current/quick ratio: niet in persberichten gedetailleerd; —.

- **Toelichting balans:** Let bij deze balans op het onderscheid tussen bruto en netto: de bruto schuld steeg in 2025 naar €4.972 mln (mede door twee nieuwe eurobonds van elk €500 mln tegen 3,0% en 3,375%), en de nettoschuld naar €4.024 mln (2,0x EBITDA) — maar per eind maart 2026 was de nettopositie alweer verbeterd naar €3.788 mln (1,9x). De stijging van de leverage is een bewuste keuze: circa €900 mln aan overnames plus €1,1 mld buybacks in één jaar. Zorgwekkender oogt het eigen vermogen, dat door de jarenlange inkopen boven boekwaarde is uitgehold tot €798 mln — boekwaarde per aandeel is daarmee €3,53 en de P/B-ratio een betekenisloze 16x. Dat is geen solvabiliteitsprobleem (rente-dekking: adj. operationele winst €1.687 mln tegenover €86 mln financieringslasten, bijna 20x), maar het maakt boekwaarde-gebaseerde maatstaven zoals het Graham-raamwerk voor dit aandeel structureel onbruikbaar. Goodwill van €4.787 mln (50% van de activa) weerspiegelt de acquisitiestrategie; er zijn in de geopende bronnen geen impairments in de reeks gemeld.

### Kapitaalstructuur huidig
- **Nettoschuld (huidig)**: 4.070 (30-09-2026)
- **Bruto schuld**: 5.548 (30-06-2026; inclusief de obligatie van €500 mln met looptijd tot september 2026, die op 2 juli 2026 vervroegd is afgelost. Op 22 juni 2026 werd een nieuwe 7-jarige obligatie van €500 mln tegen 3,625% uitgegeven.)
- **Cash & equivalents**: 1.211 beschikbare kas (30-06-2026)
- **Lease-verplichtingen (IFRS-16)**: inbegrepen in schuld; aparte specificatie niet in de geopende persberichten
- **Gemiddelde rente %**: ~1,9% effectief (guidance aangepaste netto financieringslasten 2026 circa €105 mln op bruto schuld €5.548 mln); nieuwe obligaties 3,0-3,625%
- **Rente-dekking (adj. op. winst/financieringslasten)**: ~16,5x (TTM adj. operationele winst 1.715 / TTM adj. netto financieringslasten 104)
- **Kredietfaciliteit**: €600 mln, onbenut, verlengd tot 2031

### Non-GAAP / aanpassingen
- **Gebruikt?**: true
- **Welke aanpassingen**: WKL rapporteert "benchmark"-cijfers (adjusted operating profit, adjusted net profit, adjusted EPS, adjusted FCF) naast IFRS. Uitgesloten worden m.n. amortisatie van geacquireerde immateriële activa, boekwinsten/verliezen op divestments (zoals de €232 mln FRR-winst in 2025) en eenmalige posten (pensioenbate €27 mln in 2024, herstructureringen). Deze analyse gebruikt de adjusted reeks voor marges, EPS en FCF en vermeldt IFRS er telkens naast.
- **Waarom**: de adjusted reeks geeft het beste beeld van de onderliggende verdienkracht over tijd; de uitsluitingen zijn overwegend non-cash (acquisitie-amortisatie) of werkelijk eenmalig (FRR-boekwinst). Let op: acquisitie-amortisatie is elk jaar aanwezig — wie het streng bekijkt, rekent met IFRS-EPS die circa 5-12% lager ligt. De DCF is op kasstromen gebaseerd en heeft hier geen last van.

### Earnings quality
Accruals ratio ((IFRS-nettowinst − CFO) / gem. totale activa): 2023: −5,8% | 2024: −6,2% | 2025: −3,8%. De ratio is diep negatief — de kasstroom is structureel groter dan de winst — wat op conservatieve winstverantwoording duidt; de minder negatieve 2025-waarde komt door de (non-cash meegetelde) FRR-boekwinst in de IFRS-winst, niet door verslechterende cash-generatie. Het verschil adjusted vs. IFRS nettowinst was +11% (2023), +10% (2024) en −6% (2025, IFRS hoger door FRR); de aanpassingen zijn transparant gespecificeerd in de persberichten en jaar-op-jaar consistent van aard. Controle kasbelasting (METHODE REGEL 5): in H1 2026 betaalde WKL €220 mln winstbelasting (H1 2025: €192 mln), tegenover een aangepaste nettowinst van €637 mln bij een benchmark-tarief van 23,8%. Dat komt neer op circa €199 mln belasting over de aangepaste winst; de betaalde belasting ligt daar iets boven. Er is dus geen belastingvakantie die de vrije kasstroom opblaast en geen correctie nodig. SBC kon niet apart worden gekwantificeerd uit de geopende bronnen (zie sectie 13) — de verwatering wordt in de praktijk ruimschoots overgecompenseerd door buybacks (aandelenaantal −22% in tien jaar), maar een expliciete FCF-na-SBC-reeks ontbreekt daardoor.

### Dividend

| Jaar | DPS (€) | Groei % | Payout op adj. EPS % | FCF-dekking (adj. FCF / cash-dividend) | Type |
|---|---|---|---|---|---|
| 2015 | 0,75 | — | 38 | — | regulier |
| 2016 | 0,79 | +5,3 | 38 | 3,2 | regulier |
| 2017 | 0,85 | +7,6 | 38 | — | regulier |
| 2018 | 0,98 | +15,3 | 40 | 2,8 | regulier |
| 2019 | 1,18 | +20,4 | 41 | 2,9 | regulier |
| 2020 | 1,36 | +15,3 | 43 | 2,7 | regulier |
| 2021 | 1,57 (AGGR.) | +15,4 | 46 | 2,7 | regulier |
| 2022 | 1,81 | +15,3 | 44 | 2,9 | regulier |
| 2023 | 2,08 | +14,9 | 46 | 2,3 | regulier |
| 2024 | 2,33 | +12,0 | 47 | 2,3 | regulier |
| 2025 | 2,52 | +8,2 | 48 | ~2,4 | regulier |

- **Dividend-CAGR 2015-2025:** 12,9%. Geen enkele verlaging of overslag in de reeks — ook niet in 2020 — en sinds 2007 een progressief beleid (persberichten spreken consistent van dividendverhogingen). Speciale of stockdividenden komen niet voor; keuzedividend evenmin in de recente jaren.
- **Huidig rendement:** 2,52 / 93,30 = 2,7% (in juli bij €57,56 was dat 4,4%). Dat ligt nu onder de Nederlandse 10-jaarsrente van 3,30%. De payout (48% van adj. EPS; ~42% van FCF) is comfortabel en de FCF-dekking van 2,4x ruim.
- **Eerstvolgend besluit:** het interimdividend 2026 van €1,01 (40% van het totaal over 2025) is uitbetaald na ex-datum 1 september 2026. Het slotdividend over 2026 wordt voorgesteld bij de jaarcijfers op 24 februari 2027; ex-datum 24 mei 2027, betaling 16 juni 2027. Gegeven de guidance (hoog enkelcijferige groei van de aangepaste winst per aandeel) is een verdere verhoging aannemelijk; dat is een verwachting, geen toezegging.
- **Oordeel houdbaarheid:** Conservatief gefinancierd dividend: minder dan de helft van winst en kasstroom, dekking 2,4x, progressief beleid dat door de kredietcrisis noch corona is onderbroken. Zelfs in het pessimistische AI-scenario (FCF −2% per jaar) blijft het huidige dividend jaren houdbaar; het risico zit in groei, niet in continuïteit.

### Sector-KPI's (informatie/software)

| KPI | Eenheid | 2021 | 2022 | 2023 | 2024 | 2025 | 9M 2026 |
|---|---|---|---|---|---|---|---|
| Organische omzetgroei | % | 6 | 6 | 6 | 6 | 6 | 6 |
| Adjusted operating margin | % | 25,3 | 26,1 | 26,4 | 27,1 | 27,5 | 29,4 (H1) |
| Recurring omzet als % totaal | % | — | — | — | — | 83 | 85 (+7% org.) |
| Cloudsoftware als % omzet | % | — | — | — | — | 21 | 24 (+15% org.) |
| ROIC (gerapporteerd) | % | 13,7 | 15,5 | 16,8 | 18,1 | 18,0 | 18,2 (H1, 12 mnd) |
| FCF-conversie (FCF/adj. winst) | % | 114 | 115 | 104 | 108 | 110 | — (guidance kasconversie 95-100) |

Toelichting: de KPI-set laat precies zien waarom dit bedrijfsmodel wordt gewaardeerd zoals SaaS-bedrijven wórden gewaardeerd — behalve nu bij WKL zelf. Vijf jaar lang exact 6% organische groei is een zeldzaam consistentieniveau; de recurring-ratio van 85% (Q1 2026) en cloudgroei van 14-15% wijzen op een gezond migratiepad; ROIC bijna verdubbelde sinds 2015. Churn-, ARR- en netto-retentiecijfers publiceert WKL niet — de recurring-groei van +7% organisch is de beste beschikbare proxy en impliceert lage churn plus prijsverhogingen. De vraag die deze KPI's niet kunnen beantwoorden: of AI-substitutie de komende jaren in deze cijfers gaat verschijnen. Tot en met september 2026 is daarvan niets zichtbaar: de organische groei versnelde in het derde kwartaal en de terugkerende omzet groeide opnieuw 7%. Volgens het bedrijf drukte de krimp van print (nog 4% van de omzet) de organische groepsgroei over negen maanden met 1 procentpunt.

---

## 4. Moat (concurrentievoordeel)

- **Oordeel** (enum): **NARROW MOAT**
- **Moat-categorieën**:

| Naam | Sterkte (sterk/middel/zwak/geen) | Toelichting |
|---|---|---|
| Immateriële activa | sterk | Bijna twee eeuwen geredigeerde, geverifieerde vakcontent (UpToDate, CCH, Kluwer-jurisprudentie), merken die in beroepsgroepen de facto standaard zijn, en regulatoire expertise die continu wordt bijgehouden door duizenden vakredacteuren. Dit corpus is niet legaal kopieerbaar en vormt de trainings- en verificatiebasis die generieke AI-modellen juist missen — maar AI verlaagt wél de waarde van pure content-toegang, vandaar geen wide-moat-oordeel meer. |
| Overstapkosten | sterk | CCH Axcess zit in de kernprocessen van accountantskantoren, UpToDate in klinische protocollen van ziekenhuizen, CT Corporation in juridische entiteitsadministratie. Overstappen betekent dataconversie, hertraining, workflow-herbouw en compliance-risico. De recurring-retentie (organische groei recurring +7%, boven groepsgemiddelde) bevestigt dit gedrag in de cijfers. |
| Netwerkeffecten | zwak | Beperkt aanwezig: UpToDate wint aan gezag naarmate meer clinici bijdragen en citeren, en compliance-netwerken (Isabel) hebben transactienetwerk-elementen, maar het klassieke marktplaats-effect ontbreekt. Dit is geen kern van de moat. |
| Kostenvoordeel | middel | Schaalvoordelen in contentproductie en productontwikkeling: de kosten van het actueel houden van wet- en regelgevingsdatabases spreiden zich over honderdduizenden abonnees. Een nieuwkomer moet die vaste kosten dragen bij nul omzet. AI verlaagt echter de reproductiekosten van content, wat dit voordeel geleidelijk kan verdunnen. |
| Efficiënte schaal | middel | In niches als klinische beslisondersteuning en bank-compliance is ruimte voor twee à drie spelers; de markt is te specialistisch voor generieke techreuzen om er vol op in te zetten, maar groot genoeg voor WKL om er schaal te hebben. AI-native startups (aangejaagd door goedkoop kapitaal richting legal-AI) testen deze barrière momenteel actief. |

- **Kwantitatief bewijs:** ROIC steeg van 9,3% (2015) naar 18,0-18,2% (2024 tot H1 2026). Tegen de WACC van het basisscenario (7,17%) is de spread 11,0 procentpunt; de ROIC ligt al vijf jaar ruim boven de kapitaalkosten. De aangepaste marge steeg elf jaar op rij. Prijszettingsmacht blijkt uit organische groei van 6% bij volwassen eindmarkten die zelf 2-4% groeien. Dit is het cijferprofiel van een moat; de onzekerheid zit uitsluitend in de houdbaarheid ervan.
- **Duurzaamheid:** 5-10 jaar mits WKL de AI-transitie zelf leidt. Morningstar verlaagde in 2025/2026 de rating van Wide naar Narrow precies op dit punt: het risico is niet dat de huidige klanten morgen vertrekken, maar dat de volgende generatie professionals (en hun software-stack) om de gevestigde content-plus-workflow heen wordt gebouwd. Deze analyse volgt dat oordeel: NARROW MOAT met twee sterke categorieën.
- **Erosierisico's:** (1) Generatieve AI die "goed genoeg" juridisch/fiscaal onderzoek levert tegen een fractie van de prijs, met name in het L&R-segment; (2) AI-native concurrenten die workflow plus AI bouwen zonder legacy-content-kosten; (3) grote klanten (Big Four, ziekenhuisketens) die eigen AI-oplossingen op eigen data trainen; (4) druk op prijs-per-seat-modellen als AI het aantal benodigde professionals per kantoor verlaagt — een tweede-orde-effect dat zelden wordt ingeprijsd.

---

## 5. Management

- **CEO-naam + tenure**: Stacey Caywood, CEO sinds februari 2026; daarvoor CEO van Wolters Kluwer Health en ruim 30 jaar bij het bedrijf (o.a. CEO Legal & Regulatory). Opvolging van Nancy McKinstry (CEO 2003-2026) is ruim een jaar van tevoren aangekondigd en intern ingevuld — een ordelijke, cultuurbestendige transitie.
- **CFO-naam + tenure**: Kevin Entricken, CFO sinds 2013; blijft aan onder de nieuwe CEO (bevestigd bij de opvolgingsaankondiging van 26-02-2025).
- **Oprichter nog betrokken?**: n.v.t. (bedrijf uit 1836/1987; geen oprichtersfamilie meer betrokken)
- **Insider ownership %**: ~0,25% van de aandelen (StockAnalysis); Executive Board hield per 31-12-2025 samen 535.921 aandelen (FY2025-rapport) — bij de huidige koers ~€31 mln, substantieel in absolute termen maar geen owner-operator-profiel.
- **Capital allocation track record**:

| Jaar | Dividend cash | Aandeleninkoop | M&A-uitgaven (bruto) | Capex |
|---|---|---|---|---|
| 2022 | 424 | 1.000 | — | 295 |
| 2023 | 500 | 1.000 | — | 323 |
| 2024 | 545 | 1.000 | 342 (o.a. Isabel) | 313 |
| 2025 | ~570 | 1.100 | 896 (RASi, Brightflag, Libra) | 303 |
| 2026 (t/m sep/dec) | 547 (9M) | 275,6 (t/m 02-12) | 145 netto (9M; o.a. StandardFusion, Marosa) | 143 (H1) |

- **M&A-track-record**: Update 2026: Marosa (Europese belastingautomatisering) gekocht op 4 augustus 2026 voor een ondernemingswaarde van €112 mln bij circa €10 mln omzet; de Duitse consumentenfiscaal-activiteit eind oktober verkocht voor €40 mln. Volgens de CEO presteren RASi, Brightflag en Libra beter dan gepland. Consequent bolt-on-beleid: kleinere software-overnames die in bestaande divisies worden geïntegreerd (Isabel Group 2024; RASi €386 mln, Brightflag €436 mln, Libra tot €90 mln in 2025; StandardFusion ~€32 mln in januari 2026), gecombineerd met discipline aan de verkoopkant (FRR-divestment 2025 voor netto €399 mln mét €232 mln boekwinst). Geen megadeals, geen gerapporteerde goodwill-impairments in de geopende bronnen. De stijgende ROIC (9,3% → 18,0%) ondanks €4,8 mld goodwill is het beste bewijs dat de acquisities per saldo waarde toevoegen.
- **Beloning**: Details van de remuneratiestructuur (bonusdoelen, LTI-KPI's, pay ratio) staan in het remuneratierapport binnen het jaarverslag, dat in deze run niet als PDF is doorgenomen — zie sectie 13. Bekend uit de persberichten: guidance stuurt op adjusted EPS-groei, marge, FCF en ROIC — precies de maatstaven waarop ook de LTI's historisch zijn geënt. Geen beloningscontroverses gevonden in het nieuws van de afgelopen 24 maanden.
- **Insider-transacties (24 maanden):** Sinds de koersval vrijwel alleen aankopen. Caywood (toen beoogd CEO) kocht 15-08-2025 3.775 aandelen à €112,92 (~€426k); CFO Entricken kocht 27-08-2025 2.700 à €111,30 (~€301k); commissaris Sides kocht 18-08-2025 1.875 ADR's à $131,52; De Kreij (commissaris) kocht 07-11-2025 3.000 à €97,49. Na de jaarcijfers van februari 2026 kochten De Kreij 3.000 à €62,50 (25-02), Vogelzang 780 à €64,12 en voorzitter van de raad van commissarissen Ziegler 1.285 ADR's à $78,16 (beide 26-02). Op 26-02-2026 verkochten Entricken (3.457 à €64,79) en Caywood (1.533 à €64,79) aandelen om belasting te betalen over vrijgevallen prestatieaandelen; dat zijn geen beleggingsbeslissingen. Bron: Hargreaves Lansdown director deals en het AFM-register; de volumes van februari 2026 die in versie 2.0 nog onzeker waren, zijn hiermee vastgesteld. InsiderScreener meldt geen transacties in de drie maanden voor de peildatum, dus ook geen verkopen na het koersherstel. Netto-oordeel: NETTO KOPER.
- **Aandeleninkoop 2026, uitvoering:** van het programma van maximaal €500 mln was op 4 augustus €244 mln uitgevoerd (gemiddeld €67,79) en op 2 december €275,6 mln (4,0 mln aandelen, gemiddeld €68,59). Na de halfjaarcijfers is in vier maanden dus maar circa €32 mln ingekocht, terwijl een derde partij tot 28 december tot €256 mln mocht inkopen. De koers steeg in die periode van circa €70 naar €90. Of het programma bewust prijsgevoelig wordt uitgevoerd, staat niet in de geopende bronnen; de guidance gaat uit van €500 mln. Voor 2027 is een eerste mandaat van tot €75 mln getekend (4 januari tot 22 februari 2027). Op 18 september 2026 zijn 7,8 mln eigen aandelen ingetrokken.
- **Oordeel management** (enum): **STERK**
- **Toelichting**: Het managementoordeel steunt op vier poten. Eén: een capital-allocation-track-record van meer dan tien jaar waarin ROIC verdubbelde, marges elf jaar op rij stegen en desinvesteringen op het juiste moment gebeurden. Twee: prikkels die aan langetermijn-KPI's (EPS, ROIC, FCF) zijn gekoppeld en een bestuur dat sinds augustus 2025 consequent eigen geld in het aandeel steekt. Drie: transparantie — guidance wordt gegeven, gehaald en in mei 2026 ondanks de koersval onverkort herbevestigd; tegenvallers zoals valuta-effecten worden expliciet gekwantificeerd. Vier: een ordelijke CEO-successie met een interne opvolger en een blijvende CFO. Kritiekpunten zijn er ook: de buybacks van 2022-2024 (à €98-149) waren achteraf duur — hoewel dat deels hindsight-bias is — en het insider-belang van 0,25% is te klein om van echte skin-in-the-game te spreken. Per saldo: STERK, maar zonder de owner-operator-premie.

---

## 6. Sector & concurrentie

- **Sector-groeivooruitzicht**: De professionele informatie- en compliance-softwaremarkt groeit structureel 4-7% per jaar, gedreven door toenemende regelgevingscomplexiteit (ESG-rapportage, fiscale hervormingen zoals Pillar 2, zorgdigitalisering); WKL's eigen consensus-omzetgroei staat op +4,4% per jaar (3-jaars, StockAnalysis). Het sectorsentiment is echter fors negatief sinds 2025: beleggers herprijzen het hele cluster op AI-disruptierisico, los van de gerapporteerde groei.
- **Porter five forces**:
  - Rivaliteit: MIDDEL — per niche twee à drie gevestigde spelers (Thomson Reuters en LexisNexis/RELX in legal-tax, Elsevier in medisch, Diligent/AuditBoard in GRC) die op kwaliteit en integratie concurreren, niet op prijs; maar AI-startups introduceren voor het eerst in decennia echte prijscompetitie aan de onderkant.
  - Nieuwe toetreders: MIDDEL — klassiek waren de drempels zeer hoog (contentcorpus, redactie-infrastructuur, distributie, vertrouwen); generatieve AI verlaagt de contentdrempel wezenlijk, al blijft de workflow-integratie en aansprakelijkheidsbestendigheid een barrière. De dreiging is reëler dan vijf jaar geleden.
  - Substituten: HOOG — dit ís het kernrisico: generieke LLM's en AI-native tools als substituut voor opzoek- en researchabonnementen. Voor klinische beslissingen en compliance-workflows is het substitutierisico lager (validatie- en aansprakelijkheidseisen), voor juridisch-fiscale naslag het hoogst.
  - Macht leveranciers: LAAG — de belangrijkste inputs zijn publieke bronnen (wetten, jurisprudentie, literatuur) en eigen redacties; geen geconcentreerde leveranciersmacht. Nieuwe afhankelijkheid van LLM-leveranciers (compute, modellen) is een aandachtspunt maar momenteel geen prijszettingsprobleem.
  - Macht afnemers: MIDDEL — klanten zijn gefragmenteerd en gebonden via overstapkosten, maar accountants- en advocatenkantoren staan zelf onder AI-druk op hun facturabele uren, wat op termijn seat-gebaseerde omzet kan raken; grote klanten (Big Four) hebben onderhandelingsmacht en eigen AI-programma's.
- **Concurrenten**:

| Concurrent | Marktaandeel % | Kerncijfers (peildatum juni/juli 2026, AGGREGATOR) |
|---|---|---|
| RELX (LexisNexis, Elsevier) | — | P/E fwd ~17,2; EV/EBITDA ~15,7; underlying groei +8% (FY25); adj. marge 34,8%; koers −41% vanaf top |
| Thomson Reuters | — | P/E fwd ~21,1; EV/EBITDA-bronnen tegenstrijdig (11,5-20,6); koers −48% vanaf top |
| SS&C Technologies | — | P/E fwd ~10,5; EV/EBITDA ~12,3; omzetgroei +8,8% (Q1'26); koers −12% |
| Clarivate | — | Krimpende omzet; EV/EBITDA ~6,2; het waarschuwende voorbeeld van een info-dienstverlener zonder groei |
| Intuit / AI-native legal-tech (Harvey e.a.) | — | Niet-genoteerd of niet direct vergelijkbaar; relevant als disruptiedreiging, niet als multiple-referentie |

Betrouwbare marktaandeelcijfers per niche zijn niet uit een verifieerbare bron beschikbaar — weggelaten (zie sectie 13).

- **Positie van het bedrijf**: Leider of nummer twee in elk van zijn vijf divisies, met de hoogste recurring-ratio van de peer-groep en — na de derating — de laagste waardering van de kwaliteitsnamen: WKL deed in juli fwd P/E ~10 tegen RELX ~17 en Thomson Reuters ~21, bij vergelijkbare of betere organische groei. Na het koersherstel staat WKL op 17,2 keer de aangepaste winst over de laatste twaalf maanden (peildatum december); de peer-multiples in de tabel hierboven zijn niet ververst en dateren van juni/juli 2026. De korting ten opzichte van RELX is deels te verklaren (RELX heeft met exhibitions en risk-analytics een bredere mix en toonde +8% groei), maar de omvang van de korting — bijna een halvering van de multiple — impliceert dat de markt WKL het hardst afstraft voor hetzelfde sectorrisico. Binnen de sectortrends (AI, cloud, compliance-groei) is WKL eerder koploper dan volger: 21-23% van de omzet is al cloud en het bedrijf verhoogt de productontwikkelingsuitgaven naar 12-13% van de omzet in 2026 — de facto een verdedigingsinvestering tegen disruptie.

### TAM/SAM/SOM
- **TAM (mln lokale valuta)**: — (geen verifieerbare recente bron geopend in deze run)
- **TAM-groei %**: —
- **SAM (mln)**: —
- **SAM-groei %**: —
- **Huidige penetratie %**: —
- **Impliciete penetratie na horizon %**: —
- **Groei plausibel?**: true
- **Bron TAM/SAM**: geen — bewust leeggelaten in plaats van een niet-verifieerbaar marktrapport te citeren
- **Toelichting**: Een formele TAM-berekening ontbreekt bij gebrek aan een geopende, betrouwbare bron. De plausibiliteitscheck kan wel kwalitatief: WKL groeit 6% organisch in eindmarkten (zorg, fiscaal, juridisch, compliance) die zelf laag-enkelcijferig groeien, dus de groei komt uit prijs, cloudmigratie-upsell en aandeelwinst in software-niches — geen heroïsche penetratie-aannames nodig. De DCF-basisaanname van 5% FCF-groei vereist geen marktaandeelwonder; dat maakt de groeiprognose robuust voor TAM-onzekerheid.

---

## 7. Analyse-frameworks (9 frameworks, SCORES 1-5)

Scores volgen de deterministische rubrics uit METHODE.md H9, gelezen als cascade: van score 5 naar beneden, de eerste regel die klopt telt (leesregel vastgesteld in augustus 2026, na versie 2.0 van deze analyse). Kwantitatieve invoer op peildatum 2026-12-08: P/E 17,2 (koers 93,30 / aangepaste winst per aandeel over de laatste twaalf maanden 5,42), P/B 26,4 (boekwaarde per aandeel 3,53 ultimo 2025), P/FCF 15,1, PEG 1,90 (consensusgroei winst per aandeel 9,08%), ROIC 18,2%, WACC 6,17% (componenten) en 7,17% (basisscenario), earnings yield 6,91%, moat NARROW (2 categorieën sterk), management STERK, DCF-upside +49,7%.

### Graham
- **Oordeel**: GEDEELTELIJK
- **Graham number**: 20,7 (√(22,5 × aangepaste winst per aandeel 5,42 × boekwaarde per aandeel 3,53))
- **Margin of safety %** (koers t.o.v. Graham number): −77,8
- **Toelichting**: Graham zoekt tastbare zekerheid: een lage koers-winstverhouding én een lage koers ten opzichte van het eigen vermogen. Na het koersherstel staat de koers op 17,2 keer de winst, binnen Grahams grens van 20, maar het eigen vermogen is door jarenlange inkoop van eigen aandelen uitgehold tot €3,53 per aandeel. De koers ligt daardoor 26 keer boven de boekwaarde en ver boven het Graham-getal van €20,7. Er botsen twee regels: score 3 (P/E ≤ 20, waar) en score 1 (P/B > 3,0, ook waar). Volgens de cascade-leesregel telt de eerste: score 3. In versie 2.0 werd hier 1 gegeven; met dezelfde leesregel was dat toen ook 3 geweest.
- **Score (1-5)**: 3

### Buffett / Munger
- **Oordeel**: GEDEELTELIJK
- **ROIC structureel boven WACC?**: true
- **Toelichting**: Het bedrijf is begrijpelijk, de kasstromen zijn voorspelbaar en het rendement op geïnvesteerd kapitaal (ROIC, 18,2%) ligt al vijf jaar ruim boven twee keer de kapitaalkosten van 6,17%. Ook de prijs is met 15 keer de vrije kasstroom redelijk. Wat ontbreekt voor een hogere score is zekerheid over de duurzaamheid van het concurrentievoordeel: AI kan juist het gezag van betaalde vakinformatie aantasten, en daarom beoordeelt deze analyse de moat als NARROW. Score 4 en 5 vereisen WIDE. De eerste regel die klopt is score 3: ROIC structureel boven WACC, moat NARROW en P/FCF onder 30.
- **Score (1-5)**: 3

### Peter Lynch
- **Categorie**: Stalwart
- **Oordeel**: NEUTRAAL
- **PEG-ratio**: 1,90
- **Toelichting**: WKL is een stalwart: een groot, solide bedrijf met betrouwbare maar geen spectaculaire winstgroei (analisten verwachten 9,08% per jaar over drie jaar). In juli was de PEG 1,21 en daarmee aantrekkelijk; na de koersstijging van ruim 60% is de PEG 1,90 (koers-winstverhouding 17,2 gedeeld door 9,08). Dat is voor Lynch een redelijke maar geen goedkope prijs voor een stalwart. Het verhaal blijft helder en de laatste kwartalen bevestigen het. Score 3 vereist een PEG van maximaal 1,5, wat bij de huidige winstverwachting overeenkomt met een koers van circa €73,8. De eerste regel die klopt is score 2: PEG ≤ 2,0.
- **Score (1-5)**: 2

### Phil Fisher
- **Oordeel**: STERK
- **Toelichting**: Fisher kijkt naar producten met lang groeipotentieel, investeringen in vernieuwing, bescherming van de winstmarge en een integer management. Alle vier zijn aantoonbaar: de uitgaven aan productontwikkeling gaan in 2026 naar 12-13% van de omzet, de aangepaste marge steeg in H1 2026 met nog eens 1 procentpunt naar 29,4%, en het management communiceert open en haalt zijn guidance. De eigen AI-producten worden breed afgenomen: UpToDate Expert AI bij meer dan 95% van de grote Amerikaanse zorgklanten, de agentische modules van CCH Axcess bij meer dan 400 kantoren. Wat ontbreekt voor score 5 is een geverifieerde vergelijking van de onderzoeksuitgaven met het sectorgemiddelde. Twee van drie rubriccriteria zijn hard aantoonbaar (margebescherming door moat, management STERK): score 4.
- **Score (1-5)**: 4

### Magic Formula (Greenblatt)
- **Oordeel**: GEMIDDELD
- **Earnings yield %**: 6,91 (aangepaste operationele winst over de laatste twaalf maanden 1.715 / ondernemingswaarde 24.820; ondernemingswaarde = marktkapitalisatie 20.750 + nettoschuld 4.070)
- **Return on capital %**: 18,2 (gerapporteerde ROIC als voorzichtige vervanger; zie versie 2.0 voor de reden)
- **Toelichting**: Greenblatts formule combineert goedkoop (hoge winst ten opzichte van de ondernemingswaarde) met goed (hoog rendement op kapitaal). Door het koersherstel daalde het winstrendement van 10,1% in juli naar 6,9%: het aandeel is niet meer uitzonderlijk goedkoop. Het rendement op kapitaal van 18,2% is solide, maar wordt gedrukt door €4,8 mld goodwill uit overnames; op tastbaar kapitaal ligt het hoger, maar dat is niet uit de geopende bronnen te berekenen. De eerste rubricregel die klopt is score 3 (winstrendement ≥ 5%). Voor score 4 is een winstrendement van 7% nodig én een rendement op kapitaal van 30%; dat laatste haalt WKL met deze maatstaf niet.
- **Score (1-5)**: 3

### Moat
- **Score (1-5)**: 3 — NARROW MOAT met twee sterke categorieën (immateriële activa, overstapkosten) en een ROIC-WACC-spread van 11,0 procentpunt tegen de WACC van het basisscenario (12,0 tegen de componenten-WACC), vijf jaar op rij boven de drempel van 5. Geen 4 omdat die WIDE vereist. Het Morningstar-oordeel Narrow uit 2025/2026 is voor deze update niet opnieuw gecontroleerd.

### Management
- **Score (1-5)**: 4 — kapitaalallocatie GOED (ROIC verdubbeld sinds 2015, overnames van 2025 presteren volgens de CEO boven plan), prikkels gekoppeld aan winst per aandeel, ROIC en vrije kasstroom, insiders netto kopers. Geen 5 omdat het insiderbelang (0,25%) onder de drempel van 1% blijft. Het cyberincident is nog geen bestuurlijke controverse in de zin van de rubric; als blijkt dat de informatievoorziening erover tekortschiet, is dat een reden om deze score te herzien.

### Fair Value DCF
- **Score (1-5)**: 5 — basis-fair-value €139,67 tegen koers €93,30: upside +49,7%, boven de drempel van 30%. De score daalt naar 4 als de WACC van het basisscenario boven circa 7,8% komt (fair value onder €121,3).

### Fair Value IPO-gecorr.
- **Score (1-5)**: 5 — beursnotering sinds 1987 (> 10 jaar), dus per rubric gelijk aan de Fair Value DCF-score.

### Scorekaart totaal
- **Totaalscore**: 32
- **Max**: 45 (9 × 5)
- **Eindoordeel** (enum): **HOLD** (totaal 32 < 33, dus geen KOOP ondanks DCF-score 5; totaal ≥ 24 en DCF-score ≠ 1, dus geen PASS)
- **Samenvatting**: De scorekaart staat op 32 van de 45 punten, één punt onder de KOOP-grens. Ten opzichte van juli zijn twee dingen veranderd. Graham ging van 1 naar 3 door de cascade-leesregel die in augustus is vastgesteld; met die regel had de scorekaart in juli op 33 gestaan, en was het oordeel toen KOOP geweest bij een koers van €57,56. Lynch ging van 3 naar 2, omdat de koers ruim 60% steeg terwijl de winstverwachting gelijk bleef. Het oordeel kantelt naar KOOP bij een koers van circa €73,8 of lager (PEG 1,5, Lynch weer 3), of als de verwachte winstgroei stijgt naar circa 11,5% per jaar bij de huidige koers. Het kantelt naar PASS pas bij een WACC in het basisscenario boven circa 10,2%. De voornaamste onzekerheid is of AI de prijzen en het aantal gebruikers per klant op termijn aantast; daarnaast moet blijken hoe ernstig het cyberincident is. De jaarcijfers van 24 februari 2027 zijn het eerstvolgende harde toetsmoment. Gerechtvaardigde veiligheidsmarge: 25%, wat bij de gewogen fair value van €98,06 een koopniveau van €73,54 geeft.

---

## 8. Risico's

| # | Omschrijving | Kans | Impact | DCF-aanname geraakt | Toelichting |
|---|---|---|---|---|---|
| 1 | Generatieve AI commoditiseert juridisch/fiscaal/medisch onderzoek en drukt abonnementsprijzen | MIDDEN | GROOT | omzetgroei fase 1-2, terminal groei | Het kernrisico achter de koersval van 2025-2026. Tot en met september 2026 is het niet zichtbaar in de cijfers: de terugkerende omzet groeide 7% organisch en de groei versnelde in het derde kwartaal. Het enige zwakkere punt is Tax & Accounting Noord-Amerika (5% tegen 7%), volgens het bedrijf door print en uitbestede dienstverlening. Het pessimistische scenario (-2% per jaar) weegt 30% mee. |
| 2 | AI-native concurrenten (goed gefinancierde legal-tech/tax-tech startups) winnen de volgende productgeneratie | MIDDEN | GROOT | omzetgroei fase 2, terminal groei | Gespecialiseerde nieuwkomers zonder oude kostenstructuur. WKL antwoordt met eigen producten (Libra AI Workspace met 17.000 verkochte licenties, partnerschappen met OpenAI, Epic, Suki en Doximity) en met uitgaven aan productontwikkeling van 12-13% van de omzet. Die uitgaven vallen vooral in het vierde kwartaal van 2026 en drukken de kasconversie naar 95-100%. |
| 3 | USD-verzwakking drukt gerapporteerde resultaten en waardering | HOOG | MIDDEL | FCF-basis (in EUR), geen effect op organische groei | Ruim 60% van omzet en winst komt uit Noord-Amerika. Over negen maanden 2026 kostte valuta 2 procentpunt omzetgroei bij een gemiddelde koers van €/$ 1,16 (2025: 1,12). Elke dollarcent kost circa 4,5 eurocent winst per aandeel. De FCF-guidance is gerekend tegen 1,13; bij de huidige koers valt de vrije kasstroom in euro's lager uit. |
| 4 | Klantenbestand onder druk: AI verlaagt personeelsbehoefte bij accountants- en advocatenkantoren (minder gebruikers per klant) | MIDDEN | MIDDEL | omzetgroei fase 2 | Ook als kantoren klant blijven, daalt bij prijzen per gebruiker de omzet mee met het aantal professionals. WKL verkoopt AI deels als losse modules (CCH Axcess agentische modules), wat dit kan compenseren. Het tempo van die omschakeling is niet gepubliceerd. Raakt vooral de jaren 6-10 van de projectie. |
| 5 | Integratie van overnames en goodwill | LAAG | MIDDEL | FCF-basis, marge | Na circa €900 mln aan overnames in 2025 kwamen in 2026 StandardFusion en Marosa (€112 mln) erbij. Volgens de CEO presteren RASi, Brightflag en Libra boven plan. De goodwill (€4,8 mld, de helft van de activa) blijft een aandachtspunt omdat het eigen vermogen dun is (€798 mln ultimo 2025). |
| 6 | Vrije kasstroom blijft achter bij de winst door hogere investeringen | MIDDEN | MIDDEL | FCF-basis, groei fase 1 | De winst per aandeel groeit in 2026 hoog enkelcijferig, maar de vrije kasstroom is over negen maanden maar 3% hoger en de jaarguidance (€1.300-1.350 mln) ligt rond het niveau van 2025. Blijven de investeringen in AI langer hoog, dan groeit de vrije kasstroom de komende jaren trager dan de 5% in het basisscenario. |
| 7 | Leverage: nettoschuld/EBITDA 2,0x bij uitgehold eigen vermogen | LAAG | KLEIN | WACC (schuldkosten) | De verhouding is stabiel op 2,0x (30-09-2026). De financieringslasten stijgen naar circa €105 mln (2025: €86 mln) door duurdere nieuwe obligaties (3,625% in juni 2026). De kredietfaciliteit van €600 mln is onbenut en verlengd tot 2031. Alleen in combinatie met een diepe krimp van de kasstroom zou de schuld gaan knellen. |
| 8 | Cyberincident: mogelijke diefstal van klant- en bedrijfsgegevens | MIDDEN | MIDDEL | marge (eenmalige kosten), groei fase 1 | Op 29-11-2026 meldde WKL een cyberincident. De groep DireWolf claimt 17,92 TB te hebben buitgemaakt, waaronder broncode, contracten en klantprofielen; dat is onbevestigd. Alle systemen werken. Een bevestigd lek bij fiscale of medische klantdata kan leiden tot meldplichten, claims en verlies van vertrouwen, precies waar de waarde van WKL op rust. De koers reageerde nauwelijks (-0,8% op de eerste handelsdag). |
| 9 | Pre-IPO financial engineering | LAAG | KLEIN | geen | Verplicht checkpunt: niet van toepassing en niet geconstateerd. WKL is sinds 1987 genoteerd; er zijn geen pre-IPO-schulden bij gerelateerde partijen, geen IPO-opbrengsten naar insiders en geen dividend-recapitalisatie. Geen correctie op de fair value nodig. |

---

## 9. These invalide bij

Deze these is weerlegd wanneer de organische groei twee kwartalen op rij onder de 3% zakt of de terugkerende omzet trager groeit dan de groep (eerste harde bewijs dat klanten afhaken door AI), wanneer het management de marge- of kasstroomguidance verlaagt met verwijzing naar prijsdruk of klantverlies aan AI-alternatieven, of wanneer het cyberincident leidt tot bevestigde diefstal van gevoelige klantdata op grote schaal met claims of klantverlies als gevolg. Omgekeerd verdwijnt de veiligheidsmarge als de koers boven de gewogen fair value van circa €98 stijgt zonder dat de groeiverwachting omhoog gaat.

---

## 10. ESG

### Materiële factoren (SASB-gebaseerd)

| Factor | SASB-categorie | Risiconiveau (Laag/Midden/Hoog) | Financiële impact | DCF-impact |
|---|---|---|---|---|
| Databeveiliging & privacy (klinische en fiscale klantdata) | Customer Privacy / Data Security | Hoog | Sinds 29-11-2026 onderzoekt WKL een cyberincident; de groep DireWolf claimt 17,92 TB aan gegevens buitgemaakt te hebben, waaronder broncode, contracten en klantprofielen (onbevestigd). Een bevestigd lek kan meldplichten, claims (AVG/HIPAA) en klantverlies opleveren | Marge (eenmalige kosten, hogere beveiligingsuitgaven); groei fase 1 bij klantverlies; geen aparte DCF-aftrek zolang de omvang onbekend is |
| Betrouwbaarheid en aansprakelijkheid van (AI-)content | Product Quality & Safety | Midden | Foutieve klinische of fiscale AI-adviezen kunnen tot claims en vertrouwensverlies leiden; tegelijk is gevalideerde content juist WKL's verkoopargument | Terminal groei (vertrouwen = moat); opwaarts én neerwaarts |
| Talentbehoud (redacteuren, domein-experts, AI-engineers) | Employee Engagement | Midden | De AI-transitie vergt schaars talent; verloop onder domeinexperts zou de contentkwaliteit — de kern van de moat — uithollen | Marge (loonkosten), fase-2-groei |
| CO2-voetafdruk | GHG Emissions | Laag | Asset-light dienstenmodel met beperkte directe emissies; geen materiële transitiekosten | Geen |

- **Eindoordeel ESG** (enum): **GEMIDDELD RISICO** (was LAAG RISICO; verhoogd vanwege het cyberincident, tot de omvang bekend is)
- **Toelichting**: De materiële ESG-factoren van WKL zijn de klassieke risico's van een informatiebedrijf — data, contentintegriteit en mensen — en geen daarvan wijkt negatief af van de sector; de milieu-voetafdruk is verwaarloosbaar. De AI-ethiek-dimensie verdient monitoring omdat WKL's waardepropositie juist op gevalideerde, aansprakelijkheidsbestendige informatie rust: één groot incident met AI-gegenereerde fouten in klinische of fiscale producten zou onevenredig schadelijk zijn. Een gedetailleerde beoordeling van het duurzaamheidsverslag viel buiten de geopende bronnen van deze run. Update december 2026: het cyberincident maakt de factor databeveiliging van een theoretisch naar een actueel risico. Het bedrijf meldt dat alle systemen werken en dat het getroffen klanten zelf benadert; het heeft geen schadebedrag genoemd. Het eindoordeel gaat terug naar LAAG RISICO als het onderzoek uitwijst dat er geen gevoelige klantdata is buitgemaakt.

---

## 11. Katalysatoren (chronologisch)

| Datum ca. | Omschrijving | Richting | Impact |
|---|---|---|---|
| 2026-12 | Nadere informatie over het cyberincident: welke producten, welke soort gegevens en hoeveel klanten | BINAIR | MIDDEL |
| 2026-12-28 | Einde mandaat aandeleninkoop 2026: hoeveel van het programma van €500 mln is uitgevoerd (€275,6 mln op 2 december) | NEUTRAAL | KLEIN |
| 2027-01 | Start mandaat aandeleninkoop 2027, tot €75 mln (4 januari tot 22 februari) | POSITIEF | KLEIN |
| 2027-02-24 | Jaarcijfers 2026, guidance 2027, omvang aandeleninkoop 2027 en slotdividend: eerste volle jaar onder CEO Caywood en eerste blik op het effect van de verhoogde AI-uitgaven op marge en kasstroom | BINAIR | GROOT |
| 2027-03-10 | Jaarverslag 2026 met remuneratierapport, SBC en mogelijk een verantwoording over het cyberincident | NEUTRAAL | KLEIN |
| 2027-05-05 | Handelsupdate eerste kwartaal 2027 | BINAIR | MIDDEL |
| 2027-05-24 | Ex-dividend slotdividend 2026 (betaling 16 juni) | POSITIEF | KLEIN |
| doorlopend | Verdienen aan eigen AI (UpToDate Expert AI, CCH Axcess-modules, Libra) tegenover doorbraken van AI-native concurrenten | BINAIR | GROOT |

De jaarcijfers van 24 februari 2027 zijn de belangrijkste katalysator. Twee dingen tellen dan: of de organische groei op 6% blijft nu de AI-producten breed zijn uitgerold, en of de vrije kasstroom weer gaat groeien na een vlak 2026. Blijft de kasstroom achter, dan raakt dat direct de groeiaanname van 5% in het basisscenario.

---

## 12. Fair value — kwantitatief (DCF)

### DCF-invoeren

```
Basis            fcf=1414 shares=222.4 net_cash=-4070 gross_debt=5548 revenue=6106
                 koers=93.30 ipo_jaar=1987
WACC             rf=3.30 erp=4.62 beta=0.82 crp=0 size_premium=0
                 cost_of_debt_pretax=3.625 tax_rate=24.0
Pessimistisch    g1=-2.0 g2=-2.0 gt=0.0 wacc_adj=2.0 kans=30
Basis            g1=5.0 g2=3.5 gt=2.25 wacc_adj=1.0 kans=50
Optimistisch     g1=7.5 g2=5.0 gt=2.5 wacc_adj=0.5 kans=20
EPV              norm_ebit_margin=24.4 maintenance_capex=299 da=320
                 norm_ebitda_margin=—
Multiples        pe=17.21 pb=26.4 p_fcf=15.08 peg=1.90
Rendement        roic=18.2 earnings_yield=6.91 roc_greenblatt=18.2
Kwalitatief      moat_oordeel=NARROW moat_categorieen_sterk=2
                 management_oordeel=STERK
                 capital_allocation=GOED insider_alignment_pct=0.25
                 roic_wacc_spread_5j_plus=true structureel_dividend=true debt_equity=6.95
Eenheid          bedragen in EUR mln; percentages als getal (3.05 = 3,05%)
```

Rekenconventies (zelfde als versie 2.0): fase 1 jaar 1-5, fase 2 jaar 6-10; kasstromen verdisconteerd halverwege het jaar (t − 0,5); eindwaarde volgens Gordon op jaar 10, verdisconteerd met (1+WACC)^10; scenario-WACC = componenten-WACC afgerond op 6,17 plus wacc_adj. Nettoschuld per 30-09-2026; aandelen uitstaand per 30-09-2026. debt_equity = bruto schuld 5.548 / eigen vermogen 798 (ultimo 2025). norm_ebitda_margin niet ingevuld: de EPV is op EBIT-basis berekend.

### WACC-componenten
- **Risicovrije rente %**: 3,30
- **Bron risicovrije rente**: Nederlandse 10-jaars staatsobligatie, 08-12-2026 (Trading Economics); kasstromen zijn in EUR gemodelleerd
- **Type**: nominal, spot (het 10-jaarsgemiddelde ligt lager, maar de huidige rente wijkt minder dan 150 basispunten af van het niveau van de afgelopen jaren; geen normalisatie toegepast)
- **ERP (equity risk premium) %**: 4,62
- **Bron ERP**: Damodaran implied ERP per 01-12-2026 (homepage, "Trailing 12 month, with adjusted payout"); in versie 2.0 4,23% per 01-01-2026
- **Beta (adjusted)**: 0,82
- **Bron beta**: Damodaran betaEurope.xls (jan 2026), industrie "Information Services": levered beta 0,82. De eigen 5-jaars regressiebeta (0,18 volgens StockAnalysis, oktober 2026) meet door de bedrijfsspecifieke koersval vooral iets anders dan marktrisico en is NIET gebruikt.
- **Type beta**: bottom-up (sectorbeta; eigen regressie verworpen)
- **Country risk premium %**: 0 (Nederland)
- **Size premium %**: 0 (large cap, €20,8 mld)
- **Cost of equity %**: 7,09
- **Schuldkosten na belasting %**: 2,76 (vóór belasting 3,625%, de coupon van de obligatie van juni 2026; belasting 24,0%, midden van de guidance 23,5-24,5%)
- **E/V gewicht %**: 78,90
- **D/V gewicht %**: 21,10 (bruto schuld €5.548 mln tegen marktkap €20.750 mln)
- **WACC %**: 6,17 (componenten-uitkomst)
- **Sector WACC % (referentie)**: ~7-8 (Damodaran-gebaseerde sectorreferenties voor information services); KBC Securities rekent sinds augustus 2026 met 8,0%
- **Illiquiditeitskorting %**: null (AEX-hoofdfonds, zeer liquide)

**Belangrijke keuze (ongewijzigd t.o.v. versie 2.0):** de componenten-WACC van 6,17% ligt onder de sectorreferentie. Alle scenario's krijgen daarom een expliciete opslag: basis +1,0 → **7,17%**, pessimistisch +2,0 → 8,17%, optimistisch +0,5 → 6,67%. Dat de basis-WACC nu 7,17% is in plaats van 6,37%, komt vooral door de hogere rente (+0,27 procentpunt) en de hogere ERP (+0,39 × beta 0,82 = +0,32 op de kosten van eigen vermogen), en verder door duurdere nieuwe schuld (3,625% in plaats van 3,2%) en een kleiner schuldgewicht door de hogere koers.

### DCF model-specs
- **Model type**: 2-fase (5 + 5 jaar) + Gordon growth terminal
- **FCF-definitie**: FCFF (vrije kasstroom voor de hele onderneming), verdisconteerd tegen de WACC; nettoschuld afgetrokken voor de waarde van het eigen vermogen
- **Basis FCF**: 1.414 (aangepaste FCF 2025 van 1.348 plus netto financieringslasten na belasting van 66). Ongewijzigd t.o.v. versie 2.0. Ter controle: de FCFF over de laatste twaalf maanden t/m H1 2026 is circa 1.455 (1.376 + 104 × 0,76) en het midden van de jaarguidance 2026 plus financieringslasten na belasting circa 1.405 (1.325 + 105 × 0,76). De basis ligt tussen beide.
- **Basis FCF na SBC**: — (SBC niet apart beschikbaar uit geopende bronnen)
- **FCF-type**: adjusted (WKL is met 85% terugkerende omzet niet cyclisch; 2025 is geen piekjaar)
- **Groei fase 1 %** (jaar 1-5): 5,0 (basis)
- **Groei fase 2 %** (jaar 6-10): 3,5 (basis)
- **Terminal groei %**: 2,25 (basis)
- **Terminal methode**: Gordon growth
- **Exit multiple gebruikt**: 12x EV/EBITDA als kruiscontrole
- **Bron exit multiple**: peer-multiples juni/juli 2026 (StockAnalysis, AGGREGATOR; niet ververst)
- **Terminal value Gordon growth**: 44.545 (FCFF jaar 10 = 2.143 × 1,0225 / (7,17% − 2,25%)); contante waarde 22.288
- **Terminal value exit multiple**: 36.744 (12 × 3.062, met EBITDA jaar 10 benaderd als FCFF / 0,70), 17,5% lager dan Gordon; fair value op exit-multiple-basis €122,1
- **Terminal value % van totaal**: 63,4 (basis; onder de drempel van 75%)
- **Terminal implied EV/EBITDA**: 14,5 (basis); optimistisch 17,2; pessimistisch 8,6
- **Terminal groei consistentie**: 2,25% eindgroei vereist bij een ROIC van voorzichtig 12% een herinvestering van circa 19% van de NOPAT. WKL herinvesteert nu meer dan dat (investeringen 5-6% van de omzet plus productontwikkeling 12-13%). Past bij nominale BBP-groei in de ontwikkelde wereld (2-3,5%).
- **Mid-year convention**: true
- **Aandelen uitstaand (mln)**: 222,4 (30-09-2026)
- **Nettoschuld huidig**: 4.070 (30-09-2026)

### DCF-toelichting
De DCF rekent met de vrije kasstroom voor de hele onderneming: de aangepaste vrije kasstroom van 2025 (€1.348 mln, na rente) plus €66 mln rente na belasting geeft €1.414 mln. Die basis is niet aangepast, omdat 2026 volgens de guidance een vlak kasstroomjaar wordt en de waarde over de laatste twaalf maanden (circa €1.455 mln) en het midden van de guidance (circa €1.405 mln) er dicht omheen liggen. De groeiaannames zijn ook niet veranderd: 5% in fase 1, onder de historische 7,6% en de verwachte winstgroei van 9%, omdat AI een korting op doortrekken rechtvaardigt. Wat wel veranderde is de disconteringsvoet: 7,17% in plaats van 6,37%, door de hogere rente en ERP. Daardoor daalde de basiswaarde van €170 naar €139,67. De eindwaarde is 63% van het totaal en de impliciete EV/EBITDA aan het eind 14,5 keer, beide binnen de norm. De kruiscontrole met 12 keer EBITDA geeft €122,1. De kasbelasting is gecontroleerd (H1 2026) en vraagt geen correctie.

### 5-jaars projectie (basisscenario)

| Jaar | Omzet | Omzetgroei % | Adj. EBIT | EBIT-marge % | NOPAT | Capex | ΔNWC | SBC | FCFF |
|---|---|---|---|---|---|---|---|---|---|
| 2026 | 6.248 | 2,0 | 1.749 | 28,0 | 1.329 | 344 | — | — | 1.485 |
| 2027 | 6.529 | 4,5 | 1.848 | 28,3 | 1.404 | 339 | — | — | 1.559 |
| 2028 | 6.822 | 4,5 | 1.951 | 28,6 | 1.483 | 355 | — | — | 1.637 |
| 2029 | 7.129 | 4,5 | 2.060 | 28,9 | 1.566 | 371 | — | — | 1.719 |
| 2030 | 7.450 | 4,5 | 2.175 | 29,2 | 1.653 | 387 | — | — | 1.805 |

Aannames: omzet 2026 +2% gerapporteerd (de groei over negen maanden, inclusief valuta en de verkoop van FRR), daarna 4,5% (consensus omzetgroei 4,61%); marge 2026 28,0% volgens guidance, daarna +0,3 procentpunt per jaar; belasting 24,0%; capex 5,5% van de omzet in 2026 (guidance 5-6%) en daarna 5,2%. De FCFF-kolom volgt het groeipad van het scenario (5% per jaar op 1.414) en is niet uit de andere kolommen afgeleid; ΔNWC en SBC staan niet in de bronnen. Let op: de FCFF voor 2026 (1.485) ligt boven wat de guidance aangeeft (circa 1.405); 2026 loopt dus een jaar achter op het pad, wat in de waardering circa €8,50 per aandeel scheelt (basiswaarde €131,19 als het hele pad vanaf de guidance van 2026 start).

### Scenarios

| Scenario | FCF-groei % (fase 1 / fase 2 / terminal) | WACC % | Fair value | Upside % | Kans % |
|---|---|---|---|---|---|
| Pessimistisch | -2,0 / -2,0 / 0,0 | 8,17 | 50,67 | -45,7 | 30 |
| Basis | 5,0 / 3,5 / 2,25 | 7,17 | 139,67 | 49,7 | 50 |
| Optimistisch | 7,5 / 5,0 / 2,5 | 6,67 | 198,00 | 112,2 | 20 |

Scenariologica en kansen zijn ongewijzigd t.o.v. versie 2.0. Het pessimistische scenario is het AI-ontwrichtingsscenario: tien jaar lang 2% krimp van de vrije kasstroom en geen eindgroei. In juli lag dat scenario op de koers; nu ligt het 46% eronder. De markt prijst het dus niet meer volledig in. De kans van 30% is bewust boven de standaard 25% gehouden: drie kwartalen zonder zichtbare AI-schade bewijzen nog niets over de jaren 6-10, en het cyberincident is nog niet opgehelderd.

- **Kansgewogen fair value**: 124,64 (0,30 × 50,67 + 0,50 × 139,67 + 0,20 × 198,00)

### Reverse DCF
- **Impliciete groei %**: 1,3 (constante groei van de vrije kasstroom over tien jaar én in de eindwaarde, WACC 7,17%, kasstromen halverwege het jaar)
- **Historische FCF CAGR %**: 7,6 (2015-2025)
- **Consensus groei % (analisten)**: 4,61 (omzet, 3 jaar) / 9,08 (winst per aandeel, 3 jaar) — StockAnalysis, oktober 2026
- **Interpretatie**: In juli prijsde de markt een eeuwige krimp van 2% per jaar in; nu een eeuwige groei van 1,3%. Dat is nog steeds ruim onder de historische kasstroomgroei van 7,6% en de verwachte winstgroei van 9%, maar het disruptieoordeel is verdwenen. Bij nul groei is het aandeel €71,9 waard; de koers van €93,30 vraagt dus een beetje groei, niet veel. Wie gelooft dat WKL ook maar de helft van zijn historische groei vasthoudt, vindt het aandeel nog altijd ondergewaardeerd. Het verschil met juli is dat je nu betaalt voor een gematigd optimistisch verhaal in plaats van voor een somber verhaal dat niet uitkwam.

### EPV (Bruce Greenwald)
- **Genormaliseerde EBIT-marge %**: 24,4 (mediaan aangepaste operationele marge 2015-2025; bewust onder de huidige 28%)
- **Genormaliseerde NOPAT**: 1.132 (omzet laatste twaalf maanden 6.106 × 24,4% × (1 − 24,0%))
- **Maintenance capex**: 299 (capex laatste twaalf maanden; D&A exclusief afschrijving op overnames ligt in dezelfde orde: 320 in 2025). Onderhoudsinvesteringen en afschrijvingen vallen tegen elkaar weg.
- **Adjusted earnings power**: 1.132
- **EPV per aandeel**: 52,71 (1.132 / 7,17% = 15.792; min nettoschuld 4.070 = 11.722; gedeeld door 222,4 mln aandelen). Bij de componenten-WACC van 6,17% zou de EPV €64,16 zijn.
- **Groeipremie %**: 77,0 (koers 93,30 t.o.v. EPV 52,71). In juli lag de koers 9% onder de EPV; nu betaalt de markt duidelijk voor groei. De DCF-basiswaarde ligt 165% boven de EPV.

### Andere methoden
- **DDM uitgevoerd?**: false — het dividend (payout ~48%) vangt maar de helft van de kasstroom; FCF-methoden zijn geschikter.
- **SOTP uitgevoerd?**: false — WKL is een geïntegreerd bedrijf met gedeelde technologie en klantoverlap, geen conglomeraat.
- **Multiples**: 12 × aangepaste EBITDA 2025 (2.007) = 24.084; min nettoschuld 4.070 = 20.014; per aandeel €89,99. Ter vergelijking: het gemiddelde koersdoel van analisten was €91,22 (16 analisten, oktober 2026).

### Synthese fair value
- **Bandbreedte laag**: 50,67
- **Bandbreedte centraal**: 98,06
- **Bandbreedte hoog**: 198,00
- **Methode-gewichten**:
  - DCF %: 35
  - EPV %: 25
  - Multiples %: 40
- **Margin of safety vereist %**: 25
- **Koopniveau**: 73,54 (gewogen fair value 98,06 × (1 − 0,25))
- **Synthese-toelichting**: De basis-DCF (€139,67) ligt 55% boven de waardering op 12 keer EBITDA (€89,99) en 53% boven het gemiddelde koersdoel van analisten (€91,22). Volgens de werkwijze die na de TMUS-analyse is vastgesteld, laat ik bij zo'n afstand de multiples zwaarder wegen: DCF 35%, multiples 40%, EPV 25% (in versie 2.0: 60/20/20, zonder gewogen middenwaarde). De multiples bevatten het rendement dat de markt werkelijk eist; de beta en ERP in de DCF missen dat deels. De gewogen fair value is €98,06, 5% boven de koers. Met een veiligheidsmarge van 25%, passend bij de omstreden duurzaamheid van de moat, ligt het koopniveau op €73,54. Dat komt vrijwel overeen met de koers waarbij de scorekaart naar KOOP kantelt (€73,8).

### Gevoeligheid (DCF)
- **FCF-groei ↔ WACC matrix** (fair value in EUR per aandeel; groei = constante groei over tien jaar, eindgroei 2,0% behalve bij de rijen 0% en -2%, waar eindgroei gelijk is aan de groeivoet; basis-FCFF 1.414, nettoschuld 4.070, 222,4 mln aandelen, kasstromen halverwege het jaar):
  - WACC range: [6,17%, 6,67%, 7,17%, 7,67%, 8,17%, 8,67%]
  - Groei range: [-2%, 0%, 2%, 4%, 6%]
  - Matrix:

| Groei ↓ / WACC → | 6,17% | 6,67% | 7,17% | 7,67% | 8,17% | 8,67% |
|---|---|---|---|---|---|---|
| -2% | 59 | 55 | 51 | 48 | 45 | 42 |
| 0% | 86 | 79 | 72 | 66 | 61 | 57 |
| +2% | 139 | 122 | 109 | 98 | 89 | 81 |
| +4% | 167 | 147 | 131 | 117 | 106 | 97 |
| +6% | 200 | 176 | 156 | 140 | 127 | 115 |

De koers van €93,30 hoort in deze matrix bij 2% groei en een WACC van circa 7,9%; bij 0% groei zou de WACC onder 5,8% moeten liggen. In juli hoorde de koers bij de somberste hoek (krimp en hoge WACC). Het risicoprofiel is daarmee minder scheef dan in juli: er is minder ruimte naar boven, en bij aanhoudende krimp is er ook weer ruimte naar beneden.

---

## 13. Databronnen

### Bronnen-hiërarchie
- **Jaarverslag PDF / IR-pagina / officieel persbericht** → betrouwbaarheid **HOOG**
- **Beursmelding / prospectus** → betrouwbaarheid **HOOG**
- **Aggregator** (MacroTrends / StockAnalysis / Yahoo / Trading Economics / InsiderScreener) → betrouwbaarheid **AGGREGATOR**

### Financiële bronnen (10+ jaar historie)

| Jaar | Bron | URL | Betrouwbaarheid (HOOG/AGGREGATOR) |
|---|---|---|---|
| 2015 | Wolters Kluwer 2016 Full-Year Report (vergelijkende kolom) | https://www.globenewswire.com/news-release/2017/02/22/926171/0/en/Wolters-Kluwer-2016-Full-Year-Report.html | HOOG |
| 2016 | Wolters Kluwer 2016 Full-Year Report | https://www.globenewswire.com/news-release/2017/02/22/926171/0/en/Wolters-Kluwer-2016-Full-Year-Report.html | HOOG |
| 2017 | Wolters Kluwer 2018 Full-Year Report (vergelijkende kolom, IFRS 15-restated) | https://www.globenewswire.com/news-release/2019/02/20/1738056/0/en/Wolters-Kluwer-2018-Full-Year-Report.html | HOOG |
| 2018 | Wolters Kluwer 2018 Full-Year Report (+ IFRS 16-restatement uit 2019 Full-Year Report) | https://www.globenewswire.com/news-release/2019/02/20/1738056/0/en/Wolters-Kluwer-2018-Full-Year-Report.html | HOOG |
| 2019 | Wolters Kluwer 2019/2020 Full-Year Reports | https://www.globenewswire.com/news-release/2020/02/26/1990636/0/en/Wolters-Kluwer-2019-Full-Year-Report.html | HOOG |
| 2020 | Wolters Kluwer 2020 Full-Year Report | https://www.globenewswire.com/news-release/2021/02/24/2181083/0/en/Wolters-Kluwer-2020-Full-Year-Report.html | HOOG |
| 2021 | Wolters Kluwer 2022 Full-Year Report (vergelijkende kolom) | https://www.globenewswire.com/en/news-release/2023/02/22/2612844/0/en/Wolters-Kluwer-2022-Full-Year-Report.html | HOOG |
| 2022 | Wolters Kluwer 2022 Full-Year Report | https://www.globenewswire.com/en/news-release/2023/02/22/2612844/0/en/Wolters-Kluwer-2022-Full-Year-Report.html | HOOG |
| 2023 | Wolters Kluwer 2024 Full-Year Report (vergelijkende kolom) | https://www.globenewswire.com/news-release/2025/02/26/3032585/0/en/Wolters-Kluwer-2024-Full-Year-Report.html | HOOG |
| 2024 | Wolters Kluwer 2024 Full-Year Report | https://www.globenewswire.com/news-release/2025/02/26/3032585/0/en/Wolters-Kluwer-2024-Full-Year-Report.html | HOOG |
| 2025 | Wolters Kluwer 2025 Full-Year Report | https://www.globenewswire.com/news-release/2026/02/25/3244280/0/en/Wolters-Kluwer-2025-Full-Year-Report.html | HOOG |

| TTM t/m H1 2026 | Wolters Kluwer 2026 Half-Year Report (+ FY2025-rapport) | https://www.globenewswire.com/news-release/2026/08/05/3339046/0/en/Wolters-Kluwer-2026-Half-Year-Report.html | HOOG |

Harde eis voldaan: de vijf meest recente jaren (2021-2025) zijn allemaal HOOG. Aanvullende AGGREGATOR-cellen (EBITDA 2021-2022, eigen vermogen 2021-2022, DPS 2021) zijn in de tabellen expliciet gelabeld.

### Jaarverslagen / officiële rapporten geraadpleegd

| Jaar | Bron | URL |
|---|---|---|
| 2025 | 2025 Full-Year Report persbericht (25-02-2026) | https://www.globenewswire.com/news-release/2026/02/25/3244280/0/en/Wolters-Kluwer-2025-Full-Year-Report.html |
| 2024 | 2024 Full-Year Report persbericht (26-02-2025) | https://www.globenewswire.com/news-release/2025/02/26/3032585/0/en/Wolters-Kluwer-2024-Full-Year-Report.html |
| 2022 | 2022 Full-Year Report persbericht (22-02-2023) | https://www.globenewswire.com/en/news-release/2023/02/22/2612844/0/en/Wolters-Kluwer-2022-Full-Year-Report.html |
| 2020 | 2020 Full-Year Report persbericht (24-02-2021) | https://www.globenewswire.com/news-release/2021/02/24/2181083/0/en/Wolters-Kluwer-2020-Full-Year-Report.html |
| 2019 | 2019 Full-Year Report persbericht (26-02-2020) | https://www.globenewswire.com/news-release/2020/02/26/1990636/0/en/Wolters-Kluwer-2019-Full-Year-Report.html |
| 2018 | 2018 Full-Year Report persbericht (20-02-2019) | https://www.globenewswire.com/news-release/2019/02/20/1738056/0/en/Wolters-Kluwer-2018-Full-Year-Report.html |
| 2016 | 2016 Full-Year Report persbericht (22-02-2017) | https://www.globenewswire.com/news-release/2017/02/22/926171/0/en/Wolters-Kluwer-2016-Full-Year-Report.html |

### Beursmeldingen geraadpleegd

| Datum | Omschrijving | URL |
|---|---|---|
| 2026-12-03 | Share buyback transaction details 26 nov – 2 dec 2026 (cumulatief €275,6 mln) | https://www.wolterskluwer.com/en/news/share-buyback-transaction-details-november-26-december-2-2026 |
| 2026-11-29 | Cyberincident gemeld (weergave De Belegger, Cybernews, Lawyers Weekly) | https://cybernews.com/security/wolters-kluwer-security-incident/ |
| 2026-11-04 | 2026 Nine-Month Trading Update (guidance herbevestigd) | https://via.ritzau.dk/pressemeddelelse/15269032/wolters-kluwer-nv |
| 2026-08-05 | 2026 Half-Year Report | https://www.globenewswire.com/news-release/2026/08/05/3339046/0/en/Wolters-Kluwer-2026-Half-Year-Report.html |
| 2026-05-06 | First-Quarter 2026 Trading Update (guidance herbevestigd) | https://www.globenewswire.com/news-release/2026/05/06/3288504/0/en/wolters-kluwer-first-quarter-2026-trading-update.html |
| 2026-07-02 | Share Buyback Transaction Details June 25 – July 1, 2026 | https://www.globenewswire.com/news-release/2026/07/02/3321127/0/en/Share-Buyback-Transaction-Details-June-25-July-1-2026.html |
| 2025-02-26 | CEO-opvolging: McKinstry met pensioen, Caywood genomineerd | https://www.globenewswire.com/news-release/2025/02/26/3032584/0/en/Wolter-Kluwer-CEO-Nancy-McKinstry-announces-retirement-in-early-2026-Stacey-Caywood-nominated-as-successor.html |

### IPO-prospectus
- **Geraadpleegd?**: false (notering dateert van 1987; niet relevant en niet digitaal beschikbaar)
- **URL**: —
- **Pre-IPO data beschikbaar?**: false (niet van toepassing: beursnotering ~39 jaar)
- **Pre-IPO bron**: —

### Non-GAAP
- **Gebruikt?**: true
- **Toelichting**: De analyse gebruikt WKL's "benchmark"-cijfers (adjusted operating profit/marge, adjusted net profit, adjusted EPS, adjusted FCF) voor trends, ratio's en de DCF-basis. Uitsluitingen betreffen amortisatie van geacquireerde immateriële activa, divestment-boekwinsten (FRR: €232 mln in 2025) en eenmalige posten (pensioenbate €27 mln in 2024). Rechtvaardiging: acquisitie-amortisatie is non-cash en vertekent de verdienkrachttrend bij een seriële acquirer; de FRR-boekwinst is werkelijk eenmalig. IFRS-cijfers zijn in alle tabellen naast de adjusted reeks gerapporteerd zodat de brug zichtbaar blijft. De DCF-basis (adjusted FCF, omgerekend naar FCFF met rente na belasting) is een kasstroommaatstaf en daarmee het minst gevoelig voor non-GAAP-keuzes.

### Ontbrekende data (eerlijke lijst)
- SBC (stock-based compensation) per jaar: niet apart vermeld in de persberichten; staat in het jaarverslag 2025 (gepubliceerd 11-03-2026), dat niet is geopend. Gevolg: geen FCF-na-SBC-reeks. Mitigatie: het aandelenaantal daalt al tien jaar.
- Eigen vermogen en totale activa 2015-2020 in EUR, en per 30-06-2026: niet in de geopende delen van de persberichten.
- Current ratio / quick ratio: geen volledige balansdetaillering in de persberichten.
- Verwaterde aandelenaantallen 2015-2016; capex 2015 in €; buyback-bedrag 2015.
- Remuneratiedetails (bonus-KPI's, LTI-structuur, CEO pay ratio): remuneratierapport niet doorgenomen.
- Absolute omzet- en winstcijfers over negen maanden 2026: een trading update publiceert alleen groeipercentages.
- Peer-multiples (RELX, Thomson Reuters, SS&C, Clarivate) zijn niet ververst en dateren van juni/juli 2026.
- Moat-oordeel van Morningstar (Narrow) niet opnieuw gecontroleerd voor deze update.
- Omvang en gevolgen van het cyberincident: onbekend op de peildatum; het bedrijf heeft de claim niet bevestigd en geen schadebedrag genoemd.
- Marktaandelen per niche, formele TAM/SAM-cijfers, churn en netto-retentie: geen verifieerbare bron.
- Damodaran-sectorbeta's dateren van januari 2026 (volgende update januari 2027).
- De koers op de peildatum komt uit één bron (De Belegger, slot 8 december €93,30), gecontroleerd tegen InvestSmart (slot 7 december €92,50).

### Peildatum analyse
- 2026-12-08 (koers €93,30, slot 8 december 2026)

---

## 14. Volledige bronnen-lijst

| Titel | URL | Type |
|---|---|---|
| Wolters Kluwer 2025 Full-Year Report | https://www.globenewswire.com/news-release/2026/02/25/3244280/0/en/Wolters-Kluwer-2025-Full-Year-Report.html | jaarverslag |
| Wolters Kluwer 2024 Full-Year Report | https://www.globenewswire.com/news-release/2025/02/26/3032585/0/en/Wolters-Kluwer-2024-Full-Year-Report.html | jaarverslag |
| Wolters Kluwer 2022 Full-Year Report | https://www.globenewswire.com/en/news-release/2023/02/22/2612844/0/en/Wolters-Kluwer-2022-Full-Year-Report.html | jaarverslag |
| Wolters Kluwer 2020 Full-Year Report | https://www.globenewswire.com/news-release/2021/02/24/2181083/0/en/Wolters-Kluwer-2020-Full-Year-Report.html | jaarverslag |
| Wolters Kluwer 2019 Full-Year Report | https://www.globenewswire.com/news-release/2020/02/26/1990636/0/en/Wolters-Kluwer-2019-Full-Year-Report.html | jaarverslag |
| Wolters Kluwer 2018 Full-Year Report | https://www.globenewswire.com/news-release/2019/02/20/1738056/0/en/Wolters-Kluwer-2018-Full-Year-Report.html | jaarverslag |
| Wolters Kluwer 2016 Full-Year Report | https://www.globenewswire.com/news-release/2017/02/22/926171/0/en/Wolters-Kluwer-2016-Full-Year-Report.html | jaarverslag |
| Wolters Kluwer Q1 2026 Trading Update | https://www.globenewswire.com/news-release/2026/05/06/3288504/0/en/wolters-kluwer-first-quarter-2026-trading-update.html | beursmelding |
| Share Buyback Details 25 jun – 1 jul 2026 | https://www.globenewswire.com/news-release/2026/07/02/3321127/0/en/Share-Buyback-Transaction-Details-June-25-July-1-2026.html | beursmelding |
| CEO-opvolging McKinstry → Caywood | https://www.globenewswire.com/news-release/2025/02/26/3032584/0/en/Wolter-Kluwer-CEO-Nancy-McKinstry-announces-retirement-in-early-2026-Stacey-Caywood-nominated-as-successor.html | beursmelding |
| Yahoo Finance WKL.AS (koers) | https://finance.yahoo.com/quote/WKL.AS/ | aggregator |
| StockAnalysis.com WKL statistieken/financials | https://stockanalysis.com/quote/ams/WKL/statistics/ | aggregator |
| Trading Economics — NL 10Y yield | https://tradingeconomics.com/netherlands/government-bond-yield | aggregator |
| Damodaran datacurrent (ERP jan 2026) | https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datacurrent.html | onderzoeksrapport |
| Damodaran betaEurope.xls (industrie-betas jan 2026) | https://pages.stern.nyu.edu/~adamodar/pc/datasets/betaEurope.xls | onderzoeksrapport |
| Morningstar — moat-downgrade WKL/TRI naar Narrow | https://www.morningstar.com/stocks/downgrading-wolters-kluwer-thomson-reuters-moats-narrow-ai-disruption-potential | analistenrapport |
| Morningstar — WKL in-line growth, shares undervalued | https://www.morningstar.com/company-reports/1480514-wolters-kluwer-in-line-growth-not-enough-to-quell-markets-ai-fears-shares-undervalued | analistenrapport |
| Investing.com — WKL -12% op AI-concurrentievrees | https://ng.investing.com/news/earnings/wolters-kluwer-shares-drop-over-12-on-ai-competition-concerns-93CH-2484380 | nieuwsartikel |
| Stockopedia/Reuters — Thomson Reuters slumps on legal-AI worries | https://www.stockopedia.com/share-prices/wolters-kluwer-nv-AMS:WKL/news/thomson-reuters-slumps-amid-worries-over-legal-ai-disruption-019e6a09-54aa-78f2-be05-6f74c1b2e9cd/ | nieuwsartikel |
| InsiderScreener — WKL insider-transacties | https://www.insiderscreener.com/en/company/wolters-kluwer-nv | aggregator |
| TipRanks — WKL analistenconsensus | https://www.tipranks.com/stocks/nl:wkl/forecast | aggregator |
| MarketScreener — WKL consensus | https://www.marketscreener.com/quote/stock/WOLTERS-KLUWER-N-V-6291/consensus/ | aggregator |
| StockAnalysis — RELX / TRI / SSNC / CLVT statistieken | https://stockanalysis.com/stocks/relx/statistics/ | aggregator |
| RELX FY2025 results persbericht | https://www.relx.com/~/media/Files/R/RELX-Group/documents/press-releases/2026/results-2025-pressrelease.pdf | jaarverslag |
| Wolters Kluwer — Our heritage (geschiedenis) | https://www.wolterskluwer.com/en/about-us/our-heritage | IR-pagina |
| Wikipedia — Wolters Kluwer (geschiedenis 1836/1889/1987, kruisverificatie) | https://en.wikipedia.org/wiki/Wolters_Kluwer | aggregator |
| Stocksguide — WKL dividendkalender | https://stocksguide.com/en/dividends/Wolters-Kluwer-NL0000395903 | aggregator |
| Wolters Kluwer 2026 Half-Year Report | https://www.globenewswire.com/news-release/2026/08/05/3339046/0/en/Wolters-Kluwer-2026-Half-Year-Report.html | jaarverslag |
| Wolters Kluwer 2026 Nine-Month Trading Update | https://via.ritzau.dk/pressemeddelelse/15269032/wolters-kluwer-nv | beursmelding |
| Share buyback 26 nov – 2 dec 2026 | https://www.wolterskluwer.com/en/news/share-buyback-transaction-details-november-26-december-2-2026 | beursmelding |
| De Belegger — cyberincident en slotkoers 8 december | https://www.debelegger.nl/post/wolters-kluwer-onderzoekt-cyberincident-datadiefstal-18-terabyte | nieuwsartikel |
| Cybernews — WKL onderzoekt beveiligingsincident | https://cybernews.com/security/wolters-kluwer-security-incident/ | nieuwsartikel |
| Lawyers Weekly — DireWolf-claim 17,92 TB | https://www.lawyersweekly.com.au/biglaw/45592-wolters-kluwer-investigates-potential-cyber-incident | nieuwsartikel |
| InvestSmart — dagkoersen WKL (Morningstar-data) | https://www.investsmart.com.au/security/ams/wkl/wolters-kluwer/share-price | aggregator |
| Damodaran homepage — implied ERP 1 december 2026 | https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm | onderzoeksrapport |
| Trivano — analistenadviezen WKL | https://www.trivano.com/aandeel/wolters-kluwer.508-55.beleggingsadvies | aggregator |
| Bolero/KBC Securities — koersdoel naar €98, WACC 8,0% | https://www.bolero.be/nl/analyse-en-inzicht/blog/wolters-kluwer-krijgt-koersdoelverlaging-van-kbc-securities | analistenrapport |
| Hargreaves Lansdown — director deals WKL | https://www.hl.co.uk/shares/shares-search-results/w/wolters-kluwer-cva-eur0.12-5671519/director-deals | aggregator |

---

## 15. Update-historie

| Datum | Versie | Wijziging |
|---|---|---|
| 2026-04-28 | 1.0 | Eerste publicatie (koers €68; historie 2015-2019 ontbrak) |
| 2026-07-02 | 2.0 | Volledige herbouw: historie 2015-2025 HOOG, WACC/DCF/EPV herrekend, scorekaart 31/45, HOLD |
| 2026-12-08 | 3.0 | Update: koers €93,30; H1- en 9M-cijfers 2026 (TTM-rij, kapitaalstructuur, divisies, AI-adoptie); cyberincident als risico, katalysator en ESG-factor; rente 3,30% en ERP 4,62% (WACC basis 7,17%); fair value basis 139,67, kansgewogen 124,64, EPV 52,71; synthese-gewichten naar DCF 35 / multiples 40 / EPV 25 volgens de TMUS-werkwijze; scorekaart gelezen als cascade (Graham 1 → 3), Lynch 3 → 2; totaal 32/45, HOLD |

---

## Afronding (check voor oplevering)

- [x] Elk cijfer in de tabellen heeft een bron in de bronnen-inventaris of staat op "—"
- [x] De recente 5 jaren in sectie 13 (2021-2025) zijn allemaal HOOG; TTM t/m H1 2026 ook
- [x] Geen enum-variant verzonnen
- [x] Scorekaart heeft 9 frameworks (3+3+2+4+3+3+4+5+5 = 32, max 45); eindoordeel volgt de drempels (32 < 33 → HOLD)
- [x] DCF-invoerenblok aanwezig (sectie 12); scenario's en kansgewogen waarde nagerekend in Python
- [x] Synthese-toelichting aanwezig (sectie 12)
- [x] Non-GAAP adjustments expliciet toegelicht (sectie 3 en 13)
- [x] Kasbelasting gecontroleerd (REGEL 5, sectie 3): geen correctie nodig
- [x] IPO-carve-out n.v.t. (notering 1987)

---

## Opmerkingen voor Claude Code

1. **Consistentie-ankers:** koers 93,30 (peildatum 2026-12-08); fair value basis 139,67; kansgewogen 124,64; EPV per aandeel 52,71; upside basis 49,7%; scenario's 50,67/139,67/198,00 met kansen 30/50/20; scorekaart 3,3,2,4,3,3,4,5,5 = 32/45 → HOLD; synthese centraal 98,06; koopniveau 73,54; MOS 25%; reverse-DCF impliciete groei 1,3.
2. **Rekenconventie (zelfde als v2.0):** kasstromen halverwege het jaar (t − 0,5), Gordon-eindwaarde verdisconteerd met (1+WACC)^10. Met die conventie reproduceerde ik de v2.0-uitkomsten (170,2 / 58,3 / 249,6). Scenario-WACC = componenten-WACC afgerond (6,17) + wacc_adj.
3. **WACC-structuur:** componenten Rf 3,30 + 0,82 × ERP 4,62 → Ke 7,09; Kd na belasting 2,76 (3,625% × 0,76); E/V 78,90 / D/V 21,10 → 6,17. Opslag per scenario +2,0 / +1,0 / +0,5. EPV op 7,17 (bij 6,17: 64,16).
4. **Bruto schuld 5.548 is per 30-06-2026** en bevat nog de obligatie van €500 mln die op 02-07-2026 is afgelost. Nettoschuld 4.070 is per 30-09-2026. Met een bruto schuld na aflossing zou D/V iets lager uitvallen en de WACC iets hoger.
5. **Synthese-gewichten gewijzigd** (60/20/20 → 35/40/25), omdat de basis-DCF meer dan 50% boven zowel de multiples-waarde (89,99) als het analistenkoersdoel (91,22) ligt (werkwijze na TMUS). De DCF-score in de scorekaart blijft op de basis-fair-value gebaseerd, zoals de rubric voorschrijft.
6. **Cascade-leesregel toegepast** (vastgesteld na ACN, aug 2026). Graham: botsing tussen regel 3 (P/E 17,2 ≤ 20) en regel 1 (P/B 26,4 > 3) → 3. Met dezelfde leesregel was v2.0 op 33/45 (KOOP) uitgekomen.
7. **Kantelpunten:** KOOP bij een koers ≤ ~€73,8 (PEG 1,5); DCF-score 4 vanaf een basis-WACC van ~7,8%; PASS pas bij een basis-WACC > ~10,2%.
8. **Projectietabel:** de FCFF-kolom volgt het scenariopad (1.414 × 1,05^t) en ligt in 2026 boven de guidance (~1.405 FCFF); start het pad op de guidance, dan is de basiswaarde 131,19.
9. **Aandeleninkoop 2026** loopt achter: €275,6 mln van max. €500 mln op 2 december, terwijl de guidance €500 mln aanneemt. Bij de jaarcijfers controleren.
10. **SBC ontbreekt nog steeds.** Het jaarverslag 2025 (11-03-2026) is niet geopend; dat is de eerstvolgende bron voor SBC en remuneratie.
11. **Geen wijzigingen aangebracht** buiten research/WKL.md.
