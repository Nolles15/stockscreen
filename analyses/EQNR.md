# Research: EQNR — Equinor ASA

> Opgesteld volgens `research/METHODE.md` en `research/TEMPLATE.md`.
> Peildatum 23 december 2026 (laatste handelsdag voor Kerst), versie 1.0.
> Het bedrijf rapporteert in **US dollar**; het aandeel noteert in **Noorse kroon**. Omrekening: USD/NOK 9,9372 (23-12-2026).

> **Let op, 2026 is een uitzonderlijk jaar.** Door de oorlog rond Iran is de scheepvaart door de Straat van Hormuz sterk beperkt. Olie kostte in 2026 gemiddeld ongeveer 96 dollar per vat, tegen 69 dollar in 2025. Deze analyse rekent daarom met een normaal jaar en niet met 2026.

---

## Bronnen-inventaris (Stap 0.5)

**Overzichtspagina's en registers die ik heb geopend**

1. `https://data.sec.gov/submissions/CIK0001140625.json`: lijst van alle meldingen die Equinor bij de Amerikaanse beurswaakhond SEC deed, met de links die hieronder staan.
2. `https://data.sec.gov/api/xbrl/companyfacts/CIK0001140625.json`: alle jaarcijfers uit de gecontroleerde 20-F-jaarverslagen, boekjaar 2015 tot en met 2025.
3. `https://www.equinor.com/news`: nieuwsoverzicht van september tot en met december 2026.

Een Excelbestand met meerjarige cijfers was niet nodig. Het cijferbestand van de SEC (punt 2) dekt alle elf jaren rechtstreeks uit de jaarrekeningen.

```
Jaar 2025 — HOOG
  Bron: Form 20-F FY2025, plus jaarverslag (exhibit 15.4), reserverapport (15.5) en beloningsrapport (15.6), plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/eqnr-20251231.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2024 — HOOG
  Bron: Form 20-F FY2025 (vergelijkende kolom, herrekend) en Form 20-F FY2024, plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062525000062/eqnr-20241231.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2023 — HOOG
  Bron: Form 20-F FY2025 (tweede vergelijkende kolom, herrekend) en Form 20-F FY2023, plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062524000034/eqnr20231231.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2022 — HOOG
  Bron: Form 20-F FY2022, FY2023 en reserverapport 2022, plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062523000036/eqnr20221231.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2021 — HOOG
  Bron: Form 20-F FY2021 en FY2022, plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062522000038/eqnr20211231.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2020 — HOOG
  Bron: Form 20-F FY2020 en FY2021, plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062521000006/eqnr20f20.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2019 — HOOG
  Bron: Form 20-F FY2019 en FY2020, plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062520000007/eqnr20f19.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2018 — HOOG
  Bron: Form 20-F FY2018 en FY2019, plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062519000013/eqnr_20-f18.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2017 — HOOG
  Bron: Form 20-F FY2017 en FY2018 (kasstroom herrekend), plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062518000007/sto_20-f17.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2016 — HOOG
  Bron: Form 20-F FY2016 en FY2018 (kasstroom herrekend), plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062517000006/sto_20-f16.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: (geen)

Jaar 2015 — HOOG
  Bron: Form 20-F FY2016 (vergelijkende kolom), plus SEC-cijferbestand
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062517000006/sto_20-f16.htm
  Daadwerkelijk geopend: ja
  Cijfers overgenomen: volledige W&V, balans, kasstroom, belasting, aandelen, productie, reserves
  Cijfers NIET overgenomen: kortlopende schulden (current ratio)

TTM (laatste twaalf maanden tot en met 30-09-2026) — HOOG
  Bron: kwartaalbericht derde kwartaal 2026 (6-K van 28-10-2026)
  URL:  https://www.sec.gov/Archives/edgar/data/1140625/000114062526000027/equinorfinancialstatements.htm
  Daadwerkelijk geopend: ja
  Berekend als: boekjaar 2025 min negen maanden 2025 plus negen maanden 2026
```

**Marktgegevens en invoer voor de waardering**

```
Koers                — NOK 384,10, slotkoers Oslo Børs 23-12-2026 (Portfolio Dividend Tracker).
                       Kruiscontrole: fincharter.no geeft dezelfde slotkoers op dezelfde datum.
USD/NOK              — 9,9372 op 23-12-2026 (Portfolio Dividend Tracker).
Aandelen             — 2.390.749.040 uitgegeven sinds 02-07-2026 (6-K kapitaalvermindering), min
                       29.458.125 eigen aandelen op 18-12-2026 (6-K inkoop) = 2.361.290.915.
Risicovrije rente    — Amerikaanse 10-jaarsrente 5,02% op 22-12-2026 (FRED, reeks DGS10);
                       gemiddelde over tien jaar 2,97% (zelfde reeks, zelf berekend).
ERP                  — Damodaran implied ERP 4,62% per 1 december 2026.
Beta (bottom-up)     — Damodaran januari 2026, Oil/Gas (Integrated), wereldwijd, 34 bedrijven:
                       0,6325 zonder schuld en kas. Gemiddelde van vijf jaar: 0,9113.
Landenrisico         — Damodaran januari 2026: Brazilië 3,24%, Angola 8,41%, Algerije 5,83%, Libië 3,90%,
                       Verenigd Koninkrijk 0,78%, Canada en Noorwegen 0%.
Renteopslag AA       — Damodaran januari 2026: 0,55%.
Sector-WACC          — Damodaran januari 2026, Oil/Gas (Integrated): wereldwijd 7,16%, VS 5,07%, Europa 5,85%.
Olieprijs            — FRED, reeks DCOILBRENTEU (jaargemiddelden zelf berekend); slot 24-12-2026 USD 90,80.
Consensus            — MarketScreener, 27-11-2026: winst per aandeel 2026 5,957, 2027 4,703, 2028 3,614 dollar.
Koersdoelen          — MarketScreener, 18-12-2026: gemiddeld USD 42,34, hoog 58,29, laag 28,07 (25 analisten).
Belang in Ørsted     — 10% van 1.321.197.680 aandelen; slotkoers DKK 156,85 op 23-12-2026; USD/DKK 7,0012.
```

**Zelf-check (regel 6).** Elk ingevuld getal is te herleiden naar een bron hierboven of in sectie 14. Projecties voor 2027 en later zijn mijn eigen aannames. Ze staan in sectie 12 en zijn daar als aanname benoemd.

**Haallijst.** Leeg. Alle bronnen waren zelf op te halen.

---

## Metadata

- **Ticker (bare):** EQNR
- **Yahoo symbol:** EQNR.OL
- **Exchange:** OSL (Oslo Børs); tweede notering New York (NYSE: EQNR, 1 ADS = 1 gewoon aandeel)
- **Sector (GICS-achtig):** Energie
- **Industrie:** Geïntegreerde olie en gas
- **Land:** Noorwegen
- **Peildatum analyse:** 2026-12-23
- **Koers op peildatum:** 384,10
- **Valuta:** NOK (rapportagevaluta bedrijf: USD; USD/NOK 9,9372)
- **Marktkapitalisatie:** NOK 907 mld (US$ 91,3 mld)
- **Marktkap in mln (lokale valuta):** 906.972
- **Free float pct:** 33
- **Indexlidmaatschap:** OBX (Oslo)
- **Domein:** equinor.com

---

## 1. Executive summary

- **Kernthese:**

Equinor is het grootste olie- en gasbedrijf van Noorwegen en een van de grootste gasleveranciers van Europa. De Noorse staat bezit 67% van de aandelen. De kracht zijn de lage kosten: een vat oppompen kost in Noorwegen ongeveer 6 dollar. De prijs van olie en gas bepaalt bijna alles, en die is in 2026 hoog door de oorlog rond Iran. Van elke extra dollar winst in Noorwegen gaat 78 cent naar de belasting. Het plan voor 2030 belooft 30% meer kasstroom dan in 2025. Daar staat tegenover dat de bewezen voorraad nog zeven jaar productie dekt. Equinor moet dus veel blijven investeren. Het belangrijkste risico is een lange periode met lage prijzen, zoals van 2015 tot en met 2020.

- **Oordeel:** **HOLD**
- **Fair value basis** (basisscenario, NOK): 420,87
- **Fair value kansgewogen**: 392,38
- **EPV per aandeel**: 349,59
- **Upside pct**: +9,6
- **Fair value scenarios:**

| Scenario | Fair value | Upside % | FCF groei % | WACC % | Kans % |
|---|---|---|---|---|---|
| Pessimistisch | 138,16 | −64,0 | 0,0 | 9,04 | 25 |
| Basis | 420,87 | +9,6 | 2,0 | 8,04 | 50 |
| Optimistisch | 589,61 | +53,5 | 5,0 | 8,04 | 25 |

De groei geldt voor jaar 1 tot en met 5. Elk scenario heeft een eigen startkasstroom: 3.500, 7.000 en 8.000 miljoen dollar.

- **Reverse-DCF impliciete groei pct**: 0,4 (vrije kasstroom, tien jaar lang)

- **Wat de koers al weet**: Van de 384 kroon betaal je rond 350 kroon voor het bedrijf zoals het nu is, in een normaal jaar (de EPV). Rond 35 kroon, of 9% van de koers, betaal je voor groei. De vrije kasstroom is het geld dat overblijft na alle kosten, belasting en investeringen. Wie 384 kroon betaalt, rekent op 7,3 miljard dollar in 2036, tegen 7,0 miljard in een normaal jaar nu. Dat vraagt weinig groei. Het vraagt wel dat 7,0 miljard echt normaal is. Van 2016 tot en met 2025 was het gemiddelde 6,8 miljard, maar zonder de topjaren 2021 tot en met 2023 maar 3,2 miljard.
- **Waar wij afwijken**: Iedereen weet dat 2026 een topjaar is en dat de prijzen zullen dalen. De koers rekent op ongeveer 67 dollar per vat olie, met een gasprijs die daarbij past. Deze analyse gaat uit van 70 dollar. Dat verschil is klein. Ik wijk dus nauwelijks af van de markt en zie geen reden om nu te kopen. Eén cijfer verdient wel een waarschuwing. De nettoschuld van 1,8 miljard dollar geeft een te mooi beeld, want er staat 17,6 miljard aan belasting open die nog betaald moet worden.
- **De knop**: De olie- en gasprijs beweegt de waarde het meest. Tien dollar per vat meer of minder, met een gasprijs die meebeweegt, scheelt rond 1,9 miljard dollar kasstroom per jaar. Dat is ongeveer 123 kroon per aandeel. De tweede knop zijn de investeringen: één miljard per jaar meer kost 64 kroon per aandeel. De meetpunten staan in sectie 9.
- **Scenario's in gewone woorden**: De koers van 384 kroon ligt tussen het pessimistische scenario (138) en het basisscenario (421).
  - Pessimistisch: De oorlog stopt en er komt te veel olie op de markt. Een vat kost jarenlang 55 dollar en gas zakt mee. Equinor blijft winst maken, maar er blijft half zo veel geld over.
  - Basis: De prijzen zakken naar 70 dollar voor olie en 9 dollar voor gas. Equinor haalt ruim de helft van de groei die het voor 2030 belooft.
  - Optimistisch: De prijzen zijn dezelfde als in het basisscenario, maar het plan voor 2030 lukt helemaal. De nieuwe velden komen op tijd en de investeringen blijven op 12 miljard dollar per jaar.
- **Grootste kans**: het plan voor 2030 slaagt volledig, met een vrije kasstroom van ruim 40 miljard dollar in vijf jaar.
- **Grootste risico**: een lange periode met lage olie- en gasprijzen, terwijl de investeringen door moeten gaan om de productie op peil te houden.

---

## 2. Bedrijfsprofiel

- **Beschrijving:**

Equinor zoekt, produceert en verkoopt olie en gas. Het hoofdkantoor staat in Stavanger. In 2025 produceerde het 2,137 miljoen vaten per dag, omgerekend naar olie. Ongeveer de helft daarvan is gas. Twee derde komt van de Noorse zeebodem, een vijfde uit de Verenigde Staten en de rest uit onder meer Brazilië, Angola en het Verenigd Koninkrijk.

Het bedrijf zit aan het begin van de keten: het haalt de grondstof uit de grond. Daarnaast vervoert en verhandelt het olie en gas, ook voor de Noorse staat. Het heeft een raffinaderij in Mongstad. Klanten zijn raffinaderijen, energiebedrijven en fabrieken in Europa en Noord-Amerika. Olie gaat tegen de marktprijs weg. Gas gaat deels via langlopende contracten, met een prijs die de markt volgt.

Bijzonder aan Equinor zijn drie dingen. Het produceert goedkoop, op grote velden met bestaande leidingen naar Europa. Het heeft een lage uitstoot per vat, 6,3 kilo CO2 tegen gemiddeld 16 in de sector. En de Noorse staat is grootaandeelhouder, vergunningverlener en belastingdienst tegelijk. Naast olie en gas bouwt Equinor windparken op zee, zoals Dogger Bank en Empire Wind, en bezit het 10% van het Deense Ørsted. Die tak levert nog geen winst op. Het bedrijf telt gemiddeld 24.700 medewerkers en is actief in ruim twintig landen.

- **Geschiedenis:**

De Noorse staat richtte in september 1972 Statoil op, om zelf greep te houden op de olie in de Noordzee. In 1974 werd het veld Statfjord ontdekt, dat vanaf 1979 produceerde. In de jaren tachtig en negentig volgden grote velden als Gullfaks, Oseberg en Troll. Troll maakte van Noorwegen een gasland.

Op 18 juni 2001 ging Statoil naar de beurs in Oslo en New York. De uitgifteprijs was 69 kroon. De staat hield ongeveer 80%. In oktober 2007 fuseerde Statoil met de olie- en gastak van Norsk Hydro. Daarmee was het veruit de grootste op het Noorse plat.

Daarna wilde het bedrijf groeien in Noord-Amerika. Het kocht teerzanden in Canada en schaliegas en schalieolie in de Verenigde Staten. Dat liep slecht af. Toen de olieprijs eind 2014 instortte, volgden jaren van afschrijvingen, het zwaarst op deze Amerikaanse bezittingen. In 2015 was dat 8,0 miljard dollar en in 2020 nog eens 7,1 miljard.

In mei 2018 veranderde de naam in Equinor, omdat het bedrijf meer wilde zijn dan een oliebedrijf. In oktober 2019 startte Johan Sverdrup, het grootste nieuwe veld in decennia. In 2020 kwam het coronajaar, met een verlies van 5,5 miljard dollar en een lager dividend. Twee jaar later bracht de oorlog in Oekraïne een recordwinst van 28,7 miljard dollar, doordat Europa Russisch gas moest vervangen.

In 2024 kocht Equinor 10% van Ørsted. In december 2025 bracht het zijn Britse velden onder in Adura, een bedrijf samen met Shell. Op 16 juni 2026 kwam het nieuwe plan voor 2030, met minder nadruk op wind en meer op olie en gas.

- **Bedrijfsmodel:**

Equinor verdient bijna alles met het oppompen van olie en gas. In 2025 kwam 24,1 van de 25,4 miljard dollar bedrijfsresultaat uit Noorwegen. De kosten om een vat op te pompen waren 6,60 dollar. Het verschil met de verkoopprijs is groot, maar daar gaan nog afschrijvingen en belasting vanaf.

De omzet van 106 miljard dollar lijkt groter dan het bedrijf is. Daar zit veel handel in, ook van olie die Equinor van de Noorse staat koopt en doorverkoopt. Aan die handel verdient het weinig per dollar omzet. Er zijn geen abonnementen of vaste klanten zoals bij software. Elk vat is een nieuwe verkoop tegen de prijs van die dag. Voor de belegger telt dus wat er per vat overblijft, en hoeveel er elk jaar in nieuwe putten moet.

- **IPO-context:**

Statoil ging op 18 juni 2001 naar de beurs voor 69 kroon per aandeel, zowel in Oslo als in New York. De staat verkocht een minderheid, om het bedrijf zakelijker te maken en geld op te halen voor groei. Het bedrijf was toen 151 miljard kroon waard. Na de fusie met Norsk Hydro in 2007 bezit de staat 67%. Dat percentage houdt hij vast: bij elke inkoop van aandelen verkoopt de staat naar verhouding mee. De beursgang is 25 jaar geleden. Een correctie op de waardering is niet nodig.

- **Klantprofiel:** Equinor levert aan bedrijven: raffinaderijen, energiebedrijven, gashandelaren en industrie. Er zijn geen consumenten. Het verkoopt ongeveer twee derde van al het Noorse gas, ook het deel van de staat. Noorwegen leverde in 2025 bijna een derde van de gasimport van de EU. Klanten willen weer langere contracten. In november 2026 tekende Equinor voor 18 jaar met het Duitse VNG, en in december voor 10 jaar met Eni voor levering in Frankrijk. Olie gaat naar wie er het meest voor betaalt. Overstappen kost een olieklant niets, een gasklant met een leiding heeft minder keus.
- **Oprichtingsjaar**: 1972
- **IPO-datum**: 2001-06-18 (Oslo Børs en NYSE)
- **IPO-koers** (lokale valuta): 69
- **Personeel** (FTE): 24.700 gemiddeld in 2025 (2024: 24.400), waarvan het grootste deel in Noorwegen
- **Landen actief**: ruim 20, met als belangrijkste Noorwegen, Verenigde Staten, Brazilië, Verenigd Koninkrijk, Angola, Algerije, Canada, Polen, Duitsland en Denemarken
- **Klantconcentratie**: Equinor noemt in het 20-F geen afzonderlijke klanten en geen percentages per klant. Ik kon dit dus niet nagaan. Het bedrijf schrijft wel dat het kredietrisico over veel partijen is verdeeld en dat de meeste daarvan een goede kredietbeoordeling hebben. Het risico zit minder in één klant en meer in één regio. Europa koopt bijna al het Noorse gas. Een Europese prijsgrens of extra belasting raakt Equinor daarom direct.

### Geografische spreiding (omzet)

| Regio | Omzet % | Valuta-exposure |
|---|---|---|
| Noorwegen (land van de verkopende vennootschap) | 77 | USD (olie), EUR en GBP (gas); kosten in NOK |
| Verenigde Staten | 19 | USD |
| Overig | 4 | USD, BRL, GBP |

**Toelichting geografie:** Dit is de verdeling volgens de jaarrekening 2025: naar het land van de vennootschap die verkoopt. Het zegt dus niet waar de klant zit. Voor het risico is de productie belangrijker: 66% komt uit Noorwegen, 20% uit de Verenigde Staten en 14% uit de rest van de wereld. De opbrengst is vooral in dollars en euro's, de kosten vooral in kronen. Een sterke kroon is daardoor nadelig. Dat speelde in 2026: de dollar daalde van gemiddeld 10,39 naar 9,56 kroon.

### Segmenten

| Naam | Omzet % | Beschrijving |
|---|---|---|
| Exploration & Production Norway | — | Olie en gas van het Noorse plat. Bedrijfsresultaat 2025: 24.121 mln dollar, 95% van het totaal |
| Exploration & Production International | — | Brazilië, Angola, Verenigd Koninkrijk (via Adura), Canada en andere. Resultaat 2025: 470 mln, na 851 mln afschrijvingen |
| Exploration & Production USA | — | Schaliegas in de Appalachen en velden in de Golf. Resultaat 2025: 668 mln |
| Marketing, Midstream & Processing | — | Handel, vervoer, raffinage en LNG. Resultaat 2025: 1.730 mln (herrekend) |
| Power | — | Wind op zee en op land, gascentrales en stroomhandel. Resultaat 2025: −1.644 mln (herrekend), door 1.355 mln afschrijvingen |

De omzetkolom is leeg. De productietakken verkopen vrijwel alles intern aan de handelstak. Percentages van de externe omzet zouden een verkeerd beeld geven.

### Aandeelhouders (top 5)

| Naam | Belang % | Type |
|---|---|---|
| Noorse staat (ministerie van Handel) | 67,0 | staat |
| Folketrygdfondet | 3,1 | institutioneel (Noors staatsfonds) |
| The Vanguard Group | 1,1 | institutioneel |
| DNB Asset Management | 1,0 | institutioneel |
| BlackRock Institutional Trust | 1,0 | institutioneel |

- **Institutioneel eigendomstrend**: stabiel. De stand is van 31 december 2025. De staat houdt precies 67% aan en verkoopt bij elke inkoop naar verhouding mee. Van de vrij verhandelbare aandelen zat eind 2025 ruim 31% bij Noorse beleggers en ruim 34% bij Amerikaanse. Met 67% kan de staat alleen besluiten nemen waarvoor twee derde van de stemmen nodig is, ook een wijziging van de statuten.

---

## 3. Financieel — historische data (10 jaar + TTM)

### Resultatenrekening (US$ mln)

| Jaar | Omzet | Omzetgroei % | Brutowinst | Brutomarge % | EBIT | EBIT-marge % | EBITDA | EBITDA-marge % | Nettowinst | Nettomarge % | EPS | EPS-groei % | Aandelen mln |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 59.642 | — | 33.388 | 56,0 | 1.366 | 2,3 | 18.081 | 30,3 | −5.192 | −8,7 | −1,63 | — | 3.179 |
| 2016 | 45.873 | −23,1 | 24.368 | 53,1 | 80 | 0,2 | 11.630 | 25,4 | −2.922 | −6,4 | −0,91 | — | 3.195 |
| 2017 | 61.187 | +33,4 | 32.975 | 53,9 | 13.771 | 22,5 | 22.415 | 36,6 | 4.590 | 7,5 | 1,40 | — | 3.268 |
| 2018 | 79.593 | +30,1 | 41.077 | 51,6 | 20.137 | 25,3 | 29.386 | 36,9 | 7.535 | 9,5 | 2,27 | +62,1 | 3.326 |
| 2019 | 64.357 | −19,1 | 34.825 | 54,1 | 9.299 | 14,4 | 22.503 | 35,0 | 1.843 | 2,9 | 0,55 | −75,8 | 3.326 |
| 2020 | 45.818 | −28,8 | 24.832 | 54,2 | −3.423 | −7,5 | 11.812 | 25,8 | −5.510 | −12,0 | −1,69 | — | 3.269 |
| 2021 | 90.924 | +98,4 | 55.764 | 61,3 | 33.663 | 37,0 | 45.382 | 49,9 | 8.563 | 9,4 | 2,63 | — | 3.245 |
| 2022 | 150.806 | +65,9 | 97.000 | 64,3 | 78.811 | 52,3 | 85.202 | 56,5 | 28.746 | 19,1 | 9,03 | +243,3 | 3.174 |
| 2023 | 107.174 | −28,9 | 58.999 | 55,0 | 35.770 | 33,4 | 46.404 | 43,3 | 11.885 | 11,1 | 3,93 | −56,5 | 3.021 |
| 2024 | 103.774 | −3,2 | 53.734 | 51,8 | 30.927 | 29,8 | 40.762 | 39,3 | 8.806 | 8,5 | 3,11 | −20,9 | 2.821 |
| 2025 | 106.462 | +2,6 | 51.298 | 48,2 | 25.352 | 23,8 | 37.670 | 35,4 | 5.043 | 4,7 | 1,94 | −37,6 | 2.593 |
| TTM | 121.557 | — | 65.133 | 53,6 | 39.217 | 32,3 | 50.833 | 41,8 | 11.803 | 9,7 | 4,82 | — | 2.374 |

Omzet is "total revenues and other income". Brutowinst is omzet min inkoop van olie en gas. EBITDA is EBIT plus afschrijvingen en bijzondere waardeverminderingen. Nettowinst is het deel voor aandeelhouders. EPS is verwaterd. Aandelen zijn het gewogen gemiddelde; bij TTM is dat het derde kwartaal van 2026. De TTM-EPS is de optelsom van de kwartalen.

- **Toelichting resultaten:** De winst volgt de prijzen. In 2016 en 2020 was er verlies, bij olie rond 43 dollar. In 2022 was de winst 28,7 miljard dollar, door extreem dure gas. In 2025 zakte de winst naar 5,0 miljard, bij bijna dezelfde omzet als in 2024. Dat had twee oorzaken. De olieprijs daalde van gemiddeld 81 naar 69 dollar. En er waren 2,5 miljard dollar aan bijzondere waardeverminderingen, vooral op Empire Wind en Britse velden. De belasting nam 80% van de winst vóór belasting weg, tegen 71% in 2024. In de eerste negen maanden van 2026 was de nettowinst 10,5 miljard, tegen 3,7 miljard een jaar eerder. Voor de waardering is die laatste stijging niet bruikbaar, want zij komt door de oorlog.
- **Omzet-CAGR** (2015-2025): 6,0% per jaar. Dit getal zegt weinig, omdat 2015 een jaar met lage prijzen was. De productie groeide in dezelfde tien jaar met 0,8% per jaar.

### Kasstromen (US$ mln)

| Jaar | CFO | Capex | FCF | FCF na SBC | FCF/aandeel | FCF-marge % | FCF-groei % | FCF-conversie % | SBC | Dividend totaal | Aandeleninkoop |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 13.628 | 15.518 | −1.890 | −1.967 | −0,62 | −3,2 | — | — | 77 | 2.836 | 0 |
| 2016 | 8.818 | 12.191 | −3.373 | −3.434 | −1,07 | −7,4 | — | — | 61 | 1.876 | 0 |
| 2017 | 14.802 | 10.755 | 4.047 | 3.985 | 1,22 | 6,6 | — | 88 | 62 | 1.491 | 0 |
| 2018 | 19.694 | 11.367 | 8.327 | 8.255 | 2,48 | 10,5 | +105,8 | 111 | 72 | 2.672 | 0 |
| 2019 | 13.749 | 10.204 | 3.545 | 3.472 | 1,04 | 5,5 | −57,4 | 192 | 73 | 3.342 | 442 |
| 2020 | 10.386 | 8.476 | 1.910 | 1.836 | 0,56 | 4,2 | −46,1 | — | 74 | 2.330 | 1.059 |
| 2021 | 28.816 | 8.040 | 20.776 | 20.697 | 6,38 | 22,8 | +987,7 | 243 | 79 | 1.797 | 321 |
| 2022 | 35.136 | 8.758 | 26.378 | 26.293 | 8,28 | 17,5 | +27,0 | 92 | 85 | 5.380 | 3.315 |
| 2023 | 29.257 | 10.575 | 18.682 | 18.604 | 6,16 | 17,4 | −29,2 | 157 | 78 | 10.906 | 5.589 |
| 2024 | 19.465 | 12.177 | 7.288 | 7.205 | 2,55 | 7,0 | −61,0 | 83 | 83 | 8.578 | 6.013 |
| 2025 | 19.971 | 13.994 | 5.977 | 5.895 | 2,27 | 5,6 | −18,0 | 119 | 82 | 4.791 | 5.916 |
| TTM | 24.335 | 13.006 | 11.329 | — | — | 9,3 | — | 96 | — | 3.747 | 3.880 |

**Van gerapporteerde naar genormaliseerde vrije kasstroom (US$ mln)**

| Jaar | Kasstroom vóór belasting en werkkapitaal | Belastinglast van het jaar | Betaalde belasting | Capex | Aflossing lease | Netto rente na belasting | SBC | Genormaliseerde FCFF |
|---|---|---|---|---|---|---|---|---|
| 2015 | 20.414 | 6.579 | 8.078 | 15.518 | 0 | 368 | 77 | **−1.392** |
| 2016 | 14.843 | 4.027 | 4.386 | 12.191 | 0 | 600 | 61 | **−836** |
| 2017 | 20.985 | 7.805 | 5.766 | 10.755 | 0 | 724 | 62 | **3.087** |
| 2018 | 27.615 | 10.773 | 9.010 | 11.367 | 0 | 637 | 72 | **6.040** |
| 2019 | 21.776 | 7.822 | 8.286 | 10.204 | 1.104 | 771 | 73 | **3.344** |
| 2020 | 14.045 | 802 | 3.134 | 8.476 | 1.277 | 683 | 74 | **4.099** |
| 2021 | 41.950 | 21.299 | 8.588 | 8.040 | 1.238 | 730 | 79 | **12.024** |
| 2022 | 83.608 | 52.236 | 43.856 | 8.758 | 1.366 | 569 | 85 | **21.732** |
| 2023 | 48.016 | 24.149 | 28.276 | 10.575 | 1.422 | −156 | 78 | **11.636** |
| 2024 | 38.483 | 19.987 | 20.592 | 12.177 | 1.491 | −225 | 83 | **4.520** |
| 2025 | 37.477 | 20.035 | 20.460 | 13.994 | 1.459 | 189 | 82 | **2.096** |
| Gem. 2016-2025 |  |  |  |  |  |  |  | **6.774** |

Zo lees je deze tabel: ik neem de kasstroom vóór belasting en trek daar de belasting af die bij dat jaar hoort, niet de belasting die toevallig betaald is. Daarna gaan investeringen, huur (lease) en beloning in aandelen eraf. De netto rente tel ik na belasting weer op, omdat die in de operationele kasstroom zit en deze waardering met de kasstroom vóór rente rekent. Ik heb onderpand voor handelsposities eruit gelaten. Voor 2023 tot en met 2025 is dat het verschil met de tabel hierboven.

- **Toelichting kasstromen:** Drie dingen vallen op. Ten eerste liep de betaalde belasting in 2021 en 2022 samen 21 miljard dollar achter op de belastinglast. De vrije kasstroom leek toen mooier dan hij was. In 2026 gebeurt hetzelfde. Ten tweede stegen de investeringen van 8,0 miljard dollar in 2021 naar 14,0 miljard in 2025. Daardoor zakte de genormaliseerde vrije kasstroom naar 2,1 miljard, bij een olieprijs van 69 dollar. Ten derde veranderde Equinor in 2025 de presentatie. Onderpand telt niet meer als kas. De operationele kasstroom van 2023 ging daardoor van 24,7 naar 29,3 miljard. In 2025 daalde de vrije kasstroom met 18% ten opzichte van 2024, volledig door hogere investeringen. Dat laatste moet volgens het plan in 2027 omkeren.

### Balans-ratio's (US$ mln)

| Jaar | Nettoschuld | Nettoschuld/EBITDA | Eigen vermogen | ROE % | ROIC % | ROCE % | Current ratio | Solvabiliteit % | Goodwill % van EV | Working capital |
|---|---|---|---|---|---|---|---|---|---|---|
| 2015 | 13.852 | 0,77 | 40.307 | −11,3 | −6,6 | — | — | 36,7 | — | — |
| 2016 | 18.372 | 1,58 | 35.099 | −7,8 | −4,9 | 0,1 | 1,48 | 33,6 | — | 8.115 |
| 2017 | 15.437 | 0,69 | 39.885 | 12,3 | 9,1 | 15,0 | 1,36 | 35,9 | — | 6.803 |
| 2018 | 11.130 | 0,38 | 42.990 | 18,2 | 16,1 | 21,0 | 1,57 | 38,2 | — | 9.451 |
| 2019 | 16.429 | 0,73 | 41.159 | 4,4 | 3,3 | 9,3 | 1,27 | 34,3 | — | 5.221 |
| 2020 | 19.493 | 1,65 | 33.892 | −14,7 | −8,4 | −3,3 | 1,58 | 27,2 | — | 11.322 |
| 2021 | 867 | 0,02 | 39.024 | 23,5 | 22,8 | 31,1 | 1,59 | 26,5 | — | 22.821 |
| 2022 | −13.287 | −0,16 | 53.989 | 61,8 | 71,8 | 68,8 | 1,77 | 34,2 | — | 33.613 |
| 2023 | −5.499 | −0,12 | 48.500 | 23,2 | 23,8 | 33,2 | 1,71 | 33,8 | — | 25.271 |
| 2024 | 8.856 | 0,22 | 42.380 | 19,4 | 18,6 | 32,2 | 1,31 | 32,3 | — | 10.944 |
| 2025 | 11.888 | 0,32 | 40.497 | 12,2 | 10,3 | 25,1 | 1,24 | 30,7 | 1,9 | 7.433 |
| 30-09-2026 | 5.668 | 0,11 | 44.995 | — | — | — | 1,16 | 30,6 | — | 6.832 |

Nettoschuld is hier de bruto rentedragende schuld inclusief lease, min kas en kortlopende beleggingen, zoals in de jaarrekening ("net interest-bearing debt before adjustments"). Een minteken betekent meer kas dan schuld. De stand van 2023 en 2024 is herrekend omdat onderpand geen kas meer is. ROIC is EBIT min de belastinglast, gedeeld door het gemiddelde van eigen vermogen plus nettoschuld. ROCE is EBIT vóór belasting gedeeld door totale activa min kortlopende schulden.

- **Toelichting balans:** De balans is sterk. De bruto schuld inclusief lease was 29,7 miljard dollar op 30 september 2026. Daar stond 24,0 miljard aan kas en beleggingen tegenover. De nettoschuld daalde in negen maanden van 11,9 naar 5,7 miljard. De bruto schuld daalde maar licht, van 31,2 naar 29,7 miljard; de verbetering zit vooral in extra kas. Equinor zelf noemt 1,8 miljard, zonder lease en met een kleine correctie voor de eigen verzekeraar. Dat is te rooskleurig. In dezelfde negen maanden steeg de te betalen belasting van 11,0 naar 17,6 miljard dollar. De financieel directeur zei bij de cijfers over het derde kwartaal dat de schuldratio eind 2026 rond nul uitkomt, maar boven 10% ligt als alle belasting over 2026 al betaald was. Van de langlopende schuld vervalt 5,4 miljard in 2027 en 2028, volgens de stand van eind 2025. Er is een ongebruikte kredietlijn van 5 miljard. Een herfinancieringsprobleem zie ik niet.

### Kapitaalstructuur huidig (30 september 2026, US$ mln)
- **Nettoschuld (huidig)**: 5.668 inclusief lease; 1.786 volgens Equinor zelf (zonder lease, verzekeraar uitgezonderd)
- **Bruto schuld**: 25.376 zonder lease (21.130 langlopend en 4.246 kortlopend)
- **Cash & equivalents**: 6.304, plus 17.691 kortlopende beleggingen
- **Lease-verplichtingen (IFRS-16)**: 4.286
- **Gemiddelde rente %**: 3,54 (langlopende schuld inclusief het deel dat binnen een jaar vervalt, eind 2025)
- **Rente-dekking (EBIT/rente)**: 17,7 in 2025 (rentelast 1.436). Inclusief 798 aan geactiveerde rente is dat 11,3

### Non-GAAP / aanpassingen
- **Gebruikt?** true
- **Welke aanpassingen**: Equinor publiceert een "adjusted operating income". Daar zijn waardeverminderingen, boekwinsten op verkopen en waardeveranderingen van handelsposities uit gehaald. In 2025 was dat 27,6 miljard dollar tegen 25,4 miljard volgens IFRS. In 2024 was het 29,8 tegen 30,9 miljard.
- **Waarom**: voor de vergelijking tussen kwartalen is het nuttig. Voor de waardering gebruik ik IFRS. De netto waardeverminderingen telden van 2015 tot en met 2025 op tot 23 miljard dollar, ruim 2 miljard per jaar. Dat is een terugkerende kostenpost en geen incident.

### Earnings quality

| Jaar | Nettowinst | CFO | Gem. totale activa | Accruals ratio % | Betaalde belasting min belastinglast | Netto waardeverminderingen |
|---|---|---|---|---|---|---|
| 2021 | 8.563 | 28.816 | 135.964 | −14,9 | −12.711 | 1.439 |
| 2022 | 28.746 | 35.136 | 152.570 | −4,2 | −8.380 | −2.419 |
| 2023 | 11.885 | 29.257 | 150.800 | −11,5 | +4.127 | 1.321 |
| 2024 | 8.806 | 19.465 | 137.360 | −7,8 | +605 | 151 |
| 2025 | 5.043 | 19.971 | 131.434 | −11,4 | +425 | 2.481 |

- **Toelichting earnings quality:** De winst is van redelijke kwaliteit. De accruals ratio vergelijkt winst met kasstroom en is elk jaar negatief: er komt meer geld binnen dan de winst laat zien. Dat is normaal bij hoge afschrijvingen. Vier punten verdienen aandacht. De belasting wordt een half jaar later betaald dan verdiend. Er ging in 2025 798 miljoen dollar rente naar de balans in plaats van naar de winst-en-verliesrekening; dat is 55% van alle betaalde rente. De waardeverminderingen keren terug. En de kasstroom van 2023 bevat na de herziening 4,6 miljard teruggekregen onderpand, dat niets met de productie te maken heeft. De accountant (EY) gaf een goedkeurende verklaring. EY noemt twee kernpunten: de waardering van productievelden en de kosten van opruimen.
- **Non-GAAP brug**: zie hierboven. Het verschil met IFRS was in 2025 +8,8% en in 2024 −3,7%.
- **Beloning in aandelen (SBC)**: 82 miljoen dollar in 2025. Dat is 1,4% van de vrije kasstroom en 0,1% van de beurswaarde. Er is geen verwatering, want de aandelen worden op de beurs gekocht.

### Rendementsindicatoren (ROIC tegen WACC)

| Jaar | ROIC % | WACC % (stand nu) | Verschil | Oordeel |
|---|---|---|---|---|
| 2015 | −6,6 | 8,0 | −14,6 | waardevernietiging |
| 2016 | −4,9 | 8,0 | −13,0 | waardevernietiging |
| 2017 | 9,1 | 8,0 | +1,1 | waardecreatie |
| 2018 | 16,1 | 8,0 | +8,0 | waardecreatie |
| 2019 | 3,3 | 8,0 | −4,7 | waardevernietiging |
| 2020 | −8,4 | 8,0 | −16,4 | waardevernietiging |
| 2021 | 22,8 | 8,0 | +14,8 | waardecreatie |
| 2022 | 71,8 | 8,0 | +63,8 | waardecreatie |
| 2023 | 23,8 | 8,0 | +15,8 | waardecreatie |
| 2024 | 18,6 | 8,0 | +10,6 | waardecreatie |
| 2025 | 10,3 | 8,0 | +2,2 | waardecreatie |

- **Toelichting rendement:** Het geld in het bedrijf moet minstens 8,0% per jaar opleveren (de WACC). In zeven van de elf jaren lukte dat, in 2015, 2016, 2019 en 2020 niet. Het gemiddelde over 2016 tot en met 2025 was 16,3%, maar 2022 trekt dat sterk omhoog. De mediaan is 13,2%. In 2025 was het rendement 10,3%, dus nog maar net boven de eis. Equinor rekent zelf met aangepaste cijfers en kwam in 2025 op 14,5%. De goede jaren hangen aan de prijs en niet aan een vast voordeel. Voor het plan belooft Equinor meer dan 15% per jaar van 2026 tot en met 2030.

### Waarderingsratio's (peildatum 23-12-2026)

| Ratio | Laatste 12 maanden | Consensus 2027 | Consensus 2028 | Normaal jaar (eigen basis) |
|---|---|---|---|---|
| Koers/winst | 8,0 | 8,2 | 10,7 | — |
| Koers/vrije kasstroom na lease | 9,3 | — | — | 13,0 |
| EV/EBITDA (nettoschuld zonder lease) | 1,8 | — | — | — |
| EV/Omzet | 0,77 | — | — | — |
| Koers/boekwaarde | 2,03 | — | — | — |
| Dividendrendement (4 × 0,39 dollar) | 4,0% | — | — | — |

Koers/winst op basis van de koers aan het eind van het jaar in New York: 15,3 (2017), 9,3 (2018), 36,2 (2019), 10,0 (2021), 7,6 (2024) en 12,2 (2025). In 2015, 2016 en 2020 was er verlies.

- **Toelichting waardering:** Acht keer de winst lijkt goedkoop. Bij een grondstoffenbedrijf is dat juist vaak een teken van een topjaar. Analisten verwachten dat de winst per aandeel daalt van 5,96 dollar in 2026 naar 3,61 dollar in 2028. Op die winst is de koers 10,7 keer, en dat is een normale prijs. EV/EBITDA van 1,8 is misleidend laag. EBITDA is vóór belasting, en Equinor betaalt ongeveer 70% belasting. Vergelijk Equinor op dit getal nooit met Shell of TotalEnergies.

### Sector-KPI's

| Jaar | Productie (dzd vaten/dag) | Bewezen reserves (mln vaten) | Vervangingsratio % | Productiekosten (USD/vat) | Olieprijs Brent (USD) |
|---|---|---|---|---|---|
| 2015 | 1.971 | 5.060 | 55 | 5,9 | 52,4 |
| 2016 | 1.978 | 5.013 | 93 | 5,0 | 43,7 |
| 2017 | 2.080 | 5.367 | 150 | 4,8 | 54,2 |
| 2018 | 2.111 | 6.175 | 213 | 5,2 | 71,1 |
| 2019 | 2.074 | 6.004 | 75 | 5,3 | 64,3 |
| 2020 | 2.070 | 5.260 | −5 | 4,8 | 41,7 |
| 2021 | 2.079 | 5.356 | 113 | 5,4 | 70,7 |
| 2022 | 2.039 | 5.191 | 76 | 6,1 | 101,2 |
| 2023 | 2.082 | 5.214 | 103 | 6,2 | 82,6 |
| 2024 | 2.067 | 5.571 | 151 | 6,4 | 80,8 |
| 2025 | 2.137 | 5.183 | 48 | 6,6 | 69,1 |
| 9M 2026 | 2.214 | — | — | — | 94,0 |

- **Toelichting sector-KPI's:** De bewezen reserves zijn goed voor 7,0 jaar productie: 5.183 miljoen vaten tegen 741 miljoen vaten in 2025. Vergeleken met 2024 (8,0 jaar) is dat een daling. In 2025 werd maar 48% van de productie vervangen door nieuwe reserves. Over drie jaar was dat precies 100%, en zonder aankopen en verkopen 91%. De productiekosten stegen sinds 2017 van 4,8 naar 6,6 dollar per vat. Dat is nog steeds laag. Equinor stelt dat het dividend, de huur en de lage kant van de investeringen in 2028 tot en met 2030 gedekt zijn bij 50 dollar per vat.

### Dividend

| Jaar | Betaald per aandeel (USD) | Groei % | Uitkering % van winst | Vrije kasstroom na lease / dividend | Bijzonderheden |
|---|---|---|---|---|---|
| 2015 | 0,90 | — | verlies | negatief | Overgang van kroon naar dollar |
| 2016 | 0,88 | −2,2 | verlies | negatief | Keuze voor dividend in aandelen (eind 2015 tot 2017) |
| 2017 | 0,88 | 0,0 | 63 | 2,7 | Keuze voor dividend in aandelen |
| 2018 | 0,91 | +3,4 | 40 | 3,1 |  |
| 2019 | 1,01 | +11,0 | 184 | 0,7 |  |
| 2020 | 0,71 | −29,7 | verlies | 0,3 | Verlaagd in de coronacrisis |
| 2021 | 0,56 | −21,1 | 21 | 10,9 | Nog het verlaagde niveau |
| 2022 | 1,68 | +200,0 | 19 | 4,6 | Deels extra dividend |
| 2023 | 3,60 | +114,3 | 92 | 1,6 | Deels extra dividend |
| 2024 | 3,00 | −16,7 | 96 | 0,7 | Deels extra dividend |
| 2025 | 1,81 | −39,7 | 93 | 0,9 | Laatste extra dividend begin 2025 |

Over 2026 betaalt Equinor vier keer 0,39 dollar. Dat is 1,56 dollar, of 4,0% van de koers. De Amerikaanse 10-jaarsrente is 5,02%.

- **Toelichting dividend:** Het beleid is een kwartaaldividend dat meer dan 5% per jaar groeit, plus inkoop van eigen aandelen. Vanaf 2027 is dat 2 tot 4 miljard dollar per jaar, bij olie tussen 60 en 80 dollar. In 2020 ging het kwartaaldividend van 0,27 naar 0,09 dollar. Pas in 2022 betaalde Equinor over een heel jaar weer meer dan in 2019. In 2022 tot en met 2024 betaalde Equinor er grote extra bedragen bovenop. Vergelijk het dividend van nu dus met 2019: 1,56 tegen 1,01 dollar, een groei van 6% per jaar. Voor een Nederlandse belegger houdt Noorwegen in beginsel 25% belasting in. Een belastingverdrag kan dat verlagen, maar dan moet je dat zelf regelen.
- **Oordeel houdbaarheid**: Het gewone dividend is houdbaar. Het kost ongeveer 3,7 miljard dollar per jaar, ruim de helft van mijn normale vrije kasstroom van 7,0 miljard. Met 3 miljard inkoop erbij gaat bijna alles op. Bij olie op 55 dollar moet de inkoop vrijwel zeker omlaag. Eerstvolgende ex-dividenddatum: 15 februari 2027.

---

## 4. Moat (concurrentievoordeel)

- **Oordeel**: **NARROW MOAT**

Een moat is een voordeel dat concurrenten op afstand houdt. Bij Equinor zijn dat de lage kosten in Noorwegen. Op de prijs heeft het geen invloed.

- **Moat-categorieën:**

| Naam | Sterkte | Toelichting |
|---|---|---|
| Immateriële activa | middel | Equinor heeft vergunningen voor de beste velden van Noorwegen, zoals 42,63% van Johan Sverdrup en 30,55% van Troll. Die zijn niet te koop voor een nieuwkomer. Ze lopen wel af: Troll in 2030 en Johan Sverdrup rond 2036. De overheid verlengt ze meestal, maar dat is geen recht. In Brazilië en Angola is de positie zwakker. |
| Overstapkosten | zwak | Olie is overal hetzelfde, dus een klant stapt zonder kosten over. Bij gas ligt dat iets anders. Een Duits energiebedrijf met een contract van 18 jaar zit vast, en leidingen uit Noorwegen zijn niet te verplaatsen. De prijs volgt toch de markt. Equinor kan dus geen hogere prijs vragen omdat klanten vastzitten. |
| Netwerkeffecten | geen | Een vat olie wordt niet meer waard doordat meer mensen het gebruiken. Het leidingnet in de Noordzee heeft wel een schaalvoordeel, maar dat telt bij de andere categorieën. De handelstak ziet door zijn omvang veel van de markt. Dat helpt bij de handel, maar levert geen voordeel op dat vanzelf groter wordt. |
| Kostenvoordeel | sterk | Een vat oppompen kostte in 2025 in Noorwegen 6 dollar, tegen 20 dollar in Noord- en Zuid-Amerika buiten de VS. Nieuwe putten bij bestaande platforms verdienen zich volgens Equinor in 2,5 jaar terug, bij een prijs onder 35 dollar. Van de deelnemers in zijn vergelijkingsgroep van twaalf haalde Equinor in 2025 het op een na hoogste rendement op kapitaal. |
| Efficiënte schaal | middel | Op het Noorse plat liggen de leidingen en platforms er al. Een tweede net aanleggen loont niet. Equinor beheert er de meeste grote velden en kan kleine vondsten goedkoop aansluiten. Aker BP en Vår Energi doen hetzelfde op hun velden. Het voordeel geldt voor een paar zittende bedrijven en alleen in dit gebied. |

- **Kwantitatief bewijs:** Het harde bewijs voor een moat is een rendement dat jarenlang boven de kosten van het geld ligt. Van 2021 tot en met 2025 was dat zo, met een ROIC tussen 10% en 72% tegen een WACC van 8,0%. In vier van de zes jaren daarvoor was het niet zo. Het gemiddelde over tien jaar ligt 8 procentpunt boven de WACC. De mediaan ligt er 5 procentpunt boven. Dat wijst op een echt, maar smal voordeel. De Noorse belasting van 78% haalt er veel van weg.
- **Duurzaamheid:** 10 jaar. De productie op het Noorse plat blijft volgens Equinor rond 1,3 miljoen vaten per dag tot 2035. Daarvoor moet het zes tot acht kleine velden per jaar aansluiten, waar dat er vroeger veel minder waren. Johan Sverdrup, het beste veld, levert al minder: de daling was 11% in de eerste negen maanden van 2026 en wordt in 2027 groter. Na 2035 hangt alles af van nieuwe vondsten, vooral in het noorden. In december 2026 sprak de regering af dat een deel van dat gebied dicht blijft.
- **Erosierisico's:** het leeg raken van de grote velden, stijgende kosten per vat, strengere regels voor zoeken in het noorden, en op de lange termijn minder vraag naar olie en gas in Europa.

---

## 5. Management

- **CEO-naam + tenure**: Anders Opedal, sinds 2 november 2020 (werkt sinds 1997 bij het bedrijf)
- **CFO-naam + tenure**: Torgrim Reitan, sinds 6 oktober 2022; hij was ook CFO van 2010 tot 2015
- **Oprichter nog betrokken?**: nee; de Noorse staat is oprichter en grootaandeelhouder
- **Insider ownership %**: 0,003 (Opedal bezat eind 2025 73.759 aandelen, Reitan 24.196)

**Achtergrond.** Anders Opedal is ingenieur en begon als petroleumingenieur op het veld Statfjord. Hij leidde inkoop, grote projecten en de tak in Brazilië. Als topman zette hij eerst stevig in op wind en waterstof. In 2025 en 2026 draaide hij dat grotendeels terug. Onder hem kwam de recordwinst van 2022, en ook de aankoop van 10% Ørsted. Hij kent het bedrijf door en door, maar kijkt ook met de ogen van dat bedrijf.

Torgrim Reitan is econoom en kent bijna elke hoek van Equinor. Hij was eerder financieel directeur, leidde de Amerikaanse tak van 2015 tot 2018 en daarna de internationale productie. In die Amerikaanse jaren werd er veel afgeschreven op aankopen van vóór zijn tijd. In gesprekken met analisten is hij open. Zo wees hij in oktober 2026 zelf op het effect van de latere belastingbetaling.

- **Capital allocation track record** (US$ mln):

| Jaar | Dividend totaal | Aandeleninkoop | M&A uitgaven | Organische capex |
|---|---|---|---|---|
| 2021 | 1.797 | 321 | 111 | 8.040 |
| 2022 | 5.380 | 3.315 | −147 | 8.758 |
| 2023 | 10.906 | 5.589 | 1.195 | 10.575 |
| 2024 | 8.578 | 6.013 | 1.710 | 12.177 |
| 2025 | 4.791 | 5.916 | 26 | 13.994 |

M&A is de regel "cash used in business combinations". De aankoop van Ørsted (2.500 in 2024 en 900 in 2025) staat daar niet in, want die telt als financiële belegging. Capex is de regel uit het kasstroomoverzicht.

- **M&A-track-record**: Gemengd. De fusie met Norsk Hydro in 2007 was goed. De groei in Noord-Amerika na 2008 was slecht en leidde tot miljarden aan afschrijvingen. Van recenter datum: de 10% in Ørsted kostte volgens Equinor ongeveer 3,4 miljard dollar en is nu 3,0 miljard waard. Op Empire Wind en andere projecten werd in 2025 1,4 miljard afgeschreven. Goed was de verkoop van het Argentijnse schaliebezit in mei 2026, met 467 miljoen winst. De samenvoeging met Shell in Adura leverde in het derde kwartaal van 2026 al 225 miljoen dividend op.
- **Aandeleninkoop**: Equinor kocht het meest in 2023, 2024 en 2025, samen 17,5 miljard dollar. De koers stond aan het eind van die jaren op 322, 265 en 237 kroon. Dat was ruim onder de koers van nu. Het aantal aandelen daalde van 3.245 miljoen in 2021 naar 2.361 miljoen nu, een daling van 27%. In het vierde kwartaal van 2026 betaalde het gemiddeld 391 kroon.
- **Beloning**: Bescheiden. Opedal kreeg in 2025 2,2 miljoen dollar: 1,2 miljoen salaris, 0,3 miljoen bonus, 0,3 miljoen in aandelen en de rest aan vergoedingen. De staat eist dat de bonus hoogstens 25% van het salaris is, en bonus plus aandelen samen hoogstens 55%. De bonus hangt af van eigen doelen, het rendement op kapitaal en het aandeelhoudersrendement tegenover elf vergelijkbare bedrijven. Hij verdient 15 keer zo veel als de gemiddelde Noorse medewerker. De prikkel om te veel risico te nemen is dus klein. De prikkel om als eigenaar te denken ook, want het eigen belang is klein. Oordeel: gedeeltelijk in lijn met aandeelhouders.
- **Insidertransacties**: Bestuurslid Hilde Møllerstad verkocht op 28 oktober 2026 1.662 aandelen voor 442,50 kroon, vlak bij de hoogste koers van het jaar. Verder zag ik alleen toekenningen uit het spaarplan voor personeel (18 november 2026). Ik heb niet alle meldingen van 24 maanden kunnen openen.
- **Oordeel management**: **NEUTRAAL**
- **Toelichting:**

De leiding voert de kern goed uit. De productie was in 2025 een record en het rendement op kapitaal was het op een na beste van twaalf bedrijven. De beloning is netjes. Daar staan drie dingen tegenover. De investeringen in wind leverden tot nu toe verlies op. De strategie draaide in vijf jaar twee keer. En het aandeelhoudersrendement was over 2021 tot en met 2025 met 104% het negende van die twaalf.

**Kapitaalverdeling.** Sinds 2021 ging 31 miljard dollar naar dividend en 21 miljard naar inkoop. Dat was meer dan de vrije kasstroom na lease van 2023 tot en met 2025: 27,6 miljard tegen 41,8 miljard aan uitkeringen. De rest kwam uit de kas die in 2021 en 2022 was opgebouwd. Eind 2022 had het bedrijf 13,3 miljard dollar meer kas dan schuld, eind 2025 was er 11,9 miljard nettoschuld. In 2026 daalt die weer. Vanaf 2027 wil Equinor voorspelbaarder uitkeren.

**Integriteit.** Er lopen volgens het 20-F geen zaken die het bedrijf in gevaar brengen. Een lange rechtszaak over een Braziliaans veld eindigde in juli 2026 zonder schade. Beloften werden deels waargemaakt. In 2025 groeide de productie 3%. In oktober 2026 verhoogde Equinor de verwachting voor 2026 van 3% naar 4%. Vier weken later ging die weer terug naar 3%, na een brand op Visund en een ongeval op Bacalhau. Het meldde dat snel. Een cyberaanval in november 2026 werd ook direct gemeld en raakte de productie niet.

---

## 6. Sector & concurrentie

- **Sector-groeivooruitzicht**: Nauwelijks groei. Het Internationaal Energieagentschap verwacht dat de vraag naar olie rond 2030 een top bereikt van ongeveer 103 miljoen vaten per dag, tegen 102,2 miljoen in 2025. Dat is 0,2% per jaar (World Energy Outlook 2026, scenario met aangekondigd beleid). In een tweede scenario, zonder nieuw beleid, groeit de vraag door tot 114 miljoen in 2050.

**Sectorprofiel.** Dit is een van de meest wisselvallige sectoren die er zijn. De prijs kan in een jaar halveren of verdubbelen, en geen enkel bedrijf heeft daar invloed op. Olie kostte sinds 2015 gemiddeld per jaar tussen 42 en 101 dollar. De sector vraagt veel kapitaal, want een veld raakt leeg en moet vervangen worden. Politiek speelt overal mee. In 2026 is dat extreem. Door de oorlog rond Iran varen er veel minder schepen door de Straat van Hormuz. Half december waren dat er ongeveer 80% minder dan voor de oorlog. De Amerikaanse overheid (EIA) verwacht dat olie daalt van gemiddeld 96 dollar in 2026 naar 85 in 2027, en naar 75 eind 2027. ING rekent voor 2027 op 77 dollar.

- **Porter five forces:**
  - Rivaliteit: middel. Bedrijven strijden niet om klanten, want alles is te verkopen tegen de marktprijs. Ze strijden om de beste velden en de laagste kosten. In Noorwegen zijn Aker BP en Vår Energi de voornaamste andere partijen, en ze werken ook samen. In augustus 2026 spraken de drie af samen naar grote velden te gaan zoeken.
  - Nieuwe toetreders: laag. Een veld op zee ontwikkelen kost miljarden en duurt vijf tot tien jaar. In Noorwegen is een vergunning van de overheid nodig. Nieuwe bedrijven komen er vooral bij door velden van anderen te kopen, zoals Aker BP en Vår Energi ontstonden.
  - Substituten: middel. Elektrische auto's verdringen benzine, en wind en zon verdringen gas uit centrales. Dat gaat traag. Op vijf jaar is het effect klein, op twintig jaar kan het groot zijn. Voor gas in de Europese industrie bestaat nog weinig vervanging.
  - Macht leveranciers: middel. Boorschepen en platformbouwers zijn schaars als iedereen tegelijk investeert. Equinor merkt dat aan stijgende kosten. Door zijn omvang in Noorwegen is het wel de belangrijkste klant van veel leveranciers. De sterkste leverancier is de staat, die de grond verhuurt en 78% belasting heft.
  - Macht afnemers: laag. Geen klant bepaalt de prijs. Overheden kunnen dat wel. In het voorjaar van 2026 vroegen vijf EU-landen om een extra belasting op energiewinsten. Die is er niet gekomen, maar het idee keert bij hoge prijzen steeds terug.

**Conclusie Porter:** een gemiddelde sector. De toegang is moeilijk, maar niemand heeft grip op de prijs en de overheid deelt ruim mee.

- **Concurrenten:**

| Concurrent | Marktaandeel % |
|---|---|
| Shell | — |
| TotalEnergies | — |
| BP | — |
| Eni | — |
| Aker BP | — |

Marktaandelen heb ik niet ingevuld. In een wereldmarkt van 102 miljoen vaten per dag zeggen ze weinig. Equinor produceerde in 2025 ongeveer 1,1% van alle olie.

| Bedrijf | EBIT-marge % | ROIC % | Koers/winst (verwacht) | Koers/vrije kasstroom | EV/EBITDA | Dividend + inkoop % | Koers van |
|---|---|---|---|---|---|---|---|
| Equinor | 32,1 | 22,9 | 7,0 | 7,7 | 1,9 | 11,7 | 11-12-2026 |
| Shell | 15,3 | 14,1 | 8,5 | 7,4 | 4,7 | 9,1 | 04-12-2026 |
| TotalEnergies | 17,0 | 14,3 | 6,9 | 7,6 | 4,3 | 7,2 | 11-12-2026 |
| BP | 10,8 | 8,4 | 6,8 | 8,2 | 4,7 | 7,3 | 23-10-2026 |
| Eni | 8,5 | 7,7 | 8,7 | 12,8 | 5,9 | 6,2 | 11-12-2026 |
| Aker BP | 68,8 | 11,6 | 7,9 | 11,1 | 2,4 | 7,7 | 01-12-2026 |

Bron: StockAnalysis (AGGREGATOR), laatste twaalf maanden. De koersdata verschillen, dus lees de tabel als orde van grootte. Aker BP is de zuiverste vergelijking, want dat betaalt dezelfde Noorse belasting. Alle bedrijven profiteren in deze cijfers van de hoge prijzen.

- **Positie van het bedrijf**: Leider in Noorwegen, middenmoter in de wereld. Equinor is de grootste producent en de grootste gasverkoper van het Noorse plat. Wereldwijd zijn Shell en TotalEnergies veel groter en breder gespreid. Equinor heeft lagere productiekosten, maar houdt door de belasting minder over van een hoge prijs. Het hangt ook sterker af van de Europese gasprijs. Daarmee is het een gerichte keuze voor Noors gas en minder een gespreid energiebedrijf.

### TAM/SAM/SOM
- **TAM (mln lokale valuta)**: US$ 2.579.129 mln (olievraag 2025 van 102,2 miljoen vaten per dag, tegen gemiddeld 69,14 dollar)
- **TAM-groei %**: 0,2 per jaar tot 2030 (IEA, aangekondigd beleid)
- **SAM (mln)**: —
- **SAM-groei %**: —
- **Huidige penetratie %** (productie / wereldvraag olie): 1,1
- **Impliciete penetratie na horizon %** (bij aangenomen groei): 1,1
- **Groei plausibel?** true
- **Bron TAM/SAM**: IEA World Energy Outlook 2026 via OPIS; olieprijs FRED
- **Toelichting**: De markt is zo groot dat hij geen grens vormt. Equinor kan elk vat verkopen dat het oppompt. De grens ligt aan de andere kant: hoeveel er in de grond zit en wat het kost om het eruit te halen. Mijn basisscenario gaat uit van de groei die Equinor voor 2030 noemt, van 2,14 naar 2,3 miljoen vaten per dag. Dat is 1,4% per jaar en past in de markt. Voor gas heb ik geen betrouwbaar cijfer voor de omvang van de markt in geld gevonden.

---

## 7. Analyse-frameworks (9 frameworks, SCORES 1-5)

Bij elke rubric uit METHODE.md loop ik van score 5 naar beneden en neem ik de eerste regel die klopt.

### Graham
- **Oordeel**: GEDEELTELIJK
- **Graham number**: 390,81
- **Margin of safety %**: +1,7 (het Graham number tegenover de koers)
- **Toelichting**: Graham zocht goedkope aandelen van stabiele bedrijven. Hij wilde hooguit 15 keer de winst betalen, en hier is dat 8,0 keer de winst van de laatste twaalf maanden. Voor het eigen vermogen wilde hij hooguit anderhalf keer betalen; hier is het 2,03 keer. De schuld is laag en er is al 25 jaar dividend. Hij eiste ook jaren zonder verlies, en Equinor had er drie met verlies sinds 2015. Zijn rekensom geeft met de verwachte winst van 2028 bijna precies de koers. Er is dus geen veiligheidsmarge. De koers/boekwaarde ligt net boven de grens van 2,0. Daarom wordt het 3 en geen 4.
- **Score (1-5)**: **3**

### Buffett / Munger
- **Oordeel**: GEDEELTELIJK
- **ROIC structureel boven WACC?** true (vijf jaar op rij, 2021 tot en met 2025)
- **Toelichting**: Buffett zoekt een begrijpelijk bedrijf met een voorspelbare kasstroom en een blijvend voordeel. Begrijpelijk is Equinor: het haalt olie en gas uit de grond en verkoopt die. Voorspelbaar is het niet. De genormaliseerde vrije kasstroom liep van −1,4 miljard dollar in 2015 naar 21,7 miljard in 2022 en 2,1 miljard in 2025. Het rendement lag de laatste vijf jaar boven de kosten van het geld, maar in vier van de zes jaren daarvoor niet. Het voordeel is smal. De prijs is redelijk, met 13 keer de normale vrije kasstroom. De rubric geeft daarvoor 3. Wie naar elf jaar kijkt in plaats van vijf, zou 2 geven.
- **Score (1-5)**: **3**

### Peter Lynch
- **Categorie**: Cyclical
- **Oordeel**: ONINTERESSANT
- **PEG-ratio**: niet zinvol (de verwachte winst per aandeel daalt)
- **Toelichting**: Lynch noemde dit soort bedrijven cyclisch. Zijn regel daarvoor is bekend: koop ze als de koers/winst hoog is en de winst laag, en verkoop ze als het andersom is. Nu is het andersom. De winst is hoog en de koers/winst is 8. Analisten verwachten dat de winst per aandeel tussen 2026 en 2028 met 39% daalt. De PEG deelt de koers/winst door de groei en is bij een daling niet te berekenen. Het verhaal zelf is helder. Toch is dit volgens Lynch niet het moment om in te stappen. De koers steeg in een jaar met ruim 60%.
- **Score (1-5)**: **1**

### Phil Fisher
- **Oordeel**: GEMIDDELD
- **Toelichting**: Fisher zocht bedrijven die door onderzoek jarenlang kunnen groeien. Equinor gaf in 2025 352 miljoen dollar uit aan onderzoek, tegen 311 miljoen in 2023. Dat is 0,3% van de omzet. De grote Amerikaanse oliebedrijven zitten rond hetzelfde niveau. In het bedrag zit ook het deel dat partners betalen, dus het eigen deel is lager. De marge wordt beschermd door lage kosten, en dat telt als één van de drie criteria. De leiding is eerlijk, maar krijgt van mij geen STERK. Eén criterium plus een groeiend onderzoeksbudget geeft 3 punten.
- **Score (1-5)**: **3**

### Magic Formula (Greenblatt)
- **Oordeel**: AANTREKKELIJK op papier, GEMIDDELD na belasting
- **Earnings yield %**: 25,8 (EBIT 2025 gedeeld door de ondernemingswaarde)
- **Return on capital %**: 38,6 (EBIT 2025 gedeeld door vaste activa plus werkkapitaal)
- **Toelichting**: Greenblatt zoekt bedrijven die veel verdienen op hun kapitaal en weinig kosten. Ik gebruik 2025, omdat 2026 een topjaar is. Beide getallen halen de grens voor score 4. Ze zijn vóór belasting, en daar zit een probleem. Equinor betaalt rond 70% belasting en een gewoon bedrijf rond 25%. Reken je de winst om naar die 25%, dan is de earnings yield 10% en het rendement op kapitaal 15%. Dan zou de score 3 zijn. Ik volg de rubric en noem het verschil hier.
- **Score (1-5)**: **4**

### Moat
- **Score (1-5)**: **3** (NARROW MOAT, één categorie sterk; het rendement ligt gemiddeld 8 procentpunt boven de WACC over tien jaar)

### Management
- **Score (1-5)**: **3** (kapitaalverdeling gemengd, prikkels deels in lijn, geen grote controverses)

### Fair Value DCF
- **Score (1-5)**: **3** (de waarde in het basisscenario ligt 9,6% boven de koers; tussen 0% en 15% is 3)

### Fair Value IPO-gecorr.
- **Score (1-5)**: **3** (beursgang langer dan tien jaar geleden, dus gelijk aan Fair Value DCF)

### Scorekaart totaal
- **Totaalscore**: 26
- **Max**: 45
- **Eindoordeel**: **HOLD**
  - totaal 26 ligt tussen 24 en 33, en de Fair Value DCF-score is 3 → HOLD
- **Samenvatting:**

Equinor krijgt 26 van de 45 punten. Het is een degelijk bedrijf tegen een eerlijke prijs. De kosten zijn laag, de balans is sterk en het dividend is goed gedekt. Er zijn ook duidelijke minpunten. De winst daalt de komende jaren, de reserves dekken zeven jaar en de vrije kasstroom viel buiten de topjaren tegen.

Het oordeel hangt aan drie grensgevallen. Lees je Buffett, Fisher en Magic Formula zo streng mogelijk, dan wordt het totaal 23 en is het PASS. KOOP is in geen enkele lezing haalbaar. Het oordeel verandert ook als het geld duurder wordt: bij een WACC boven 10,0% ligt de waarde meer dan 15% onder de koers, en dan is het PASS.

De belangrijkste onzekerheid is de olie- en gasprijs na de oorlog. De kalender helpt op korte termijn niet, want de dalende prijs komt eraan en de belasting over 2026 moet nog betaald worden. Ik wil een veiligheidsmarge van 25%. Het aandeel wordt dan interessant onder ongeveer 292 kroon.

---

## 8. Risico's (minimaal 5-8 stuks)

### Pre-mortem

Het was december 2027 en het aandeel stond op 150 kroon. In februari was er een bestand met Iran gekomen en gingen de tankers weer varen. De landen aan de Golf pompten alles wat ze konden, en OPEC+ hield niets tegen. Olie zakte in de zomer naar 55 dollar. De winter was zacht en gas viel terug naar 6 dollar. Equinor betaalde in het voorjaar nog miljarden belasting over het dure jaar 2026. De nettoschuld liep in zes maanden op met 8 miljard dollar. Johan Sverdrup leverde 18% minder. Bij Empire Wind en Bacalhau kwamen er kosten bij. In oktober halveerde Equinor de inkoop van aandelen. Beleggers die het dividend plus de inkoop als vast inkomen zagen, verkochten.

### Risicoregister

| # | Omschrijving | Kans | Impact | Blijvend verlies | DCF-aanname geraakt | Toelichting |
|---|---|---|---|---|---|---|
| 1 | Olie blijft jarenlang onder 60 dollar | MIDDEN | GROOT | JA | startkasstroom | De oorlog houdt de prijs nu hoog. ING verwacht voor 2027 een overschot van ruim 3 miljoen vaten per dag. Elke 10 dollar lager, met gas dat meedaalt, kost rond 1,9 miljard dollar kasstroom per jaar en 123 kroon per aandeel. Van 2015 tot en met 2020 kostte olie gemiddeld 55 dollar. De vrije kasstroom was toen 2,4 miljard per jaar. |
| 2 | Europees gas zakt naar het niveau van voor 2021 | MIDDEN | GROOT | JA | startkasstroom | Gas kostte in 2019 en 2020 gemiddeld 3 tot 5 dollar, tegen 19 dollar gemiddeld in 2026. Vanaf 2027 komt er veel nieuwe LNG bij. Elke 2 dollar lager kost Equinor volgens zijn eigen opgave 0,8 miljard dollar per jaar. Dat is ongeveer 51 kroon per aandeel als het blijvend is. |
| 3 | Het plan voor 2030 lukt maar half | HOOG | GROOT | JA | groei fase 1 | Equinor belooft 30% meer kasstroom, terwijl Johan Sverdrup jaarlijks meer dan 10% daalt. In 2025 was mijn genormaliseerde vrije kasstroom 2,1 miljard, tegen de 8 miljard per jaar die het plan nodig heeft. Een deel van dat gat sluit doordat Empire Wind klaar is. Mijn basisscenario rekent op ruim de helft van de groei. |
| 4 | De investeringen vallen hoger uit | MIDDEN | GROOT | JA | capex | Om de productie gelijk te houden moet Equinor elk jaar veel nieuwe putten boren. De investeringen gingen van 8,0 miljard dollar in 2021 naar 14,0 miljard in 2025. Het plan rekent met 11 tot 13 miljard. Eén miljard per jaar extra kost 64 kroon per aandeel. Een sterke kroon maakt het erger, want de meeste kosten zijn in kronen. |
| 5 | Reserves worden niet genoeg aangevuld | MIDDEN | GROOT | JA | terminale waarde | De bewezen voorraad dekt zeven jaar. In 2025 werd maar 48% van de productie vervangen. Mijn waarde haalt de helft uit de jaren na 2036, en dan is de voorraad van nu op. Wie alleen de bewezen reserves waardeert, volgens de Amerikaanse rekenregels, komt op 33 miljard dollar bij 69,51 dollar olie. De ondernemingswaarde is drie keer zo hoog. |
| 6 | Extra belasting of een prijsgrens op gas | MIDDEN | MIDDEL | NEE | belastingtarief | Noorwegen veranderde het tarief van 78% al jaren niet. De druk komt uit Europa. Vijf EU-landen vroegen in april 2026 om een extra belasting, en leden van het Europees Parlement wilden dat Noorwegen winst deelt. Of zo'n belasting ook winst buiten de EU raakt, is niet duidelijk. Een prijsgrens op gas raakt Equinor direct. |
| 7 | Storingen, ongelukken en cyberaanvallen | HOOG | MIDDEL | NEE | omzetgroei | Alleen al in november 2026 waren er een brand op Visund, een vallend voorwerp op Bacalhau, een stilgevallen overslag op Johan Castberg en een cyberaanval. De verwachting voor de productie ging terug van 4% naar 3% groei. Eén zo'n kwartaal kost weinig waarde. Een ernstig ongeluk op zee zou dat wel doen, zoals BP in 2010 merkte. |
| 8 | Opnieuw slechte grote investeringen | MIDDEN | MIDDEL | JA | capex, nettoschuld | De Amerikaanse avonturen kostten miljarden, en Empire Wind en Ørsted staan ook op verlies. In het derde kwartaal van 2026 sprak Equinor af om voor 940 miljoen dollar een belang in een Amerikaanse gascentrale te kopen. In goede jaren wordt het geld meestal het slechtst besteed. De staat kan bovendien andere doelen hebben dan rendement. |
| 9 | Opruimkosten vallen hoger uit | LAAG | MIDDEL | JA | nettoschuld | Voor het verwijderen van platforms en putten staat 13,6 miljard dollar op de balans, 20,1 miljard als je niet terugrekent naar nu. In 2025 steeg de post met 2,7 miljard. De belasting draagt het grootste deel. Ik trek 5,3 miljard na belasting van de waarde af. Eén procentpunt lagere rente verhoogt de post met 2,1 miljard. |
| 10 | De belastingrekening over 2026 valt samen met dalende prijzen | HOOG | KLEIN | NEE | nettoschuld | Er staat 17,6 miljard dollar belasting open. Equinor verwacht in de eerste helft van 2027 meer te betalen dan in de tweede helft van 2026. Dalen de prijzen tegelijk, dan loopt de nettoschuld snel op. Het is geen verlies, want het geld was nooit van de aandeelhouders. De koppen in de krant kunnen de koers wel raken. |

**Verplichte check: schulden vóór de beursgang.** Niet geconstateerd. De beursgang was in 2001 en de verkoper was de staat. Er was geen investeerder die het bedrijf vooraf met schuld belaadde. De fair value hoeft daarvoor niet te worden aangepast.

**Wat het gevoeligst is.** De startkasstroom van 7,0 miljard dollar draagt de hele waardering. Hij is goed te verdedigen, maar niet te bewijzen. Bij 5,0 miljard is het aandeel 292 kroon waard, bij 8,0 miljard 485.

---

## 9. These invalide bij

De these is: een degelijk bedrijf tegen een eerlijke prijs, met een normale vrije kasstroom rond 7 miljard dollar per jaar.

- Vrije kasstroom na lease over 2027 — onder 5 miljard dollar bij olie boven 70 dollar · jaarbericht vierde kwartaal 2027 · begin 2028, en elk kwartaal te volgen
- Verwachte investeringen voor 2027 en 2028 — boven 13 miljard dollar per jaar, zonder belastingkortingen · kwartaalbericht en presentatie · 3 februari 2027
- Vervanging van reserves zonder aan- en verkopen — onder 80% over 2026, na 61% in 2025 · reserverapport bij het jaarverslag · 18 maart 2027
- Olie op termijn (Brent, levering over drie jaar) — onder 60 dollar of boven 80 dollar, langer dan een kwartaal · ICE-termijnprijzen · dagelijks

De eerste drie grenzen maken het aandeel minder waard. De vierde kan twee kanten op: boven 80 dollar is mijn basiswaarde te laag.

---

## 10. ESG

### Materiële factoren (SASB-gebaseerd)

| Factor | SASB-categorie | Risiconiveau (Laag/Midden/Hoog) | Financiële impact | DCF-impact |
|---|---|---|---|---|
| Uitstoot bij productie | Greenhouse Gas Emissions | Laag | 10,1 miljoen ton CO2 in 2025, 34% minder dan in 2015; 6,3 kilo per vat tegen 16 gemiddeld in de sector | CO2-kosten zitten in de marge |
| Minder vraag naar olie en gas | Reserves Valuation & Capital Expenditures | Hoog | Bij de prijzen van een wereld met nul uitstoot in 2050 daalt de contante waarde van de portefeuille volgens Equinor met 28% | terminale groei 1% in plaats van 2% |
| Veiligheid op zee | Critical Incident Risk Management | Midden | Ernstige incidenten: 0,26 per miljoen gewerkte uren, tegen 0,21 eind 2025 | risico, niet in de kasstroom |
| Opruimen van velden | Ecological Impacts | Midden | Voorziening van 13,6 miljard dollar | 5,3 miljard van de waarde afgetrokken |
| Invloed van de staat | Management of the Legal & Regulatory Environment | Midden | 67% van de aandelen en 78% belasting | hogere veiligheidsmarge |

- **Eindoordeel ESG**: **HOOG RISICO**
- **Toelichting**: Equinor doet het binnen de sector goed. De uitstoot per vat is minder dan de helft van het gemiddelde en de veiligheid is redelijk. Het product zelf blijft olie en gas. Dat maakt het risico op de lange termijn hoog, hoe netjes de productie ook is. Equinor verlaagde bovendien zijn doelen: de uitstoot over de hele keten moet in 2035 15 tot 30% lager zijn, waar dat eerder 30 tot 40% was. Equinor rekent zelf voor wat verschillende werelden met de waarde doen. Bij de prijzen van het scenario met aangekondigd beleid verandert die bijna niet (−1%). In een wereld met nul uitstoot in 2050 daalt hij met 28%. Beleggers die fossiele bedrijven uitsluiten, komen hier niet terecht.

---

## 11. Katalysatoren (5-8 stuks, chronologisch)

| Datum ca. | Omschrijving | Richting | Impact |
|---|---|---|---|
| 2027-01 | Herstart van Bacalhau en Visund, na stilstand sinds november | POSITIEF | KLEIN |
| 2027-02-03 | Cijfers vierde kwartaal, vooruitzicht voor 2027 en eerste inkoopronde van het jaar | BINAIR | GROOT |
| 2027-02-15 | Ex-dividend, 0,39 dollar per aandeel | NEUTRAAL | KLEIN |
| 2027-03-18 | Jaarverslag met de reserves van eind 2026 | BINAIR | MIDDEL |
| 2027-04-28 | Cijfers eerste kwartaal, met een grote belastingbetaling | NEGATIEF | MIDDEL |
| 2027-05-13 | Aandeelhoudersvergadering; intrekken van aandelen van de staat | NEUTRAAL | KLEIN |
| 2027 eerste helft | Eerste stroom van Empire Wind; ongeveer 2 miljard dollar belastingkorting in 2027 | POSITIEF | MIDDEL |
| 2027 (onbekend) | Einde van de beperkingen in de Straat van Hormuz | NEGATIEF | GROOT |
| 2027-12 | Besluit over het veld Wisting in de Barentszzee | BINAIR | MIDDEL |

Een open Straat van Hormuz is goed voor de wereld en slecht voor de koers van Equinor. Reken in dat geval op lagere prijzen en een lagere winstverwachting.

---

## 12. Fair value — kwantitatief (DCF)

### DCF-invoeren

```
Basis            fcf=7000 shares=2361.291 net_cash=-6878.9 gross_debt=25376 revenue=106462
                 koers=38.6527 ipo_jaar=2001
WACC             rf=5.02 erp=4.62 beta=0.77 beta_type=bottom_up crp=0.49 size_premium=0.00
                 cost_of_debt_pretax=5.57 tax_rate=22.00
Pessimistisch    g1=0.00 g2=0.00 gt=0.00 wacc_adj=1.00 kans=25 fcf=3500
Basis            g1=2.00 g2=1.00 gt=1.00 wacc_adj=0.00 kans=50 fcf=7000
Optimistisch     g1=5.00 g2=1.50 gt=1.50 wacc_adj=0.00 kans=25 fcf=8000
EPV              norm_ebit_margin=23.12 maintenance_capex=9838 da=9838
                 norm_ebitda_margin=32.36 epv_tax_rate=70.62
Multiples        pe=8.02 pb=2.03 p_fcf=13.04 peg=n.v.t.
Rendement        roic=10.3 earnings_yield=25.8 roc_greenblatt=38.6
Kwalitatief      moat_oordeel=NARROW moat_categorieen_sterk=1 management_oordeel=NEUTRAAL
                 capital_allocation=GEMENGD insider_alignment_pct=0.003
                 roic_wacc_spread_5j_plus=true structureel_dividend=true debt_equity=0.56
Eenheid          bedragen in USD mln; koers en fair value per aandeel in USD
                 (omgerekend naar NOK tegen USD/NOK 9,9372)
```

> **Let op bij het narekenen (stage 2).** Elk scenario heeft een eigen startkasstroom (`fcf=` op de scenarioregels). De eindwaarde is teruggerekend over 10 jaar, de jaarlijkse kasstromen vallen halverwege het jaar. De EPV gebruikt een eigen belastingtarief van 70,6%, het gemiddelde dat Equinor van 2016 tot en met 2025 over het bedrijfsresultaat betaalde. Met `tax_rate=22` komt de EPV veel te hoog uit. Lease is van de kasstroom afgetrokken en zit daarom niet in de nettoschuld.

### Van nettoschuld naar aandeelhouderswaarde

| Post | US$ mln | Bron of berekening |
|---|---|---|
| Nettoschuld volgens Equinor, zonder lease | 1.786 | kwartaalbericht, 30-09-2026 |
| Dividend dat op 30 september al was toegekend | 925 | balans; betaald in november 2026 |
| Aandelen gekocht na 30 september | 351 | 102 uit ronde 3, NOK 2.134 mln uit ronde 4 en NOK 334 mln voor personeel |
| Pensioentekort na belasting | 1.436 | 4.434 min 2.415, min 28,9% belasting |
| Opruimkosten na belasting | 5.260 | 13.598 min 8.338 belastingvordering, eind 2025 |
| Belang van derden | 81 | balans, 30-09-2026 |
| Belang van 10% in Ørsted | −2.960 | 132,1 mln aandelen × DKK 156,85 |
| **Totaal af te trekken** | **6.879** | |

De belastingschuld van 17,6 miljard staat hier bewust niet in. Uitleg volgt in de DCF-toelichting.

### WACC-componenten
- **Risicovrije rente %**: 5,02
- **Bron risicovrije rente**: Amerikaanse staatsobligatie, 10 jaar, 22-12-2026 (FRED). De kasstromen zijn in dollars, dus niet de Noorse rente
- **Type**: spot. De rente ligt 2,05 procentpunt boven het gemiddelde van tien jaar (2,97%); de variant met die lagere rente staat onder de gevoeligheid
- **ERP (equity risk premium) %**: 4,62
- **Bron ERP**: Damodaran, implied ERP per 1 december 2026
- **Beta (adjusted, Blume)**: 0,77 (bottom-up)
- **Bron beta**: Damodaran januari 2026, Oil/Gas (Integrated) wereldwijd, 0,6325 zonder schuld en kas; opnieuw belast met 25.376 schuld op 91.270 beurswaarde en 22% belasting
- **Type beta**: bottom-up, in afwijking van de standaardregel. Zie de uitleg hieronder
- **Country risk premium %**: 0,49 (gewogen naar olie- en gasopbrengst 2025: Afrika 4,6%, Amerika buiten de VS 5,2%, Verenigd Koninkrijk 1,8%)
- **Size premium %**: 0
- **Cost of equity %**: 9,07
- **Schuldkosten na belasting %**: 4,34 (5,02 plus 0,55 opslag voor AA, min 22% belasting)
- **E/V gewicht %**: 78,2
- **D/V gewicht %**: 21,8
- **WACC %**: 8,04
- **Sector WACC % (referentie Damodaran)**: 7,16 (wereldwijd, januari 2026, bij een rente die toen lager was)
- **Illiquiditeitskorting %**: null

**Waarom geen beta uit de koersen.** METHODE.md schrijft voor een bedrijf als dit de beta uit de eigen koershistorie voor. Ik heb die zelf berekend, op maandcijfers tegen een wereldwijd aandelenfonds. Over de laatste vijf jaar is hij 0,03, met een foutmarge van 0,37 naar beide kanten. Dat getal bevat dus geen informatie. Het komt doordat olie steeg op de momenten dat aandelen daalden, door de oorlogen in Oekraïne en Iran. StockAnalysis toont om dezelfde reden −0,66 voor Equinor, −0,25 voor Shell en 0,07 voor TotalEnergies. Over tien jaar kom ik zelf op 0,68, en na de gebruikelijke correctie (Blume) op 0,79. Dat ligt vlak bij de 0,77 die ik gebruik.

**Controle met Equinor zelf.** Het bedrijf rekent in zijn jaarrekening met 5,5% na belasting en zonder inflatie. Met 2 tot 2,5% inflatie erbij is dat 7,6 tot 8,1%. Mijn 8,0% past daarin.

### DCF model-specs
- **Model type**: 2-fase (jaar 1-5 en 6-10), daarna een eindwaarde
- **FCF-definitie**: vrije kasstroom voor alle geldschieters, na belasting, investeringen, lease en SBC
- **Basis FCF**: 7.000 mln dollar per jaar
- **Basis FCF na SBC**: 7.000 (SBC van 82 mln is al afgetrokken)
- **FCF-type**: "Genormaliseerde FCF 7.000 mln (mid-cyclus)", bij olie rond 70 dollar en Europees gas rond 9 dollar
- **Groei fase 1 %** (jaar 1-5): 2,0
- **Groei fase 2 %** (jaar 6-10): 1,0
- **Terminal groei %**: 1,0
- **Terminal methode**: Gordon growth
- **Exit multiple gebruikt** (EV/EBITDA): 2,4
- **Bron exit multiple**: Aker BP (zelfde Noorse belasting), StockAnalysis 01-12-2026
- **Terminal value Gordon growth**: 116.535

- **Terminal value exit multiple**: 114.706 (2,4 × een EBITDA van ongeveer 47.794 in 2036)
- **Terminal value % van totaal**: 50,3
- **Terminal implied EV/EBITDA**: 2,4
- **Terminal groei consistentie**: 1% groei vraagt bij een rendement van 10% dat 10% van de winst extra wordt geïnvesteerd. Dat is haalbaar. Ik blijf onder de 2 tot 3% uit de methode, omdat Equinor voor Noorwegen na 2030 zelf een lichte daling van de productie verwacht. Eén procent is dan prijsstijging min krimp
- **Mid-year convention**: true (kasstromen halverwege het jaar, eindwaarde teruggerekend over 10 jaar)
- **Aandelen uitstaand (mln)**: 2.361,3
- **Nettoschuld huidig**: 6.879 inclusief de schuldachtige posten uit de tabel hierboven

### DCF-toelichting

Equinor is cyclisch, dus ik reken niet met 2026. De vrije kasstroom na lease was de laatste twaalf maanden 9,8 miljard dollar, en daar zit nog onbetaalde belasting in. Mijn normale jaar is 7,0 miljard. Vier manieren van rekenen komen daar vlakbij uit:

| Methode | US$ mln |
|---|---|
| Gemiddelde genormaliseerde FCFF 2016-2025 | 6.774 |
| Mediaan van de marge (6,4%) × omzet 2025 | 6.805 |
| Analisten, gemiddelde 2027 en 2028, min 1.500 lease | 6.972 |
| Plan van Equinor: ruim 40 miljard over 2026-2030 | 8.000 |

**Rode vlag.** Dit startpunt is ruim drie keer de genormaliseerde vrije kasstroom van 2025 (2,1 miljard). De piek was 21,7 miljard in 2022 en het dal −1,4 miljard in 2015. Het verschil met 2025 moet komen van lagere investeringen, meer productie en het einde van de bouw van Empire Wind. Dat is aannemelijk, maar nog niet bewezen.

**Belasting (regel 5).** Ik heb in elk jaar de betaalde belasting vervangen door de belastinglast. Dat verlaagt het gemiddelde over 2021 en 2022 met ruim 10 miljard per jaar. In negen maanden van 2026 was de last 5,8 miljard hoger dan de betaling.

**Waarom de belastingschuld niet in de tabel staat.** De hoge belastingschuld en de hoge winst van 2026 en 2027 horen bij elkaar. De financieel directeur zegt dat de schuldratio eind 2026 rond nul ligt, maar boven 10% als alle belasting over 2026 al betaald was. Dat verschil is 5 tot 6 miljard dollar, of ongeveer 23 kroon per aandeel. Daar staat tegenover dat 2027 nog een goed jaar wordt. Analisten rekenen voor 2027 en 2028 samen op 13.943 miljoen na lease, met de belastingbetaling erin verwerkt. Mijn basisscenario komt over die twee jaar op 14.423 miljoen. De twee effecten vallen dus vrijwel tegen elkaar weg. Trek je de belastingschuld af zonder de extra winst mee te tellen, dan reken je hem dubbel.

**IPO-correctie:** niet nodig. **Valuta:** alles in dollars; alleen de uitkomst is omgerekend naar kronen.

### 5-jaars projectie (basisscenario, US$ mln)

| Jaar | Omzet | Omzetgroei % | EBIT | EBIT-marge % | NOPAT | Capex | ΔNWC | SBC | FCF |
|---|---|---|---|---|---|---|---|---|---|
| 2027 | 109.464 | +1,4 | 33.121 | 30,3 | 9.730 | 13.100 | 0 | 90 | 7.140 |
| 2028 | 110.996 | +1,4 | 33.693 | 30,4 | 9.898 | 13.231 | 0 | 90 | 7.283 |
| 2029 | 112.550 | +1,4 | 34.274 | 30,5 | 10.069 | 13.363 | 0 | 90 | 7.428 |
| 2030 | 114.126 | +1,4 | 34.867 | 30,6 | 10.243 | 13.497 | 0 | 90 | 7.577 |
| 2031 | 115.724 | +1,4 | 35.470 | 30,7 | 10.420 | 13.632 | 0 | 90 | 7.729 |

Deze tabel is teruggerekend vanuit de vrije kasstroom. De omzet groeit mee met de productie (1,4% per jaar) vanaf 2025, bij gelijke prijzen. Capex is inclusief 1.500 lease en na aftrek van belastingkortingen. De afschrijvingen zijn 10.600 in 2027 en groeien 1% per jaar. De EBIT-marge van ruim 30% ligt boven het gemiddelde van tien jaar (23,1%) en vlak bij het gemiddelde van 2023 tot en met 2025 (29,0%). Zo zie je wat er nodig is om mijn basisscenario waar te maken.

### Scenarios

| Scenario | FCF-groei % | WACC % | Fair value | Upside % | Kans % |
|---|---|---|---|---|---|
| Pessimistisch | 0,0 | 9,04 | 138,16 | −64,0 | 25 |
| Basis | 2,0 | 8,04 | 420,87 | +9,6 | 50 |
| Optimistisch | 5,0 | 8,04 | 589,61 | +53,5 | 25 |

- **Kansgewogen fair value**: 392,38
- **Koers naast de scenario's**: De koers van 384,10 ligt tussen het pessimistische (138) en het basisscenario (421). Hij ligt 2% onder de kansgewogen waarde. De markt en deze analyse zien dus vrijwel hetzelfde.
- **Toets van het pessimistische scenario**: Het slechtste dat Equinor de afgelopen vijftien jaar overkwam, was de periode 2015 tot en met 2020. Olie kostte gemiddeld 55 dollar en de genormaliseerde vrije kasstroom was gemiddeld 2,4 miljard dollar per jaar. Mijn pessimistische scenario rekent met 3,5 miljard, voor altijd en zonder groei. Per aandeel is dat 1,48 dollar, tegen 0,73 dollar toen, want er zijn 28% minder aandelen. Ik ga niet lager, om twee redenen. Die zes jaren bevatten twee crises met olie onder 45 dollar, en zulke prijzen houden niet eeuwig stand omdat dan niemand meer nieuwe velden ontwikkelt. En dit scenario heeft ook nog een hogere rendementseis van 9,0%. De koers zou met 64% dalen. Ter vergelijking: van eind 2022 tot eind 2025 daalde hij met 33%.

Zo kom ik van 7,0 naar 3,5 miljard: olie 15 dollar lager kost 1,8 miljard, gas 3 dollar lager kost 1,2 miljard en Amerikaans gas 1 dollar lager 0,35 miljard. Dat zijn de gevoeligheden die Equinor zelf geeft. De laatste 0,15 miljard is afronding naar beneden.

### Reverse DCF
- **Impliciete groei %**: 0,4 per jaar, tien jaar lang, met daarna 1%
- **Historische FCF CAGR %**: niet te berekenen (2015 en 2016 waren negatief)
- **Consensus groei % (analisten)**: de verwachte winst per aandeel daalt 22% per jaar van 2026 tot 2028
- **Eindbeeld**: De vrije kasstroom is over tien jaar 7,3 miljard dollar, tegen 7,0 miljard in een normaal jaar nu. In de afgelopen tien jaar was hij gemiddeld 6,8 miljard.
- **Interpretatie**: De koers vraagt weinig groei. Hij vraagt wel dat Equinor dit niveau tien jaar volhoudt, terwijl de grote velden leeg raken. Je kunt het ook in een olieprijs uitdrukken. Bij mijn aannames past de koers bij een startkasstroom van 6,4 miljard dollar. Dat hoort bij een olieprijs van ongeveer 67 dollar, met gas en Amerikaans gas naar verhouding lager. Eind 2025 stond olie op 62 dollar en het aandeel op 237 kroon. De koers is sindsdien met 62% gestegen. De markt gaat er dus van uit dat een deel van de prijsstijging blijft.

### EPV (Bruce Greenwald)
- **Genormaliseerde EBIT-marge %**: 23,1 (gemiddelde 2016-2025, met waardeverminderingen)
- **Genormaliseerde NOPAT**: 7.232 (EBIT van 24.618 min 70,6% belasting)
- **Maintenance capex**: 9.838 (gelijk aan de gewone afschrijvingen van 2025)
- **Adjusted earnings power**: 7.232
- **EPV per aandeel**: 349,59
- **Groeipremie %**: +20,4 (basiswaarde tegenover EPV)
- **De koers in twee stukken**: Van de koers betaal je 350 kroon voor het bedrijf zoals het nu is en 35 kroon voor groei. Dat is 9% van de koers. Op nieuw geld verdient Equinor meer dan het kost, maar in 2025 was het verschil klein: 10,3% tegen 8,0%. Groei maakt hier dus weinig waarde.

### Andere methoden
- **DDM uitgevoerd?** false; de inkoop van aandelen is bijna even groot als het dividend, dus een model met alleen dividend zegt te weinig
- **SOTP uitgevoerd?** false; 95% van het resultaat komt uit één onderdeel. Het belang in Ørsted is wel apart meegeteld

### Synthese fair value
- **Bandbreedte laag**: 350
- **Bandbreedte centraal**: 390
- **Bandbreedte hoog**: 421
- **Methode-gewichten** (som = 100%):
  - DCF %: 50
  - EPV %: 25
  - Multiples %: 25
- **Margin of safety vereist %**: 25
- **Koopniveau** (fair value × (1 − MOS)): 292
- **Synthese-toelichting**: De drie methoden liggen dicht bij elkaar. De DCF geeft 421 kroon, de EPV 350 en de vergelijking met andere oliebedrijven 367. Voor die laatste neem ik de mediaan van de verwachte koers/winst van vijf bedrijven (7,86) maal de verwachte winst van 2027 (4,703 dollar). Met de winst van 2028 zou dat 282 zijn, dus deze uitkomst is eerder ruim dan krap. De DCF weegt het zwaarst, omdat alleen die rekening houdt met een normaal prijsniveau. Ik vraag een veiligheidsmarge van 25%. De kasstroom is slecht te voorspellen en de staat beslist mee. De balans en de lage kosten maken een nog grotere marge onnodig. Onder ongeveer 292 kroon wordt het aandeel interessant.

### Gevoeligheid (DCF)

Waarde per aandeel in kronen. De groei geldt voor jaar 1 tot en met 5; daarna 1%.

| Groei \ WACC | 6,54% | 7,04% | 7,54% | 8,04% | 8,54% | 9,04% |
|---|---|---|---|---|---|---|
| −2% | 447 | 409 | 376 | 349 | 325 | 304 |
| 0% | 491 | 450 | 414 | 384 | 357 | 334 |
| 2% | 540 | 494 | 454 | 421 | 392 | 366 |
| 4% | 592 | 541 | 498 | 461 | 429 | 401 |
| 6% | 648 | 592 | 545 | 504 | 469 | 438 |

**Olieprijs tegen startkasstroom.** Regels: de olieprijs op lange termijn, met gas dat naar verhouding meebeweegt. Kolommen: wat Equinor bij 70 dollar aan vrije kasstroom overhoudt.

| Brent (USD) | 5,0 mld | 6,0 mld | 7,0 mld (basis) | 8,0 mld (plan) |
|---|---|---|---|---|
| 50 | 46 | 111 | 175 | 239 |
| 60 | 169 | 234 | 298 | 362 |
| 70 | 292 | 357 | 421 | 485 |
| 80 | 415 | 480 | 544 | 608 |
| 90 | 538 | 603 | 667 | 731 |

**Andere keuzes voor de rendementseis**

| Keuze | WACC % | Waarde basisscenario (NOK) |
|---|---|---|
| Basis: actuele rente, beta 0,77 | 8,04 | 421 |
| Beta uit de koersen van vijf jaar (0,35 na Blume) | 6,52 | 542 |
| Gemiddelde sectorbeta van vijf jaar (1,11) | 9,27 | 356 |
| Gemiddelde rente van tien jaar (2,97%) | 6,09 | 590 |
| Kantelpunt naar PASS | 9,97 | 326 |

---

## 13. Databronnen

### Bronnen-hiërarchie
- **Jaarverslag / beursmelding bij de SEC** → betrouwbaarheid **HOOG**
- **Aggregator** (StockAnalysis, MarketScreener) → betrouwbaarheid **AGGREGATOR**, alleen gebruikt voor vergelijking met andere bedrijven, consensus en koersdoelen

### Financiële bronnen (10 jaar historie)

| Jaar | Bron | URL | Betrouwbaarheid (HOOG/AGGREGATOR) |
|---|---|---|---|
| 2015 | Annual report Form 20-F (FY2016) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062517000006/sto_20-f16.htm | HOOG |
| 2016 | Annual report Form 20-F (FY2016) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062517000006/sto_20-f16.htm | HOOG |
| 2017 | Annual report Form 20-F (FY2017) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062518000007/sto_20-f17.htm | HOOG |
| 2018 | Annual report Form 20-F (FY2018) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062519000013/eqnr_20-f18.htm | HOOG |
| 2019 | Annual report Form 20-F (FY2019) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062520000007/eqnr20f19.htm | HOOG |
| 2020 | Annual report Form 20-F (FY2020) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062521000006/eqnr20f20.htm | HOOG |
| 2021 | Annual report Form 20-F (FY2021) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062522000038/eqnr20211231.htm | HOOG |
| 2022 | Annual report Form 20-F (FY2022) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062523000036/eqnr20221231.htm | HOOG |
| 2023 | Annual report Form 20-F (FY2023) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062524000034/eqnr20231231.htm | HOOG |
| 2024 | Annual report Form 20-F (FY2024) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062525000062/eqnr-20241231.htm | HOOG |
| 2025 | Annual report Form 20-F (FY2025) en SEC-cijferbestand | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/eqnr-20251231.htm | HOOG |
| TTM | Kwartaalbericht Q3 2026 (6-K) | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000027/equinorfinancialstatements.htm | HOOG |

### Jaarverslagen geraadpleegd

| Jaar | Bron | URL |
|---|---|---|
| 2016 | Annual report on Form 20-F 2016 | https://www.sec.gov/Archives/edgar/data/1140625/000114062517000006/sto_20-f16.htm |
| 2017 | Annual report on Form 20-F 2017 | https://www.sec.gov/Archives/edgar/data/1140625/000114062518000007/sto_20-f17.htm |
| 2018 | Annual report on Form 20-F 2018 | https://www.sec.gov/Archives/edgar/data/1140625/000114062519000013/eqnr_20-f18.htm |
| 2019 | Annual report on Form 20-F 2019 | https://www.sec.gov/Archives/edgar/data/1140625/000114062520000007/eqnr20f19.htm |
| 2020 | Annual report on Form 20-F 2020 | https://www.sec.gov/Archives/edgar/data/1140625/000114062521000006/eqnr20f20.htm |
| 2021 | Annual report on Form 20-F 2021 | https://www.sec.gov/Archives/edgar/data/1140625/000114062522000038/eqnr20211231.htm |
| 2022 | Annual report on Form 20-F 2022 | https://www.sec.gov/Archives/edgar/data/1140625/000114062523000036/eqnr20221231.htm |
| 2023 | Annual report on Form 20-F 2023 | https://www.sec.gov/Archives/edgar/data/1140625/000114062524000034/eqnr20231231.htm |
| 2024 | Annual report on Form 20-F 2024 | https://www.sec.gov/Archives/edgar/data/1140625/000114062525000062/eqnr-20241231.htm |
| 2025 | Annual report on Form 20-F 2025 | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/eqnr-20251231.htm |
| 2025 | Integrated Annual Report 2025 (exhibit 15.4) | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/exhibit154equinor2025ann.htm |
| 2025 | Oil and gas reserves report 2025 (exhibit 15.5) | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/exhibit155oilandgasreser.htm |
| 2025 | Remuneration report 2025 (exhibit 15.6) | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/exhibit156remunerationre.htm |

### Beursmeldingen geraadpleegd (kwartaalupdates, winstwaarschuwingen, M&A)

| Datum | Omschrijving | URL |
|---|---|---|
| 2026-12-22 | Inkoop eigen aandelen, stand 18 december | https://www.sec.gov/Archives/edgar/data/1140625/000117184326008211/f6k_122226.htm |
| 2026-12-15 | Inkoop voor het spaarplan van personeel | https://www.sec.gov/Archives/edgar/data/1140625/000117184326008044/f6k_121526.htm |
| 2026-11-25 | Productieverwachting 2026 terug naar 3% | https://www.equinor.com/news/20261125-equinor-updates-2026-production-guidance |
| 2026-11-17 | Cyberaanval | https://equinor.com/news/20261711-equinor-detected-cyber-attack |
| 2026-11-02 | Financiële kalender 2027 | https://www.inderes.dk/en/releases/eqnr-financial-calendar-8 |
| 2026-10-28 | Kwartaalbericht derde kwartaal 2026 | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000027/equinorfinancialstatements.htm |
| 2026-10-28 | Verkoop door bestuurslid Møllerstad | https://www.sec.gov/Archives/edgar/data/1140625/000117184326006892/f6k_102826.htm |
| 2026-10-28 | Dividend derde kwartaal, data | https://www.equinor.com/news/20261028-key-information-cash-dividend-third-quarter-2026 |
| 2026-07-02 | Kapitaalvermindering, nieuw aantal aandelen | https://www.sec.gov/Archives/edgar/data/1140625/000117184326004458/f6k_070226.htm |
| 2026-06-16 | Presentatie Capital Markets Day 2026 (prijsscenario's p. 70, gevoeligheden p. 72) | https://www.sec.gov/Archives/edgar/data/1140625/000117184326004141/eqnr_attachment.pdf |

### IPO-prospectus
- **Geraadpleegd?** false (beursgang in 2001; niet nodig voor deze waardering)
- **URL**: —
- **Pre-IPO data beschikbaar?** false
- **Pre-IPO bron**: —

### Non-GAAP
- **Gebruikt?** true
- **Toelichting**: alleen ter vergelijking. De waardering rust op IFRS-cijfers. De eigen normalisatie (belastinglast in plaats van betaalde belasting, zonder onderpand) staat per jaar in sectie 3.

### Ontbrekende data (eerlijke lijst)
- Omzet per segment aan derden als percentage: bewust leeg, omdat de productietakken intern verkopen.
- Klantconcentratie: niet gepubliceerd.
- Marktaandelen van concurrenten: niet opgezocht, zegt weinig bij een wereldmarkt.
- Omvang van de Europese gasmarkt in geld: geen betrouwbare bron gevonden.
- Kortlopende schulden eind 2015: niet overgenomen, dus geen current ratio voor dat jaar.
- Goodwill per jaar: alleen eind 2024 en eind 2025 overgenomen.
- Alle meldingen van aandelentransacties door bestuurders over 24 maanden: niet volledig doorgenomen.
- De opruimverplichting en de belastingvordering daarop zijn van 31 december 2025. Het kwartaalbericht splitst die niet uit.
- Afschrijvingen op waardeverminderingen: tot en met 2023 inclusief afgeboekte exploratie, vanaf 2024 zonder. De optelsom van 23 miljard dollar is dus een benadering.

### Peildatum analyse
- 2026-12-23

---

## 14. Volledige bronnen-lijst

| Titel | URL | Type |
|---|---|---|
| SEC-cijferbestand Equinor (XBRL) | https://data.sec.gov/api/xbrl/companyfacts/CIK0001140625.json | jaarverslag |
| SEC-overzicht van meldingen | https://data.sec.gov/submissions/CIK0001140625.json | beursmelding |
| Form 20-F 2025 | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/eqnr-20251231.htm | jaarverslag |
| Form 20-F 2024 | https://www.sec.gov/Archives/edgar/data/1140625/000114062525000062/eqnr-20241231.htm | jaarverslag |
| Form 20-F 2023 | https://www.sec.gov/Archives/edgar/data/1140625/000114062524000034/eqnr20231231.htm | jaarverslag |
| Form 20-F 2022 | https://www.sec.gov/Archives/edgar/data/1140625/000114062523000036/eqnr20221231.htm | jaarverslag |
| Form 20-F 2021 | https://www.sec.gov/Archives/edgar/data/1140625/000114062522000038/eqnr20211231.htm | jaarverslag |
| Form 20-F 2020 | https://www.sec.gov/Archives/edgar/data/1140625/000114062521000006/eqnr20f20.htm | jaarverslag |
| Form 20-F 2019 | https://www.sec.gov/Archives/edgar/data/1140625/000114062520000007/eqnr20f19.htm | jaarverslag |
| Form 20-F 2018 | https://www.sec.gov/Archives/edgar/data/1140625/000114062519000013/eqnr_20-f18.htm | jaarverslag |
| Form 20-F 2017 | https://www.sec.gov/Archives/edgar/data/1140625/000114062518000007/sto_20-f17.htm | jaarverslag |
| Form 20-F 2016 | https://www.sec.gov/Archives/edgar/data/1140625/000114062517000006/sto_20-f16.htm | jaarverslag |
| Annual Report 2025 | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/exhibit154equinor2025ann.htm | jaarverslag |
| Reserves report 2025 | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/exhibit155oilandgasreser.htm | jaarverslag |
| Reserves report 2023 | https://www.sec.gov/Archives/edgar/data/1140625/000114062524000034/exhibit155.htm | jaarverslag |
| Reserves report 2022 | https://www.sec.gov/Archives/edgar/data/1140625/000114062523000036/exhibit155.htm | jaarverslag |
| Annual report 2022 | https://www.sec.gov/Archives/edgar/data/1140625/000114062523000036/exhibit154.htm | jaarverslag |
| Remuneration report 2025 | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000013/exhibit156remunerationre.htm | jaarverslag |
| Kwartaalbericht Q3 2026 | https://www.sec.gov/Archives/edgar/data/1140625/000114062526000027/equinorfinancialstatements.htm | beursmelding |
| Capital Markets Day 2026, presentatie | https://www.sec.gov/Archives/edgar/data/1140625/000117184326004141/eqnr_attachment.pdf | beursmelding |
| Capital Markets Day 2026, persbericht | https://www.globenewswire.com/news-release/2026/06/16/3312355/0/en/equinor-s-capital-markets-day-2026.html | beursmelding |
| Inkoop eigen aandelen 22-12-2026 | https://www.sec.gov/Archives/edgar/data/1140625/000117184326008211/f6k_122226.htm | beursmelding |
| Inkoop personeel 15-12-2026 | https://www.sec.gov/Archives/edgar/data/1140625/000117184326008044/f6k_121526.htm | beursmelding |
| Kapitaalvermindering 02-07-2026 | https://www.sec.gov/Archives/edgar/data/1140625/000117184326004458/f6k_070226.htm | beursmelding |
| Verkoop bestuurslid 28-10-2026 | https://www.sec.gov/Archives/edgar/data/1140625/000117184326006892/f6k_102826.htm | beursmelding |
| Productieverwachting 25-11-2026 | https://www.equinor.com/news/20261125-equinor-updates-2026-production-guidance | beursmelding |
| Gesprek met analisten Q3 2026 | https://stockanalysis.com/quote/osl/EQNR/transcripts/380493-q3-2026/ | transcript |
| Gesprek met analisten Q3 2026, tweede bron | https://gloom.sh/stocks/eqnr/transcripts/q3-2026 | transcript |
| Nieuwsoverzicht Equinor | https://www.equinor.com/news | bedrijfssite |
| Aankoop 10% Ørsted | https://www.equinor.com/news/20241223-completes-10-percent-stake-orsted | beursmelding |
| Ørsted, aantal aandelen na emissie | https://www.investegate.co.uk/announcement/eqs/orsted-a-s--0rhe/-rsted-completes-rights-issue/9160329 | beursmelding |
| Financiële kalender 2027 | https://www.inderes.dk/en/releases/eqnr-financial-calendar-8 | beursmelding |
| Amerikaanse 10-jaarsrente | https://fred.stlouisfed.org/series/DGS10 | statistiek |
| Olieprijs Brent | https://fred.stlouisfed.org/series/DCOILBRENTEU | statistiek |
| Europese gasprijs, maandcijfers | https://fred.stlouisfed.org/series/PNGASEUUSDM | statistiek |
| Damodaran, implied ERP | https://pages.stern.nyu.edu/~adamodar/New_Home_Page/home.htm | onderzoek |
| Damodaran, beta wereldwijd | https://pages.stern.nyu.edu/~adamodar/pc/datasets/betaGlobal.xls | onderzoek |
| Damodaran, WACC wereldwijd | https://pages.stern.nyu.edu/~adamodar/pc/datasets/waccGlobal.xls | onderzoek |
| Damodaran, landenrisico | https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ctryprem.html | onderzoek |
| Damodaran, renteopslagen | https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/ratings.html | onderzoek |
| Consensus winst en kasstroom | https://www.marketscreener.com/quote/stock/EQUINOR-ASA-1413290/finances/ | aggregator |
| Koersdoelen | https://www.marketscreener.com/quote/stock/EQUINOR-ASA-1413290/consensus/ | aggregator |
| Slotkoers, tweede bron | https://fincharter.no/ressurser/aksjer/equinor | aggregator |
| Equinor, kerngetallen | https://stockanalysis.com/stocks/eqnr/statistics/ | aggregator |
| Shell, kerngetallen | https://stockanalysis.com/stocks/shel/statistics/ | aggregator |
| TotalEnergies, kerngetallen | https://stockanalysis.com/stocks/tte/statistics/ | aggregator |
| BP, kerngetallen | https://stockanalysis.com/stocks/bp/statistics/ | aggregator |
| Eni, kerngetallen | https://stockanalysis.com/stocks/e/statistics/ | aggregator |
| Aker BP, kerngetallen | https://stockanalysis.com/quote/osl/AKRBP/statistics/ | aggregator |
| EIA Short-Term Energy Outlook, december 2026 | https://www.eia.gov/outlooks/steo/pdf/steo_full.pdf | onderzoeksrapport |
| ING, prijsverwachting 2027 | https://www.trend.az/world/4256341.html | nieuwsartikel |
| ING, olie- en gasmarkt 2027 | https://www.investing.com/analysis/fossil-fuels-3-calls-as-oil-and-gas-prices-move-lower-200693502 | onderzoeksrapport |
| IEA World Energy Outlook 2026 | https://www.opis.com/resources/energy-market-news-from-opis/iea-nudges-up-peak-oil-forecast-as-ev-rollbacks-hormuz-crisis-reshape-outlook/ | nieuwsartikel |
| Verkeer door de Straat van Hormuz | https://straits.live/ | nieuwssite |
| Zoekprogramma met Aker BP en Vår Energi | https://www.equinor.com/news/20260824-equinor-aker-bp-and-var-energi-join-forces | beursmelding |
| Capital Markets Day 2026, Noorse versie | https://www.equinor.com/no/nyheter/20260616-equinors-kapitalmarkedsdag-2026 | beursmelding |
| Olieprijs 24-12-2026 | https://admiralmarkets.com/analytics/traders-blog/hormuz-tankers-mines-christmas-oil-prices | nieuwsartikel |
| Empire Wind, uitstel | https://splash247.com/equinors-us-offshore-wind-project-faces-fresh-schedule-setback/ | nieuwsartikel |
| Zoekgebied Noordpool beperkt | https://www.usnews.com/news/world/articles/2026-12-07/norway-government-in-last-minute-budget-talks-to-avert-collapse | nieuwsartikel |
| Oproep EU-landen extra belasting | https://www.euronews.com/2026/04/10/eu-considering-excessive-profit-taxes-on-oil-and-gas-companies-foreign-profits-remain-uncl | nieuwsartikel |
| Gasimport van de EU | https://www.consilium.europa.eu/en/infographics/eu-gas-supply/ | overheid |
| Aandeel van Equinor in Noors gas | https://www.equinor.com/magazine/energy-security-and-norwegian-gas | bedrijfssite |
| Beursgang 2001, uitgifteprijs | https://www.carnegie.se/transaction/initial-public-offering-of-statoil-asa-no-nok-264-billion/ | bank |
| Geschiedenis van Equinor | https://equinor.industriminne.no/en/equinors-company-history-in-brief/ | bedrijfssite |

Koersen en wisselkoersen: Portfolio Dividend Tracker (geen openbare link).

---

## 15. Update-historie

| Datum | Versie | Wijziging |
|---|---|---|
| 2026-12-27 | 1.0 | Eerste publicatie. Peildatum 23-12-2026 |

---

## Afronding (check voor oplevering)

- [x] Elk cijfer in de tabellen heeft een bron-voetnoot of staat in de bronnen-tabel
- [x] De recente 5 jaren in sectie 13 zijn allemaal HOOG (alle elf jaren zijn HOOG)
- [x] Geen enum-variant verzonnen
- [x] Scorekaart heeft 9 frameworks, totaal 26 van 45
- [x] Synthese-toelichting aanwezig
- [x] Non-GAAP adjustments toegelicht
- [x] IPO-carve-out: niet van toepassing (beursgang 2001)
- [x] De vier leesblokken staan in de samenvatting; "Waar wij afwijken" zegt dat we nauwelijks afwijken
- [x] De koers ligt binnen de scenario's
- [x] Pre-mortem staat er; elk risico heeft JA/NEE voor blijvend verlies
- [x] Sectie 9 is een lijst meetpunten met grens, bron en moment

---

## Opmerkingen voor Claude Code

1. **Eigen startkasstroom per scenario** (3.500, 7.000 en 8.000). `dcf_calculator.py` moet per scenario met die waarde rekenen.
2. **De EPV heeft een ander belastingtarief** (70,62%) dan de WACC (22%). Met één tarief voor beide klopt de EPV niet. Dit speelt bij elk Noors oliebedrijf.
3. **Beta: bewust afgeweken van METHODE.md H7 stap 4D.** De regressiebeta is 0,03 met een standaardfout van 0,37. De bottom-up beta (0,77) komt overeen met voorstel A in `_VOORSTEL_beta_en_scorekaart_2026-10-13.md`. Met de regressiebeta na Blume (0,35) is de basiswaarde 542 en wordt de Fair Value DCF-score 5. Het totaal wordt dan 30 en het oordeel blijft HOLD.
4. **Grensgevallen in de scorekaart.** Graham: koers/boekwaarde 2,03, grens 2,0. Buffett: vijf jaar boven de WACC, elf jaar niet. Magic Formula: vóór belasting 4, omgerekend naar 25% belasting 3. De strengste lezing van Buffett, Fisher en Magic Formula geeft 23 en PASS.
5. **Nettoschuld.** Het model gebruikt 6.879, met pensioen en opruimkosten na belasting en zonder Ørsted. De tabel in sectie 3 toont 5.668 (met lease). Dat verschil is bewust.
6. **Belastingschuld niet afgetrokken.** Zie de DCF-toelichting. Wie dat anders wil, trekt 23 kroon per aandeel af en moet dan ook de extra winst van 2027 meetellen.
7. **Herrekende cijfers.** Equinor herrekende 2023 en 2024 (onderpand is geen kas meer). De tabellen gebruiken de laatste versie. Voor 2022 en eerder is niet herrekend.
8. **Volgende update:** 3 februari 2027 (vierde kwartaal). Let op de investeringen voor 2027, de eerste inkoopronde en de belastingbetaling. Op 18 maart volgen de reserves.

---

## Leesbewijs (stap 0)
- Kop STAP 0.5 uit METHODE.md, letterlijk: "STAP 0.5 — VERPLICHTE BRONNEN-INVENTARIS (VÓÓR JE ÉÉN WOORD VAN HET RAPPORT SCHRIJFT)"
- Aantal genummerde secties volgens TEMPLATE.md: 15
