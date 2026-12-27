"""
Slaat /api/health alarm als de verversing stilstaat — en zwijgt hij anders?

Aanleiding: de kritische review van november noemde dit punt 7. De verversing
draait goed, maar niemand wordt gewaarschuwd als ze stopt — en dat is het
patroon van de zes weken stilstand in juni 2026, alleen korter.

Het alarmkanaal bestond al: de wekker (cron-job.org, elke minuut in de uren
3, 4, 18 en 19) mailt bij een foutstatus. /api/health moest alleen durven falen.

Twee dingen mogen daarbij niet kapot, en die zijn het echte risico:
  1. `base.html` haalt de gezondheidsbanner en de dekkingsregel bij /api/health
     met `r.ok ? r.json() : null`. Een foutstatus laat die regel verdwijnen —
     juist als er iets mis is. Daarom faalt alleen `?alarm=1`.
  2. `deploy.yml` eist een 200 op /api/health na elke deploy. Zonder de vlag
     zou een deploy mislukken zodra de cijfers toevallig oud zijn.

En `scheduler_alive` doet niet mee: sinds de machine zichzelf slaapt legt die
vlag vrijwel altijd om, en een alarm dat altijd afgaat is geen alarm.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

fout = 0

# De logica staat in engine/refresh.py en niet in app.py, juist zodat dit te
# testen is: app.py opent bij het importeren de database.
from engine import refresh as applicatie  # noqa: E402

stil = applicatie.stilstand


# --- Gezond systeem zwijgt ---------------------------------------------------
#
# Gemeten op 2026-11-28 bij een gezond systeem: koersen 13,0 uur, jaarcijfers
# 4,4 uur. Vlak voor de avondronde loopt de koersleeftijd op naar ~24 uur; dat
# is normaal en mag niet alarmeren.

for koers, jaar, wat in ((13.0, 4.4, "de gemeten stand van 28 nov"),
                         (23.9, 24.0, "vlak voor de avondronde"),
                         (0.1, 0.1, "net na een ronde")):
    r = stil(koers, jaar)
    ok = r == []
    fout += not ok
    print(f"  [{'OK ' if ok else 'FOUT'}] {wat}: geen alarm ({koers}u / {jaar}u){' -> ' + str(r) if r else ''}")


# --- Een gemiste ronde slaat alarm -------------------------------------------

r = stil(31.0, 4.0)
ok = len(r) == 1 and "koersen" in r[0]
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] gemiste koersronde: {r}")

r = stil(13.0, 49.0)
ok = len(r) == 1 and "jaarcijfers" in r[0]
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] gemiste jaarcijferronde: {r}")

r = stil(200.0, 400.0)
ok = len(r) == 2
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] alles stil geeft beide redenen: {len(r)}")

# De zes weken van juni: dat moet er onmiskenbaar uit komen.
r = stil(42 * 24.0, 42 * 24.0)
ok = len(r) == 2 and "1008" in r[0]
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] zes weken stilstand: {r[0] if r else 'niets'}")


# --- Nooit gedraaid is ook stilstand -----------------------------------------
#
# Een verse database zonder enige ronde mag niet als gezond gelden; dan zie je
# een leeg dashboard zonder te weten waarom.

r = stil(None, None)
ok = len(r) == 2 and all("nog geen" in x for x in r)
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] nooit gedraaid telt als stilstand: {r}")

r = stil(None, 4.0)
ok = len(r) == 1 and "koersronde" in r[0]
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] alleen koersen nooit gedraaid: {r}")


# --- De grenzen zelf ---------------------------------------------------------
#
# Boven de 24 uur, want vlak voor de avondronde is 24 uur normaal. Zou de grens
# daaronder liggen, dan mailt de wekker elke avond.

ok = applicatie.KOERSEN_STIL_UREN > 24
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] koersgrens ({applicatie.KOERSEN_STIL_UREN}u) ligt boven "
      f"de 24 uur die normaal voorkomt")

ok = applicatie.JAARCIJFERS_STIL_UREN >= 2 * 24
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] jaarcijfergrens ({applicatie.JAARCIJFERS_STIL_UREN}u) laat "
      f"een gemiste nacht toe")

# Precies op de grens nog niet, erboven wel — zodat de grens eenduidig is.
ok = stil(applicatie.KOERSEN_STIL_UREN, 1.0) == []
fout += not ok
print(f"  [{'OK ' if ok else 'FOUT'}] precies op de grens nog geen alarm")

print("\nFALEND:", fout)
sys.exit(1 if fout else 0)
