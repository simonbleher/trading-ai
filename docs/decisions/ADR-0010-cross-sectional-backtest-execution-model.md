# ADR-0010: Cross-sektionaler Backtest — periodisches Rebalancing, Long-only-Momentum, Baselines

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung
  im Rahmen der Projektvorgabe für Phase 6; keine Eskalation nötig.

## Kontext

ADR-0007 beschreibt die sequentielle Einzeltitel-Ausführung von
`workers/backtest_runner.py`: ein Symbol, eine Position gleichzeitig,
volle Wiederanlage. Phase 6 braucht eine grundsätzlich andere
Ausführung: mehrere Symbole gleichzeitig gehalten (Top-`top_n` von 8),
gleichgewichtet (ADR-0008), periodisch neu bestimmt (Cross-Sektional-
Ranking ändert sich jeden Handelstag, siehe ADR-0009). `core.portfolio`
unterstützt bereits mehrere gleichzeitige Positionen über verschiedene
Symbole (ein `dict[str, Position]`) — das war für Phase 1 vorgesehen,
aber bisher (Phase 5) nie von einem Worker genutzt.

Zusätzlich verlangt der Projektauftrag für Phase 6 einen ehrlichen
Vergleich gegen eine sinnvolle Baseline: nicht mehr "Immer-Long" oder
Zufall auf Einzeltitelebene (ADR-0006), sondern **"halte den
gleichgewichteten Korb aller 8 Titel"** — die Strategie muss zeigen,
dass aktives Ranking einen Mehrwert gegenüber passivem Halten des
gesamten Universums bietet, plus eine Zufalls-Ranking-Baseline als
zweite Kontrolle.

## Entscheidung

### 1. Neuer Worker: `workers/cross_sectional_backtest_runner.py`

Koexistiert mit `workers/backtest_runner.py` (Phase 5, unverändert).
Contract-Pattern identisch (Input/Output-Pydantic-Schemas,
`run()`-Einstiegspunkt), aber:

- **Input:** `bars_by_symbol: dict[str, list[MarketBar]]` (Tages-Bars,
  bereits durch `workers.cross_sectional_common` auf gemeinsame
  Handelstage ausgerichtet — Aufrufer-Verantwortung, analog zur
  Aufrufer-Verantwortung für Horizont-Konsistenz in ADR-0007),
  `signals: list[Signal]` (ein Eintrag pro Symbol/Tag, aus
  `workers.cross_sectional_model_training.oos_signals` oder einer
  Baseline-Signal-Liste — siehe Punkt 4), `horizon_days`, `top_n`
  (informativ, keine harte Validierung — siehe Punkt 3),
  `initial_cash`, `commission_bps`/`slippage_bps` (Defaults wie
  ADR-0003), `position_fraction` (Default `1.0`, siehe ADR-0008).
- **Output:** analog `BacktestRunnerOutput`, plus
  `n_rebalances`, `n_selected_per_rebalance: list[int]` (Transparenz,
  wie viele Symbole an jedem Rebalancing-Zeitpunkt tatsächlich
  ausgewählt wurden — kann von `top_n` abweichen, z. B. wenn an einem
  Tag weniger als `top_n` Symbole `prediction == 1` tragen).

### 2. Rebalancing-Mechanik: periodisch, alle `horizon_days` gemeinsame Handelstage

Ein einziges `core.portfolio.Portfolio` + `core.broker_sim.BrokerSim`
für alle 8 Symbole (kein separates Portfolio pro Symbol). Iteration
über die gemeinsamen Handelstage mit striktem Index-Raster
(`i == next_rebalance_index`, Start bei `i = 0`):

1. **Alle offenen Positionen schließen** (Sell-Order für jedes Symbol
   mit `quantity = portfolio.position_quantity(symbol)`, zum
   Schlusskurs des aktuellen Tages).
2. **Auswahl bestimmen:** alle Symbole mit `signal.prediction == 1` für
   den aktuellen Tag (aus dem Signal-Contract, ADR-0009: Rang
   `<= top_n`).
3. **Gleichgewichtet neu kaufen** (ADR-0008): Budget pro Symbol wird
   **vor** der ersten Kauforder dieses Rebalancing-Zeitpunkts fixiert
   (`cash * position_fraction / n_selected`), inklusive Slippage-/
   Kommissions-Puffer analog `_entry_quantity` aus ADR-0007.
   Ist `n_selected == 0` (kein Symbol mit `prediction == 1` an diesem
   Tag), bleibt das Portfolio in Cash bis zum nächsten Rebalancing.
4. `next_rebalance_index = i + horizon_days`.

Am Ende der Bar-Serie werden etwaige offene Positionen **nicht**
zwangsweise geschlossen (keine künstliche Extra-Order) — ihr
Marktwert fließt über `core.portfolio.Portfolio.equity()` (bereits
Mark-to-Market zum letzten bekannten Fill-Preis) in `final_equity` ein.
Sie zählen aber nicht als abgeschlossener "Trade" in
`trade_returns`/`win_rate` (ein Trade ist ein abgeschlossenes
Kauf-Verkauf-Paar, analog ADR-0007 Punkt 6) — eine dokumentierte,
bewusste Randbedingung des endlichen Backtest-Fensters, kein
Datenproblem (im Unterschied zu ADR-0007 Punkt 7, wo fehlende Bar-
Abdeckung ein lauter Fehler ist: hier ist "das Fenster endet" ein
normaler, erwarteter Abschluss, kein Hinweis auf unvollständige Daten).

### 3. Keine harte Validierung von `n_selected == top_n`

Die Anzahl tatsächlich ausgewählter Symbole an einem Rebalancing-Tag
kann von `top_n` abweichen (z. B. wenn Baseline-Signale — Punkt 4 —
bewusst eine andere Anzahl Symbole markieren, oder ein Randfall in der
Label-Erzeugung weniger als `top_n` Symbole mit `prediction == 1`
liefert). `n_selected_per_rebalance` macht das sichtbar, statt es zu
erzwingen oder zu verschleiern — konsistent mit dem
Contract-Prinzip "sichtbar zählen statt still normalisieren".

### 4. Baselines laufen durch **denselben** Rebalancing-Mechanismus

Damit der Vergleich fair ist (identische Kosten, identischer
Ausführungspfad, ADR-0002), werden alle drei Varianten mit demselben
`run()` ausgeführt, nur mit unterschiedlichen `signals`:

- **Momentum-Strategie:** `signals` = `oos_signals` aus
  `workers.cross_sectional_model_training` (Modellvorhersage,
  Top-`top_n`-Ranking).
- **Gleichgewichteter Korb ("halte alle 8"):** `signals` markiert
  **alle 8 Symbole** mit `prediction == 1` an genau **einem**
  Zeitpunkt (dem ersten Tag des OOS-Fensters), mit `horizon_days`
  auf einen Wert größer als die Fensterlänge gesetzt — dadurch löst
  die Rebalancing-Schleife genau einmal aus (Kauf aller 8 Symbole zu
  gleichem Gewicht) und hält bis zum Ende des OOS-Fensters, ohne
  erneut zu rebalancen. Dieselbe Engine, kein separater Code-Pfad.
- **Zufalls-Ranking:** `signals` markiert an jedem Rebalancing-Tag
  `top_n` zufällig gezogene Symbole (fester Seed, `np.random.default_rng`,
  Default-Seed `42`, wie ADR-0006) als `prediction == 1` — sonst
  identische Rebalancing-Frequenz wie die Momentum-Strategie.

Alle drei laufen über **denselben** OOS-Zeitraum (Start = frühester
Zeitstempel in `oos_signals`, Ende = letzter gemeinsamer Handelstag) —
sonst wäre der Vergleich unfair (z. B. Korb über die volle 2-Jahres-
Historie vs. Momentum nur über den OOS-Schwanz).

### 5. Long-only-Einschränkung: bewusst akzeptiert, nicht verdeckt

`core.broker_sim` unterstützt weiterhin nur Long (ADR Phase 1,
unverändert). Die Cross-Sektional-Strategie kauft daher ausschließlich
die stärksten `top_n` Symbole — sie geht die schwächsten Symbole
**nicht** short, obwohl das klassische Cross-Sektional-Momentum
typischerweise Long-Short ist (Long stärkste, Short schwächste
Symbole). Diese Einschränkung ist in Phase 6 **bewusst akzeptiert und
nicht implementiert** (kein neuer Short-Broker in dieser Phase, siehe
Projektvorgabe) — sie bedeutet konkret: die Strategie kann von der
relativen Schwäche der untersten Symbole nicht profitieren, nur von der
relativen Stärke der obersten. Ein etwaiger "wahrer" Long-Short-Edge des
Rankings wird von diesem Backtest strukturell unterschätzt, nicht
überschätzt — das macht ein negatives Ergebnis eher konservativ
(glaubwürdig), ein positives Ergebnis aber umso bemerkenswerter (es
müsste allein aus der Long-Seite kommen).

## Begründung

Siehe Kontext/Punkte oben. Zentrale Leitlinie unverändert: derselbe
echte Ausführungspfad (`core.broker_sim`/`core.portfolio`) für Modell
und Baselines, keine separate vereinfachte Buchhaltung — direkte
Fortsetzung des ADR-0007-Prinzips, jetzt für ein Portfolio statt einen
Einzeltitel.

## Alternativen (verworfen)

- **Tägliches Rebalancing (statt alle `horizon_days`)** — verworfen:
  würde `horizon_days` als Label-Horizont widersprechen (das Ranking
  an Tag `t` sagt etwas über die nächsten `horizon_days` aus, nicht nur
  über den nächsten Tag) und die Kosten durch deutlich mehr Trades
  künstlich erhöhen, ohne dass mehr Information realisiert würde.
- **Lot-basiertes/überlappendes Rebalancing (neue Position alle
  `horizon_days`, alte Positionen laufen bis zu ihrem eigenen Ende
  weiter)** — verworfen: würde, wie in ADR-0007 Punkt 3 diskutiert,
  ein Lot-Tracking in `core.portfolio` erfordern (mehrere gleichzeitige
  Positionen desselben Symbols mit unterschiedlichem Einstiegszeitpunkt)
  — Kandidat für eine spätere Phase, nicht nötig, um die
  Kernhypothese zu testen.
- **Long-Short-Strategie mit einem provisorischen Short-Mechanismus nur
  für Phase 6** — verworfen: verstößt gegen die Projektvorgabe ("kein
  neuer Short-Broker in dieser Phase") und würde `core.broker_sim`s
  Long-only-Invariante (Phase 1, strukturell in `Position.quantity >=
  0` verankert) für eine einzelne Phase durchbrechen — zu invasiv für
  einen noch unbewiesenen Ansatz.
- **Erzwungenes Schließen aller Positionen am Backtest-Ende** —
  verworfen: fügt eine künstliche letzte Order hinzu, die keinem realen
  Rebalancing-Ereignis entspricht, nur um eine "cleane" letzte Zahl zu
  erzeugen. `Portfolio.equity()` liefert bereits eine korrekte
  Mark-to-Market-Bewertung ohne diese künstliche Order.

## Konsequenzen

- Das Ergebnis von Phase 6 sagt nichts über eine Long-Short-Variante
  der Cross-Sektional-Strategie aus — jede zukünftige Short-fähige
  Erweiterung von `core.broker_sim` würde eine neue, eigene Auswertung
  brauchen.
- `workers/backtest_runner.py` (ADR-0007) bleibt für Einzeltitel-
  Anwendungsfälle bestehen; `workers/cross_sectional_backtest_runner.py`
  ist kein Ersatz, sondern ein zusätzlicher, portfoliofähiger Worker.
- Baseline- und Modell-Läufe teilen sich exakt dieselbe
  Rebalancing-/Kosten-/Ausführungslogik — jede zukünftige Änderung an
  dieser Logik (z. B. andere Gewichtung, ADR-0008) wirkt automatisch
  konsistent auf alle drei Vergleichsläufe.
