# ADR-0007: `backtest_runner` — Signal-Contract, sequentielle Long-only-Ausführung gegen den echten Broker-Simulator

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung im
  Rahmen der Projektvorgabe für Phase 5 ("erster belastbarer echter
  Backtest"); keine Eskalation nötig.

## Kontext

Phase 4 (`workers/model_training.py`, ADR-0006) bewertet Modelle bereits
out-of-sample und kostenbereinigt, aber mit einer **vereinfachten**
Handelsbuchhaltung: `_strategy_metrics` summiert `forward_return - cost_frac`
über alle Zeilen mit Vorhersage `1`, unabhängig davon, ob sich die
resultierenden Halteperioden zeitlich überlappen, und ohne dass ein
einziger Trade tatsächlich `core.broker_sim.BrokerSim.execute` durchläuft.
Das ist für Phase 4 (reine Modellbewertung) akzeptabel, aber für Phase 5
("schlägt das Modell auf echten Daten nach Kosten die Baseline OOS?")
nicht ausreichend: der Projektauftrag verlangt explizit, dass **jeder** Trade
durch die echte Ausführungs-/Kosten-/PnL-Schicht aus Phase 1 läuft, nicht
durch eine Summenformel.

Zwei strukturelle Fakten aus Phase 1 begrenzen den Lösungsraum:

1. `core.portfolio.Portfolio.positions` hält **eine** `Position` pro
   Symbol mit **gewichtetem Durchschnittspreis** (`avg_price`) — es gibt
   keinen Lot-/FIFO-Mechanismus, der mehrere gleichzeitig offene
   Teil-Positionen desselben Symbols mit unterschiedlichen
   Einstiegszeitpunkten und -preisen sauber auseinanderhalten könnte.
2. `core.broker_sim` unterstützt nur Long (ADR Phase 1) — Vorhersage `0`
   bedeutet weiterhin "Cash halten", nie ein simuliertes Short (ADR-0006,
   Punkt 2, gilt unverändert auch hier).

Damit muss entschieden werden, wie ein Strom von Klassifikations-Signalen
(ein Signal pro `FeatureRow`, potenziell dichter als eine Halteperiode
lang) in eine Sequenz von `Order`-Objekten übersetzt wird, die der echte
`BrokerSim` ausführen kann, ohne die Avg-Price-Buchhaltung von
`core.portfolio` zu verletzen oder zu verkomplizieren.

## Entscheidung

### 1. Neues Domänenmodell `Signal`

`core/models/domain.py` bekommt `Signal`: `symbol`, `timestamp`,
`prediction: Literal[0, 1]`. Analog zu `MarketBar`/`FeatureRow` ein
schema-validiertes, unveränderliches Datenobjekt — kein LLM-Freitext,
keine Sonderfälle. Der Docstring von `domain.py` kündigte dieses Modell
bereits als "kommt erst, wenn der erste Worker es braucht" an — das ist
jetzt `backtest_runner`.

### 2. `ModelTrainingOutput` bekommt `oos_signals: list[Signal]`

`workers/model_training.py` berechnet walk-forward bereits `oos_pred`
(eine Vorhersage pro out-of-sample getesteter Zeile, siehe `tested_mask`
in `run()`). Diese werden jetzt zusätzlich als `Signal`-Liste
(chronologisch, ein Eintrag pro `tested_mask`-Zeile) im Output
zurückgegeben. Das ist eine additive, rückwärtskompatible Erweiterung
des Contracts (bestehende Felder unverändert) und macht `model_training`
zur einzigen Quelle für "was hätte das Modell an Tag X wirklich
vorhergesagt" — `backtest_runner` selbst lädt nie ein Modell und ruft nie
`.predict()` auf; es konsumiert nur bereits erzeugte, validierte
`Signal`-Objekte (Worker-Contract-Prinzip: ein Worker, eine Aufgabe).

### 3. Sequentielle (nicht überlappende) Ausführung, immer voll investiert

`backtest_runner` iteriert die (nicht-Gap-)Bars eines Symbols
chronologisch. Ist gerade **keine** Position offen und liegt für den
aktuellen Bar ein Signal mit `prediction == 1` vor, wird eine Long-Order
über `BrokerSim.execute` ausgeführt (Kaufmenge: siehe Punkt 4). Die
Position wird exakt `horizon_bars` echte Bars später (derselbe Horizont,
der das Label erzeugt hat, ADR-0005) durch eine Sell-Order vollständig
geschlossen. Signale mit `prediction == 1`, die eintreffen, während
bereits eine Position offen ist, werden **übersprungen und gezählt**
(`n_signals_skipped_overlap`) — nicht stillschweigend verworfen.

Das ist eine bewusste Vereinfachung gegenüber "jedes Signal wird sofort
gehandelt, auch überlappend": Überlappende Lots ließen sich nur über
gewichtete Durchschnittspreise korrekt schließen, was ein
Lot-Tracking (Warteschlange aus Einstiegszeitpunkt+Menge pro Symbol)
erfordern würde, das `core.portfolio` heute nicht kennt. Die
sequentielle Variante braucht keine Änderung an `core.portfolio` oder
`core.broker_sim` (Kern-Contract aus Phase 1 bleibt unangetastet) und
bleibt trotzdem strukturell ehrlich: sie handelt **weniger** Trades als
die Phase-4-Summenmetrik (die jede Signal-Zeile zählt, auch
überlappende) — das macht das Phase-5-Ergebnis eher konservativer, nie
optimistischer, als Phase 4.

### 4. Positionsgröße: konfigurierbarer Anteil des verfügbaren Cash, Default 100 %

`BacktestRunnerInput.position_fraction` (`0 < x <= 1`, Default `1.0`):
bei Eröffnung wird `cash * position_fraction` in die Position investiert.
Die Kaufmenge wird so berechnet, dass Slippage **und** Kommission
(beide aus `commission_bps`/`slippage_bps`, Default wie ADR-0003)
bereits eingepreist sind, bevor die Order an `BrokerSim.execute`
geht — sonst könnte die Order wegen `insufficient_cash` abgelehnt
werden, obwohl "genug" Cash für den Nominalwert allein da wäre:

```
quantity = (cash * position_fraction) / (market_price * (1 + slippage_bps/10000) * (1 + commission_bps/10000)) * 0.999999
```

Der `0.999999`-Sicherheitsfaktor fängt Floating-Point-Rundung ab, ändert
das Ergebnis aber um weniger als 1e-4 % — keine ökonomisch relevante
Verzerrung.

### 5. `n_rejected_orders` ist ein Pflichtfeld, kein stiller Fehlerpfad

Sollte `BrokerSim.execute` trotz obiger Vorsicht eine `OrderRejection`
zurückgeben (z. B. bei `position_fraction`-Werten nahe 1.0 und
ungewöhnlichen Rundungsfällen), wird das gezählt und in
`BacktestRunnerOutput.rejections` aufgeführt — es gibt keinen Pfad, der
eine Rejection verschluckt oder den Backtest deswegen abbricht (jede
simulierte Order ging durch `core.broker_sim`, ADR-0002/Contract-Vorgabe
aus dem `backtest_runner`-Stub).

### 6. Metriken: Sharpe explizit "pro Trade", nicht annualisiert

`BacktestRunnerOutput` meldet `total_return`, `max_drawdown` (aus der
echten `core.portfolio.EquitySnapshot`-Kurve), `win_rate`,
`mean_return_per_trade`, und `sharpe_ratio_per_trade`
(`mean(trade_net_returns) / std(trade_net_returns)`, **ohne**
Annualisierung). Trades sind je nach Symbol/Historie nicht exakt
äquidistant über die Zeit verteilt (Wochenenden, Feiertage,
übersprungene überlappende Signale) — eine annualisierte Sharpe Ratio
würde eine Präzision vortäuschen, die die Daten nicht hergeben. Der
Name macht die Einschränkung explizit, statt sie zu verschweigen.
`None`, wenn `n_trades < 2` (Standardabweichung nicht definierbar).

### 7. Validierung: laute Fehler bei fehlender Daten-Deckung

`BacktestRunnerInput` verlangt, dass jedes Signal einen zugehörigen
Bar-Zeitstempel hat und dass für jedes `prediction == 1`-Signal auch ein
Bar `horizon_bars` Schritte später existiert. Fehlt das (z. B. weil der
Aufrufer `bars` zu kurz zugeschnitten hat), wirft `run()` einen lauten
`BacktestRunnerError` (analog zu `DataSourceError` aus ADR-0004) statt
das Signal still zu überspringen — eine unvollständige Datenlage soll
nicht als "das Modell hat hier nichts vorhergesagt" fehlinterpretierbar
sein.

## Begründung

Die zentrale Leitlinie aus CLAUDE.md/den bisherigen ADRs gilt
unverändert: lieber eine Zeile/ein Signal explizit auslassen (hier:
überlappende Signale) und das sichtbar zählen, als eine Buchhaltung zu
erfinden, die der echte Broker-Simulator so nicht abbilden könnte. Die
sequentielle Ausführung ist die einzige Variante, die ohne Änderung an
`core.portfolio`/`core.broker_sim` (beide seit Phase 1 stabil und
getestet) auskommt und trotzdem jeden Trade real durch `BrokerSim`
schickt.

## Alternativen (verworfen)

- **Lot-basiertes Tracking mehrerer gleichzeitig offener Positionen
  desselben Symbols** (Warteschlange aus Einstiegszeitpunkt+Menge) —
  verworfen für Phase 5: hätte eine Erweiterung von `core.portfolio`
  erfordert (das seit Phase 1 stabile Fundament), um korrekt zu
  bestimmen, welche Teilmenge einer Avg-Price-Position zu welchem
  Zeitpunkt geschlossen wird. Kandidat für eine spätere, eigene ADR,
  falls Phase 6 eine dichtere Handelsfrequenz braucht.
- **`backtest_runner` lädt selbst das `joblib`-Modell und ruft
  `.predict()`** — verworfen: verletzt das Worker-Contract-Prinzip
  (ein Worker, eine Aufgabe) und würde `backtest_runner` von
  `model_training`-internen Details (Feature-Reihenfolge,
  Hyperparameter) abhängig machen, statt von einem stabilen
  `Signal`-Contract.
- **Kaufmenge = ganzer Cash-Bestand ohne Kosten-Puffer** — verworfen:
  hätte zu häufigen `insufficient_cash`-Rejections geführt, rein aus
  Rundungsgründen, ohne ökonomische Aussage.
- **Annualisierte Sharpe Ratio** — verworfen für Phase 5: Trades sind
  nicht äquidistant, eine Annualisierungsannahme (z. B. "252
  Handelstage") würde falsche Präzision vortäuschen.

## Konsequenzen

- `model_training`-Output-Contract wächst um ein Feld (`oos_signals`) —
  bestehende Konsumenten, die nur die bisherigen Felder lesen, sind
  unberührt.
- Der Phase-5-OOS-Report zeigt zwangsläufig **weniger** Trades als die
  Phase-4-Summenmetrik (`oos_aggregate.n_trades`), weil überlappende
  Signale übersprungen werden — das ist erwartet und wird im Report
  benannt, nicht als Diskrepanz versteckt.
- Eine spätere Erweiterung um überlappende/Lot-basierte Positionen ist
  möglich, ohne den `Signal`-Contract zu ändern (nur `backtest_runner`
  und ggf. `core.portfolio` müssten wachsen).
