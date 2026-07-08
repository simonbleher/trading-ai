# Phase 5 — Out-of-Sample-Backtest-Report (echte Daten)

- **Datum:** 2026-07-08
- **Autor:** Manager (Claude), Phase 5
- **Daten:** 8 Symbole, ~2 Jahre echte 1h-Bars via yfinance (`scripts/fetch_live_data.py`,
  Fenster 2024-07-09 bis 2026-07-07, `data/raw/manifest.json`)
- **Pipeline:** `data_pipeline` → `feature_engineering` → `model_training`
  (XGBoost + LightGBM) → `backtest_runner` (echter `core.broker_sim`)
  (`scripts/run_oos_report.py`, Rohdaten: `docs/reports/phase-5-oos-results.json`)
- **Symbole:** AAPL, MSFT, SPY, QQQ, NVDA, AMZN, GLD, TLT
- **Konfiguration:** `horizon_bars=6`, `neutral_zone_bps=30`, `n_splits=5`
  (walk-forward, `TimeSeriesSplit`), `cost_bps_round_trip=30`
  (10 bps Kommission + 5 bps Slippage, je Seite — ADR-0003), `random_seed=42`

## Zentrale Antwort

**Nein.** Das Modell schlägt die Zufalls-Baseline out-of-sample, nach
Kosten, auf **1 von 8 Symbolen** (TLT) — bei beiden Modelltypen
(XGBoost und LightGBM) identisch. Auf den übrigen 7 Symbolen ist die
OOS-Accuracy (Mittelwert 51,0 % XGBoost / 50,7 % LightGBM) praktisch
Münzwurf, während die In-sample-Accuracy bei 74,7–80,2 % liegt — eine
Overfitting-Lücke von durchschnittlich **27 Prozentpunkten Accuracy**,
konsistent über alle 8 Symbole und beide Modelltypen. Das ist kein
Rauschen, das ist ein klares, wiederholtes Muster: das Modell lernt in
der Trainingsphase etwas, das im Testfenster nicht generalisiert.

Das Modell schlägt die "Immer-Long"-Baseline auf 8 von 8 Symbolen — das
ist aber, wie unten begründet, ein schwacher, fast bedeutungsloser
Vergleichsmaßstab und keine Evidenz für ein echtes Signal.

## 1. Modellgüte: In-sample vs. Out-of-sample, beide Baselines

| Symbol | Modell | IS Acc | OOS Acc | Gap (Acc) | schlägt Zufall? | schlägt Immer-Long? | OOS Trades | OOS Hit-Rate |
|---|---|---|---|---|---|---|---|---|
| AAPL | xgboost | 0.784 | 0.511 | 0.273 | nein | ja | 1490 | 0.554 |
| AAPL | lightgbm | 0.779 | 0.518 | 0.261 | nein | ja | 1466 | 0.560 |
| MSFT | xgboost | 0.765 | 0.474 | 0.291 | nein | ja | 1155 | 0.480 |
| MSFT | lightgbm | 0.767 | 0.477 | 0.290 | nein | ja | 1220 | 0.484 |
| SPY | xgboost | 0.781 | 0.526 | 0.255 | nein | ja | 1160 | 0.567 |
| SPY | lightgbm | 0.793 | 0.504 | 0.289 | nein | ja | 1172 | 0.549 |
| QQQ | xgboost | 0.771 | 0.513 | 0.258 | nein | ja | 1430 | 0.555 |
| QQQ | lightgbm | 0.771 | 0.521 | 0.250 | nein | ja | 1435 | 0.561 |
| NVDA | xgboost | 0.747 | 0.522 | 0.225 | nein | ja | 1631 | 0.535 |
| NVDA | lightgbm | 0.763 | 0.512 | 0.251 | nein | ja | 1582 | 0.528 |
| AMZN | xgboost | 0.779 | 0.509 | 0.270 | nein | ja | 1442 | 0.519 |
| AMZN | lightgbm | 0.766 | 0.498 | 0.268 | nein | ja | 1455 | 0.510 |
| GLD | xgboost | 0.781 | 0.511 | 0.270 | nein | ja | 1405 | 0.567 |
| GLD | lightgbm | 0.782 | 0.512 | 0.270 | nein | ja | 1385 | 0.568 |
| TLT | xgboost | 0.802 | 0.514 | 0.288 | **JA** | ja | 767 | 0.501 |
| TLT | lightgbm | 0.786 | 0.516 | 0.269 | **JA** | ja | 766 | 0.504 |

**Aggregiert (8 Symbole):**

| Modell | schlägt Zufall (Anzahl Symbole) | schlägt Immer-Long | OOS Acc (Ø) | IS Acc (Ø) | Gap Acc (Ø) |
|---|---|---|---|---|---|
| XGBoost | **1 / 8** | 8 / 8 | 0.510 | 0.776 | **0.266** |
| LightGBM | **1 / 8** | 8 / 8 | 0.507 | 0.776 | **0.269** |

Die zentrale, verifizierbare Kennzahl aus ADR-0006
(`beats_random_baseline`) ist also für 14 von 16 Modell-Symbol-
Kombinationen `False`. TLT ist der einzige wiederholbare Treffer, bei
beiden Modelltypen — das ist ein Hinweis (kein Beweis), dass bei
Anleihen-ETFs mit diesem Feature-Set ein schwaches, reales Signal
existieren könnte, aber ein einzelnes Symbol aus acht ist zu wenig, um
das von Zufall zu unterscheiden.

**Warum "schlägt Immer-Long" kein guter Maßstab ist:** Die
Immer-Long-Baseline sagt für **jede** Zeile mit Label voraus, dass sie
steigt — auch für die rund die Hälfte der Zeilen, deren Label "fällt"
ist (per Definition Bewegungen über der 30-bps-Kostenschwelle in die
falsche Richtung). Sie nimmt also systematisch jeden Verlust-Trade mit,
den ein Münzwurf im Schnitt nur zur Hälfte nehmen würde. Random schlägt
Immer-Long in praktisch jedem Fall (siehe Rohdaten) — das Modell "zu
schlagen" heißt hier nur, nicht schlechter als der schlechtestmögliche
naive Ansatz zu sein. Die aussagekräftige Latte ist `beats_random_baseline`.

## 2. Overfitting-Lücke: konsistent und groß

Jedes einzelne Symbol zeigt eine Accuracy-Lücke zwischen 0,225 und
0,291 — die Streuung ist klein, die Lücke selbst ist groß. Das spricht
gegen "ein Symbol hatte Pech im Testfenster" und für ein strukturelles
Problem: 13 technische Features auf ~3.400 echten 1h-Bars reichen aus,
um in 4 von 5 expandierenden Trainingsfenstern Trainingsmuster zu
lernen, die im jeweils folgenden, ungesehenen Fenster nicht
reproduzierbar sind. Die konservativen, nicht getunten Hyperparameter
aus ADR-0006 (Punkt 5) haben das Overfitting spürbar reduziert
gegenüber unrestringierten Bäumen, aber nicht beseitigt.

## 3. Realer Backtest (echter `core.broker_sim`, sequentiell, voll investiert)

Zusätzlich zur vereinfachten Metrik aus `model_training` (linearer
Summen-Return, siehe ADR-0006) lief jedes Symbol durch
`backtest_runner` (ADR-0007): echte `Order → Fill`-Sequenz durch
`core.broker_sim`, sequentiell (kein Überlappen mehrerer offener
Positionen), Positionsgröße = 100 % des verfügbaren Cash pro Trade
(`position_fraction=1.0`, Default). Baselines (Immer-Long, Zufall)
liefen durch **denselben** echten Broker-Pfad, nicht nur als
Summenformel.

| Symbol | Modell (XGBoost) | Immer-Long (echt) | Zufall (echt) |
|---|---|---|---|
| AAPL | −57,7 % (366 Trades, DD 63 %) | −63,6 % (446 Trades, DD 69 %) | −60,8 % (369 Trades, DD 68 %) |
| MSFT | −70,2 % (322 Trades, DD 73 %) | −74,8 % (439 Trades, DD 77 %) | −71,1 % (374 Trades, DD 74 %) |
| SPY | −52,4 % (314 Trades, DD 53 %) | −61,0 % (395 Trades, DD 62 %) | −48,0 % (325 Trades, DD 48 %) |
| QQQ | −53,8 % (365 Trades, DD 56 %) | −58,4 % (426 Trades, DD 60 %) | −46,7 % (359 Trades, DD 51 %) |
| NVDA | −64,6 % (386 Trades, DD 66 %) | −66,4 % (466 Trades, DD 67 %) | −65,6 % (390 Trades, DD 66 %) |
| AMZN | −59,3 % (369 Trades, DD 63 %) | −70,0 % (457 Trades, DD 72 %) | −69,2 % (387 Trades, DD 72 %) |
| GLD | −55,4 % (346 Trades, DD 57 %) | −57,0 % (421 Trades, DD 58 %) | −55,1 % (353 Trades, DD 56 %) |
| TLT | −53,6 % (257 Trades, DD 54 %) | −72,3 % (405 Trades, DD 73 %) | −64,5 % (325 Trades, DD 65 %) |

**Wichtige methodische Einschränkung, nicht verschweigen:** Jede der
drei Spalten — Modell **und** beide Baselines — verliert über 2 Jahre
zwischen 47 % und 75 % des Kapitals. Das ist in erster Linie ein
Artefakt der Positionsgrößen-Annahme aus ADR-0007
(`position_fraction=1.0`, volle Wiederanlage bei jedem Trade,
Trefferquote nahe 50 %): wiederholtes Voll-Risiko bei einem Edge nahe
Null compoundiert fast sicher in Richtung Ruin, unabhängig von der
Signalquelle. Das ist real und korrekt simuliert (jeder Trade lief
durch den echten Broker), aber es ist **keine** eigenständige Evidenz
gegen das Modell — Modell, Immer-Long und Zufall zeigen alle dasselbe
Muster. Die eigentliche Modellbewertung ist Abschnitt 1
(`beats_random_baseline`), nicht diese Tabelle. Diese Tabelle zeigt
zusätzlich: das Modell handelt wegen der sequentiellen,
nicht-überlappenden Ausführung (ADR-0007) nur einen Bruchteil seiner
Signale (z. B. AAPL: 366 von 1.490 OOS-Signalen realisiert, Rest als
Überlappung übersprungen) — die reale Handelsfrequenz ist also viel
niedriger als die rohe Signalzahl suggeriert.

## 4. Ehrliches Fazit

1. **Kein robustes, generalisierbares Signal** mit diesem Feature-Set
   (13 technische Indikatoren), diesem Horizont (6 Bars ≈ 1
   Handelstag) und diesen Modelltypen (XGBoost/LightGBM, ADR-0005/0006)
   auf stündlichen Einzelaktien/ETF-Daten. Das Modell schlägt die
   Zufalls-Baseline nur bei TLT — bei 7 von 8 Symbolen ist es nicht von
   Münzwurf zu unterscheiden.
2. **Die Overfitting-Lücke ist der auffälligste Befund**, nicht die
   Baseline-Vergleiche selbst: ~27 Punkte Accuracy-Verlust von
   In-sample zu Out-of-sample, auf jedem einzelnen Symbol, bei beiden
   Modelltypen. Das Modell passt sich an Trainingsrauschen an.
3. **Positionsgröße (100 % Wiederanlage) ist als Default für Phase 6
   ungeeignet**, unabhängig vom Signal — das muss vor jeder
   Portfolio-Interpretation der Zahlen behoben werden (siehe
   Empfehlung unten), sonst verschleiert reines Compounding-Risiko jede
   Signalbewertung.
4. Dieses Ergebnis ist **kein Fehlschlag von Phase 5** — es ist die
   Antwort, die gebraucht wurde: eine belastbare, kostenbereinigte,
   walk-forward-validierte, auf echtem `core.broker_sim` ausgeführte
   Messung, die zeigt, dass die aktuelle Modellierung (noch) kein
   tragfähiges Handelssignal liefert.

## 5. Empfehlung für Phase 6

Kein Vorschlag, an denselben Stellschrauben (Hyperparameter-Tuning auf
demselben Feature-Set) weiterzudrehen — ADR-0006 hat das bereits
bewusst ausgeschlossen, und die Overfitting-Lücke deutet nicht auf zu
konservative Hyperparameter, sondern auf ein strukturelles
Signal-Rausch-Problem hin. Konkrete, priorisierte Optionen:

1. **Positionsgröße realistisch machen, unabhängig vom Signal.**
   `position_fraction` drastisch reduzieren (z. B. 5–10 % Kapital pro
   Trade statt 100 %) oder eine Fractional-Kelly-Regel einführen. Das
   ist eine Voraussetzung, um in Phase 6 überhaupt sinnvoll über
   Rendite/Drawdown zu sprechen — aktuell verschleiert Compounding-Risiko
   jede Signalbewertung auf Portfolio-Ebene. Niedrige Priorität für die
   Kernfrage "hat das Signal Edge", aber Pflicht, bevor irgendeine
   Kapitalkurve als Entscheidungsgrundlage dient.
2. **Klassifikations-Konfidenz statt binärem Predict nutzen.**
   `predict_proba` statt `predict`: nur die obersten/untersten X % der
   vorhergesagten Wahrscheinlichkeit handeln (hohe Konviktion), Rest als
   Cash halten. Sehr direkt mit dem bestehenden Contract umsetzbar
   (kein neues Feature-Set nötig), oft der schnellste Hebel gegen
   "Accuracy nahe 50 % im Aggregat, aber vielleicht ein Randbereich mit
   echtem Edge".
3. **Längerer Horizont testen.** 6 Bars (~1 Handelstag) ist evtl. zu
   kurz für 1h-technische-Features, um über Mikrostruktur-Rauschen
   hinauszukommen. Ein Horizont von z. B. 24–48 Bars (mehrere
   Handelstage) ist eine naheliegende, günstige Variation (reine
   Config-Änderung laut ADR-0005).
4. **Cross-sektionaler statt Zeitreihen-Ansatz.** Statt "wird AAPL
   morgen steigen", die 8 Symbole gegeneinander ranken (relative
   Stärke) und die Top-K long gehen. Cross-sektionale Signale
   generalisieren in der Literatur oft robuster als
   Einzeltitel-Zeitreihen-Prognosen — wäre aber ein größerer
   Architektur-Schritt (neues Feature-/Label-Design, eigenes ADR nötig).
5. **Nüchterne Grundsatzoption:** sollte (2) und (3) ebenfalls gegen
   die Zufalls-Baseline scheitern, ist die ehrliche Schlussfolgerung,
   dass stündliche Einzeltitel-Richtungsvorhersage mit generischen
   technischen Features kein tragfähiges Signal für dieses Projekt ist
   — und Phase 6 sollte dann eher (4) oder einen fundamental anderen
   Datentyp (z. B. Cross-Asset-/Makro-Features) prüfen, statt weiter am
   selben Ansatz zu justieren.

Empfehlung an den CEO: **Option 2 (Konfidenz-Filter) zuerst**, weil sie
mit dem bestehenden Modell/Feature-Set in Tagen statt Wochen testbar
ist und die schnellste, günstigste Antwort auf "gibt es doch einen
nutzbaren Teilbereich des Signals" liefert, bevor größere
Architektur-Änderungen (Punkt 4) investiert werden.

## Reproduzierbarkeit

- Live-Datenabruf: `python scripts/fetch_live_data.py` (nicht Teil der
  Testsuite, braucht Internet, schreibt nach `data/raw/`, gitignored)
- Vollständige Pipeline + Report-Rohdaten:
  `python scripts/run_oos_report.py` (schreibt
  `docs/reports/phase-5-oos-results.json`)
- Alle Zahlen in diesem Report sind direkt aus
  `docs/reports/phase-5-oos-results.json` abgeleitet, keine manuelle
  Schätzung.
- Modell-Contracts: ADR-0005 (Features/Label), ADR-0006
  (Walk-Forward/Baselines), ADR-0007 (Backtest-Ausführungsmodell).
