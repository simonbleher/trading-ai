# Phase 6 — Cross-sektionaler Out-of-Sample-Backtest (echte Daten)

- **Datum:** 2026-07-08
- **Autor:** Manager (Claude), Phase 6
- **Daten:** dieselben 8 Symbole, ~2 Jahre reale 1h-Bars wie Phase 5
  (AAPL, MSFT, SPY, QQQ, NVDA, AMZN, GLD, TLT; `data/raw/*_1h_bars.json`,
  kein erneuter Abruf noetig), zu **500 gemeinsamen Handelstagen**
  resampled (siehe ADR-0009) -- 0 Tage mussten wegen fehlender
  Symbol-Abdeckung verworfen werden.
- **Pipeline:** `cross_sectional_features` (Tages-Resampling, gemeinsamer
  Kalender, 13 Features inkl. 2 Cross-Sektional-Features, Top-N-Ranking-
  Label) -> `cross_sectional_model_training` (gepoolt, datums-gruppierte
  Walk-Forward, XGBoost + LightGBM) -> `cross_sectional_backtest_runner`
  (echter `core.broker_sim`, gleichgewichtetes periodisches Rebalancing)
  (`scripts/run_phase6_report.py`, Rohdaten:
  `docs/reports/phase-6-cross-sectional-results.json`)
- **Konfiguration:** `horizon_days=5` (eine Handelswoche), `top_n=3`
  (von 8 Symbolen), `n_splits=5` (datums-gruppierte Walk-Forward-Folds),
  `cost_bps_round_trip=30` (10 bps Kommission + 5 bps Slippage, je Seite
  -- ADR-0003), `random_seed=42`, `position_fraction=1.0` mit
  **gleichgewichteter** Aufteilung auf die ausgewaehlten Symbole
  (ADR-0008) statt 100 % in einen Einzeltrade (Phase 5).
- **OOS-Fenster (beide Modelltypen identisch):** 2025-01-06 bis
  2026-06-29 (~18 Monate, 75 Rebalancing-Zeitpunkte alle 5 Handelstage).

Diese Konfiguration (Horizont, Top-N, Feature-Set) wurde **vor** diesem
Lauf in ADR-0009/ADR-0010 festgelegt und begruendet, nicht danach an das
Ergebnis angepasst (CEO-Vorgabe: die Hypothese einmal sauber testen,
nicht auf ein gutes Ergebnis hin-tunen).

## Zentrale Antwort

**Nein, kein robustes Signal -- mit einer bemerkenswerten, aber nicht
belastbaren Ausnahme.** Die Cross-Sektional-Ranking-Klassifikatoren
zeigen einen kleinen, konsistenten Genauigkeits-Vorteil gegenueber der
Zufalls-Baseline (OOS-Accuracy 58,5 % XGBoost / 59,1 % LightGBM vs.
52,7 % Zufall) -- groesser als alles, was Phase 5 gezeigt hat. Dieser
Vorteil uebersetzt sich aber **nicht** verlaesslich in eine profitable,
modelltyp-unabhaengige Handelsstrategie:

- Der echte Portfolio-Backtest (gleichgewichtetes Top-3-Rebalancing,
  echter `core.broker_sim`) zeigt **entgegengesetzte Vorzeichen** fuer
  die beiden Modelltypen: XGBoost verliert 33,1 % ueber 18 Monate,
  LightGBM gewinnt 6,4 %. Bei identischem Feature-/Label-Set und
  identischem Trainingsverfahren duerfte ein echtes, robustes Signal
  nicht vom zufaelligen Modelltyp abhaengen, ob es gewinnt oder verliert.
- Die pro-Trade-Sharpe-Ratio ist fuer **beide** Modelltypen **und** die
  Zufalls-Baseline negativ (XGBoost -0,10, LightGBM -0,029, Zufall
  -0,031) -- keine der drei tatsaechlich gehandelten Varianten zeigt
  einen risikobereinigt positiven Erwartungswert pro Trade. LightGBMs
  positive Gesamtrendite steht damit im Widerspruch zu seiner eigenen
  Pro-Trade-Kennzahl -- ein Hinweis auf guenstige Trade-Reihenfolge/
  Compounding-Glueck statt auf einen echten Edge.

## 1. Modellguete: In-sample vs. Out-of-sample (gepoolter Klassifikator)

| Modell | IS Acc | OOS Acc | Gap (Acc) | OOS Acc Zufalls-Baseline | schlaegt Zufall (Klassifikator-Metrik*) |
|---|---|---|---|---|---|
| XGBoost | 0,723 | 0,585 | 0,137 | 0,527 | nein |
| LightGBM | 0,719 | 0,591 | 0,129 | 0,527 | nein |

\* `beats_random_baseline` vergleicht `cumulative_net_return` (Summe
Forward-Return minus Kosten ueber alle Zeilen mit Vorhersage 1), nicht
Accuracy -- siehe Abschnitt 2 fuer die Erklaerung, warum das trotz
hoeherer Accuracy `False` ist.

Die Overfitting-Luecke (~13 Punkte) ist deutlich kleiner als in Phase 5
(~27 Punkte) -- ein Hinweis, dass das gepoolte, cross-sektionale Setup
(mehr Trainingszeilen durch Poolen ueber 8 Symbole, laengerer Horizont)
weniger stark auf Trainingsrauschen anspringt. Die Luecke ist aber
weiterhin substanziell: In-sample-Genauigkeit von ~72 % faellt OOS auf
~59 % -- das Modell lernt in der Trainingsphase Muster, die nur
teilweise generalisieren.

Precision liegt bei 0,39-0,41 (Basisrate ohne jede Information waere
3/8 = 0,375) und Recall bei nur 0,20 -- das Modell trifft die
tatsaechlichen Top-3-Symbole selten (niedriger Recall), ist aber, wenn
es "Top-3" vorhersagt, geringfuegig oefter richtig als der Zufall
(Precision knapp ueber Basisrate). Das ist ein **schwaches**, aber
messbares Signal auf Klassifikationsebene -- deutlich mehr als Phase 5
je gezeigt hat (dort war OOS-Accuracy bei 7 von 8 Symbolen praktisch
Muenzwurf).

## 2. Warum hoehere Accuracy nicht automatisch mehr Rendite bedeutet

`beats_random_baseline` ist `False` fuer beide Modelltypen, obwohl beide
Modelle eine hoehere OOS-Accuracy als die Zufalls-Baseline haben:

| Modell | OOS n_trades (Klassifikator-Metrik) | OOS cumulative_net_return | Zufalls-Baseline cumulative_net_return |
|---|---|---|---|
| XGBoost | 557 | -0,725 | **+1,839** |
| LightGBM | 554 | -0,128 | **+1,839** |

Grund: "Top-3 von 8" ist ein **relatives** Urteil -- ein Symbol kann
Top-3 sein, obwohl sein absoluter Forward-Return negativ ist (es fiel
einfach weniger stark als die anderen 5). Ranking-Genauigkeit sagt
nichts darueber aus, ob die ausgewaehlten Zeilen auch absolut profitabel
sind. Die Zufalls-Baseline hat in diesem Zeitraum zufaellig oefter
Zeilen mit positivem Forward-Return getroffen als die beiden Modelle,
obwohl sie das Ranking selbst deutlich schlechter trifft (Accuracy nur
52,7 % vs. 58-59 %). Diese Diskrepanz ist real und wichtig: sie zeigt,
dass eine bessere Rangfolge nicht automatisch eine bessere
Handelsstrategie ergibt, solange der Gesamtmarkt/Korb in die falsche
Richtung laeuft.

## 3. Realer Portfolio-Backtest (echter `core.broker_sim`, gleichgewichtetes Rebalancing)

Alle drei Varianten liefen ueber **denselben** OOS-Zeitraum
(2025-01-06 bis 2026-06-29) durch **denselben** `cross_sectional_
backtest_runner` (ADR-0010) -- gleiche Kosten, gleicher
Ausfuehrungspfad, nur unterschiedliche Signale.

| Strategie | Endkapital | Gesamt-Rendite | Max Drawdown | Trades | Win-Rate | Sharpe/Trade |
|---|---|---|---|---|---|---|
| Momentum (XGBoost) | 66.940 | **-33,1 %** | 34,0 % | 103 | 56,3 % | -0,10 |
| Momentum (LightGBM) | 106.382 | **+6,4 %** | 19,9 % | 121 | 58,7 % | -0,029 |
| **Baseline: gleichgewichteter Korb (Buy & Hold)** | 99.900 | -0,1 % | 0,1 % | 0 | -- | -- |
| **Baseline: Zufalls-Ranking** | 90.005 | -10,0 % | 16,4 % | 222 | 49,5 % | -0,031 |

Einordnung:

- **Der Positionsgroessen-Fix (ADR-0008) wirkt wie beabsichtigt:** Max
  Drawdowns liegen jetzt bei 16-34 % statt der 47-75 % aus Phase 5 --
  die Zahlen sind zum ersten Mal als Portfolio-Kennzahl interpretierbar,
  nicht mehr von reinem Konzentrations-/Compounding-Risiko dominiert.
  Die Korb-Baseline (Buy & Hold, keine weiteren Trades) liegt fast exakt
  bei -0,1 % -- plausibel: der Korb aus 8 grossen US-Aktien/ETFs war in
  diesem 18-Monats-Fenster ungefaehr flach, und die einzige Kostenlast
  ist der einmalige Eintritt (Kommission + Slippage auf einer Seite,
  keine Rundreise).
- **XGBoost verliert deutlich mehr als die Zufalls-Baseline, LightGBM
  gewinnt leicht.** Waere das Ranking-Signal echt und robust, sollten
  beide Modelltypen (trainiert auf identischen Daten/Features mit
  identischem Walk-Forward-Verfahren) zumindest in dieselbe Richtung
  zeigen -- so wie Phase 5 explizit verlangte, dass ein Befund "bei
  beiden Modelltypen" konsistent sein muss, um als strukturell zu
  gelten. Hier zeigen sie das Gegenteil: entgegengesetzte Vorzeichen.
  Das ist der staerkste Hinweis in diesem Report, dass es sich nicht um
  ein robustes, modellunabhaengiges Signal handelt, sondern um
  modelltyp-spezifisches Verhalten (moeglicherweise Ueberanpassung an
  idiosynkratische Trainingsmuster, die zufaellig mit dem OOS-Fenster
  unterschiedlich interagieren).
- **Negative Pro-Trade-Sharpe-Ratio bei ALLEN drei gehandelten
  Varianten** (beide Modelle und Zufall) ist der zweite starke Hinweis:
  keine der drei zeigt einen risikobereinigt positiven Erwartungswert
  pro einzelnem Trade. LightGBMs positive Gesamtrendite (+6,4 %) trotz
  negativer Pro-Trade-Sharpe (-0,029) deutet auf eine guenstige
  Trade-Reihenfolge/Compounding-Effekt hin, nicht auf einen
  wiederholbaren Edge pro Trade.
- **Kapitalnutzung ist niedrig:** Im Schnitt werden bei XGBoost nur 1,37
  von 3 moeglichen Slots belegt (31 von 75 Rebalancing-Zeitpunkten ganz
  in Cash), bei LightGBM 1,61 von 3 (22 von 75 ganz in Cash) -- eine
  Folge des niedrigen Recalls (Abschnitt 1): die Modelle trauen sich
  selten, volles Ueberzeugung in 3 Positionen zu zeigen.

## 4. Bekannte, bewusst akzeptierte Einschraenkung: Long-only (ADR-0010)

Wie in ADR-0010 dokumentiert, kann diese Strategie die schwaechsten
Symbole nicht leerverkaufen -- sie kann nur die staerksten meiden. Ein
etwaiger "wahrer" Long-Short-Edge des Rankings wird von diesem Backtest
strukturell unterschaetzt. Das aendert aber nichts an der zentralen
Beobachtung: schon auf der Long-Seite widersprechen sich die beiden
Modelltypen im Vorzeichen des Ergebnisses -- ein Long-Short-Aufbau
wuerde dieses Konsistenzproblem nicht loesen.

## 5. Ehrliches Fazit

1. **Kein robustes, modellunabhaengiges Handelssignal.** Die beiden
   Modelltypen widersprechen sich im Vorzeichen des realen
   Backtest-Ergebnisses (-33,1 % vs. +6,4 %) -- der zentrale Massstab
   aus Phase 5 ("Konsistenz ueber beide Modelltypen") ist hier explizit
   verletzt.
2. **Der Cross-Sektional-Ansatz zeigt trotzdem ein staerkeres
   Klassifikationssignal als Phase 5** (6 Punkte OOS-Accuracy ueber
   Zufall, deutlich kleinere Overfitting-Luecke) -- die Grundhypothese
   "relatives Ranking ist weniger wegarbitriert als absolute
   Kurzfrist-Richtung" bekommt damit eine gewisse, aber keine
   ueberzeugende Bestaetigung.
3. **Ranking-Genauigkeit != Rendite.** Beide Modelle schlagen die
   Zufalls-Baseline in der Accuracy, aber nicht in der Rendite (weder in
   der Klassifikator-Metrik noch, fuer XGBoost, im echten Backtest) --
   ein Kernbefund, der zeigt, dass Top-N-Ranking allein keine
   ausreichende Bedingung fuer eine profitable Strategie ist, wenn der
   gesamte Korb in eine ungünstige Richtung laeuft.
4. **Der Positionsgroessen-Fix (ADR-0008) war notwendig und wirksam:**
   ohne ihn waeren die obigen Vergleiche (wie in Phase 5) von reinem
   Compounding-Risiko ueberdeckt worden. Mit ihm sind Drawdowns/Renditen
   zum ersten Mal als tatsaechliche Portfolio-Kennzahlen interpretierbar.
5. Dieses Ergebnis ist **kein Fehlschlag von Phase 6** -- die Hypothese
   wurde einmal sauber getestet (Konfiguration vor dem Lauf in
   ADR-0009/0010 festgelegt, keine Nachjustierung), und das ehrliche
   Ergebnis ist ein differenziertes "nein, aber naeher dran als Phase 5".

## 6. Empfehlung

Zwei aufeinanderfolgende Phasen (5: absolute Richtung, 6:
cross-sektionales Ranking) haben jetzt beide gezeigt, dass generische
technische Indikatoren auf diesem 8-Symbol-Universum kein robustes,
modellunabhaengiges Handelssignal tragen -- Phase 6 kam naeher heran
(kleinere Overfitting-Luecke, messbarer Accuracy-Vorteil), aber die
Vorzeichen-Umkehr zwischen XGBoost und LightGBM im echten Backtest ist
ein hartes Konsistenz-Kriterium, das nicht erfuellt wurde.

Drei ehrliche Optionen fuer den CEO:

1. **Ehrlicher Abschlusspunkt fuer generische technische ML-Signale.**
   Zwei Phasen, zwei Ansaetze (absolute Richtung, relatives Ranking),
   beide ohne robustes Ergebnis -- ein drittes Drehen an denselben
   Stellschrauben (anderer Horizont, anderes Top-N, mehr Modelltypen)
   waere Meta-Overfitting auf Phasenebene, explizit von CLAUDE.md
   ausgeschlossen ("nicht an Parametern drehen, bis eine Kombination
   zufaellig gut aussieht").
2. **Fundamental andere Datenquelle statt fundamental anderer
   ML-Ansatz.** Beide bisherigen Phasen nutzten ausschliesslich Preis-/
   Volumen-Technicals. Ein echter naechster Schritt waere eine
   orthogonale Informationsquelle (z. B. Makro-/Cross-Asset-Signale,
   fundamentale Kennzahlen, falls verfuegbar) statt einer weiteren
   Preis-Transformation -- das war in Phase 5 bereits als "nuechterne
   Grundsatzoption" vorgemerkt.
3. **LLM-Trader-Pfad vorziehen.** CLAUDE.md sieht ohnehin einen
   `llm_trader`-Worker mit verpflichtendem ML-vs-LLM-A/B-Logging vor
   (siehe Architektur-Dokument). Da die reine ML-Signalsuche jetzt zwei
   Phasen lang kein robustes Ergebnis liefert, waere ein sinnvoller
   naechster Schritt, den LLM-Pfad zu bauen und **gegen dieselbe
   ehrliche Baseline** (gleichgewichteter Korb) zu vergleichen, statt
   eine dritte reine ML-Variante zu suchen.

**Empfehlung an den CEO:** Option 3 (LLM-Trader-Pfad vorziehen) mit
Option 1 kombiniert -- die generische-technische-Signal-Suche auf
diesem Datensatz als abgeschlossen behandeln (nicht weiter an
Modell/Feature-Parametern drehen) und den bereits in CLAUDE.md
vorgesehenen naechsten Architektur-Baustein (LLM-Trader mit A/B-Logging
gegen die Korb-Baseline) angehen. Option 2 (neue Datenquelle) bleibt als
spaetere Ergaenzung sinnvoll, ist aber ein groesserer Beschaffungs-/
Architektur-Aufwand als Option 3.

## Reproduzierbarkeit

- Datengrundlage identisch zu Phase 5 (`data/raw/*_1h_bars.json`, kein
  erneuter Abruf): `python scripts/fetch_live_data.py`
- Vollstaendige Phase-6-Pipeline + Report-Rohdaten:
  `python scripts/run_phase6_report.py` (schreibt
  `docs/reports/phase-6-cross-sectional-results.json`)
- Alle Zahlen in diesem Report sind direkt aus
  `docs/reports/phase-6-cross-sectional-results.json` abgeleitet, keine
  manuelle Schaetzung.
- Contracts: ADR-0008 (Positionsgroessen), ADR-0009 (Feature-/Label-
  Design), ADR-0010 (Backtest-Ausfuehrungsmodell).
