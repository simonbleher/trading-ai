# Ergebnisse — Phase 5 vs. Phase 6 im Vergleich

Dieses Dokument fasst zwei aufeinanderfolgende, vollständige
Out-of-Sample-Backtests auf denselben Rohdaten zusammen (8 Symbole,
~2 Jahre reale 1h-Bars via yfinance) und zieht die Gesamt-Schlussfolgerung.
Für die vollständigen Einzel-Reports mit allen Detailtabellen siehe
[docs/reports/phase-5-oos-backtest.md](reports/phase-5-oos-backtest.md)
und [docs/reports/phase-6-cross-sectional-backtest.md](reports/phase-6-cross-sectional-backtest.md).

## Die zwei getesteten Hypothesen

| | Phase 5 | Phase 6 |
|---|---|---|
| **Hypothese** | Absolute Richtung eines Einzeltitels vorhersagen ("steigt AAPL morgen?") | Titel gegeneinander ranken ("welche 3 von 8 sind relativ am stärksten?") |
| **Granularität** | 1h-Bars, pro Symbol einzeln modelliert | Tages-Bars, auf gemeinsamen Handelskalender resampled, gepoolt über alle 8 Symbole |
| **Horizont** | 6 Bars (~1 Handelstag) | 5 Handelstage (~1 Handelswoche) |
| **Label** | Binär, kosten-basierte neutrale Zone (30 bps) | Top-3-von-8-Ranking, immer wohldefiniert |
| **ADRs** | 0005 (Feature/Label), 0006 (Walk-Forward/Baselines), 0007 (Ausführung) | 0008 (Positionsgröße), 0009 (Feature/Label), 0010 (Ausführung) |
| **Positionsgröße** | 100 % Wiederanlage pro Einzeltrade | Gleichgewichtet über die Top-N-Auswahl |

Beide Konfigurationen (Feature-Set, Horizont, Modelltypen) wurden **vor**
dem jeweiligen Lauf per ADR festgelegt — nicht danach an das Ergebnis
angepasst.

## Kennzahlen nebeneinander

| Kennzahl | Phase 5 (absolut) | Phase 6 (cross-sektional) |
|---|---|---|
| OOS-Accuracy (Modell) | 51,0 % (XGB) / 50,7 % (LGBM), Ø über 8 Symbole | 58,5 % (XGB) / 59,1 % (LGBM), gepoolt |
| OOS-Accuracy Zufalls-Baseline | ≈ 50 % | 52,7 % |
| Schlägt Zufall (Accuracy)? | Nur 1 von 8 Symbolen (TLT), beide Modelltypen | Ja, beide Modelltypen, deutlich (+6–6,4 Punkte) |
| In-sample-Accuracy | 74,7–80,2 % | 71,9–72,3 % |
| **Overfitting-Lücke (Accuracy)** | **~27 Punkte**, konsistent über alle Symbole/Modelle | **~13 Punkte** |
| Schlägt Zufall (Rendite-Metrik `beats_random_baseline`)? | Nein (14 von 16 Modell-Symbol-Kombinationen) | Nein (beide Modelltypen) |
| Max Drawdown, echter Backtest | 47–75 % (Modell **und** beide Baselines — Compounding-Artefakt, ADR-0007) | 16,4–34,0 % (Modell und Baselines — Positionsgrößen-Fix wirkt) |
| Gesamtrendite, echter Backtest (Modell) | Durchgehend negativ (−52 % bis −70 %), aber nicht separat von Baselines unterscheidbar (alle im selben Compounding-Regime) | **XGBoost −33,1 %, LightGBM +6,4 %** — entgegengesetzte Vorzeichen |
| Pro-Trade-Sharpe-Ratio | nicht separat ausgewiesen (Phase-5-Fokus lag auf `beats_random_baseline`) | XGBoost −0,10, LightGBM −0,029, Zufall −0,031 — **alle drei negativ** |

## Was sich verbessert hat

1. **Overfitting-Lücke fast halbiert (27 → 13 Accuracy-Punkte).** Das
   gepoolte, cross-sektionale Setup (mehr Trainingszeilen durch Poolen
   über 8 Symbole, längerer Horizont) generalisiert sichtbar besser als
   die Einzeltitel-Zeitreihen-Vorhersage aus Phase 5 — auch wenn die
   Lücke weiterhin substanziell bleibt.
2. **Drawdowns wurden zum ersten Mal interpretierbar.** Der
   Positionsgrößen-Fix (ADR-0008, gleichgewichtete Aufteilung statt
   100 % Wiederanlage pro Einzeltrade) hat das in Phase 5 dokumentierte
   Problem behoben: dort verloren Modell **und** beide Baselines
   47–75 % über 2 Jahre — reines Compounding-Risiko bei einer
   Trefferquote nahe 50 %, unabhängig vom Signal. In Phase 6 liegen
   Drawdowns bei 16–34 % und lassen sich zum ersten Mal tatsächlich als
   Portfolio-Kennzahl statt als Konzentrationsrisiko-Artefakt lesen.
3. **Ein messbares (wenn auch schwaches) Klassifikationssignal.** Beide
   Modelltypen schlagen die Zufalls-Baseline in der OOS-Accuracy
   deutlich (58–59 % vs. 52,7 %) — mehr, als Phase 5 je gezeigt hat (dort
   war OOS-Accuracy bei 7 von 8 Symbolen praktisch Münzwurf).

## Warum das trotzdem kein tragfähiges Signal ist

**Ranking-Genauigkeit übersetzt sich nicht in Rendite.** `Top-3 von 8`
ist ein relatives Urteil — ein Symbol kann "richtig" als Top-3
identifiziert werden, obwohl sein absoluter Return negativ ist (es fiel
nur weniger stark als die anderen 5). Deshalb ist `beats_random_baseline`
(rendite-basiert) für beide Modelltypen `False`, obwohl beide in der
Accuracy klar vor dem Zufall liegen — höhere Ranking-Güte reicht nicht,
wenn der gesamte gehandelte Korb in eine ungünstige Richtung läuft.

**Das Modell-Vorzeichen-Disagreement ist der stärkste Befund im ganzen
Projekt — und er ist ein Rausch-Indikator, kein Erfolg des
"Gewinner-Modells".** XGBoost und LightGBM wurden auf identischen
Features, identischem Label, identischem walk-forward-validierten
Trainingsverfahren trainiert. Ein echtes, robustes Signal dürfte nicht
davon abhängen, welcher (im Grunde austauschbare) Gradient-Boosting-
Modelltyp verwendet wird, ob eine Strategie am Ende gewinnt oder
verliert. Hier zeigen die beiden Modelle **entgegengesetzte Vorzeichen**
(−33,1 % vs. +6,4 % über 18 Monate) — das ist keine Bestätigung, dass
"LightGBM das bessere Modell ist", sondern der klarste verfügbare Beweis,
dass beide Ergebnisse überwiegend aus modellspezifischem Rauschen
bestehen, das zufällig mit dem OOS-Fenster unterschiedlich interagiert.
Ein Nutzer, der nur den LightGBM-Lauf gesehen hätte, hätte fälschlich
"funktioniert" geschlossen — genau deshalb ist Konsistenz über
Modelltypen hinweg (nicht die Performance eines einzelnen Laufs) der
Maßstab, an dem beide Phasen gemessen wurden (siehe ADR-0006, das dies
bereits für Phase 5 als Kriterium festlegte).

**Die pro-Trade-Sharpe-Ratio ist für alle drei gehandelten Varianten
negativ** — beide Modelltypen und die Zufalls-Baseline. Das ist der
zweite unabhängige Hinweis: selbst LightGBMs positive Gesamtrendite
(+6,4 %) steht im Widerspruch zu seiner eigenen negativen
Pro-Trade-Kennzahl (−0,029) — ein Hinweis auf günstige
Trade-Reihenfolge/Compounding-Glück über die 18 Monate, nicht auf einen
wiederholbaren Edge pro einzelnem Trade.

## Gesamt-Schlussfolgerung

Zwei unabhängige Phasen, zwei fundamental unterschiedliche
Modellierungs-Ansätze (absolute Richtung, relatives Ranking), derselbe
Datensatz, dieselbe Kosten-/Baseline-/Walk-Forward-Disziplin — beide
kommen zum selben ehrlichen Ergebnis: **kein robustes, modellunabhängiges
Handelssignal** in generischen technischen Preis-/Volumen-Features auf
diesem 8-Symbol-Universum. Phase 6 kam nachweislich näher heran
(kleinere Overfitting-Lücke, messbarer Accuracy-Vorteil), aber das
harte Konsistenz-Kriterium — dass ein echtes Signal nicht vom
Modelltyp abhängen darf, ob es gewinnt oder verliert — wurde explizit
verletzt.

Das ist kein Fehlschlag der Methodik, sondern ihr Erfolg: die Methodik
war präzise genug, um ein schwaches Klassifikationssignal von einer
tatsächlich handelbaren Strategie zu unterscheiden, statt beide zu
verwechseln. Empfehlung für die nächste Phase (siehe Phase-6-Report,
Abschnitt 6): die generische-technische-Signal-Suche auf diesem
Datensatz als abgeschlossen behandeln, statt ein drittes Mal an
Horizont/Top-N/Modelltyp zu drehen (Meta-Overfitting auf Phasenebene),
und stattdessen den `llm_trader`-Baustein mit verpflichtendem
ML-vs-LLM-A/B-Logging angehen, verglichen gegen dieselbe ehrliche
Baseline (gleichgewichteter Korb).

## Reproduzierbarkeit

Beide Reports sind aus JSON-Rohdaten abgeleitet, keine manuelle
Schätzung: `docs/reports/phase-5-oos-results.json`
(`python scripts/run_oos_report.py`) und
`docs/reports/phase-6-cross-sectional-results.json`
(`python scripts/run_phase6_report.py`). Beide Skripte laufen auf den
bereits vorhandenen Rohdaten unter `data/raw/` (kein erneuter
Netzwerkabruf nötig, siehe `data/raw/manifest.json`).
