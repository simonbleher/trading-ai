# ADR-0005: Feature-Set, Klassifikations-Target und Lücken-Handling für `feature_engineering`

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung
  im Rahmen der Projektvorgaben für Phase 3 (Klassifikations-Target,
  10–15 interpretierbare Features); keine Eskalation nötig, da
  reine Implementierungsdetails eines bereits vorgegebenen Rahmens.

## Kontext

Simon hat für Phase 3/4 verbindlich vorgegeben:

1. Prediction Target ist eine **Klassifikation** (steigt/fällt über
   einen definierten Horizont), binär oder mit neutraler Zone — Wahl
   und Begründung liegen beim Manager.
2. Feature-Set ist **klein und interpretierbar** (~10–15 Features),
   kein Indikator-Dump — bei ~2 Jahren 1h-Historie overfittet jedes
   Extra-Feature mehr, als es hilft.
3. Look-ahead-Schutz ist nicht verhandelbar: `Feature(t)` darf
   ausschließlich Daten bis einschließlich `t` verwenden, bewiesen
   durch Truncation-Tests (Feature bei `t` identisch, ob Daten nach
   `t` existieren oder nicht).
4. Label-Leakage muss strukturell unmöglich sein: das Label schaut in
   die Zukunft (das ist sein Zweck), aber es darf niemals in die
   Feature-Menge einfließen.
5. `is_gap=True`-Bars (siehe ADR-0004) brauchen eine dokumentierte,
   nicht-NaN-propagierende, nicht-look-ahead-verletzende Regel.
6. Jede spätere Performance-Zahl muss Transaktionskosten (10 bps
   Kommission + 5 bps Slippage pro Fill, ADR-0003) einpreisen und
   `core.portfolio`/`core.broker_sim` unterstützt in Phase 1 nur
   **Long**-Positionen (kein Leerverkauf).

Diese ADR legt fest, wie `workers/feature_engineering.py` diese
Vorgaben konkret umsetzt.

## Entscheidung

### 1. Klassifikations-Target: binär mit kosten-basierter neutraler Zone

Das Label ist binär (`0` = fällt, `1` = steigt), aber Bars, deren
Forward-Return betragsmäßig kleiner ist als eine konfigurierbare
"neutrale Zone" (Default: `neutral_zone_bps = 30.0`, siehe unten),
bekommen `label = None` und werden von `model_training` aus dem
Trainings-/Eval-Set ausgeschlossen. Das ist kein 3-Klassen-Problem
(kein `label = 2` für "neutral") — die neutrale Zone ist ein
**Filter**, kein dritter Klassenwert. `forward_return` (die rohe
prozentuale Preisbewegung über den Horizont) wird zusätzlich immer
mitgeliefert, unabhängig vom Label, für Transparenz/Debugging und
spätere Backtest-Nutzung.

`neutral_zone_bps = 30.0` entspricht genau dem Round-Trip-Kosten-
Schätzwert aus ADR-0003 (10 bps Kommission + 5 bps Slippage, für Kauf
**und** Verkauf: `2 × (10 + 5) = 30 bps`). Eine Bewegung, die kleiner
ist als das, was ein Round-Trip an Kosten frisst, ist per Definition
nicht profitabel handelbar — sie als "steigt" oder "fällt" zu
labeln, würde das Modell zwingen, auf Rauschen zu lernen, das im
echten (simulierten) Handel ohnehin nie zu einem Gewinn führen könnte.

### 2. Horizont: 6 Bars (~1 Handelstag bei 1h-Bars)

`horizon_bars` ist ein Input-Parameter (kein Hardcode), Default `6`.
Der Horizont ist in **echten Bars gezählt** (nicht in Kalenderstunden)
— siehe Punkt 4 unten für die Begründung. 6 Bars entsprechen bei US-
Aktien-Handelszeiten (~6,5 Handelsstunden/Tag) ungefähr einem
Handelstag: lang genug, dass ein Preis-Signal über das Bar-zu-Bar-
Rauschen hinausgeht, kurz genug, dass es bei ~2 Jahren Historie noch
tausende überlappende Trainingsbeispiele gibt.

### 3. Feature-Set: 13 Features, jedes mit dokumentierter Begründung

Alle Features sind reine Funktionen von `bars[0..t]` (kausale
Rolling-/EWM-Fenster, nie `shift(-k)`, nie `center=True`). Kein
Feature verwendet das Label oder Daten nach `t`.

| Feature | Definition | Begründung |
|---|---|---|
| `return_1h` | `close_t / close_{t-1} - 1` | unmittelbares Momentum |
| `return_4h` | `close_t / close_{t-4} - 1` | kurzfristiges Momentum |
| `return_24h` | `close_t / close_{t-24} - 1` | Kontext über ~4 Handelstage |
| `sma_ratio_10` | `close_t / SMA(10)_t - 1` | Position relativ zu kurzem Trend |
| `sma_ratio_50` | `close_t / SMA(50)_t - 1` | Position relativ zu längerem Trend |
| `volatility_20` | Rolling-Std der 1h-Returns, Fenster 20 | aktuelles Vol-Regime |
| `rsi_14` | klassischer RSI(14), kausal (rolling avg gain/loss) | begrenzter (0–100), interpretierbarer Momentum-Indikator |
| `macd_hist` | MACD-Histogramm (EMA12−EMA26, Signal EMA9), normalisiert durch `close_t` | Trend-/Momentum-Crossover-Signal |
| `bollinger_pct_b` | `(close_t − Lower20) / (Upper20 − Lower20)`, 2σ-Bänder | Position innerhalb der Volatilitätsbänder (Mean-Reversion-Signal) |
| `volume_zscore_20` | `(volume_t − rolling_mean_20) / rolling_std_20` | ungewöhnliches Volumen als Interesses-/News-Proxy |
| `high_low_range_pct` | `(high_t − low_t) / close_t` | Intrabar-Unsicherheit/Volatilität |
| `close_open_pct` | `(close_t − open_t) / open_t` | Intrabar-Richtungsdruck |
| `hours_since_last_bar` | `(t − t_prev) in Stunden`, `t_prev` = vorheriger **echter** Bar | macht Zeitlücken (Wochenende, Feiertag, fehlender Bar) explizit für das Modell sichtbar statt sie zu verstecken |

13 Features, alle mit klarer, einzelner Begründung — bewusst kein
Indikator-Dump (z. B. kein zusätzliches Stochastic, kein ADX, kein
zweites RSI-Fenster). `SMA(50)` ist das längste Fenster → 50 echte
Bars "Warm-up" nötig, bevor der erste vollständige Feature-Vektor
existiert.

### 4. Lücken-Handling (`is_gap=True`)

- `is_gap=True`-Bars werden **vor** jeder Feature-Berechnung aus der
  Zeitreihe entfernt — sie tragen keine OHLCV-Werte (ADR-0004) und
  können strukturell nicht in eine Rolling-Berechnung einfließen, ohne
  entweder NaN zu propagieren oder einen Wert zu erfinden. Für
  gap-Bars wird **keine** `FeatureRow` erzeugt.
- Alle Rolling-/EWM-Fenster (SMA, RSI, Bollinger, Volatilität, MACD)
  laufen über die Sequenz der **echten** Bars — eine Wochenend-Lücke
  "verkürzt" das Fenster nicht künstlich mit NaN, sondern das Fenster
  zählt einfach die nächsten 50 echten Bars, unabhängig davon, wie
  viel Kalenderzeit dazwischen liegt. Das ist bewusst kein
  Trading-Calendar-Modell (siehe ADR-0004, Konsequenzen) — für Phase 3
  ausreichend, weil `hours_since_last_bar` die verlorene Information
  (wie viel Kalenderzeit wirklich verging) explizit als eigenes
  Feature zurückgibt, statt sie stillschweigend zu verschlucken.
- Der Horizont (`horizon_bars`) für das Label zählt ebenfalls echte
  Bars, nicht Kalenderstunden — sonst würde ein Wochenend-Gap
  automatisch dazu führen, dass für Freitags-Bars kein Label
  existiert, obwohl die Daten (Montag-Bar) vorhanden sind. Diese
  Abweichung von "nächste N Stunden" (Wortlaut der Vorgabe) auf "nächste N
  echte Bars" ist eine bewusste, hier dokumentierte Interpretation:
  Kalenderstunden ergeben für eine Bar-Sequenz mit Markt-geschlossen-
  Lücken keinen konsistenten Sinn, ohne eine echte Trading-Calendar-
  Bibliothek einzuführen (YAGNI für Phase 3, siehe ADR-0004).

### 5. Truncation-Beweis (Look-ahead-Schutz)

Jede Rolling-/EWM-Operation im Implementierungscode verwendet
ausschließlich rückwärtsgerichtete Pandas-Primitiven
(`rolling(window=W)`, `ewm(span=W, adjust=False)`, `diff()`,
`pct_change()`, alle mit `center=False`/Default, nie `shift(-k)` mit
negativem `k`). Das macht jedes Feature bei Konstruktion strukturell
truncation-sicher: `Feature(t)` hängt nur von `bars[0..t]` ab.
Bewiesen wird das per Test (`tests/test_feature_engineering.py`):
dieselbe Bar-Sequenz wird einmal komplett und einmal bei `t`
abgeschnitten durch `run()` geschickt — die Feature-Werte für Bars
`≤ t` müssen exakt identisch sein.

### 6. Strukturelle Trennung von Feature und Label

`FeatureRow` (in `core/models/domain.py`, geteilt mit
`model_training`) hat getrennte Felder: `features: dict[str, float]`,
`label: int | None`, `forward_return: float | None`. Es gibt keinen
Code-Pfad, der `label`/`forward_return` in `features` schreibt — die
beiden werden in getrennten Funktionen berechnet
(`_compute_features` liest nur Vergangenheit, `_compute_label` liest
ausschließlich den Punkt `t + horizon_bars`). `model_training`
konsumiert nur `row.features` als `X` und `row.label` als `y` — ein
Leak wäre nur durch aktives Umschreiben des Contracts möglich, nicht
durch einen Implementierungsfehler in `model_training` selbst.

### 7. Warm-up- und End-of-Series-Ausschluss

- Die ersten `warmup_bars` (= 50, das längste Fenster) echten Bars
  erzeugen keine `FeatureRow` (unvollständige Rolling-Fenster würden
  sonst NaN in `features` erzeugen — das ist ebenso wenig erlaubt wie
  NaN aus Gap-Bars).
- Die letzten `horizon_bars` echten Bars erzeugen zwar eine
  `FeatureRow` (Features sind vollständig berechenbar), aber
  `label = None` und `forward_return = None`, weil der
  Zielzeitpunkt außerhalb der verfügbaren Daten liegt. Das ist
  struktureller Fehlbetrag an Zukunftsdaten, keine Leakage-Lücke.

## Begründung

Siehe Kontext — jede Einzelentscheidung oben ist direkt aus einer
Projektvorgabe oder einer vorherigen ADR (0003, 0004) abgeleitet. Die
zentrale Leitlinie: lieber eine Zeile/ein Feature explizit auslassen
(warm-up, Ende der Serie, neutrale Zone, Gap-Bar) als einen Wert zu
erfinden oder NaN durchzureichen.

## Alternativen (verworfen)

- **3-Klassen-Target (down/neutral/up) statt binär+Filter** — verworfen,
  weil ein echtes 3-Klassen-Problem bei ohnehin knapper Datenmenge
  (~2 Jahre 1h) die pro Klasse verfügbaren Trainingsbeispiele weiter
  verknappt und die meisten Klassifikatoren (inkl. XGBoost/LightGBM)
  für binäre Probleme direkter optimierbare Metriken (AUC, log-loss)
  liefern. Der Filter-Ansatz erreicht denselben Effekt (uninformative
  Nahe-Null-Bewegungen nicht ins Training lassen) ohne die
  Klassifikationsaufgabe selbst zu verkomplizieren.
- **Horizont in Kalenderstunden statt Bars** — verworfen für Phase 3,
  siehe Punkt 4 oben (erfordert echte Trading-Calendar-Logik, YAGNI
  laut ADR-0004).
- **Größeres Feature-Set (20+ Indikatoren)** — von Simon explizit
  ausgeschlossen (Overfitting-Risiko bei ~2 Jahren Historie).
- **Forward-Fill über Gap-Bars, um Rolling-Fenster "voll" zu halten**
  — verworfen, weil das genau das stille Erfinden von Werten ist, das
  ADR-0004 und CLAUDE.md ausschließen.
- **Label auch bei Gap im Zielzeitpunkt zulassen (z. B. letzten
  bekannten Preis vor der Lücke als Ziel nehmen)** — verworfen, weil
  `is_gap`-Punkte keine echten Marktpreise sind (siehe ADR-0004); das
  Label zählt daher explizit nur echte Bars durch, nie Gap-Bars.

## Konsequenzen

- `model_training` (Phase 4) muss `label = None`-Zeilen aus Training
  und Evaluation ausschließen, darf sie aber für Diagnosen (z. B.
  "Anteil neutraler Zone am Gesamt-Sample") nutzen.
- Da `core.broker_sim` nur Long unterstützt (Phase 1), übersetzt sich
  `label = 0` ("fällt") operational in "keine Position eingehen", nicht
  in "shorten" — das fließt in die Backtest-/Strategie-Metriken von
  Phase 4 ein (siehe ADR-0006).
- Ein Wechsel des Horizonts oder der neutralen Zone ist eine reine
  Config-Änderung (`FeatureEngineeringInput`-Felder), kein Code-Umbau.
- Sollte eine echte Trading-Calendar-Integration (siehe ADR-0004,
  offener Punkt) später eingeführt werden, muss Punkt 4 dieser ADR
  überarbeitet werden (Bars vs. Kalenderstunden für Horizont/Fenster).
