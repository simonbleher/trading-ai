# ADR-0009: Cross-sektionales Feature-/Label-Design für Phase 6

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung
  im Rahmen der Projektvorgabe für Phase 6 (Ansatzwechsel zu
  Cross-Sektional-Ranking, längerer Horizont); keine Eskalation
  nötig (Strategie-Pivot war bereits Projektvorgabe, die konkrete
  Feature-/Label-Umsetzung ist Implementierungsdetail).

## Kontext

Phase 5 (`docs/reports/phase-5-oos-backtest.md`) hat gezeigt: absolute
Richtungsvorhersage einzelner Titel auf 1h-Bars mit 6-Bar-Horizont
(~1 Handelstag) liefert kein robustes Signal (schlägt Zufall nur bei
1/8 Symbolen, ~27 Punkte Overfitting-Lücke, konsistent über alle
Symbole/Modelle). Simon hat für Phase 6 einen fundamentalen
Ansatzwechsel vorgegeben: cross-sektionales Ranking (relative Stärke
innerhalb eines Korbs von 8 Titeln) statt absoluter Richtung, mit
längerem Horizont (1–5 Handelstage statt Stunden).

Dieses ADR legt fest, wie `workers/cross_sectional_features.py` diesen
Rahmen konkret umsetzt: Datengranularität, Horizont, Label-Definition,
Feature-Set und Look-ahead-Schutz. Die Truncation-Test-Disziplin aus
ADR-0005 gilt dabei unverändert und ist nicht verhandelbar (Projektvorgabe
in der Phase-6-Aufgabenstellung).

## Entscheidung

### 1. Datengranularität: Resampling von 1h- auf Tages-Bars

Die vorhandenen ~2 Jahre echter 1h-Bars (`data/raw/*_1h_bars.json`,
8 Symbole, aus Phase 5) werden pro Symbol zu Tages-Bars aggregiert
(`open` = erster echter Bar des Tages, `high`/`low` = Max/Min,
`close` = letzter echter Bar, `volume` = Summe). `is_gap=True`-Bars
tragen nichts zur Aggregation bei (ADR-0004); ein Handelstag ohne
jeden echten 1h-Bar erzeugt keinen Tages-Bar (kein erfundener Wert).
Da die US-Handelszeiten (13:30–21:00 UTC bzw. 14:30–22:00 UTC während
Winterzeit) niemals über Mitternacht UTC hinausreichen, ist die
Gruppierung nach UTC-Kalendertag ohne Trading-Calendar-Bibliothek
korrekt (kein Handelstag wird künstlich gesplittet).

### 2. Gemeinsamer Handelskalender über alle 8 Symbole ("Common Dates")

Cross-sektionale Features/Labels brauchen einen Zeitpunkt, an dem
**alle** Symbole gleichzeitig einen gültigen Bar haben — sonst ist "Rang
unter den 8" an manchen Tagen für manche Symbole undefiniert. Deshalb:
`workers/cross_sectional_common.py::align_common_trading_dates()`
berechnet die Schnittmenge der Tages-Zeitstempel aller gelieferten
Symbole und schneidet jede Symbolreihe auf exakt diese gemeinsamen Tage
zu. Tage, die nicht bei allen 8 Symbolen vorhanden sind, werden **für
alle Symbole** verworfen (nicht nur für das fehlende) — sichtbar
gezählt (`dropped_noncommon_dates` im Output), nicht still. Das ist
eine bekannte, akzeptierte Vereinfachung (siehe Konsequenzen).

### 3. Horizont: 5 Handelstage (eine Handelswoche)

`horizon_days` ist Input-Parameter (Default `5`), analog zu
`horizon_bars` in ADR-0005. Begründung für 5 (statt 1–4) am unteren
bis oberen Ende der Projektvorgabe (1–5 Handelstage):

- Ein 1-Tages-Horizont wäre auf Tages-Bars vermutlich denselben
  Mikrostruktur-Rausch-Problemen ausgesetzt wie der 6-Bar/1h-Horizont
  aus Phase 5 (nur eine Größenordnung langsamer) — die Grundannahme
  von Phase 6 ist gerade, dass ein längerer Horizont dem Signal Raum
  gibt, sich gegen Rauschen durchzusetzen.
  Klassische Cross-Sektional-Momentum-Literatur (Jegadeesh/Titman)
  arbeitet mit Monats-/Quartalshorizonten, was hier mit nur ~2 Jahren
  Historie (~500 Handelstage) zu wenigen, hochgradig überlappenden
  Trainingsbeispielen führen würde.
- 5 Handelstage (eine Kalenderwoche) ist der längste Horizont innerhalb
  der Projektvorgabe, der bei ~500 Handelstagen Historie noch ~100
  nicht-überlappende Rebalancing-Zyklen für den echten Backtest ergibt
  (ADR-0010) und gleichzeitig für das gepoolte Modelltraining (jeder
  Tag ist ein Trainingsbeispiel, siehe ADR unten) tausende Zeilen
  liefert (~500 Tage × 8 Symbole abzüglich Warm-up/Ende).

### 4. Label: relatives Ranking statt absoluter Richtung

Für jeden gemeinsamen Handelstag `t` und jedes Symbol `s`:

```
forward_return(s, t) = close(s, t + horizon_days) / close(s, t) - 1
rank(s, t) = Rang von forward_return(s, t) unter allen 8 Symbolen an Tag t
             (1 = höchster Forward-Return)
label(s, t) = 1  wenn rank(s, t) <= top_n
              0  sonst
```

`top_n` ist Input-Parameter (Default `3` von 8 Symbolen — knapp unter
der Hälfte des Korbs, groß genug für Diversifikation innerhalb der
Long-Auswahl, klein genug, um eine echte Selektionsentscheidung zu
bleiben statt fast den ganzen Korb zu kaufen). **Keine neutrale Zone**
(im Unterschied zu ADR-0005): Ranking ist immer wohldefiniert (es gibt
immer einen Top-`top_n`, unabhängig davon, wie klein die
Renditespreizung zwischen den Symbolen an diesem Tag ist) — anders als
bei einer absoluten Bewegung gibt es keinen sinnvollen
"Rang zu unklar, um ihn zu werten"-Fall. Kosten fließen stattdessen
weiterhin überall dort ein, wo tatsächlich gehandelt wird (Backtest,
ADR-0010) und in der klassifikator-seitigen `StrategyMetrics`-Diagnose
(analog ADR-0006, Netto-Return = Forward-Return minus Rundreise-Kosten).

### 5. Feature-Set: 13 Features, davon 11 zeitreihenbasiert (pro Symbol) + 2 cross-sektional

Alle zeitreihenbasierten Features sind (wie ADR-0005) reine Funktionen
von `bars[0..t]` desselben Symbols — kausale Rolling-/EWM-Fenster,
nie `shift(-k)`. Fensterlängen sind identisch zu ADR-0005 übernommen,
jetzt aber in **Handelstagen statt Stunden** (ein 50er-Fenster ist
jetzt ~2,5 Kalendermonate statt ~1,5 Handelswochen):

| Feature | Definition | Begründung |
|---|---|---|
| `return_1d` | `close_t / close_{t-1} - 1` | unmittelbares Tages-Momentum |
| `return_5d` | `close_t / close_{t-5} - 1` | Wochen-Momentum (= Label-Horizont-Fenster) |
| `return_20d` | `close_t / close_{t-20} - 1` | Monats-Momentum, klassischer Cross-Sektional-Faktor |
| `sma_ratio_10` | `close_t / SMA(10)_t - 1` | Position relativ zu kurzem Trend |
| `sma_ratio_50` | `close_t / SMA(50)_t - 1` | Position relativ zu längerem Trend |
| `volatility_20` | Rolling-Std der Tages-Returns, Fenster 20 | aktuelles Vol-Regime |
| `rsi_14` | klassischer RSI(14), kausal (Wiederverwendung von `workers.feature_engineering._rsi`) | begrenzter, interpretierbarer Momentum-Indikator |
| `macd_hist` | MACD-Histogramm (EMA12−EMA26, Signal EMA9), normalisiert durch `close_t` | Trend-/Momentum-Crossover |
| `bollinger_pct_b` | `(close_t − Lower20) / (Upper20 − Lower20)`, 2σ-Bänder | Mean-Reversion-Signal |
| `volume_zscore_20` | `(volume_t − rolling_mean_20) / rolling_std_20` | ungewöhnliches Volumen |
| `days_since_last_bar` | `(t − t_prev)` in Tagen, `t_prev` = vorheriger gemeinsamer Handelstag | macht Kalenderlücken sichtbar (analog `hours_since_last_bar`, ADR-0005) |
| `xs_rank_return_20d` | Cross-sektionaler Perzentil-Rang (0..1, `(rank-1)/(n-1)`) von `return_20d` unter allen 8 Symbolen an Tag `t` | **zentrales neues Signal**: relative statt absolute Stärke |
| `xs_zscore_return_20d` | `(return_20d(s,t) − mean_t) / std_t` über alle 8 Symbole an Tag `t` | Stärke der relativen Auslenkung, nicht nur Reihenfolge |

Bewusst **entfernt** gegenüber ADR-0005 (Platz für die 2
Cross-Sektional-Features, Feature-Set-Budget bleibt bei ~13,
Projektvorgabe "klein und interpretierbar"): `high_low_range_pct` und
`close_open_pct` — beide waren Intrabar-Proxies, deren Aussagekraft auf
Tagesebene (statt stündlich) geringer eingeschätzt wird als die neue
Cross-Sektional-Information, die den eigentlichen Kern der
Phase-6-Hypothese trägt.

### 6. Look-ahead-Schutz für Cross-Sektional-Features

`xs_rank_return_20d`/`xs_zscore_return_20d` an Tag `t` verwenden
ausschließlich `return_20d(s, t)` **desselben** Tages `t` für alle 8
Symbole — nie einen späteren Tag. Da `return_20d(s, t)` selbst bereits
kausal ist (ADR-0005-Prinzip, nur `bars[0..t]` desselben Symbols), ist
die daraus abgeleitete Rang-/Z-Score-Berechnung ebenfalls strukturell
look-ahead-sicher: sie aggregiert nur "zum Zeitpunkt t bereits bekannte"
Werte über die Symbol-Achse, nie über die Zeit-Achse in die Zukunft.

**Truncation-Test-Erweiterung (nicht verhandelbar, Projektvorgabe):**
Werden alle 8 Symbolreihen an einem gemeinsamen Cutoff-Tag `t`
abgeschnitten, müssen alle Feature-Zeilen mit Zeitstempel `<= t`
byte-identisch zum vollen Lauf sein — inklusive der beiden
Cross-Sektional-Features (`tests/test_cross_sectional_features.py`).
Das ist eine direkte Erweiterung des ADR-0005-Truncation-Tests auf den
Mehr-Symbol-Fall.

### 7. Warm-up: 50 gemeinsame Handelstage

Analog ADR-0005 (`WARMUP_BARS`), hier `WARMUP_DAYS = 50` (längstes
Fenster: `SMA(50)`), gezählt über die **gemeinsamen** Handelstage (nach
Common-Dates-Alignment, Punkt 2). Die letzten `horizon_days`
gemeinsamen Handelstage erzeugen Feature-Zeilen, aber `label = None`
(kein vollständiger Forward-Zeitraum verfügbar) — identisches Prinzip
zu ADR-0005, Punkt 7.

## Begründung

Siehe Kontext und Einzelpunkte oben — zentrale Leitlinie unverändert
aus CLAUDE.md/ADR-0005: lieber ein Tag/Feature explizit auslassen
(non-common date, warm-up, Serienende) als einen Wert zu erfinden oder
Look-ahead zu riskieren.

## Alternativen (verworfen)

- **Horizont von 20–60 Tagen (klassischer Momentum-Zeitraum)** —
  verworfen für Phase 6: liegt außerhalb der Projektvorgabe (1–5
  Handelstage) und würde bei ~500 Handelstagen Historie nur wenige
  Dutzend nicht-überlappende Rebalancing-Zyklen für den Backtest
  übriglassen — zu wenig, um Zufall von Signal zu unterscheiden.
- **3-Klassen-/neutrale-Zone-Label wie ADR-0005** — verworfen:
  Ranking ist immer wohldefiniert, eine neutrale Zone würde hier keine
  zusätzliche Information liefern, nur die Anzahl handelbarer Tage ohne
  Grund reduzieren.
- **Nicht-symmetrische Datenlücken pro Symbol einzeln behandeln (statt
  gemeinsamer Kalender)** — verworfen: ein Ranking unter 8 Symbolen ist
  an Tagen mit fehlenden Symbolen nicht mehr eindeutig "unter denselben
  8" — der gemeinsame Kalender ist die einzige Variante, die das
  Ranking an jedem verwendeten Tag über exakt denselben Korb definiert.
  Bekannte Einschränkung: fällt ein Symbol dauerhaft aus dem Kalender
  (z. B. Delisting), würden ALLE 8 Symbole ab diesem Punkt keine
  gemeinsamen Tage mehr haben — für Phase 6 kein Problem (Datenlage
  zeigt 0 fehlende reale Bars über alle 8 Symbole, siehe
  `data/raw/manifest.json`), aber ein dokumentierter struktureller
  Risikofall für spätere, größere Symbol-Universen.
- **Mehr als 2 Cross-Sektional-Features (z. B. auch Rang von
  `return_5d`, `volatility_20`)** — verworfen für Phase 6: das
  Feature-Set soll klein bleiben (Projektvorgabe, wie ADR-0005); der
  20-Tage-Momentum-Rang ist der am besten literaturgestützte
  Cross-Sektional-Faktor und wird zuerst sauber getestet, bevor weitere
  Cross-Sektional-Varianten hinzukommen.

## Konsequenzen

- `workers/cross_sectional_features.py` konsumiert `bars_by_symbol:
  dict[str, list[MarketBar]]` (mind. 2 Symbole) statt eines einzelnen
  Symbols wie `workers/feature_engineering.py` — beide Worker
  koexistieren, keiner ersetzt den anderen.
- `workers/cross_sectional_model_training.py` (siehe separates,
  analoges Vorgehen zu ADR-0006) trainiert einen **gepoolten** Klassifikator
  über alle Symbol-Tag-Zeilen gemeinsam, nicht einen Klassifikator pro
  Symbol — Konsequenz aus dem Ranking-Ansatz, der die Symbole
  gegeneinander bewertet, nicht isoliert.
- `workers/cross_sectional_backtest_runner.py` (ADR-0010) verlangt
  dieselbe Common-Dates-Ausrichtung wie dieser Worker, damit
  Signal-Zeitstempel garantiert zu vorhandenen Bars in **allen** 8
  Symbolen passen.
