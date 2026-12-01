# ADR-0006: Walk-Forward-Validierung, Baselines und Kosten-Accounting für `model_training`

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung
  im Rahmen der Projektvorgaben für Phase 4; keine Eskalation nötig.

## Kontext

`workers/model_training.py` konsumiert `core.models.domain.FeatureRow`
(Output von `workers/feature_engineering.py`, ADR-0005) und trainiert
XGBoost/LightGBM-Klassifikatoren. Simon hat für Phase 4 verbindlich
vorgegeben:

1. Bewertung **nur** out-of-sample, walk-forward. Die In-sample-Metrik
   wird geloggt, zählt aber nie als Erfolg. Report zeigt beide
   nebeneinander.
2. Transaktionskosten (10 bps Kommission + 5 bps Slippage, ADR-0003)
   sind in **jeder** Performance-Zahl drin — keine kostenlose Metrik.
3. **Baseline zuerst.** Ein Modell, das die Baseline nicht schlägt, ist
   wertlos, und der Report muss das ehrlich zeigen.
4. Ein guter In-sample-Wert wird mit Misstrauen behandelt, nicht mit
   Stolz — die Overfitting-Lücke muss sichtbar sein.

Zusätzlich gilt strukturell aus Phase 1: `core.broker_sim`/
`core.portfolio` unterstützen **nur Long**-Positionen (ADR
Phase 1, `Position.quantity >= 0`) — es gibt keinen Leerverkaufs-
Codepfad. Jede Strategie-Metrik in Phase 4 muss mit dieser Einschränkung
konsistent sein, sonst würde sie eine Handelsstrategie bewerten, die
mit dem tatsächlichen Broker-Simulator gar nicht ausführbar wäre.

## Entscheidung

### 1. Walk-Forward via `sklearn.model_selection.TimeSeriesSplit`

Nur `FeatureRow`s mit `label is not None` (siehe ADR-0005: neutrale
Zone und Serienende sind bereits herausgefiltert) gehen in Training/
Evaluation ein, in der von `feature_engineering` garantierten
chronologischen Reihenfolge. `TimeSeriesSplit(n_splits=n_splits)`
erzeugt `n_splits` **expandierende** Trainingsfenster mit jeweils
direkt anschließendem, nicht überlappendem Testfenster — kein
Shuffling, kein zufälliges Train/Test-Split (das würde bei
autokorrelierten Finanz-Features Zukunftsdaten ins Training
durchsickern lassen). Neue direkte Abhängigkeit: `scikit-learn`
(ausschließlich für `TimeSeriesSplit` und Standard-Klassifikations-
metriken — kein Ersatz für XGBoost/LightGBM als Modell selbst).

Für jeden Fold werden **beide** Metrik-Sets berechnet und **beide**
im Output nebeneinander gemeldet: In-sample (Trainingsfenster) und
Out-of-sample (Testfenster). `ModelTrainingOutput.oos_aggregate`
(über alle Testfenster verkettet) ist die einzige Zahl, die als
"Erfolg" zählt — `beats_always_long_baseline`/`beats_random_baseline`
werden ausschließlich daraus abgeleitet, nie aus In-sample-Werten.

### 2. Long-only Strategie-Accounting

Da Phase 1 keinen Short-Pfad kennt, übersetzt sich eine Klassifikation
in eine Handelsentscheidung so:

- **Vorhersage `1` ("steigt")** → Long-Position eröffnen, `horizon_bars`
  halten, schließen. Netto-Return = `forward_return - cost_frac`
  (`cost_frac = cost_bps_round_trip / 10000`, Default `30.0` bps ==
  derselbe Round-Trip-Wert wie die neutrale Zone in ADR-0005, aus den
  Phase-1-Kosten von ADR-0003 abgeleitet).
- **Vorhersage `0` ("fällt")** → keine Position (Cash halten). Netto-
  Return = 0, keine Kosten. Das ist keine Vereinfachung, sondern die
  einzige mit `core.broker_sim` konsistente Interpretation.

Ein `FeatureRow` mit Vorhersage `1` zählt als "Trade" (`n_trades`),
eine Vorhersage `0` nicht. `hit_rate` ist der Anteil profitabler
Trades **nach** Kosten (nicht die rohe Trefferquote vor Kosten) —
konsistent mit Projektvorgabe #2 oben.

### 3. Zwei Baselines, aus denselben OOS-Testfenstern berechnet

Damit der Vergleich fair ist, laufen beide Baselines über exakt
dieselben Testfenster (gleiche Zeilen, gleiche Kosten) wie das Modell:

- **`baseline_always_long`**: sagt für jede Zeile `1` voraus (immer
  Long, nie Cash). Zeigt, ob das Modell überhaupt einen Mehrwert
  gegenüber "kaufen und die volle Historie durchhalten" bietet.
- **`baseline_random`**: sagt mit `p=0.5` und festem Seed
  (`np.random.default_rng(random_seed)`, Default-Seed `42`,
  deterministisch reproduzierbar) `1`/`0` voraus. Zeigt, ob das Modell
  besser ist als Münzwurf.

Beide werden **vor** den Modell-Metriken im Output-Schema und im
finalen Report aufgeführt ("Baseline zuerst", Projektvorgabe #3).
`beats_always_long_baseline`/`beats_random_baseline` sind explizite
`bool`-Felder, berechnet über `oos_aggregate.cumulative_net_return`
vs. der jeweiligen Baseline — kein interpretationsbedürftiger Text,
sondern ein verifizierbares Boolean im Output-Contract.

### 4. Overfitting-Lücke ist ein Pflichtfeld, kein Nebenprodukt

`overfitting_gap_accuracy` und `overfitting_gap_return` (jeweils
`in_sample_aggregate - oos_aggregate`) sind eigene Output-Felder, kein
Text im Log. Ein großer, positiver Gap (In-sample deutlich besser als
OOS) ist der zentrale Signal, dass ein "guter" In-sample-Wert **nicht**
gefeiert werden darf (Projektvorgabe #4).

`in_sample_aggregate` ist bewusst **nicht** eine Verkettung der
In-sample-Metriken über alle Folds — die Trainingsfenster sind
expandierend und überlappen sich (jede Zeile taucht in mehreren Folds
im Trainingsfenster auf), eine Verkettung würde Zeilen mehrfach zählen
und die Metrik verzerren. Stattdessen ist `in_sample_aggregate` exakt
`folds[-1].in_sample` — die In-sample-Güte des letzten (größten)
Trainingsfensters, der beste Näherungswert für "wie gut passt sich das
Modell an die Daten an, mit denen auch das final gespeicherte Modell
trainiert wurde". `oos_aggregate` dagegen **ist** eine echte
Verkettung, weil `TimeSeriesSplit`-Testfenster garantiert disjunkt
sind (keine Zeile in mehr als einem Testfenster).

### 5. Determinismus

- `random_seed` (Default `42`) steuert `baseline_random` UND wird als
  `random_state`/`seed`-Hyperparameter an XGBoost/LightGBM
  durchgereicht.
- Hyperparameter sind bewusst konservative Defaults (`n_estimators=200`,
  `max_depth=3`, `learning_rate=0.05`), **nicht** getunt. Hyperparameter-
  Suche ist explizit auf eine spätere Phase verschoben: Tuning auf einer
  ohnehin knappen Out-of-sample-Fläche (wenige Walk-Forward-Fenster bei
  ~2 Jahren Historie) würde selbst zu einer Form von Overfitting, nur
  eine Ebene höher (Hyperparameter statt Modellgewichte). Das
  widerspräche direkt der Projektleitlinie, In-sample-Verbesserungen mit
  Misstrauen zu behandeln.
- Bekannte Einschränkung: exakte Bit-für-Bit-Reproduzierbarkeit von
  XGBoost/LightGBM über verschiedene Maschinen/Threading-Konfigurationen
  hinweg ist auch mit festem Seed keine 100%ige Garantie (bekanntes
  Verhalten beider Bibliotheken bei Multi-Threading-Histogrammen). Für
  denselben Rechner/dieselbe Bibliotheksversion ist es reproduzierbar
  genug für Phase 4. Eine strengere Garantie (z. B. `nthread=1`) ist
  YAGNI, solange kein konkreter Reproduzierbarkeits-Vorfall vorliegt.

### 6. Ein Worker-Aufruf trainiert genau einen Modelltyp

`ModelTrainingInput.model_type: Literal["xgboost", "lightgbm"]` — der
Worker trainiert nie beide gleichzeitig, konsistent mit dem
Contract-Muster ("Input-Schema ... Modelltyp"). Der Vergleich beider
Modelltypen (Teil der Projektvorgabe) passiert, indem der Worker zweimal
mit unterschiedlichem `model_type` aufgerufen wird — das ist
Orchestrator-Aufgabe (bzw. hier: Teil des Phase-4-Abschlussberichts),
nicht Teil des Einzel-Worker-Contracts.

### 7. Modell-Artefakt: `joblib`, Ablage unter `models/`

Trainierte Modelle werden per `joblib.dump()` unter
`models/<symbol>_<model_type>_<UTC-Zeitstempel>.joblib` gespeichert
und der Pfad im Output zurückgegeben. `.gitignore` schließt
`models/*.joblib` bereits aus (siehe bestehende Konvention) — Modelle
werden nie committet. `joblib` ist eine neue direkte Dependency (wird
transitiv bereits von `scikit-learn` mitgebracht, aber explizit
gelistet, weil `model_training.py` es direkt importiert — implizite
transitive Abhängigkeiten zu nutzen wäre fragil).

### 8. Feature-Reihenfolge ist generisch, nicht an `feature_engineering` gekoppelt

`model_training.py` importiert **nicht** `FEATURE_NAMES` aus
`workers.feature_engineering`. Stattdessen wird die Feature-Spalten-
Reihenfolge aus `sorted(rows[0].features.keys())` abgeleitet und per
Validator erzwungen, dass **alle** Zeilen exakt dieselben Keys tragen.
Das hält `model_training` als eigenständigen, wiederverwendbaren
Worker im Sinne des Contract-Prinzips — er verarbeitet jeden
`FeatureRow`-Strom, unabhängig von der konkreten Feature-Definition
aus Phase 3.

## Begründung

Siehe Kontext — jeder Punkt oben leitet sich direkt aus einer
Projektvorgabe oder einer Phase-1-Strukturgrenze (Long-only) ab. Leitlinie:
lieber eine explizite, verifizierbare Zahl (Boolean, Gap-Feld) als ein
Freitext-Report, der behauptet "das Modell ist gut".

## Alternativen (verworfen)

- **Zufälliger (nicht zeit-geordneter) Train/Test-Split** — verworfen,
  klassischer Look-ahead-Fehler bei Zeitreihen: autokorrelierte
  Features würden Trainingsdaten aus der Zukunft des Testpunkts
  enthalten.
- **Short-Signale simulieren, obwohl `core.broker_sim` sie nicht
  ausführen kann** — verworfen: eine Strategie-Metrik, die auf einem
  nicht existierenden Broker-Pfad basiert, wäre nicht "real" im Sinne
  der Projektvorgabe ("maximale ECHTE Performance").
- **Eine einzige Baseline (nur "always long")** — verworfen: ohne die
  Zufalls-Baseline bleibt unklar, ob ein Modell überhaupt mehr als
  Rauschen gelernt hat, unabhängig vom Marktregime im Testzeitraum.
- **Hyperparameter-Tuning bereits in Phase 4** — verworfen als
  verfrühtes Overfitting-Risiko auf einer kleinen OOS-Fläche (siehe
  Punkt 5). Kandidat für eine spätere, eigene ADR, sobald mehr
  Out-of-sample-Historie vorliegt.
- **Modell-Artefakt als natives XGBoost/LightGBM-Format
  (`.json`/`.txt`) statt `joblib`** — verworfen, weil `.gitignore`
  bereits `models/*.joblib` (und `*.pkl`) vorsieht, nicht aber
  `.json`/`.txt` unter `models/` — die bestehende Konvention
  respektieren spart eine `.gitignore`-Änderung und verhindert
  versehentliches Commit von Binär-/Modell-Artefakten.

## Konsequenzen

- Der Abschlussbericht für Phase 3+4 muss für **beide** Modelltypen
  (XGBoost, LightGBM) explizit zeigen: OOS-Metrik vs. beide Baselines,
  vs. In-sample (Overfitting-Gap) — keine Zahl ohne Baseline-Kontext.
- `pyproject.toml` bekommt zwei neue Dependencies: `scikit-learn`,
  `joblib`.
- Ein späterer `backtest_runner`-Worker kann `ModelTrainingOutput`
  (insb. `model_path`, `feature_names`) konsumieren, um echte
  Order-Sequenzen gegen `core.broker_sim` zu erzeugen, statt der hier
  verwendeten vereinfachten (nicht compoundierten) Trade-Buchhaltung.
- Sollte `core.broker_sim` in einer späteren Phase Leerverkauf
  unterstützen (nicht geplant, aber denkbar), muss Punkt 2 dieser ADR
  überarbeitet werden, um Vorhersage `0` als Short-Signal statt
  "keine Position" zu interpretieren.
