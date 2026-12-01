# ADR-0004: Marktdaten-Quelle hinter Adapter-Interface, sichtbare Lücken statt stillem Auffüllen

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung,
  keine Eskalation nötig. (Die Wahl der Quelle selbst — yfinance,
  1h-Intervall — war bereits eine Projektentscheidung; wie diese Quelle im
  Code gekapselt wird, ist reine Architektur.)

## Kontext

`workers/data_pipeline.py` ist der erste Worker, der externe
Marktdaten lädt (lesend, siehe ADR-0002 — kein Order-Ausführungspfad).
Als Quelle ist yfinance gesetzt (Projektvorgabe, kostenlos, 1h-Intraday).
yfinance hat dabei zwei praktische Eigenheiten, die die Architektur
beeinflussen:

1. Die kostenlose Yahoo-Finance-API liefert 1h-Intraday-Daten nur ca.
   730 Tage in die Vergangenheit — eine empirisch bekannte, aber nicht
   offiziell dokumentierte oder vertraglich zugesicherte Grenze. Sie
   kann sich ändern, und mit wachsender Projektlaufzeit oder größerem
   Historienbedarf ist ein Wechsel auf einen bezahlten
   Intraday-Anbieter (z. B. Polygon.io, Alpaca, IEX Cloud) nicht
   hypothetisch, sondern wahrscheinlich.
2. yfinance liefert lückenhafte 1h-Bars: Marktschluss, Wochenenden,
   Feiertage und gelegentlich einzelne fehlende Bars führen zu
   Zeitreihen mit Löchern. Simon hat vorgegeben, dass diese Lücken
   sichtbar bleiben müssen — kein stilles Auffüllen, weil das
   Backtest-Ergebnisse verfälschen würde, ohne dass es jemand bemerkt.

Beide Punkte müssen entschieden werden, bevor `workers/data_pipeline.py`
über den `NotImplementedError`-Stand aus Phase 0 hinausgeht.

## Entscheidung

1. **DataSource-Adapter-Interface.** `workers/data_sources/base.py`
   definiert eine abstrakte Basisklasse `DataSource` mit einer Methode
   `fetch(symbol, start, end, interval) -> pandas.DataFrame`. Rückgabe:
   OHLCV-Spalten (lowercase), tz-aware UTC-Index, **keine** Validierung
   oder Bereinigung — das bleibt Aufgabe von `workers/data_pipeline.py`.
   `workers/data_sources/yfinance_source.py:YFinanceDataSource` ist die
   erste (und bisher einzige) Implementierung.
   `workers/data_pipeline.py` hängt nur vom Interface ab, nicht von
   yfinance direkt: `run(payload, source: DataSource | None = None)`
   mit `YFinanceDataSource()` als Default (Dependency Injection).
2. **730-Tage-Grenze wird explizit geprüft.** `YFinanceDataSource.fetch()`
   prüft vor jedem Abruf, ob `start` mehr als ca. 730 Tage vor "jetzt"
   liegt, und wirft in dem Fall eine laute `DataSourceError` (mit
   Erklärung und Verweis auf dieses ADR) — statt still eine leere oder
   unvollständige Antwort zurückzugeben.
3. **Lücken sichtbar, nicht versteckt:**
   - a) Enthält eine von der Quelle zurückgegebene Zeile NaN-Werte in
     OHLC, entsteht daraus in `core/models/domain.py` ein explizites
     `MarketBar` mit `is_gap=True` und allen OHLCV-Feldern auf `None`.
     Das pydantic-Modell erzwingt strukturell: `is_gap=False` verlangt
     alle OHLCV-Werte gesetzt (sonst `ValidationError`), `is_gap=True`
     verbietet gesetzte OHLCV-Werte — kein "halb Lücke, halb erfundener
     Wert" ist konstruierbar.
   - b) `workers/data_pipeline.py` erkennt zusätzlich größere
     zeitliche Sprünge zwischen zwei aufeinanderfolgenden echten Bars
     je Symbol (Differenz > 1 Intervall) und meldet sie als
     `DataGap`-Einträge (`core/models/domain.py`) in
     `DataPipelineOutput.gaps` — mit `after`, `before` und
     `missing_intervals` (grobe Schätzung).
   - Duplikate (gleicher Symbol + Timestamp) werden dedupliziert
     (erstes Vorkommen bleibt erhalten), chronologische Sortierung wird
     erzwungen. Das sind reine Normalisierungsschritte — keine
     Erfindung oder Veränderung von Werten, nur Bereinigung von
     Reihenfolge/Redundanz.

## Begründung

- **Adapter-Interface ist kein YAGNI-Verstoß, weil der Wechselbedarf
  konkret absehbar ist.** Mehr Abstraktion als für eine einzelne Quelle
  nötig wäre, ist normalerweise Overengineering — hier ist die
  730-Tage-Grenze aber eine reale, absehbare Zwangsbedingung, kein
  spekulatives "vielleicht brauchen wir das mal". Mit dem
  Adapter-Interface ist ein Quellenwechsel ein neuer Adapter
  (`workers/data_sources/<neue_quelle>.py`), ohne Änderung an
  `data_pipeline.py`, `core/models/domain.py` oder downstream Workern
  (`feature_engineering`, `backtest_runner`).
- **Laute Fehler statt stiller Degradation an der 730-Tage-Grenze.**
  Ein stiller Leer-Return würde später (z. B. in `backtest_runner`)
  fehlinterpretiert werden können als "keine Daten in diesem Zeitraum
  vorhanden" statt korrekt als "Datenquelle kann das strukturell nicht
  liefern". Der Unterschied ist entscheidungsrelevant: Ersteres legt
  nahe, dass das Symbol in dem Zeitraum nicht existierte; Zweiteres ist
  eine reine Werkzeug-Limitierung.
- **Explizite `is_gap`-Bars statt stillem Drop oder Fill.** Ein
  stiller Drop verändert die Zeilenanzahl unbemerkt; ein stiller Fill
  (Forward-Fill/Interpolation) erfindet Marktdaten, die nie existiert
  haben — beides ist mit der Projektvorgabe ("Lücken sichtbar, nicht
  versteckt") unvereinbar und würde die Determinismus-/
  Nachvollziehbarkeitsanforderung aus CLAUDE.md unterlaufen, sobald
  `backtest_runner` auf diesen Daten aufsetzt.
- **Bekannte Einschränkung, bewusst akzeptiert für Phase 2:** Die
  Lücken-Erkennung ist nicht börsenkalender-bewusst — sie unterscheidet
  nicht zwischen "Markt regulär geschlossen" (Wochenende, Feiertag —
  erwartet, harmlos) und "Datenqualitätsproblem" (Yahoo hat einen Bar
  vergessen — potenziell relevant). Eine echte
  Trading-Calendar-Integration wäre für Phase 2, wo noch kein Feature
  Engineering/Backtesting auf diesen Lücken aufbaut, Overengineering.
  Sobald `backtest_runner` beginnt, Lücken tatsächlich zu
  interpretieren, ist eine Verfeinerung (z. B. via
  `pandas_market_calendars`) ein naheliegender Kandidat für ein
  eigenes ADR.

## Alternativen (verworfen)

- **yfinance direkt in `data_pipeline.py` aufrufen, ohne Adapter** —
  verworfen wegen des 730-Tage-Zwangswechsel-Risikos: Ein späterer
  Anbieterwechsel würde dann `data_pipeline.py` selbst anfassen und
  potenziell in downstream Worker ausstrahlen, statt lokal auf einen
  neuen Adapter begrenzt zu bleiben.
- **Lücken durch Forward-Fill/Interpolation still auffüllen** —
  verworfen, explizit von Simon ausgeschlossen. Verfälscht die
  Zeitreihe mit erfundenen Werten und untergräbt die
  Backtest-Determinismus- und Nachvollziehbarkeitsanforderung: ein
  Backtest, der auf interpolierten Preisen läuft, testet nicht mehr
  die reale Datenlage.
- **Volle Trading-Calendar-Integration bereits jetzt einbauen** —
  verworfen als Overengineering für Phase 2 (YAGNI): Es gibt aktuell
  keinen Konsumenten, der die Feininformation "erwartete vs.
  unerwartete Lücke" tatsächlich braucht oder auswertet.

## Konsequenzen

- Ein zukünftiger Wechsel oder eine Ergänzung der Datenquelle (z. B.
  Polygon.io, Alpaca) bedeutet: neuer Adapter unter
  `workers/data_sources/`, `DataSource`-Interface implementieren,
  `source=`-Parameter in `data_pipeline.run()` setzen — kein Umbau von
  `core/models/domain.py` oder downstream Workern.
- `backtest_runner` und `feature_engineering` müssen `is_gap=True`-Bars
  und `DataPipelineOutput.gaps` explizit behandeln (z. B. überspringen,
  gesondert markieren) — sie dürfen nicht stillschweigend NaN-Werte
  wie normale Kurswerte weiterverarbeiten.
- Tests für `YFinanceDataSource` müssen sowohl den Normalfall als auch
  den 730-Tage-Grenzfall (`DataSourceError`) abdecken, bevor der Worker
  aus dem `NotImplementedError`-Zustand aus Phase 0 herausgeht.
- Eine börsenkalender-bewusste Lücken-Klassifizierung bleibt als
  offener, bewusst zurückgestellter Punkt für eine spätere Phase
  vermerkt, sobald `backtest_runner` Lücken interpretiert statt nur
  entgegenzunehmen.
