# ADR-0008: Gleichgewichtete Positionsgrößen statt 100%-Wiederanlage pro Trade

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung im
  Rahmen der CEO-Vorgabe für Phase 6; keine CEO-Eskalation nötig (reine
  Positionsgrößen-Mechanik, keine Kapital-/Risikolimit-Entscheidung im
  Sinne der Eskalationsregel aus CLAUDE.md — die Gesamtkapitalgröße
  selbst bleibt unverändert Paper-Trading-simuliert).

## Kontext

Der Phase-5-Report (`docs/reports/phase-5-oos-backtest.md`, Abschnitt 3)
hat explizit dokumentiert, dass `position_fraction=1.0`
(`BacktestRunnerInput`, ADR-0007) — volle Wiederanlage des gesamten
Cash-Bestands in jeden einzelnen Trade — dazu führt, dass Modell,
Immer-Long-Baseline und Zufalls-Baseline alle in Richtung Totalverlust
compoundieren (47–75 % Kapitalverlust über 2 Jahre), unabhängig von der
Signalqualität. Das ist kein Fehler der Simulation, sondern ein
Artefakt der Positionsgrößen-Annahme: Bei einer Trefferquote nahe 50 %
führt wiederholtes Voll-Risiko fast sicher in Richtung Ruin
(Kelly-Kriterium mit negativem/nahe-Null-Edge bei voller Einsatzgröße).

Phase 6 wechselt zusätzlich von einer Einzeltitel- zu einer
Portfolio-Strategie (Top-N von 8 Symbolen, siehe ADR-0010). Damit stellt
sich die Positionsgrößen-Frage neu und dringlicher: eine Portfolio-
Strategie, die mehrere Positionen gleichzeitig hält, braucht eine
explizite Kapitalaufteilungsregel zwischen diesen Positionen — "100 %
Wiederanlage" ist für mehrere gleichzeitige Positionen nicht einmal
mehr wohldefiniert (100 % wovon, aufgeteilt wie?).

## Entscheidung

**Gleichgewichtete Positionsgrößen (Equal Weight) statt voller
Wiederanlage:**

- Bei jedem Rebalancing-Zeitpunkt werden alle offenen Positionen
  geschlossen und die Top-N-Symbole (aus dem Cross-Sektional-Signal,
  ADR-0009/0010) neu, **gleichgewichtet** gekauft: jede der `N`
  ausgewählten Positionen bekommt exakt `1 / N` des zu diesem Zeitpunkt
  verfügbaren Cash-Bestands zugewiesen (`N` = Anzahl tatsächlich an
  diesem Tag ausgewählter Symbole, typischerweise `top_n`).
- Die Kapitalaufteilung wird **vor** der ersten Kauforder für diesen
  Rebalancing-Zeitpunkt fixiert (`budget_per_symbol = cash *
  position_fraction / n_selected`), nicht sequentiell aus dem jeweils
  verbleibenden Cash nach vorherigen Käufen neu berechnet — sonst würde
  das zuletzt gekaufte Symbol systematisch eine kleinere Position
  bekommen als das zuerst gekaufte, ein reines Bearbeitungsreihenfolge-
  Artefakt ohne ökonomische Bedeutung.
- `position_fraction` (Default `1.0`, wie in ADR-0007 aus Konsistenzgründen
  beibehalten) bleibt konfigurierbar, um bei Bedarf einen Cash-Puffer
  vorzuhalten (z. B. `0.98`, um Rundungs-Rejections über mehrere
  gleichzeitige Orders zu vermeiden — analog zum
  `_QUANTITY_SAFETY_FACTOR` aus ADR-0007, hier zusätzlich pro Order
  angewendet, siehe ADR-0010).

Dies ersetzt **für die Phase-6-Portfolio-Strategie** die 100%-
Wiederanlage-pro-Einzeltrade-Logik aus ADR-0007. Der bestehende
Einzeltitel-`backtest_runner` (ADR-0007, `workers/backtest_runner.py`)
bleibt unverändert bestehen (weiterhin getestet, weiterhin mit
`position_fraction=1.0`-Default) — er wird in Phase 6 schlicht nicht
mehr für den zentralen Report verwendet, weil die Strategie selbst auf
ein Portfolio umgestellt wird (siehe ADR-0010). Der neue
`workers/cross_sectional_backtest_runner.py` implementiert die
gleichgewichtete Zuteilung als integralen Bestandteil seiner
Rebalancing-Logik.

## Begründung

- **Equal Weight ist die naheliegendste, am wenigsten willkürliche
  Diversifikationsregel** für ein Top-N-Ranking: das Ranking selbst
  trifft bereits die Auswahlentscheidung (welche Titel), Equal Weight
  vermeidet eine zusätzliche, unbegründete Gewichtungsentscheidung
  (z. B. nach Rang, nach Volatilität) on top. Jede kompliziertere
  Gewichtung (Risk Parity, Rang-gewichtet) wäre für Phase 6 eine weitere
  Stellschraube, an der gedreht werden könnte, ohne dass die
  Kernhypothese (trägt Cross-Sektional-Ranking ein Signal?) davon
  abhängt — YAGNI, bis Equal Weight sich als das limitierende Element
  erweist.
- **Löst das Compounding-Ruin-Problem aus Phase 5 strukturell:** Bei
  `top_n=3` von 8 Symbolen bindet ein einzelner Trade nur noch
  `~1/3` statt `100 %` des Kapitals — der Effekt eines einzelnen
  Fehltrades auf die Gesamt-Equity ist dadurch von vornherein begrenzt,
  unabhängig davon, ob das Signal am Ende trägt oder nicht. Das macht
  Rendite-/Drawdown-Zahlen aus Phase 6 zum ersten Mal als
  Portfolio-Kennzahl interpretierbar, statt von reinem
  Konzentrationsrisiko dominiert zu werden.
- **Feste Vorab-Zuteilung (statt sequentiell verbrauchtem Cash)**
  verhindert eine Verzerrung durch Ausführungsreihenfolge — wichtig für
  Determinismus (CLAUDE.md) und Vergleichbarkeit zwischen Modell- und
  Baseline-Läufen, die dieselbe Rebalancing-Maschinerie mit
  unterschiedlichen Signal-Sets durchlaufen (ADR-0010).

## Alternativen (verworfen)

- **`position_fraction` einfach auf einen festen Bruchteil wie 10 %
  reduzieren, Einzeltitel-Engine (ADR-0007) unverändert weiternutzen**
  — verworfen: das war die im Phase-5-Report skizzierte Minimal-Option,
  löst aber nicht das eigentliche Problem von Phase 6 (mehrere
  gleichzeitige Positionen brauchen eine Aufteilungsregel, nicht nur
  einen kleineren Anteil pro sequentiellem Einzeltrade) und würde die
  Cross-Sektional-Strategie nicht abbilden können.
- **Kelly-Kriterium / Risk-Parity-Gewichtung** — verworfen als
  verfrühte Komplexität: setzt eine verlässliche Edge-/Volatilitäts-
  schätzung voraus, die es für ein noch unbewiesenes Signal nicht gibt.
  Erst relevant, falls Equal Weight ein echtes Signal zeigt und
  Kapitaleffizienz zum limitierenden Faktor wird.
- **Sequentielle Cash-Verwendung (erstes Symbol bekommt vollen
  Rest-Cash-Anteil, letztes bekommt Restbetrag)** — verworfen, siehe
  Begründung oben: reines Reihenfolge-Artefakt ohne ökonomische
  Rechtfertigung.

## Konsequenzen

- `workers/cross_sectional_backtest_runner.py` (ADR-0010) implementiert
  die Zuteilungsregel aus diesem ADR direkt in seiner Rebalancing-
  Schleife — sie ist kein separates, wiederverwendbares Modul, weil sie
  eng an die Rebalancing-Zeitpunkte der Cross-Sektional-Strategie
  gekoppelt ist.
- `workers/backtest_runner.py` (Phase 5, Einzeltitel) bleibt
  unverändert und weiterhin gültig für zukünftige Einzeltitel-
  Anwendungsfälle — dieses ADR beschreibt keine Breaking Change an
  seinem Contract.
- Sollte eine spätere Phase eine andere Gewichtungsregel brauchen
  (z. B. volatilitätsgewichtet), ist das eine lokale Änderung an der
  Budget-Berechnung in `cross_sectional_backtest_runner.py`, kein
  Umbau von `core.broker_sim`/`core.portfolio`.
