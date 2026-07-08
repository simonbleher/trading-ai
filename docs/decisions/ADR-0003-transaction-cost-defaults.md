# ADR-0003: Default-Annahmen für Transaktionskosten im Broker-Simulator

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung, keine CEO-Eskalation nötig

## Kontext

`core/broker_sim.py` ist die einzige Order-Ausführungsstelle im Repo
(ADR-0002) und damit auch die einzige Stelle, die entscheidet, zu
welchem Preis und mit welchen Kosten eine Order gefüllt wird. Ein
Backtest oder Paper-Trade, der zu Null-Kosten ausgeführt wird, ist
strukturell zu optimistisch: Er ignoriert Spread, Kommission und
Marktimpact, die in echtem Handel immer anfallen. Wenn diese
Annahme sich erst in einer späteren Phase (z. B. beim Vergleich
ML- vs. LLM-Trade-Entscheidung) als falsch herausstellt, sind bereits
Wochen an A/B-Daten auf einer zu optimistischen Basis gesammelt worden.

## Entscheidung

`core.broker_sim.BrokerConfig` ist konfigurierbar, aber der Default ist
**nicht null**:

- `commission_bps = 10.0` (0,10 % des Order-Nominalwerts, pro Fill)
- `slippage_bps = 5.0` (0,05 % nachteilige Preisbewegung, pro Fill)

Mechanik:

- **Slippage** wird auf den übergebenen `market_price` angewendet,
  bevor die Order gefüllt wird — Käufe füllen teurer
  (`price * (1 + slippage_bps / 10000)`), Verkäufe billiger
  (`price * (1 - slippage_bps / 10000)`). Immer nachteilig zur
  Order-Richtung, nie zufällig (Determinismus-Anforderung, siehe
  CLAUDE.md).
- **Kommission** wird auf den Fill-Nominalwert (`quantity * fill_price`)
  berechnet und fließt bei Käufen in die Kostenbasis der Position ein,
  bei Verkäufen direkt in den realisierten PnL.

Beide Werte sind bewusst konfigurierbar (`BrokerConfig(commission_bps=...,
slippage_bps=...)`), damit spätere Phasen (z. B. Backtests über
verschiedene Kostenannahmen, oder ein realistischeres,
symbolabhängiges Modell) ohne Codeänderung an `BrokerSim` möglich sind.

## Begründung

- **10 bps Kommission** entspricht ungefähr dem, was ein Privatanleger
  bei einem güngstigen bis mittelpreisigen Online-Broker für
  Aktien-/ETF-Trades realistisch zahlt (Größenordnung, kein Anspruch
  auf Broker-Genauigkeit — es gibt in Phase 1 keinen konkreten
  Referenzbroker). Wichtiger als der exakte Wert ist, dass er ungleich
  Null ist.
- **5 bps Slippage** approximiert Spread + kleinen Marktimpact für
  liquide Symbole (Large-Cap-Aktien/ETFs). Für illiquide Symbole wäre
  das zu niedrig — das ist für Phase 1 akzeptiert, da es noch keine
  Liquiditäts-/Symbolklassifizierung gibt.
- **Deterministisch statt zufällig**: Slippage als fester bps-Aufschlag
  (statt z. B. eine Zufallsverteilung um den Marktpreis) erfüllt die
  Determinismus-Anforderung aus CLAUDE.md ("gleicher Input → exakt
  gleiches Ergebnis") ohne Seed-Verwaltung. Ein realistischeres,
  zufälliges Slippage-Modell (mit festem Seed) ist eine mögliche
  spätere Erweiterung, aber YAGNI für Phase 1.

## Alternativen (verworfen)

- **Kostenlose Default-Ausführung (0 bps)** — verworfen, weil das genau
  die Lüge ist, die dieses ADR vermeiden soll: ein Backtest ohne Kosten
  sieht künstlich gut aus und diese Verzerrung würde sich unbemerkt in
  jede spätere Phase (Model-Training, LLM-Trader-A/B-Vergleich)
  fortpflanzen.
- **Zufälliges Slippage-Modell (z. B. Normalverteilung um den
  Marktpreis) als Default** — verworfen für Phase 1, weil es
  Seed-Management in jeden Testfall trägt, ohne dass aktuell ein
  konkreter Bedarf (z. B. Robustheitstests gegen Slippage-Varianz)
  besteht. Kann bei Bedarf als optionales Modell nachgerüstet werden,
  ohne den Public-Contract von `BrokerSim.execute` zu ändern.
- **Fixe Kommission pro Order (statt bps-basiert)** — verworfen, weil
  bps-basierte Kommission über unterschiedliche Order-Größen hinweg
  realistischer skaliert (eine 10-Aktien-Order und eine
  1000-Aktien-Order haben strukturell unterschiedliche
  Kommissionskosten, kein Broker berechnet beides gleich).

## Konsequenzen

- Jeder Test/Backtest, der `BrokerSim` ohne explizite `BrokerConfig`
  instanziiert, bekommt automatisch realistische (nicht-null) Kosten.
- Wer Kosten explizit ausschalten will (z. B. für einen isolierten
  Unit-Test der reinen Fill-Logik), muss das explizit über
  `BrokerConfig(commission_bps=0.0, slippage_bps=0.0)` tun — das macht
  die Abweichung vom Realismus im Testcode sichtbar statt implizit.
- Spätere Phasen können pro Symbol/Assetklasse unterschiedliche
  `BrokerConfig`-Werte einführen, ohne den bestehenden Contract zu
  brechen.
