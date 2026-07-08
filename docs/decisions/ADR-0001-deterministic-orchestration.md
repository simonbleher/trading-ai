# ADR-0001: Deterministische Orchestrierung statt autonomer Agent-Konversation

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude) — technische Architekturentscheidung, keine CEO-Eskalation nötig

## Kontext

Bei Multi-Agent-Systemen gibt es grundsätzlich zwei Architekturmuster:

1. **Autonome Agent-Konversation**: Mehrere LLM-Agenten kommunizieren in
   Freitext miteinander (z. B. "Agent A schlägt Agent B etwas vor, B
   antwortet, A reagiert..."), der Kontrollfluss ergibt sich aus dem
   Dialog selbst.
2. **Deterministische Orchestrierung**: Ein Python-Programm steuert den
   Ablauf explizit. LLM-Calls sind einzelne, klar abgegrenzte
   Funktionsaufrufe mit festem Input und Output an vordefinierten
   Stellen im Kontrollfluss.

Für ein Trading-System, dessen Outputs (Signale, Orders, Risiko-Metriken)
nachvollziehbar, reproduzierbar und testbar sein müssen, ist die Wahl
zwischen diesen beiden Mustern grundlegend.

## Entscheidung

Wir bauen **deterministische Python-Orchestrierung**. Der Kontrollfluss
lebt vollständig in Python (Orchestrator/Manager ruft Worker mit
definierten Contracts auf). LLM-Calls sind Funktionsaufrufe an klar
definierten Knoten (z. B. "generiere Feature-Vorschlag aus diesen
Daten", "bewerte dieses Trade-Signal") — nie ein freier Dialog zwischen
Agenten, der den Ablauf selbst bestimmt.

## Begründung

- **Reproduzierbarkeit**: Ein deterministischer Kontrollfluss lässt sich
  exakt nachvollziehen und debuggen. Ein Freitext-Dialog zwischen
  Agenten ist bei jedem Lauf potenziell anders, selbst bei gleichem
  Input.
- **Testbarkeit**: Jeder Worker-Aufruf hat festes Input/Output-Schema
  und kann isoliert getestet werden (siehe
  [Worker-Contract](../agents/worker-contract.md)). Ein Freitext-Dialog
  lässt sich nicht sinnvoll unit-testen.
- **Verifizierbarkeit**: Trading-Entscheidungen müssen im Nachhinein
  erklärbar sein ("warum wurde dieser Trade ausgeführt?"). Bei
  deterministischer Orchestrierung ist der Pfad durch den Code exakt
  bekannt. Bei autonomer Agent-Konversation verschwimmt Verantwortung
  im Dialogverlauf.
- **Kostenkontrolle**: LLM-Calls nur an definierten Knoten zu erlauben
  begrenzt Tokenverbrauch vorhersehbar, statt dass Agenten beliebig oft
  "miteinander reden".
- **A/B-Vergleichbarkeit**: Das geplante A/B-Logging (ML-Signal vs.
  LLM-Entscheidung) setzt voraus, dass beide Pfade an derselben,
  eindeutig definierten Stelle im Kontrollfluss erzeugt werden. Das
  funktioniert nur mit explizitem Python-Kontrollfluss.

## Alternativen (verworfen)

- **Freitext-Multi-Agent-Dialog** (z. B. via Agent-Frameworks, die
  Agenten direkt miteinander chatten lassen) — verworfen, weil nicht
  reproduzierbar, nicht isoliert testbar und schwer prüfbar für ein
  System, das reale (wenn auch simulierte) Handelsentscheidungen trifft.
- **Hybrid mit Agent-zu-Agent-Handoff ohne Schema** — verworfen, weil es
  die Verifizierbarkeits-Anforderung ("Output ist immer Metrik, Schema
  oder Testergebnis") unterläuft, sobald ein Agent unstrukturierten
  Text an einen anderen weiterreicht.

## Konsequenzen

- Jeder neue Worker muss ein pydantic-Schema für Input und Output
  mitbringen, bevor er in den Orchestrator eingebunden wird.
- Der Orchestrator (`orchestrator/manager.py`) bleibt die einzige Stelle,
  die Kontrollfluss-Entscheidungen trifft (welcher Worker wann läuft).
- Zukünftige Erweiterungen (z. B. Split in Research-/Ops-Manager) müssen
  dieses Prinzip beibehalten: mehrere Manager sind erlaubt, aber jeder
  bleibt deterministischer Python-Code, kein Freitext-Agent-Dialog.
