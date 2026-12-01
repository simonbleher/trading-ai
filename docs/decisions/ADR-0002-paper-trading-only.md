# ADR-0002: Paper-Trading-only, echtes Geld strukturell ausgeschlossen

- **Status:** Accepted
- **Datum:** 2026-07-08
- **Entscheider:** Manager (Claude), bestätigt durch Projektvorgabe (reines Paper-Trading, kein echtes Geld)

## Kontext

Das System simuliert Trading-Entscheidungen und -Ausführung für
persönlichen/familiären Gebrauch. Es besteht kein Vorhaben, echtes Geld
zu bewegen oder das System zu verkaufen. Es gibt daher aktuell keine
regulatorischen/Compliance-Anforderungen. Trotzdem besteht das Risiko,
dass in einer späteren Phase versehentlich ein echter Broker-Zugang
(API-Keys, Live-Order-Endpunkt) eingebaut wird — z. B. durch
Copy-Paste aus einer Trading-Library, die standardmäßig live handelt,
oder durch eine Konfiguration, die aus Versehen auf "live" statt
"paper" steht.

## Entscheidung

Das System ist **strukturell** auf Paper-Trading beschränkt:

1. `core/broker_sim.py` ist die **einzige** Stelle im Code, die Orders
   "ausführt". Es gibt keinen zweiten Order-Ausführungspfad.
2. Es existiert kein Code, der eine Verbindung zu einem echten
   Broker-Order-Endpunkt herstellt. Marktdaten-Ingestion (lesend) ist
   erlaubt, Order-Ausführung (schreibend) nur gegen den Simulator.
3. `TRADING_MODE` in `.env` / `.env.example` ist fest auf `paper`
   dokumentiert. Es gibt aktuell keinen `live`-Modus im Code — dieser
   wird nicht "unterstützt und deaktiviert", sondern **existiert
   schlicht nicht**. Ein echter Live-Modus wäre eine bewusste,
   zukünftige strategische Entscheidung, die eine explizite
   menschliche Freigabe (Geld-Kategorie, siehe CLAUDE.md) und ein neues ADR
   erfordert.
4. Kein Modul in `workers/` oder `core/` darf Netzwerk-Requests an
   Broker-APIs zur Order-Platzierung senden. Reviews (`code_review`
   Worker, spätere Phase) prüfen das gezielt.

## Begründung

- **Sicherheit durch Struktur statt Disziplin**: Ein Flag, das man
  "vergessen" kann umzuschalten, ist ein schwächerer Schutz als die
  Abwesenheit des Codepfads selbst. Wenn es keinen Live-Order-Pfad
  gibt, kann er nicht versehentlich aktiviert werden.
- **Kein Compliance-Overhead nötig**: Da nachweislich kein Pfad zu
  echtem Geld existiert, entfällt die Notwendigkeit für
  KYC/regulatorische Prüfungen — das entspricht der Projektvorgabe.
- **Spätere Erweiterbarkeit bleibt möglich, aber bewusst**: Sollte
  irgendwann echtes Geld gewünscht sein, ist das eine strategische
  Entscheidung (Eskalation Kategorie "Geld" + "strategische
  Richtung"), kein stiller Config-Change.

## Alternativen (verworfen)

- **Feature-Flag `TRADING_MODE=live` im Code vorbereiten, aber
  deaktiviert lassen** — verworfen, weil totes Code für einen
  Live-Pfad genau das Risiko schafft, das vermieden werden soll (wird
  irgendwann aus Versehen aktiviert oder kopiert).
- **Compliance-Scaffolding früh mitbauen** — verworfen, weil aktuell
  nicht gebraucht (kein echtes Geld, kein Verkauf) und unnötige
  Komplexität für ein privates Projekt wäre.

## Konsequenzen

- Jeder neue Worker/jedes neue Modul, das mit "Order", "Execution" oder
  "Broker" zu tun hat, muss gegen `core/broker_sim.py` gehen — nie
  gegen eine externe Order-API.
- Ein zukünftiger Wunsch nach echtem Geld erfordert ein neues ADR plus
  explizite menschliche Freigabe, nicht nur einen Config-Wechsel.
- Reviews sollten routinemäßig nach Broker-API-Imports/Requests suchen,
  die nicht über `broker_sim.py` laufen.
