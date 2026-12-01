"""Orchestrator/Manager — Orchestrator-Rolle (Claude Opus).

Contract:
    Der Manager ist die einzige Komponente, die Kontrollfluss-
    Entscheidungen trifft. Er:

    1. liest offene Aufträge aus `orchestrator.task_queue`,
    2. beauftragt Worker aus `workers/` mit validiertem Input
       (siehe docs/agents/worker-contract.md),
    3. validiert jeden Worker-Output gegen dessen Output-Schema,
       bevor er ihn aggregiert oder weiterverwendet,
    4. entscheidet nach fester Eskalationsregel, ob ein Ergebnis
       menschliches Urteil braucht (Geld, Recht/Compliance, strategische
       Richtung) und verschickt in diesem Fall über
       `orchestrator.decision_mailer` eine Decision-Mail,
    5. trifft alle anderen (technischen/architektonischen)
       Entscheidungen eigenständig und dokumentiert sie als ADR
       unter docs/decisions/.

    Der Manager ruft niemals einen Worker auf, dessen Output nicht
    verifizierbar ist (Metrik, schema-validiertes JSON oder
    Testergebnis). Ungeprüfter LLM-Freitext wird nie aggregiert.

Nicht Teil von Phase 0: konkrete Implementierung von Dispatch-Logik,
Retry-Verhalten oder Worker-Discovery. Das folgt mit den ersten
echten Workern.
"""
