"""Task-Queue für den Orchestrator.

Contract:
    Stellt die Warteschlange offener Aufträge bereit, die der Manager
    (`orchestrator.manager`) abarbeitet. Jeder Task in der Queue ist
    ein schema-validiertes Objekt (pydantic), das mindestens enthält:

    - `task_type`: welcher Worker zuständig ist (z. B. "data_pipeline")
    - `payload`: der validierte Input für diesen Worker
    - `priority` / `created_at`: für Reihenfolge-Entscheidungen

    Die Queue selbst trifft keine inhaltlichen Entscheidungen — sie
    ist reine Datenhaltung/Ordering. Alle Entscheidungslogik lebt im
    Manager.

Nicht Teil von Phase 0: konkretes Backend (in-memory, Datei- oder
DB-gestützt). Wird mit Phase 1/2 anhand des tatsächlichen Durchsatzes
entschieden.
"""
