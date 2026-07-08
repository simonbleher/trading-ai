"""Worker: model_training.

Contract (siehe docs/agents/worker-contract.md):
    Input-Schema (pydantic, spaeter): Referenz auf Feature-Matrix,
        Modelltyp (XGBoost/LightGBM), Hyperparameter, Train/Val-Split.
    Output-Schema (pydantic, spaeter): Modell-Referenz/Pfad +
        Trainings-Metriken (z. B. Accuracy, AUC, Feature-Importances).
    Validierung: Val-Metriken vorhanden und in plausiblem Bereich,
        kein Datenleck zwischen Train- und Val-Zeitraum.

    Aufgabe: deterministisches Training von XGBoost/LightGBM-Modellen
    auf den von feature_engineering bereitgestellten Daten. Kein LLM
    beteiligt.

Nicht Teil von Phase 0: konkrete Trainingslogik/Implementierung.
"""


def run(payload):
    """Stateless Entry Point: validierter Input -> validierter Output."""
    raise NotImplementedError
