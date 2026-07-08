# Worker-Contract

Jeder Worker in `workers/` ist eine **stateless** Funktion: fester,
schema-validierter Input rein, fester, schema-validierter Output raus.
Kein Worker hält Zustand zwischen Aufrufen, kein Worker ruft einen
anderen Worker direkt auf — jede Kommunikation läuft über den
Orchestrator (`orchestrator/manager.py`).

## Die drei Pflichtteile eines Contracts

1. **Input-Schema** — pydantic `BaseModel`. Definiert exakt, was der
   Worker zum Arbeiten braucht. Keine impliziten Annahmen über globalen
   Zustand, Dateisystem-Pfade außerhalb des Inputs, oder Umgebung.
2. **Output-Schema** — pydantic `BaseModel`. Definiert exakt, was der
   Worker zurückgibt. Muss immer verifizierbar sein:
   - eine **Metrik** (z. B. Sharpe Ratio, Accuracy, Backtest-PnL), oder
   - **schema-validiertes JSON** (z. B. eine Liste von Features, ein
     Signal-Objekt), oder
   - ein **Testergebnis** (z. B. "Backtest lief durch, N Trades, Fehler:
     keine").

   Ein Worker darf **niemals** ungeprüften LLM-Freitext als Output
   zurückgeben, der direkt weiterverwendet wird. Wenn ein Worker intern
   ein LLM nutzt, muss dessen Output geparst und gegen das Output-Schema
   validiert werden, bevor er zurückgegeben wird.
3. **Validierungsregeln** — zusätzlich zu pydantic-Typ-Constraints:
   Domänenregeln (z. B. "Confidence muss zwischen 0 und 1 liegen",
   "Backtest-Zeitraum darf nicht in der Zukunft liegen"). Über
   `@field_validator` / `@model_validator` in pydantic ausgedrückt, nicht
   als Kommentar oder Doku ohne Durchsetzung.

## Vorlage

```python
from datetime import datetime
from pydantic import BaseModel, Field, field_validator


class ExampleWorkerInput(BaseModel):
    """Input-Contract für ExampleWorker."""

    symbol: str
    as_of: datetime
    lookback_days: int = Field(gt=0, le=3650)

    @field_validator("symbol")
    @classmethod
    def symbol_must_be_uppercase(cls, v: str) -> str:
        if v != v.upper():
            raise ValueError("symbol must be uppercase")
        return v


class ExampleWorkerOutput(BaseModel):
    """Output-Contract für ExampleWorker. Immer verifizierbar."""

    symbol: str
    signal: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    generated_at: datetime


def run(payload: ExampleWorkerInput) -> ExampleWorkerOutput:
    """Reine Funktion: validierter Input -> validierter Output.

    Wirft pydantic.ValidationError, wenn der Output das Schema nicht
    erfüllt. Der Orchestrator fängt das ab und behandelt es als
    fehlgeschlagenen Worker-Aufruf, nicht als stillen Fehler.
    """
    raise NotImplementedError
```

## Regeln für den Orchestrator im Umgang mit Worker-Outputs

- Der Manager validiert **immer** gegen das Output-Schema, bevor ein
  Ergebnis aggregiert oder weiterverwendet wird.
- Schlägt Validierung fehl, gilt der Worker-Aufruf als fehlgeschlagen —
  es gibt keinen "best effort"-Fallback auf ungeprüften Text.
- Worker-Ergebnisse werden geloggt (Input, Output, Zeitstempel), damit
  Entscheidungen im Nachhinein nachvollziehbar sind — besonders wichtig
  für den A/B-Vergleich ML- vs. LLM-Trade-Entscheidung.

## Naming-Konvention

- Datei: `workers/<name>.py`
- Input-Klasse: `<Name>Input`
- Output-Klasse: `<Name>Output`
- Einstiegsfunktion: `run(payload: <Name>Input) -> <Name>Output`

Diese Konvention erlaubt dem Orchestrator, Worker generisch zu laden
und aufzurufen, ohne Sonderfälle pro Worker.
