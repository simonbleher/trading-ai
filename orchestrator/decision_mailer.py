"""Decision-Mailer — Manager -> Mensch Kommunikation (Gmail-MCP, später).

Contract:
    Verschickt Decision-Mails an den Menschen, ausschließlich bei echten
    Decision Points (Geld, Recht/Compliance, strategische Richtung).
    Niemals für reine Status-Updates.

    Erwartetes Format (siehe CLAUDE.md):

        Kontext: <2-3 Saetze>
        Optionen:
          1. ...
          2. ...
        Empfehlung: <Option X> - Grund: <...>
        Default falls keine Antwort: <Option>
        Deadline: <Datum/Zeit>

    Input-Schema (spaeter, pydantic): strukturierte Decision mit
    `context`, `options`, `recommendation`, `reasoning`, `default`,
    `deadline`.
    Output: Bestaetigung des Versands (Metrik: Mail-ID/Timestamp),
    kein Freitext-Ergebnis ohne Bestaetigung.

Nicht Teil von Phase 0: Gmail-MCP-Anbindung selbst. Das folgt, sobald
der Manager echte Decision Points produziert.
"""
