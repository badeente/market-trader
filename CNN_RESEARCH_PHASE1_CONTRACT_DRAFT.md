# Phase-1-Vertrag — ENTWURF-Vervollständigung (Vorschläge, nicht eingefroren)

Stand: 27. Dezember 2026. **Dies ist ein Entwurf zur Review durch Andreas — kein
eingefrorener Vertrag, kein Implementierungs- oder Trainingsauftrag.** Die
Bestandsregeln in [CNN_RESEARCH_PHASE1_CONTRACT.md](CNN_RESEARCH_PHASE1_CONTRACT.md)
gelten; offene Entscheidungen werden hier **nicht** stillschweigend festgelegt,
sonst als `[ENTSCHEID: Andreas]` markiert.

Zweck: die in §8 des Vertrags offenen Punkte mit recherchierten Fakten +
Vorschlägen füllen, damit der Vertrag danach eingefroren und die Abnahmetests
gebaut werden können.

## Entscheidungen (Andreas, 27.12.) — TEILentscheidungen, Umfang noch nicht final

- **B2 künftige Schlussprüfung:** **nach Empfehlung** — jetzt keinen neuen
  unabhängigen Final-Test deklarieren; Validation-2024 + Multi-Seed-Stabilität
  als Entwicklungs-Evidenz; Final-Test-Protokoll bei echten neuen Daten.
- **B5 numerische Input-Form:** **separater numerischer Eingang** (Bild bleibt
  candle-only RGB 3; EMA/Volumen als Per-Kerzen-Vektor → dichter Head, Fusion
  mit dem CNN-Embedding). Keine Tensor-Kanäle im Bild.
- **B4 Volumen — GEKLÄRT (Semantik geprüft, 27.12.):** Die vorhandene
  Dukascopy-`deuidxeur`-Volume-Spalte ist **NICHT** die „Menge gehandelter
  Einheiten" (Andreas' Ziel-Semantik). Belegt: `DATASET.md` warnt explizit,
  das CLI-Standard-Volume (`millions`, „provider meaning not independently
  certified") **nicht** als exchange traded volume / executed contracts
  anzusehen; reale m15-Werte sind kleine fractionale Dezimals (min 0.0,
  max 4.06, Mean 0.3, Median 0.098; 4-Nachkommastellen-Rundung) —
  inkonsistent mit gehandelten Einheiten, konsistent mit einer tick-/
  aggregationsartigen Measure. **Folge (gemäß Andreas' B4-Regel):** Volumen
  aus der ersten Ablation **weglassen**, bis Andreas neue Daten mit echter
  Handelsmengen-Semantik organisert. Erste Ablation wird damit:
  **Kerzen / +EMA** (ohne Volumen-Konditionen).
- **B3/B8/B10 bestätigt (Andreas, 27.12.):** N=8 + EMA-Periode 50; primäre
  Auswahlkennzahl Validation-MSE (+ Handels-/Seed-Diagnose getrennt); Budget
  2 Bedingungen × 3 Seeds = 6 Runs (nach Phase-0-Messung, erst i5 dann PC).
- **Damit sind alle Vertrags-Entscheidungen getroffen** → der Draft kann zum
  eingefrorenen Vertrag werden. Nächste Schritte (Acceptance-Tests/RED,
  Implementierung) brauchen explizites Go. Commit auf Andreas' Anweisung.

---

## A. Recherchierte Fakten (belegt aus Code/Daten)

- **Datenquelle:** Dukascopy `deuidxeur` = „Germany 40 Index" (DAX), Rohquelle
  `var/market-trader/raw/dukascopy-deuidxeur-2021-2025-v1/` (manifest-gebunden).
- **Zeitgrenzen (bestehend, erzwungen):** STEP = 15 min (m15);
  Train **2021-01-01 → 2024-01-01** (VALIDATION); Validation **2024-01-01 →
  2025-01-01** (END); Test-Split im Bild-Pfad leer. `MAX_SAMPLES = 50_000`.
- **Horizon/Ziel:** `horizon_bars = 2` → **30 min** Vorwärts-Horizont; Ziel
  `forward_return_next_open_to_horizon_close` = (Exit-Close − Entry-Open)/Entry-Open
  (Entry = nächster Open, Exit = Horizon-Close). Target-Purge an Split-Cutoffs
  vorhanden (`target_available_at < cutoff`).
- **Fenster:** aktueller Default `lookback_bars = 8` (im Bild-Pfad hart auf 8/2
  genagelt; v2-Pfad needed für variables N).
- **Volumen-Feld:** in `Candle` vorhanden (`volume: Decimal`, ≥0, bei Aggregation
  summiert). **Semantik vor Gebrauch zu verifizieren** (siehe B4).
- **Vorhandene Referenzen:** Ridge-Modell (CPU, MSE + Ridge-Penality auf
  standardisierten Slopes) + Null-Referenz (Zero-Return) in `baseline.py`.

## B. Vorschläge zu den offenen Punkten

### B1. Ziel-/Split-Grenzen — Vorschlag: bestehende übernehmen
Train/Validation/Grenzen wie oben (2021→2024→2025, 30-min-Horizon, Purge).
Für die erste Ablation **unverändert** lassen (bereits erzwungen, vergleichbar).
`[bestätigen: Andreas]`

### B2. Künftige unabhängige Schlussprüfung — `[ENTSCHEID: Andreas]`
2025 ist verbraucht (AP8C). Optionen:
- **(a, empfohlen)** Jetzt **keinen** neuen unabhängigen Final-Test deklarieren;
  statt dessen Validation-2024 + Multi-Seed-Stabilität als Entwicklungs-Evidenz;
  Final-Test-Protokoll definieren, sobald ein wirklich **ungesehener** Zeitraum
  existiert (Daten enden aktuell 2025).
- (b) Walk-Forward / rollierender Final-Test auf gehaltenen Zukunfts-Segmenten.
- (c) Bewusst kein Final-Test (nur developmen­ts-Disziplin) — nicht empfohlen.
Entscheid + ggf. Öffnungsprotokoll von Andreas.

### B3. Konkretes N + EMA-Set der ersten Ablation — Vorschlag
- **Fenster N = 8 fix** (aktueller Default), Horizon = 2 (30 min) fix.
- **EMA-Periode = 50** (eine representative Trend-Periode) für den ersten
  Durchgang; EMA-Perioden-Sweep erst später (nicht gleichzeitig mit N optimibile).
- Ablations-Bedingungen (§3): Kerzen / +EMA / +Volumen / +EMA+Volumen.
- `[bestätigen/ändern: Andreas — N, EMA-Periode]`

### B4. Volumenbefund — Verifikations-Aufgabe + Vorschlag
- Dukascopy-Index-CFDs haben typischerweise **Tick-Volumen** (Anzahl
  Preis-Updates), **keine** gehandelte Stückzahl. **Das ist eine Annahme und muss
  vor Gebrauch gegen den Dukascopy-Anbieter/dessen Docs verifiziert werden** —
  Contract §4 untersagt explizit, Menge/Tick/anderes Maß gleichzusetzen.
- Vorschlag: Semantik verifizieren; dann fehlende Werte / echte Nullen /
  ungültige Werte unterscheiden; Normalisierung (z. B. Log oder Per-Fenster-
  z-Score, **train-only**) + Maske spezifizieren; **keine Werte erfinden**.
- `[Verifikation + Semantik-Entscheid: Andreas/Anbieter]`

### B5. Numerische Input-Form — Vorschlag + echter Fork
- **Vorschlag:** Bild **candle-only (RGB 3)** lassen; EMA/Volumen als
  **separater numerischer Eingang** (Per-Kerzen-Vektor → dichter Head, Fusion mit
  dem CNN-Embedding). Begründung: EMA/Volumen sind Per-Kerzen-Scalar-Werte —
  sauberer numerisch als in die block-summierte Bild-Kanäle zu pressen; etabliert
  direkt den „Bild vs. numerisch"-Vergleich (§6).
- Alternative: **ausgerichtete Tensor-Kanäle** (Bild um EMA/Volumen-Kanäle
  erweitern). beides ändert die Input-Shape → CNN-v2 leitet die Shape aus der Spec ab.
- `[Entscheid: Andreas — separater Eingang vs. Tensor-Kanäle]`

### B6. Preis-/Feature-Skalierung — Vorschlag
- Numerische Features (EMA/Volumen): **train-only-Standardisierung** (z-Score auf
  Fit-Daten), keine zukünftigen Werte.
- Preis-Scale: nur Fenster-Low/High (bestehende exact-rational-Regel), kein
  Lookahead; Extreme/Dojis/kleine Bodies bei tatsächlicher Tensor-Auflösung testen.
- `[bestätigen: Andreas]`

### B7. Kapazitätskontrolle — Vorschlag
- CNN-Architektur/**Parameterzahl über alle Ablations-Arme FIXED** halten (nur der
  Input variiert) → Unterschiede sind Input-Effekte, keine Kapazitäts-Effekte.
- Falls ein Zusatz-Input zwangsläufig Parameter addiert: ausdrücklich als
  Einschränkung berichten (Contract §5).
- `[bestätigen: Andreas]`

### B8. Auswahlkennzahl — Vorschlag
- **Primär: Validation-MSE** der Vorwärts-Rendite-Vorhersage (konsistent zum
  aktuellen MSE-Loss + Early-Stopping auf `validation_mse`).
- **Diagnose (getrennt berichtet):** Handels-/Ledger-Kennzahlen (net, DD, Win-Rate)
  + **Multi-Seed-Stabilität** (Verteilung/Streuung/Fehlläufe).
- **Nicht** nach Sichtung der Ergebnisse auf eine günstigere Hauptkennzahl wechseln.
- `[bestätigen: Andreas — primäre Kennzahl]`

### B9. Numerische Referenz (§6) — Vorschlag
- Das vorhandene **Ridge**-Modell zusätzlich mit denselben verfügbaren
  Kerzen-/EMA-/Volumen-Features füttern → isoliert, ob die **Bilddarstellung**
  echten Zusatznutzen bringt oder nur die zusätzliche Information.
- `[bestätigen: Andreas]`

### B10. Mess-/Fit-Budget — `[ENTSCHEID: Andreas]`
- Vorschlag: nach Phase-0-Messung **klein starten** — 4 Bedingungen × 3 Seeds
  = **12 Runs** zur Loop-Validierung (zuerst i5, dann Andreas' PC). Größere
  Grids erst nach gemessenem Budget. Konkrete Runzahl/Seeds = Andreas.

## C. Acceptance-Tests (nach eingefrorenem Vertrag — nur Outline)

Gemäß §8 vor Implementierung festzulegen (RED-Tests): kausaler Vorlauf +
EMA-Initialisierung; Daten-/Zielgrenzen + train-only Skalen; Volumen-Semantik +
fehlend/Null/ungültig; kanonische Input-/Architekturkennung + Shapes +
unveränderte v1-Replays; gemeinsame Vergleichskohorte + Ablehnung unzulässiger
Abweichungen; Preview-/Tensor-Abgleich bei Extremwerten + variablem N;
begrenzte Cache-/Batch-/Ressourcennutzung + vollständige Run-Nachweise;
unabhängig geprüfter Reload + Prognosen + vorhandener Backtest/Ledger.

## D. Entscheidungs-Status (27.12.)

**Entschieden (Andreas):**
- **B2** Schlussprüfung: defer + Protokoll bei neuen Daten.
- **B5** Input-Form: separater numerischer Eingang (Bild candle-only RGB 3).
- **B4** Volumen: **geklärt** — vorhandene Dukascopy-Volume ist NICHT die
  „Menge gehandelter Einheiten" (uncertified tick-/aggregationsartige Measure,
  belegt via DATASET.md + reale Werte) → **aus erster Ablation weggelassen**
  bis neue Daten mit echter Handelsmengen-Semantik. Erste Ablation: Kerzen/+EMA.
- **B3** N=8 + EMA-Periode 50 (bestätigt).
- **B8** primäre Auswahlkennzahl Validation-MSE + getrennte Handels-/Seed-Diagnose (bestätigt).
- **B10** Budget: 2 Bedingungen × 3 Seeds = 6 Runs nach Phase-0-Messung (erst i5, dann PC).

**Alle Vertrags-Entscheidungen getroffen** → Draft kann eingefroren werden.
Nächste Schritte (Acceptance-Tests/RED → delegierte Implementierung → Review →
Suiten) brauchen explizites Go. **Bis dahin kein Code, keine Fits, kein Deploy.**
