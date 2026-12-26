# CNN-Forschung & Run-Sweeps — Roadmap (Plan, kein Code)

Planungsstand: 26. Dezember 2026. **Dies ist ein Plan, keine Umsetzung.**
Kein Code, keine Deployments, keine Fits daraus abgeleitet. Freigaben pro
Phase erfolgen separat (mensch-im-Loop, wie bei AP9).

## Ziel

Einen geschlossenen Forschungskreislauf für CNN-Varianten auf Kerzenbildern:
parametrisierte Bild-Generierung → definierte Sweep-Serien → nächtliche,
budgetbegrenzte Batches auf diesem Server → lesbarer Morgendigest (Discord)
→ menschliche Freigabe für die nächste Nacht. Langfristig Migration auf
Andreas' PC/GPU; das Backtest-/Vergleichsfundament bleibt in market-trader.

## Entscheidungen (Andreas, 26.12.2026)

- **Entwicklung/Start:** auf diesem Server (PC); später auf Andreas' PC.
- **Nacht-Budget:** „so viele wie reinpassen" — wird gemessen, nicht geraten
  (Phase 0).
- **Digest-Ziel:** Discord (Start); später optional report-Seite.
- **Repo-Frage:** offen. Empfehlung siehe „Repo-Grenze" unten.

## Phase 0 — Messen (kein Risk)

- Dauer + Ressourcen eines **einen** CNN-Runs auf diesem Rechner messen
  (CPU, Speicher, Bildgrößen-Klassen). Daraus: Nacht-Budget (max. Runs/Nacht,
  Zeitfenster, Resumier-Verhalten).
- Ergebnis notiert in diesem Dokument; erst danach Phasen-Größen festlegen.

## Phase 1 — Bild-Generierung parametrisieren

Die Bild-Generierung (Kerzenfenster) wird veränderlich:

1. **Anzahl Kerzen (Fenstergröße N):** statt fixer weniger Kerzen wählbar
   (z. B. 8…100). Erzeugungs-Pipeline muss N als Parameter führen.
2. **EMA-Overlays:** eine oder mehrere EMA-Linien (z. B. 25/50/100) als
   Teil des Bildes; ebenfalls veränderlich.
3. **Volume pro Kerze:** als Bild-Kanal (Balken/Overlay) möglich machen.

Design-Grundsätze:

- **Zwei Kanäle, getrennt versioniert:** (a) Pixel-Overlays (EMA/Volume im
  Bild — visuell für das CNN), (b) optionale numerische Side-Channels
  (EMA-/Volume-Werte direkt als Input). Beide kombinierbar, aber jede
  Kombination ist eine eigene, versionierte Eingabe-Spezifikation.
- **Defaults = heutiges Verhalten,** damit bestehende Runs/Signaturen
  vergleichbar bleiben (kein stiller Break).
- **Vergleichssignatur:** jede Bild-Parameterkombination (N, EMA-Set,
  Volume ja/nein, Normalisierung) ergibt eine Signatur. Runs sind nur
  innerhalb derselben Signatur direkt vergleichbar — die bestehende
  Inkompatibilitäts-Warnung wird zum Sweep-Feature (Gruppierung).

## Phase 2 — Sweep-Serien (Run-Reihen)

- **Grid-Design statt Brute-Force:** 8–100 Kerzen × EMA 10–50 explodiert.
  Vorschlag: **Ein-Faktor-bei-einem Zeit** (Window-Sweep bei fixem EMA →
  bestes Window → EMA-Sweep) oder **stochastische Suche**
  (Random/Latin-Hypercube) in Stufen (grob → fein). Das Grid wird als
  Deklaration (Daten) beschrieben, nicht als Code-Schleife.
- **Vergleichbarkeit innerhalb eines Sweeps:** gleiche Datenfenster,
  gleicher Train/Validation-Split, gleiche Seed-Politik, gleiches Budget;
  nur die gesweepeten Parameter variieren. Gruppen pro Signaturfamilie.
- **2025 bleibt reservierter Final-Test.** Sweeps dürfen 2025 nicht anfassen
  (Bestandsregel aus AP8C/AP9).
- **Nacht-Batch auf dem bestehenden Fundament:** Queue + begrenzter Worker +
  Budget-Caps + Idempotenz + keine Auto-Retries (alles bereits vorhanden und
  geprüft). Ein „Sweep" = Serie von Variante-Jobs mit Grid-Definition;
  Resumierbar über Nächte (Abort/Stop je Nacht, keine Doppel-Fits).

## Phase 3 — Morgendigest (Discord)

- Nach der Nacht ein **lesbarer Report** (Discord): Runs der Nacht,
  Parameter-Effekt-Tabellen pro Sweep-Achse, vergleichbare Gruppen,
  Auffälligkeiten, **Vorschläge für die nächste Nacht**.
- Kein Auto-Weiterlaufen über Nacht ohne Sichtbarkeit: Andreas liest und
  gibt grünes Licht (mensch-im-Loop). Digest ist Recherche-Ausgabe;
  keine „Gewinner"-Automatik in Produktionsentscheidungen (Bestandsregel).

## Phase 4 — Scale / Migration

- Wenn GPU/Cloud oder Andreas' PC verfügbar: Worker-Migration (die
  Schnittstelle Queue/Job/Ergebnis bleibt identisch); verteilt über mehrere
  Abende oder kontinuierlich.
- Größere Grids erst, wenn Phase 0–3 auf dem Server stabil durchlaufen.

## Compute & Modell-Familie (Entscheid 26.12.)

- **Aktuell:** kleiner i5 (Laptop) — zu schwach für ernsthaftes Training;
  bleibt für Entwicklung/Control/Vergleich (das bestehende Fundament).
- **Ziel-Plattform (langfristig):** Andreas' PC — Ryzen 9 7950X3D (16 Kerne),
  64 GB RAM, AMD RX 7900 XTX (24 GB VRAM). **Training wandert dorthin;** auf
  dem i5 läuft kein ernsthaftes Training („würde kein Sinn machen").
- **AMD-GPU-Hinweis:** PyTorch läuft auf der RX 7900 XTX via **ROCm**
  (RDNA3/gfx1100, in aktuellen ROCm-/PyTorch-Versionen unterstützt) — **kein
  CUDA**. Setup-Aufwand einplanen. 24 GB VRAM reichen für deutlich größere
  Modelle/Ensembles locker (das aktuelle CNN hat ~5,4k Parameter); 16 Kerne +
  64 GB = stark für Daten-Pipeline, parallele Runs und CPU-Fallback.
- **Modell-Familie ist offen — Entscheidung empirisch:** Auf der Ziel-
  Plattform ist Rechenpower **nicht** der Engpass. „CNN vs. RNN/LSTM vs.
  Transformer vs. Hybride vs. Multi-Input" wird **nicht geraten, sondern per
  Sweeps gemessen** (gleiche Daten/Splits, 2025-Holdout, Vergleichbarkeits-
  Regeln). Der Engpass wird Forschungs-Design (Datenqualität, Labels,
  Validierungs-Disziplin, kein Lookahead/Overfitting), nicht Hardware.
- **Konsequenz:** Das Sweep-/Vergleichs-Fundament (market-trader) bleibt
  plattform-unabhängig; nur der Worker/Trainings-Ort wandert auf Andreas' PC.

## Anwendung/Inferenz-Loop (Deployment — Brainstorming)

- Ziel-Form: **neue Candle fertig → Fenster (Historie) bauen → Bild rendern →
  Model anwenden → Vorhersage → Entscheidung.** Diese Candle-für-Candle-
  Inferenz ist die Anwendungs-Form; Training ist das Gegenteil (Batch mit
  Labels).
- **Schon vorhanden:** `image_neural.predict_window(candles, decision_at)`
  rendert + prognostiziert pro Fenster.
- **Aktuelle Limitierung:** Das AP7-CNN ist frozen und auf **2021–2024 UTC**
  versiegelt (`predict_window` lehnt decision_at außerhalb ab) — ein
  Forschungs-Artefakt, kein Live-Modell.
- **Für Live-Betrieb fehlt:** (1) entsiegeltes/rollierendes Modell (neu
  trainiert/gefroren), (2) Live-Candle-Datenfeed, (3) Verdrahtung von
  `predict_window` in einen Live-Loop, (4) 2025 bleibt Holdout.
- Training vs. Inferenz: Training = Batch, vorgegerendert/gecacht, **mit
  Labels** (Vorwärts-Rendite über den Horizon bekannt); Inferenz = pro
  fertiger Candle, frisches Fenster → frisches Bild → Predict, **kein Label**
  (Zukunft unbekannt). Gleiche Fenster-Konstruktion.

## Modell-Optionen & Trainings-Parameter (Brainstorming, ohne Verpflichtung)

- **Sequenz-Modelle (RNN/LSTM/GRU, Transformer):** verarbeiten eine *Sequenz*
  (Kerzen-Sequenz oder Sequenz von Chart-Snapshots) mit Gedächtnis/Attention
  über die Schritte — Kontext über die Zeit (Trend/Pfad), anders als das
  aktuelle Ein-Snapshot-CNN. Kosten: mehr Parameter/Rechenlast, Overfitting-
  Risiko bei wenig Daten, Begrenzung auf schwachem PC. Würde von derselben
  Sweep-/Signatur-Infrastruktur umfasst („Bild" → „Bild-Folge").
- **Multi-Input:** (a) mehr Kanäle in einem Bild (aktuell 4; Volume/EMA =
  Phase 1); (b) mehrere Bilder (Multi-Scale: letzte 8 + letzte 50 + Volume;
  Early-/Late-Fusion); (c) Bild + Tabelle/numerisch (CNN-Chart-Encoder +
  dichter numerischer Head, Embedding-Fusion). Jede Input-Kombination =
  eigene Signatur/Version für Vergleichbarkeit.
- **Belohnung/Bestrafung (Loss):** aktuell **MSE** zwischen vorhergesagter
  und tatsächlicher Vorwärts-Rendite (`image_neural.py` mse_loss; Early
  Stopping über `validation_mse`). Sweepbare Trainings-Dimensionen: Loss-Wahl
  (MSE/Huber/Klassifikation/custom mit Richtungs-/Volatilitäts-Gewichtung),
  Learning-Rate, Batch-Size, Epochen, Patience, Gewichte, Horizon/Lookback.
- **Vergleichbarkeit:** Runs einer Gruppe teilen dieselbe Trainings-
  Konfiguration, ODER die Trainings-Konfiguration wird Teil der Signatur/
  Experiment-Familie. Input-seitige Parameter (N, EMA, Volume) ändern, was
  das Modell *sieht*; Trainings-seitige (Loss, LR) ändern, *wie* es lernt —
  beide sweepbar, beide müssen versioniert sein.

## Repo-Grenze (empfehlung zur „eigenen Repo"-Idee)

Andreas' Instinkt („eigenes Repo, damit der Backtester separat bleibt") ist
richtig — aber **nicht jetzt**:

- Der Sweep-Layer braucht Vergleich-/Signatur-/Queue-Infrastruktur aus
  market-trader. Ein früher Split erzeugt Interface-Churn.
- **Jetzt:** saubere Modulgrenze einhalten — Bild-Generierung mit Parametern
  und Sweep-Definitionen als selbständige Schicht (Daten/Schema), Backtest/
  Vergleich/Queue in market-trader.
- **Später:** wenn die CNN-Forschung wächst, die Sweep-/Orchestrierungs-
  Schicht in ein eigenes Repo ziehen (market-trader bleibt das
  vergleichbare, approbierte Fundament + Backtester). Die Control-API
  (Entwurf/Job/Ergebnis) ist der Übergabepunkt an Andreas' Agenten.

## Guardrails (bleiben)

- Budget-Caps + Approvals menschlich; keine Auto-Retries; Fail-Closed.
- Private Nachweise/Modelle/Rohdaten außerhalb Git/öffentlicher Verzeichnisse.
- 2025 = Final-Holdout, nicht in Sweeps.
- Kein öffentliches Internet/andere Netze; bestehende LAN+VPN-Grenze.

## Offene Punkte

- Konkrete N/EMA/Volume-Sets für den ersten Sweep (nach Phase-0-Messung).
- Digest-Format (Tabellen vs. Freitext) — mit Andreas abstimmen.
- Ob Side-Channels (numerisch) schon im ersten Sweep oder später.
- Zeitplan der Phasen (nach Phase 0 realistisch beziffern).
