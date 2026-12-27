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
- **Erster Arbeitsschritt (26.12.):** **Phase 1 zuerst** (Bild-Pipeline
  parametrisieren); **CNN ist die erste Modell-Familie.** Design-Forks A/B/C
  **entschieden** (Skalierung; EMA sofort als Kanal; Volume als Kanal) —
  siehe „Erster Sweep (CNN) — Design-Entscheide". Implementierung noch nicht
  gestartet (wartet auf explizites Go).

## Liste der Möglichkeiten (alle Varianten — festgehalten)

Andreas (26.12.): **alle Varianten sollen auf der Liste der Möglichkeiten sein.**
Vollständige Enumeration — nichts vorm Wegnehmen; die Auswahl fällt später
empirisch per Sweep, nicht durch Streichen.

**Modell-Familien:**
- CNN (Kerzen-Bild) — **erster Kandidat**
- RNN / LSTM / GRU (Kerzen-Sequenz mit Gedächtnis)
- Transformer (Attention über Kerzen-/Snapshot-Sequenz)
- Hybride (z. B. CNN-Bild-Encoder + sequenzieller Head; Bild + numerisch)
- Multi-Input: Multi-Scale-Bilder (z. B. 8/50/100 Kerzen), Bild + Tabelle/numerisch, zusätzliche Kanäle

**Input-Parameter (was das Modell sieht):**
- Fenstergröße N (Kerzenzahl): 8…100 (sweepen)
- EMA-Overlays: keine / 1 / mehrere (z. B. 25, 50, 100)
- Volume pro Kerze: ja/nein (Kanal oder Overlay)
- Normalisierung, Farbmapping, Bildgröße
- Horizon (Vorwärts-Rendite-Zeitfenster)

**Trainings-Parameter (wie das Modell lernt):**
- Loss: MSE / Huber / Klassifikation (up/down/flat) / custom (Richtungs-/Volatilitäts-Gewichtung)
- Learning-Rate, Batch-Size, Epochen, Patience
- Modell-Größe (Hidden-Units, Schichten), Ensemble
- Seed-Politik

**Vergleichbarkeit:** jede Kombination = eigene Signatur; Runs einer Gruppe
teilen Daten/Splits/Seed/Budget; 2025-Holdout bleibt unangetastet.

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

## Erster Sweep (CNN) — Voraussetzungen & Vorbereitung

Beurteilt aus dem Code — was vorbereitet sein muss, **bevor** tatsächlich
trainiert werden kann:

1. **Bild-Pipeline entsperren (größter Punkt = Phase 1):** Die CNN/Image-
   Pipeline ist aktuell auf **lookback=8, horizon=2 festgenagelt** und **lehnt
   andere Werte ab** (`image_training_data.py:122-123`), plus festes
   **256×192-Pixel-Grid** (`chart_images.py:17`). Um N (Kerzenzahl) zu sweepen:
   lookback_bars/horizon_bars im Bild-Pfad entsperren **und** das Rendering an
   variables N anpassen (skalieren / variables Grid). EMA-Overlays + Volume als
   Kanäle/Overlays ergänzen (ebenfalls Phase 1).
   - Hinweis: Die *nicht-Bild*-Trainingspfade parametrisieren lookback/horizon
     bereits (`experiment_config.py`) — nur der Bild/CNN-Pfad ist verriegelt.
2. **Signatur je Input-Kombi:** `image_input_recipe`/`image_key` müssen
   N/EMA/Volume/Normalisierung abbilden → jede Kombination = versionierte
   Signatur (Vergleichbarkeit + Gruppierung).
3. **Frisches CNN pro Variante:** Das AP7-CNN ist ein frozen Forschungs-Artefakt
   (auf 2021–2024 versiegelt). Für Sweeps wird pro Variante ein **frisches CNN**
   über `image_experiment_pipeline` (train + validate + backtest) trainiert —
   nicht das frozen Modell.
4. **Phase-0-Messung:** Dauer eines CNN-Runs auf der Ziel-Plattform messen →
   Nacht-Budget („so viele wie reinpassen"). Auf dem i5: kleiner
   Validierungs-Sweep; auf Andreas' PC: größer.
5. **Sweep-Orchestrierung:** Variant-Jobs in die bestehende Queue/Worker
   (Budget-Cap, resumierbar, keine Auto-Retries). Ggf. Sweep-Manager oder
   Andreas' Agent via Control-API.
6. **Digest-Generator:** Discord-Morgendigest (Parameter-Effekt-Tabellen,
   vergleichbare Gruppen, Vorschläge für die nächste Nacht).
7. **Baseline + Holdout-Disziplin:** Referenz-Run (aktuelles Default) als
   Baseline; 2025 unangetastet; Vergleichbarkeits-Signaturen.
8. **(Später) Modell-Familie-Erweiterung:** RNN/Transformer/Hybride/Multi-Input
   als zusätzliche Varianten, sobald der CNN-Loop bewiesen ist.

**Reihenfolge-Vorschlag:** (1)+(2) Bild-Pipeline parametrisieren → (4)
Run-Dauer messen → (3)+(5) frisches-CNN-Trainpfad + Sweep-Orchestrierung →
(6) Digest → erster kleiner CNN-Sweep (z. B. N-Sweep) als Loop-Validierung →
dann scale auf Andreas' PC + weitere Familien.

### Erster Sweep (CNN) — Design-Entscheide (Andreas, 26.12.) — UMSETZUNG NOCH NICHT GESTARTET

Befund aus dem Code: Die CNN-Architektur (`tiny_cnn_v1`) ist ein **frozen
Policy** (nicht tuning-fähig, „deliberately not a tuning API"). Zwischen PNG
und CNN liegt eine `block_sums`-Reduktion (256×192 → 3×24×32), die
unterschiedlich große Bilder auf eine fixe CNN-Input-Shape normalisieren
kann. `Candle` trägt bereits `volume: Decimal` (der Renderer ignoriert sie
bewusst).

**Entschieden (Andreas, 26.12.):**

- **Fork A (Layout) — SKALIERUNG:** Breite skaliert mit N (gedeckelt), Höhe
  fix. **Anforderung:** genug vertikaler Platz, damit Unterschiede auch bei
  **größeren Bewegungen sichtbar bleiben** — die Price-Scale/Auflösung darf
  kleine Differenzen nicht zerdrücken (bei der Umsetzung explizit prüfen/
  sicherstellen, z. B. adaptive Skalierung oder Mindest-Body-Höhe).
- **Fork B (EMA) — SOFORT, als eigener Kanal:** EMA ist **im ersten Sweep
  dabei**, **als numerischer Kanal für den Wert** (keine Overlay-Linien). Der
  Kanal muss entsprechend **bereitgestellt** werden (EMA-Werte je Kerze in
  Spec/Input-Pipeline; EMA-Periode(n) Teil der Bild-Spec).
- **Fork C (Volume) — eigener Kanal:** Volume als eigener (numerischer) Kanal.
- **Architektur — CNN_v2:** parametrisierte, **deterministische** Architektur
  **pro Bild-Spec** (input_shape/channels/flatten_size aus der Spec abgeleitet);
  jede Spec → frozen Architektur (Reproduzierbarkeit) + sweep-fähig.

**Folgerung für Sweep 1:** N-Sweep (8…100) **+ Volume-Kanal + EMA-Kanal(e)**.
EMA bleibt also **nicht** deferred. Bild-Spec = `{N, ema:[perioden], volume,
normalization}`; jede Kombi = versionierte Signatur (Vergleichbarkeit).

**Status:** Entscheide dokumentiert; **Implementierung noch nicht gestartet**
(Andreas: „noch nicht loslegen aber dokumentieren"). Start erst nach explizitem
Go. Dann: RED-Tests → designfest → delegierte Implementierung (Qwen) →
unabhängiges Review → Suiten-Gates.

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
