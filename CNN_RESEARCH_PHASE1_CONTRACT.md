# CNN-Forschung — Planungsrahmen für Phase 1

Stand: 27. Dezember 2026. **Dokumentation, kein Implementierungs- oder Trainingsauftrag.**

Andreas hat die Richtung der Ergänzungen am 27.12. bestätigt
(Discord `1586713563547041934`). Dieses Dokument konkretisiert den Vorschlag
zur [CNN-Roadmap](CNN_RESEARCH_SWEEP_ROADMAP.md). Noch offene Entscheidungen
werden nicht durch Beispiele oder diese Zustimmung stillschweigend festgelegt.
Es ist ein Planungsrahmen, noch kein vollständig eingefrorener API-Vertrag.
Der tatsächliche bisherige Lieferstand steht in [AP9_STATUS.md](AP9_STATUS.md).

## 1. Gesamtziel und getrennte Erfolgsstufen

Eine reproduzierbare Forschungsumgebung soll prüfen, ob Modelle zukünftige
Marktbewegungen besser als einfache Referenzen vorhersagen und ob daraus unter
realistischen Kosten ein robuster Handelsansatz entsteht. Ein späterer Live-Bot
ist ein eigener, hier nicht freigegebener Umfang.

- **Technischer Erfolg:** Daten, Training, sicherer Export/Reload, Inferenz und
  bestehender Backtest funktionieren überprüfbar zusammen.
- **Statistischer Erfolg:** Eine Verbesserung bestätigt sich außerhalb der für
  Modell-/Parameterauswahl verwendeten Daten und ist nicht nur ein einzelner
  günstiger Seed oder Zeitraum.
- **Wirtschaftlicher Erfolg:** Ein möglicher Vorteil bleibt nach vereinbarten
  Kosten bestehen und wird nach Zeitabschnitten/Marktphasen nachvollziehbar.

Diese Stufen werden getrennt berichtet. Ein funktionierendes CNN, bessere MSE
oder ein guter einzelner Backtest sind kein Profitabilitätsnachweis.

## 2. Forschungsvertrag vor jeder Versuchsserie

Vor Freigabe einer Serie dokumentieren und einfrieren:

1. Hypothese und Forschungsfrage; veränderte sowie bewusst konstante Faktoren.
2. Datenkennung, Informationsverfügbarkeit, Zieldefinition und Horizon.
3. Chronologische Fit-, Checkpoint-/Auswahl- und Bewertungsfenster; Grenzregeln
   anhand tatsächlicher Zielverfügbarkeit, keine zufällige Zeitvermischung.
4. Vergleichskohorte, Referenzen, Input- und Modellspezifikationen.
5. Primäre Auswahlkennzahl, ergänzende Diagnose-/Handelskennzahlen und deren
   Interpretation. Nicht nach Sichtung der Ergebnisse auf eine günstigere
   Hauptkennzahl wechseln.
6. Seed-Politik, begrenztes Trainings-/Suchbudget und Abbruchkriterien.
7. Vorab definierte Kriterien für weitere Untersuchung oder Verwerfen einer
   Hypothese; Entscheidung weiterhin durch Andreas.

Konkrete Zeitgrenzen, Schwellenwerte und Budgets sind noch offen. Entwicklungs-
prüfung und unabhängige Schlussprüfung nicht vermischen: Zeitlich rollierende
Entwicklungsbewertungen bleiben Entwicklung, wenn ihre Resultate weitere
Entscheidungen beeinflussen. Wiederholte Suche und alle untersuchten Varianten
bleiben im Versuchsregister sichtbar.

### 2025 ist bereits beobachtet

Die AP8C-Abschlussstudie hat 2025 bereits ausgewertet; die dort dokumentierte
negative Evidenz bleibt erhalten. 2025 ist **kein unberührter Final-Holdout**
mehr und wird nicht nachträglich wieder dazu erklärt. In diesem Plan ist keine
neue Auswertung oder Verwendung von 2025 freigegeben. Ein künftiger unabhängiger
Prüfzeitraum und sein Öffnungs-/Freigabeprotokoll müssen separat festgelegt
werden; dieses Dokument wählt weder neue Daten noch einen Zeitraum automatisch.

## 3. Erste Forschungsfrage: Zusatznutzen von EMA und Volumen

Vor einem breiten N-Sweep zunächst bei festgelegtem Fenster N, Horizon,
Trainingsrezept und Vergleichskohorte untersuchen:

- Kerzen allein.
- Kerzen + EMA.
- Kerzen + Volumen.
- Kerzen + EMA + Volumen.

EMA und Volumen sind damit von Anfang an Teil der Untersuchung, aber nicht
zwangsläufig eingeschaltete Inputs jedes Runs. Die Kombinationen bilden eine
kleine Faktor-/Ablationsstudie: Hauptunterschiede und das Zusammenspiel der
Zusätze werden sichtbar. Fenstergröße, EMA-Perioden, Architektur und Loss
nicht gleichzeitig breit optimieren. Anschließend folgt ein begrenzter
Fenster-Sweep, danach bei begründeter Hypothese weitere Dimensionen.

Dies sind Versuchsbedingungen, keine Zusage genau vier Fits: tatsächliche
Runzahl, Seed-Wiederholungen, Referenzen, Fenster und EMA-Perioden werden erst
mit Budget und Vertrag festgelegt. Alle späteren Modell-/Input-/Loss-Optionen
der Roadmap bleiben als Möglichkeiten erhalten.

## 4. Input-v2: Auditbild, Tensor und Datenbedeutung trennen

- Das Preview-/Auditbild und der tatsächlich konsumierte Modelleingang werden
  getrennt beschrieben, aber über dieselben kausalen Quelldaten, Zeitpunkte und
  versionierten Transformationsregeln verbunden. Vorschau nicht als identischen
  Modelleingang ausgeben, wenn zusätzliche numerische Kanäle verwendet werden.
- EMA und Volumen sind für den ersten Versuch numerische Zusatzinformationen,
  keine still hinzugefügten Pixel-Overlays. Ob sie als ausgerichtete
  Tensor-Kanäle oder separater numerischer Eingang umgesetzt werden, samt
  Shapes, Masken und Skalierung, wird vor Implementierung explizit entschieden.
  Ein separater Eingang ist gegebenenfalls bereits eine Multi-Input-Architektur.
- EMA-Periode, Initialisierung und notwendiger historischer Vorlauf gehören zur
  Spec. Die Berechnung verwendet nur zum Entscheidungszeitpunkt verfügbare
  Historie. EMA-Vorlauf kann länger als das sichtbare Kerzenfenster sein.
- Bedeutung und Verfügbarkeit des Anbieterfelds `volume` zuerst prüfen:
  gehandelte Menge, Tick-Zähler oder anderes Maß nicht gleichsetzen. Fehlende
  Werte, echte Nullen und unzulässige Werte unterscheiden; Transformation,
  Maske und Normalisierung dokumentieren, keine Werte still erfinden.
- Bei der Price-Scale keine zukünftigen Werte verwenden. Gelernte Statistiken
  ausschließlich auf Fit-Daten bestimmen. Extreme Bewegungen, Dojis und kleine
  Bodies in der tatsächlichen Tensor-Auflösung testen; visuelle Mindestgrößen
  sind eigene versionierte Darstellungsregeln, keine neutralen Preisänderungen.
- Variables N und skalierende Bildbreite bleiben die gewünschte Richtung;
  konkrete Deckelung und Reduktion werden festgelegt. `image_pixels_v1` kann
  heute nur kanonische 256×192-PNGs in 3×24×32-Blockwerte umwandeln, nicht bereits
  beliebige Größen normalisieren. Dafür einen ausdrücklich neuen v2-Pfad bauen.
- `tiny_cnn_v1`, Renderer-/Input-v1 und alte Modell-/Run-Artefakte bleiben
  unverändert. Ein gespeicherter CNN-v2-Architekturplan wird deterministisch aus
  seiner Spec abgeleitet und versioniert; er wird beim Fit nicht heimlich
  verändert. Ein Seed allein garantiert keine Bitgleichheit zwischen CPU/GPU
  oder unterschiedlichen Runtime-Versionen.

## 5. Identität und Vergleichbarkeit sind verschiedene Verträge

### Input-Signatur

Identifiziert exakt die Darstellung/Features: N, EMA-Regeln, Volumenbedeutung
und -behandlung, Skalierung, Layout/Shapes, Renderer/Reduktion und Versionen.
Modellarchitektur und Trainingsrezept werden zusätzlich eindeutig gespeichert.
Unterschiedliche Informationsmengen oder Modellkapazitäten ausdrücklich
anzeigen; eine Änderung der Parameterzahl kann einen Inputeffekt mit einem
Kapazitätseffekt vermischen und muss kontrolliert oder als Einschränkung
berichtet werden.

### Vergleichsgruppe / Versuchskohorte

Legt fest, welche unterschiedlichen Input-Signaturen für eine vorab definierte
Frage unter gemeinsamen Bedingungen verglichen werden dürfen: gleiche
Datenbasis, Ziel-/Horizon-/Zeitverträge, eligible Entscheidungszeitpunkte,
Kosten-/Ausführungsregeln, Seed-Politik und Budgetregeln. Nur die ausdrücklich
zugelassenen Versuchsachsen dürfen abweichen. Bestehende Fail-Closed-Prüfungen
nicht pauschal lockern; neue Vergleichsgruppen sind ein versionierter Vertrag.

Für einen N-/EMA-Vergleich die gemeinsame Schnittmenge zulässiger
Entscheidungszeitpunkte nach sämtlichen Vorlauf-/Verfügbarkeitsregeln bestimmen.
Unterschiedliche Marktabschnitte nicht still als reinen Inputvergleich ausgeben.
Gleiches Maximalbudget bedeutet bei Early Stopping nicht gleiche tatsächlich
verbrauchte Epochen oder Laufzeit; beides ausweisen.

## 6. Zusätzliche Referenzen und spätere Untersuchungen

- Bestehende Null-/Ridge-/Regelreferenzen passend zum Vertrag erhalten. Eine
  einfache numerische Referenz mit denselben verfügbaren Kerzen-/EMA-/
  Volumeninformationen ergänzt den Vergleich: Bringt die Bilddarstellung einen
  Zusatznutzen oder nur die zusätzliche Information?
- Kandidaten aus einer begrenzten Suche auf weiteren Seeds und chronologischen
  Entwicklungsfenstern bestätigen. Nicht nur den besten Run veröffentlichen;
  Verteilung, Streuung, Fehlläufe und die gesamte Suche dokumentieren.
- Vorhersagegüte und Handelsentscheidung trennen. Als späteres eigenes Paket
  untersuchen, wann Nicht-Handeln sinnvoll ist; Handelsschwellen nur in der
  Entwicklung auswählen, nicht am unabhängigen Schlusstest optimieren.

## 7. Betrieb, Ressourcen und Morgendigest

- Vor echten Fits ein synthetischer technischer Durchstich; anschließend
  separat freigegebene Messung von Ladezeit, RAM/VRAM, Fit-/Inferenzzeit und
  Artefaktgröße auf der tatsächlichen Zielplattform. Hardwareangaben und
  ROCm-/Runtime-Kompatibilität vor Ort verifizieren, nicht aus Modellgröße oder
  Planungsdaten Leistungsversprechen ableiten.
- i5/Server zunächst für Entwicklung, Control und Vergleich; Umfang echter
  Messläufe dort separat begrenzen. Größere Fits erst nach gemessenem Budget.
- Qwen/Ollama und Training teilen die PC-Ressourcen. Eine explizite Belegungs-
  und Freigaberegel für GPU/RAM vorsehen, keine automatische Beendigung einer
  laufenden Qwen-Sitzung und keine parallele Vollauslastung voraussetzen.
- Queue, Single-Worker-Begrenzung, Idempotenz, private Artefakte, harte
  Laufzeit-/Speicher-/Run-Caps, Abbruch und keine Auto-Retries beibehalten.
- Digest zuerst aus verifizierten Run-Artefakten erzeugen: Frage, ausgeführte
  Varianten, gemeinsame/abweichende Bedingungen, Fehler/Abbrüche, gemessene
  Ressourcen, Effekte und Stabilität. Hauptpunkt: **Was gelernt, was noch
  unklar, welcher nächste Versuch klärt die wichtigste Frage?**
- Sprachliche Zusammenfassungen dürfen keine Kennzahlen oder Schlussfolgerungen
  erfinden. Nächste Nacht und Produktionsentscheidungen bleiben menschlich
  freigegeben; keine automatische Gewinnerübernahme oder Live-Trading-Aktion.

## 8. Nächstes kleines Arbeitspaket und Abnahmegrenzen

**Nächster Vorschlag: Phase-1-Vertrag vervollständigen und einfrieren.**
Offen bleiben insbesondere Ziel-/Split-Grenzen, künftige Schlussprüfung,
konkretes N und EMA-Set, Volumenbefund, numerische Input-Form, Preis-/Feature-
Skalierung, Kapazitätskontrolle, Auswahlkennzahl und Mess-/Fitbudget.

Vor Implementierung die API/Specs und ausführbaren Abnahmetests festlegen:

- kausaler Vorlauf, EMA-Initialisierung, Daten-/Zielgrenzen und train-only Skalen;
- Volumen-Semantik sowie fehlende/Null-/ungültige Werte;
- kanonische Input-/Architekturkennung, Shapes und unveränderte v1-Replays;
- gemeinsame Vergleichskohorte und Ablehnung unzulässiger Abweichungen;
- tatsächlicher Preview-/Tensor-Abgleich bei Extremwerten und variablen N;
- begrenzte Cache-/Batch-/Ressourcennutzung und vollständige Run-Nachweise;
- unabhängig geprüfter Reload, Prognosen und vorhandener Backtest/Ledger.

Danach: RED-Tests → delegierte begrenzte Implementierung → unabhängige Tests/
Review → synthetischer Durchstich → genehmigte Ressourcenmessung → genehmigte
kleine Ablationsserie → Stabilitätsprüfung → Fenster-Sweep → Nacht-Digest.
Planungsgenehmigung ist keine Freigabe für diese Ausführungen, Downloads,
Installationen, neue Dauerjobs, Git-Push, Deployment oder Live-Handel.

---

## GEFROREN — Phase-1-Vertrag (Andreas-bestsätigt, 27. Dezember 2026)

Mit diesem Abschnitt ist der Phase-1-Vertrag **eingefroren** (versioniert).
Alle Entscheidungen sind von Andreas bestätigt (Discord, 27.12.). Änderungen
erfordern eine neue Version + explizite Freigabe. Die Arbeits-Notizen liegen
in [CNN_RESEARCH_PHASE1_CONTRACT_DRAFT.md](CNN_RESEARCH_PHASE1_CONTRACT_DRAFT.md)
(dort bleibt der Verlauf; dieser Abschnitt ist maßgeblich).

### F1. Bestätigte Entscheide

- **B2 Schlussprüfung:** defer — jetzt kein neuer unabhängiger Final-Test;
  Validation-2024 + Multi-Seed-Stabilität als Entwicklungs-Evidenz;
  Final-Test-Protokoll bei echten neuen Daten.
- **B3 Erste Ablation:** festes **N=8**, **Horizon=2 (30 min)**,
  **EMA-Periode 50**.
- **B4 Volumen:** **weggelassen** in Serie 1 — die vorhandene Dukascopy-
  `deuidxeur`-Volume ist keine „Menge gehandelter Einheiten" (uncertified
  tick-/aggregationsartige Measure; belegt via `DATASET.md` + reale Werte).
  Volumen kommt später, wenn Andreas Daten mit echter Handelsmengen-Semantik
  organisiert.
- **B5 Input-Form:** **separater numerischer Eingang** für EMA; Bild bleibt
  **candle-only (RGB 3)**. Keine Pixel-Overlays, keine EMA in Bild-Kanälen.
- **B8 Auswahlkennzahl:** primär **Validation-MSE** der Vorwärts-Rendite;
  Handels-/Ledger- + Multi-Seed-Diagnose **getrennt** berichtet. Kein Wechsel
  der Hauptkennzahl nach Ergebnissichtung.
- **B10 Budget:** **2 Bedingungen × 3 Seeds = 6 Runs** nach Phase-0-Messung
  (erst i5/Server, dann Andreas' PC).
- **Layout (Fork A):** Breite skaliert mit N (gedeckelt), Höhe fix; genug
  vertikale Auflösung, damit Unterschiede bei größeren Bewegungen sichtbar
  bleiben (keine zerdrückten kleinen Differenzen).
- **Architektur:** **CNN_v2** — parametrisierte, **deterministische**
  Architektur **pro Bild-Spec**; jede Spec → frozen Architektur.

### F2. Serie 1 — die begrenzte Ablation

Bedingungen (je 3 Seeds = 6 Runs): **Kerzen allein** vs. **Kerzen + EMA(50)**.
Fix über alle Arme: N=8, Horizon=2, Ziel
`forward_return_next_open_to_horizon_close`, Datenfenster/Splits, Seed-Politik,
budget, Vergleichskohorte. **Nur** die EMA-Zuschaltung variiert. Zusatz-
referenz: numerische Referenz (Ridge) mit denselben verfügbaren Infos —
isoliert, ob das Bild echten Zusatznutzen bringt. Frage: „Bringt EMA
Zusatznutzen jenseits der Kerzen?"

### F3. Input-Spec v2 (versioniert → Input-Signatur)

Neuer, versionierter Spec-Typ (proposed API `market_trader.image_spec`):

- Felder: `n_candles` (8…100), `horizon_bars` (2), `ema_periods` (Tuple, z. B.
  `(50,)` oder leer), `volume` (bool; **false** in Serie 1), `ema_init`
  (z. B. SMA-Seed), `normalization`, `price_scale`
  (`window-low-high-exact-rational`, kein Lookahead), `numeric_scale`
  (train-only-z-score), `renderer_version`, `reduction_version`.
- Kanonische Bytes (sort keys, compact, `allow_nan=False`) → `input_signature`
  = `sha256:` der kanonischen Spec-Bytes. Jede Kombination → eigene Signatur.
- Modellarchitektur + Trainingsrezept werden zusätzlich eindeutig gespeichert.

### F4. Architektur-Ableitung (CNN_v2)

Proposed API `market_trader.cnn_v2.derive_architecture(spec)`: leitet
`input_shape`/`channels`/`flatten_size`/Parameterzahl **deterministisch aus der
Spec** ab (N, Kanäle, Reduktion). Das Ergebnis ist **pro Spec frozen** und wird
beim Fit **nicht** heimlich verändert. `tiny_cnn_v1` bleibt unverändert.

### F5. Numerischer EMA-Eingang

Proposed API `market_trader.numeric_input.ema_features(candles, periods,
decision_at)`: gibt per Kerze die EMA-Werte (je Periode) als numerischen Vektor.
- **Kausal:** verwendet nur Historie, die zum `decision_at` verfügbar ist.
- **EMA-Vorlauf darf länger als das sichtbare Kerzenfenster sein** (EMA 50 aus
  ≥50 Kerzen Historie berechnet, auch wenn das Fenster N=8 zeigt).
- **Initialisierung** (SMA-Seed) + notwendiger Vorlauf gehören zur Spec.
- Der Vektor ist ein **separater numerischer Eingang** (dichter Head, Fusion mit
  dem CNN-Embedding) — kein Bild-Kanal.

### F6. Vergleichskohorte (versionierter Vertrag)

Proposed API `market_trader.comparison_cohort`: deklariert, welche
Input-Signaturen für eine vorab definierte Frage unter **gemeinsamen
Bedingungen** verglichen werden dürfen (gleiche Datenbasis, Ziel-/Horizon-/
Zeitverträge, eligible Entscheidungszeitpunkte nach allen Vorlauf-/
Verfügbarkeitsregeln, Kosten-/Ausführungsregeln, Seed-Politik, Budgetregeln).
**Nur** ausdrücklich zugelassene Versuchsachsen dürfen abweichen.
Bestehende Fail-Closed-Prüfungen werden **nicht** pauschal gelockert; neue
Vergleichsgruppen sind ein versionierter Vertrag. Tatsächliche verbrauchte
Epoche/Laufzeit (bei Early Stopping) wird ausgewiesen, nicht nur Maximalbudget.

### F7. Unverändert (v1 — darf nicht brechen)

`tiny_cnn_v1`, `chart_images` (v1-Renderer), `image_pixels_v1` (3×24×32-
Reduktion) und alle alten Modell-/Run-Artefakte bleiben **byte-identisch**.
Gespeicherte v1-Replays müssen unverändert reproduzierbar sein. Der v2-Pfad
(neue Module) ergänzt, ersetzt aber nicht v1.

### F8. Acceptance-Tests (vor Implementierung; RED → GREEN)

Umsetzung als testbares Modul (proposed), je §8-Fläche:

1. `tests/test_phase1_causality.py` — kausaler Vorlauf, EMA-Initialisierung +
   Vorlauf ≥ Periode, Daten-/Zielgrenzen, train-only Skalen (kein Lookahead).
2. `tests/test_phase1_volume.py` — Volumen-Semantik-Gate: in Serie 1 **aus**;
   falls aktiviert, fehlende/Null-/ungültige Werte + Normalisierung (zurzeit
   inert, da `volume=false`).
3. `tests/test_phase1_identity.py` — kanonische Input-/Architekturkennung,
   Shapes aus Spec, **unveränderte v1-Replays** (v1 byte-identisch).
4. `tests/test_phase1_cohort.py` — gemeinsame Vergleichskohorte + Ablehnung
   unzulässiger Abweichungen (fail-closed).
5. `tests/test_phase1_preview_tensor.py` — Preview-/Tensor-Abgleich bei
   Extremwerten (Dojis, kleine Bodies, extreme Bewegungen) + variablem N.
6. `tests/test_phase1_resources.py` — begrenzte Cache-/Batch-/Ressourcen-
   nutzung + vollständige Run-Nachweise.
7. `tests/test_phase1_reload.py` — unabhängig geprüfter Reload, Prognosen +
   vorhandener Backtest/Ledger.

### F9. Reihenfolge (nach Einfrieren)

RED-Tests (F8) → **delegierte** begrenzte Implementierung (Qwen) →
unabhängige Tests/Review → synthetischer technischer Durchstich → genehmigte
Ressourcenmessung auf Zielplattform → genehmigte kleine Ablationsserie (F2) →
Stabilitätsprüfung → Fenster-Sweep → budgetierter Nacht-Loop mit Digest.
**Planungsgenehmigung ist keine Freigabe für Implementation/Fits/Deploy.**
