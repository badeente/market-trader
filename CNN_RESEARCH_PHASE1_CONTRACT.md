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
