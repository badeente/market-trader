# AP8C — vorgeschlagenes Abschlussprotokoll

## 1. Status und Freigabegrenze

**Entwurf vom 4. Dezember 2026, noch nicht zur Auswertung freigegeben.** Andreas hat in Discord-Nachricht `1578290115749478422` die Vorbereitung des Abschlussprotokolls bestätigt. Diese Vorbereitung öffnet weder reservierte Kursdaten noch finale Kennzahlen. Die konkrete Modellliste, Regeln, Ressourcen und Testöffnung unten werden zunächst gemeinsam freigegeben.

Bei dieser Vorbereitung wurden bestehende Dokumente, bereits akzeptierte 2021–2024-Modellartefakte/Manifeste und ausschließlich die Metadaten des historischen Downloadmanifests gelesen. Keine reservierten 2025-CSV-/Kerzen-, Label- oder Ergebnisdateien wurden geöffnet oder gehasht; keine Inferenz, Trainingsläufe oder neuen Backtests wurden gestartet. Historische AP1-Dokumente und das Downloadmanifest enthalten bereits Struktur-/Abdeckungsangaben zum gesamten Rohbestand; das ist keine bisherige Modellbewertung, aber ausdrücklich auch keine Behauptung, dass nie Zeitstempel dieses Jahres geprüft wurden.

Keine automatische Freigabe für Implementierung/Auswertung, Commit, Push, Website-Änderungen, zusätzliche Fits oder Live-Trading. Die alten AP8A/AP8B-Budgets sind vollständig verbraucht und werden nicht wiederverwendet.

## 2. Fragestellung und festgelegte Modelle

Prüfen, wie sich die bereits eingefrorenen Referenzmodelle auf dem reservierten Folgejahr unter unveränderten Bedingungen verhalten. **Nicht** das beste Modell, den besten Seed oder die beste Handelsregel anhand von 2025 finden.

Vorgeschlagen werden genau die beiden ursprünglichen, bereits vor den AP8A-Zusatzseeds festgelegten Seed-0-Referenzen:

- **CNN:** AP7 `run-49393a443991482eb9b58eb9681336f0`, `cnn-model.json`, Tiny-CNN mit 5.409 Parametern; tatsächlich 6 Epochen, gespeicherter Checkpoint 1.
- **MLP:** AP5 `run-ff5344830dd5430a8bb42472d88f3df1`, `mlp-model.json`, Schichten 4→16→8→1; tatsächlich 20 Epochen, gespeicherter Checkpoint 20.

Beide wurden auf 2021–2023 gefittet und verwendeten 2024 zur Checkpoint-Auswahl. Ihre Auswahl für AP8C folgt der alten Referenzrolle, nicht einer Rangliste der AP8A-/AP8B-Handelsergebnisse. Keine AP8B-Fenstermodelle, neuen Seeds, Ridge-Varianten oder Ensembles hinzufügen. Beide Ergebnisse werden vollständig berichtet; kein nachträgliches Sieger-Deployment.

Die maschinenlesbare Liste `AP8C_REFERENCE_MODELS.json` enthält exakte Run-/Modell-IDs, Dateihashes, Manifesthashes und das Ausführungsprofil. Bei der Vorbereitung wurden Modell-Dateihashes gegen die bestehenden Manifeste und Modell-IDs gegen die vorherige Referenzquittung geprüft. **Alle Bytes** der gespeicherten Gewichte, Skalierer, Einstellungen, Rezepte und Checkpoints bleiben unverändert. Kein Refitting, Kalibrieren oder neues Early Stopping auf 2025.

## 3. Reservierter Zeitraum und Datenvertrag

- Genau `[2025-01-01T00:00:00+00:00, 2026-01-01T00:00:00+00:00)`; UTC, Anfang eingeschlossen, Ende ausgeschlossen.
- Bestehendes Instrument `deuidxeur`, Dukascopy-15-Minuten-Bid-Quelle; keine unbekannten GER30-Exporte, anderen Instrumente oder neueren Jahre beimischen.
- Unverändertes Forschungsfenster Montag–Freitag 09:00–17:30 `Europe/Berlin`; Sommer-/Winterzeit aus der benannten Zeitzone. Keine Behauptung offizieller Produkthandelszeiten.
- Unveränderte vollständige-Tage-Politik aus AP1: nur beobachtete Forschungstage mit allen 34 erwarteten Kerzen; partielle Tage ausschließen und offen protokollieren. Kein Forward-Fill, keine Auswahl nach Rendite. Fehlende Tage benennen, keine erfundenen Feiertagsursachen. Diese Filterung kann Auswahlverzerrungen enthalten.
- Die genaue Eingangsdeklaration ist bereits vor Datenöffnung gebunden: `raw/dukascopy-deuidxeur-2021-2025-v1/download-manifest.json`, SHA256 `e9dcc69b082e6f13dbf42ed477f8f38bf21ffd957f53de8a4985c7b136ee5b47`. Darin deklariert: `deuidxeur-2021-01-01-2026-01-01-m15-bid-utc.csv`, 8.218.339 Bytes, SHA256 `d7c694f295a863076b4b00ceb0a2adfbeed6f1b0458a2098a52cd171e24cef2f`. Die Deklaration steht auch in der JSON-Referenzliste. Nur das historische Manifest wurde gelesen/gehasht, **nicht** die CSV; ihre tatsächliche Byte-/Hashprüfung und der 2025-Import erfolgen erst nach ausdrücklicher Freigabe. Vor der kontrollierten Öffnung müssen beide Protokolldokumente, Manifestidentität und Quellendeklaration unverändert zum genehmigten Stand sein. Keine neue Quelle automatisch herunterladen oder abweichende Abdeckung stillschweigend akzeptieren. Abweichungen zur eingefrorenen Quelldeklaration stoppen die Auswertung vor Kennzahlenfreigabe.
- Acht abgeschlossene historische Kerzen innerhalb derselben Forschungssitzung als kausale Eingabe. Labels: bestehende Bruttorendite vom nächsten Einstiegs-Open zum Open zwei 15-Minuten-Intervalle später. Verfügbarkeit der Exit-Belegkerze konservativ wie im bestehenden Zielvertrag.
- Entscheidungen, Zielverfügbarkeit, Einstieg und geplanter Ausstieg müssen innerhalb des Testabschnitts und der Forschungssitzung liegen. Grenzfälle ausschließen und zählen, nicht mit 2026 vervollständigen. Keine künftigen Skalierungswerte oder Labels in Modellinputs.
- Gleiche eligible Entscheidungs-/Zielzeilen für CNN, MLP und Nullprognose. Numerische Kennzahlen und Chartbilder sind unterschiedliche Darstellungen, nicht informationsgleich. Beide Input-Rezepte bleiben eingefroren.
- Keine vorab behauptete Anzahl finaler Prognosen. Tatsächliche Kohorte und Ausschlüsse werden deterministisch aus Quellqualität/Zeitregeln gebildet, nicht nach Ergebnissen.

## 4. Handelsregeln und Kosten

Die beiden Modelle nutzen dieselbe bereits vorhandene Long-Regel: Eintritt nur bei prognostizierter Bruttorendite **strikt größer null**, Menge 1, maximal eine offene Long-Position; andernfalls kein neuer Einstieg. Bestehende Priorität des zeitgesteuerten Ausstiegs, nächstes ausführbares Open und Exit nach zwei 15-Minuten-Intervallen unverändert. Kein Short, Stop/Target, Overnight-Halten, Hebel-/Positionsgrößentuning oder nachträglicher kostenabhängiger Signalschwellenwert.

Ein separates, positionsfreies Jahreskonto je Handelsregel mit internen Startmitteln 100000 Q. Monats-/Quartalswerte aus demselben fortlaufenden Jahresledger, keine Konto-Resets je Monat. Regeln müssen rechtzeitige geplante Exits ermöglichen; keine erfundene Schlussliquidation. Unerwartet offene Endpositionen werden als Integritätsproblem geprüft und nicht still geschlossen.

Eingefrorenes hypothetisches Forschungsprofil, identisch in beiden Originalmodell-Backtests:

- Voller symmetrischer Spread: **2,0 Punkte**.
- Slippage: **0,1 Punkt je Ausführung**.
- Separate Kommission: **0**.
- Preisraster: **0,001**; feste Menge und Mengenraster **1**.
- `allow_short=false`, `liquidate_at_end=false`; vollständiges Profil in der JSON-Referenzliste.

**Primär gilt das Standardprofil.** Vorab deklarierte Sensitivitäten halbieren/verdoppeln ausschließlich Spread, Slippage und Kommission. Prognosen, Eingänge, Regel, Menge und Marktquelle bleiben gleich. Alle Szenarien laufen durch denselben bestehenden Backtester; keine pauschale Gebührenkorrektur eines alten Ergebnisses. Die Halbkostenvariante darf ein negatives Standardergebnis nicht als Erfolg umetikettieren.

Bid-Quelle plus symmetrische Kosten ist ein Modell, keine Rekonstruktion historischer Ask-Ausführungen oder bestätigter Brokerkonditionen. Ergebnisse in simulierten Punkten je fester Einheit, nicht Euro oder versprochener Kontorendite.

## 5. Vorab deklarierte Referenzen und Auswertung

**Primäre Prognosekennzahl:** RMSE in Basispunkten auf sämtlichen gemeinsamen Testentscheidungen, jeweils gegen die Nullrendite-Vorhersage. MAE wird zusätzlich berichtet. Kein Umdeuten dieser Fehler in Trefferquote, Profit oder Signifikanz.

**Primäres Handelsergebnis:** Netto-Punkte bei Standardkosten, zusammen mit Referenzbewegung, modellierten Kosten, Tradeanzahl und maximalem Drawdown. Referenz: Nicht-Handeln mit unverändertem Konto und null Trades. Positive Netto-Punkte wären eine Beobachtung in diesem einen simulierten Jahr, kein Beweis robuster Profitabilität; negative Ergebnisse sind vollständig gültige Forschungsbefunde.

**Sekundäre nicht gelernte Handelskontrolle:** die bereits in AP1 festgelegte SMA4/8-Regel (Long, wenn SMA4 > SMA8, sonst kein neuer Einstieg), auf denselben eligible Zeitpunkten mit derselben Menge, Haltedauer und Kosten. Kein neuer Crossover-Adapter, keine Periodensuche. Für SMA wird kein erfundener numerischer Renditeforecast/MAE angegeben.

Damit: zwei gespeicherte Modelle, Nullprognose/Nicht-Handeln und eine feste SMA-Kontrolle; drei tatsächliche Handelspfade × drei Kostenszenarien = **neun Ledgers**, keine Fits. Alle Modell-/Kontroll-/Kostenergebnisse zeigen, keine nachträgliche Auswahl günstiger Jahre oder Szenarien.

Zusätzlich vorab deklarierte, rein beschreibende Monats-/Quartalsaufschlüsselungen und tatsächliche 2025-Eigenkapital-/Drawdown-Verläufe. Keine nachträgliche Marktregime-Suche, Konfidenz-/Signifikanzbehauptung oder Parameteränderung aus günstigen Teilgruppen. Zu AP8A/AP8B nur mit klarer Trennung von Entwicklungs- und Abschlussdaten einordnen; verschiedene Jahre sind kein kontrollierter Modellwettbewerb.

## 6. Vorgeschlagene Ausführung und Ressourcen — Freigabe offen

- **Null neue Fits.** Vorhersagen aus genau den beiden gespeicherten Modellartefakten; bevorzugt separat installiertes frameworkfreies Paket mit Torch/NumPy-Importen gesperrt.
- Ein budgetierter, sequenzieller finaler Daten-/Inferenz-/Neun-Ledger-Lauf: höchstens **3600 Sekunden Wall**, erfolgreich gemessene CPU **unter 2400 Sekunden**, Address-Space **2048 MiB**, ein Rechenthread. Das sind Obergrenzen, keine Laufzeitprognose. Entwicklung, rein synthetische Tests und unabhängige Verifikation werden separat als solche protokolliert.
- Eigener privater Ausgabeordner, exklusiver dauerhafter Invokationsclaim vor Öffnung des reservierten Quellenpfads; CPU/Wall/Memory/Parent-Death-/Lock-/Rezept-/Quellkontrollen und exakte geprüfte Skript-/Receipt-Bindung wie im verbesserten AP8B-Prozess.
- Kein stiller Retry, zusätzlicher Datenabruf, Modellwechsel oder neues Budget aus AP8A/AP8B. Bei Fehler/Timeout nach Testöffnung bleiben Claim, Teilartefakte und mögliche Ergebniseinsicht dokumentiert; vor jeder Fortsetzung gesonderte Entscheidung. Technische Wiederholbarkeit desselben eingefrorenen Ergebnisses ist keine Erlaubnis, nach dessen Sichtung Varianten zu optimieren.
- Vor Testöffnung: additive Implementierung, synthetische Daten/Labels für Zeitgrenzen, Leakage-, Modellidentitäts-, Inferenz-, Ledger-/Report- und Budgettests; vollständige Tests und unabhängiges Review auf eingefrorenem Code. Reale 2025-Daten nicht zum Debuggen verwenden. Alte 2024-only-Validatoren nicht abschwächen oder Jahreskonstanten monkeypatchen; eigener expliziter AP8C-Vertrag.
- Nach dem eingefrorenen Lauf: begrenzte frameworkfreie Wiederherstellung derselben Prognosen/Scorer und Ledger aus denselben gespeicherten Artefakten/Quellen, ohne weitere Fits oder Alternativen. Dieser rein verifizierende Replay wird vor Testöffnung mit eigener Wall/CPU-Grenze höchstens 3600/2400 Sekunden und 2048 MiB deklariert; nicht als zweiter Forschungsversuch zählen. **Genau eine Verifikationsinvokation mit eigenem dauerhaftem Claim, derselben No-Retry-Policy und keiner Budgetübertragung**; sie darf keinen fehlgeschlagenen Forschungslauf fertigstellen oder ersetzen. Scheitert Forschung oder Verifikation, keine erfolgreichen Abschlusszahlen behaupten und vor Fortsetzung gesondert entscheiden.

## 7. Abnahme und Abschluss

1. Nach ausdrücklicher Freigabe werden **die Hashes beider Dateien** `AP8C_FINAL_PROTOCOL.md` und `AP8C_REFERENCE_MODELS.json`, genaue Evaluatorversion, Eingangsmanifeste und Invokations-/Verifikationsbudgets gebunden. Die JSON-Datei ist nur Modell-/Ausführungs-/Quellensnapshot, kein allein ausführbarer Studienvertrag; Zeitfenster, Eligibility, Kontrollen und Budgets im Markdown gehören zwingend dazu. Änderungen danach benötigen eine sichtbare neue Protokollentscheidung, keine rückwirkende Umschreibung.
2. Modell-Dateien/Manifeste und historische Artefakte vor/nach unverändert, train-only Skalierer geprüft, gespeicherte Modell-/Rezept-/Checkpoint-Identität belegt. Exakte gemeinsame Testkohorte und alle Grenz-/Qualitätsausschlüsse offen.
3. Beide Modelle tatsächlich aus den gespeicherten Gewichten ausgewertet; vollständige Prognosen mit Quellen-/Zeitbindung. Trainingsframeworks, wenn nicht erforderlich, nicht installiert oder importiert. Keine Trainings-/Tuningaufrufe und kein Score-gesteuertes Checkpointing.
4. Jahresledger und alle neun Szenarien, Kosten, Fills, Equity/Drawdown und Monatsprojektionen rekonstruiert. **Gleiches-Code-Replay ist ein Reproduzierbarkeitsnachweis, keine unabhängige Korrektheitsprüfung.** Zusätzlich werden die numerischen Fehler-/Kosten-/Fill-/Kontoprojektionen in einer gesondert implementierten, ebenfalls vor Öffnung geprüften Checkrechnung gegen dieselben unveränderten Quellen/Artefakte abgeglichen; kein zweiter Simulator oder neuer Forschungsversuch. Beide Prüfumfänge werden einzeln offengelegt, keine unabhängige Prüfung behaupten, wenn nur derselbe Evaluator wiederholt wurde. Diese Checkrechnung gehört in denselben einmaligen Verifikationslauf und dessen Budget. Nicht-Handeln eindeutig separate Referenz; keine erfundenen SMA-Forecastfehler.
5. Ein unveränderlicher Abschlussbericht bindet AP8A, AP8B und AP8C mit ihren jeweiligen Datenrollen. Negativer Evidenzbefund ist ein zulässiger Abschluss. Keine Live-Trading-/Deployment-Empfehlung aus einem positiven Einzeljahr ableiten.
6. Selbstenthaltendes HTML mit allen Ergebnissen und klaren Einschränkungen; tatsächliche Desktop-/390px-/320px-Browserprüfung und numerische DOM-Reconciliation. Rohdaten, Gewichte und private Quellen bleiben privat.
7. Abschlussquittung trennt lokale technische Abnahme, Nutzerbewertung, Git-/Website-Veröffentlichung und den Status des reservierten Zeitraums. Commit/Push und Website-Publikation bedürfen separater Freigabe, keine Browser-Trainingsbuttons.

**Nach finaler Ergebniseinsicht ist 2025 für weitere davon beeinflusste Modellentscheidungen kein unberührter Test mehr.** Weiterentwicklung nutzt einen neuen Entwicklungs-/Holdout-Plan, nicht dieselben Daten mit neuem Etikett.

## 8. Jetzt zur Entscheidung

Freigabe genau dieses Protokolls einschließlich beider Referenzartefakte, SMA-Kontrolle, Kosten/Zeitraum sowie je eines begrenzten Auswertungs- und identischen Verifikationslaufs. Bis zu dieser Freigabe: **2025 geschlossen, keine neue Auswertung, keine Fits, keine Veröffentlichung.**
