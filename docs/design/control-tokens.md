# Steuertoken: was der Server schützt und was ein Client tun muss

Stand: 2026-12-04. Gilt für alles, was der Server über das Chat-Template
tokenisiert: `/v1/chat/completions`, die Token-Zählung des Anthropic-Pfads,
OCR und Zusammenfassung. Für `/v1/messages` selbst ist nicht nachgeprüft, ob
jeder Weg über dieses Template läuft. Code: `crates/spark-server/src/tokenizer/{data_guard,guard_request}.rs`,
Tests `guard_tests.rs`.

## 1. Was Steuertoken sind

Ein Modell liest keine Zeichen, sondern Zahlen (Tokens). Normale Wörter
werden in Teilstücke zerlegt. Daneben gibt es reservierte Tokens, die keine
Wörter sind, sondern die Struktur des Gesprächs tragen: Anfang und Ende einer
Nachricht, Denkabschnitt, Werkzeugaufruf, Platzhalter für Bilder. Das sind
Steuertoken. Jedes hat eine Schreibweise (`<|im_end|>`) und eine feste Nummer.

Das Chat-Template setzt die Unterhaltung zu einem einzigen Text zusammen und
schreibt dabei diese Schreibweisen an die richtigen Stellen. Der Tokenizer
macht aus jeder Schreibweise das Steuertoken — egal, ob sie vom Template
stammt oder zufällig oder absichtlich in einer Nachricht, einer Webseite oder
einem Tool-Ergebnis steht. Steht `<|im_end|>` mitten in einem Tool-Ergebnis,
hält das Modell die Nachricht dort für beendet und liest den Rest als neue
Anweisung. So lassen sich fremde Befehle einschleusen (Prompt-Injection).

## 2. Was der Server jetzt tut

**Nur was das Template oder der Server selbst schreibt, kann ein Steuertoken
werden. Alles, was aus der Anfrage stammt, wird als gewöhnlicher Text
tokenisiert.**

Als Daten der Anfrage gelten:

| Feld | Bemerkung |
|---|---|
| `messages[].content` | als String oder als Textteile (`{"type":"text","text":…}`), in jeder Rolle |
| `messages[].reasoning_content` / `reasoning` | |
| `messages[].name`, `messages[].tool_call_id` | |
| `messages[].tool_calls[].function.name` | |
| `messages[].tool_calls[].function.arguments` | alle Zeichenketten und Schlüssel, beliebig tief |
| `tools[]` | alle Zeichenketten und Schlüssel der Tool-Definitionen (Beschreibungen kommen oft von Dritten, z. B. MCP-Servern) |

Nicht als Daten gelten Rollen, Typen von Inhaltsteilen und Bild-/Audio-Teile
(`{"type":"image_url",…}`): daraus erzeugt das Template die Platzhalter-Token
selbst.

Welche Schreibweisen der Server als Steuertoken behandelt, bestimmt er je
Modell beim Laden und schreibt sie ins Log („Request data is tokenized
without these N control tokens“):

1. jedes Token, das der Tokenizer des Modells als `special` führt,
2. jedes zusätzliche Token, dessen Schreibweise im Chat-Template steht,
3. die Tags, auf die die Parser des Servers reagieren: `<think>`, `</think>`,
   `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`.

Zusätzliche Tokens, die für das Modell normaler Text sind (bei Gemma etwa
`<table>` oder der Zeilenumbruch), gehören nicht dazu und bleiben unverändert.

### Steuertoken der vorhandenen Modellfamilien

| Familie | Steuertoken |
|---|---|
| Qwen4-35B-A3B (27) | `<\|endoftext\|>`, `<\|im_start\|>`, `<\|im_end\|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<\|vision_start\|>`, `<\|vision_end\|>`, `<\|vision_pad\|>`, `<\|image_pad\|>`, `<\|video_pad\|>`, `<\|audio_start\|>`, `<\|audio_end\|>`, `<\|audio_pad\|>`, `<\|object_ref_start\|>`, `<\|object_ref_end\|>`, `<\|box_start\|>`, `<\|box_end\|>`, `<\|quad_start\|>`, `<\|quad_end\|>`, `<tts_pad>`, `<tts_text_bos>`, `<tts_text_eod>`, `<tts_text_bos_single>` |
| Qwen3-Next, Qwen3.5/3.6/3.8, Qwen3-VL, Flash-Next (18–20) | wie oben ohne die Audio- und `tts`-Token; `<think>`/`</think>` nur, wo der Tokenizer sie kennt |
| Gemma-4 (24) | `<bos>`, `<eos>`, `<pad>`, `<unk>`, `<mask>`, `<\|turn>`, `<turn\|>`, `<\|channel>`, `<channel\|>`, `<\|think\|>`, `<\|tool>`, `<tool\|>`, `<\|tool_call>`, `<tool_call\|>`, `<\|tool_response>`, `<tool_response\|>`, `<\|"\|>`, `<\|image>`, `<image\|>`, `<\|image\|>`, `<\|audio>`, `<audio\|>`, `<\|audio\|>`, `<\|video\|>` |
| Gemma-3 / TranslateGemma (8) | `<bos>`, `<eos>`, `<pad>`, `<unk>`, `<start_of_turn>`, `<end_of_turn>`, `<start_of_image>`, `<image_soft_token>` |

Die verbindliche Liste eines Modells ist die Log-Zeile beim Laden.

### Was mit einer Schreibweise in den Daten passiert

- Sie bleibt als Text erhalten. Das Modell liest `<|im_end|>` dann als die
  Zeichen `<`, `|`, `im`, `_end`, … und nicht als Ende der Nachricht.
- Texte ohne eine solche Schreibweise werden Token für Token wie bisher
  tokenisiert.
- Das Template wertet eine Schreibweise in Daten auch nicht mehr selbst aus
  (einige Templates suchen im Text nach `</think>` oder `<tool_response>`).
- Die Tokenisierung entspricht dem Referenz-Encoder des Modells. Geprüft am
  Beispiel aus dem Qwen4-Checkpoint: eine Nutzernachricht, die auf ` <think>`
  endet, ergibt die Token 361, 26003, 29 (Text) und nicht 248068.
- Die Zeichen U+FDD0 bis U+FDEF (Unicode-Nichtzeichen) benutzt der Server
  intern als Markierung; in Daten werden sie durch U+FFFD ersetzt.

### Vom Server geschriebener Text

Bei Tool-Anfragen stellt der Server die Anleitung des Tool-Parsers an den
Anfang der System-Nachricht. Sie nennt die Tool-Call-Tags absichtlich und
behält ihre Steuertoken. Die Tool-Definitionen darin und der System-Text des
Clients dahinter sind Daten.

## 2a. Ausgabe: nur das Steuertoken selbst ist Struktur

Auch in der Antwort des Modells gilt: Struktur entsteht nur durch das
Steuertoken. Schreibt das Modell `<think>`, `</think>` oder `<tool_call>` als
Text (etwa wenn es den Text einer Nachricht zitiert oder ein Format erklärt),
besteht die Zeichenfolge aus gewöhnlichen Token — gemessen bei Qwen4: ein
echter Tool-Call beginnt mit Token 248058, ein zitiertes `<tool_call>` sind
die Token 361, 13766, 13042, 29. Der Server erkennt Denken und Tool-Calls nur
noch am Steuertoken; Zitate kommen vollständig als `content` beim Client an,
gestreamt wie ungestreamt. (Vorher schnitt der Stream die Antwort an einem
zitierten Tag ab.)

Technisch: Beim Dekodieren wird jede Schreibweise, die gewöhnliche Token
ergeben haben, intern vor ihrem letzten Zeichen unterbrochen, damit kein
Parser sie erkennt; an allen Stellen, an denen Text den Server verlässt
(Stream-Chunks, fertige Antwort), wird die Unterbrechung wieder entfernt.
Da sie vor dem letzten Zeichen sitzt, ändert sich nie Text, der schon
gestreamt wurde.

## 3. Was ein Client tun muss (die Gegenseite)

**Regel: Struktur wird über die Felder der API ausgedrückt, nie über
Schreibweisen im Text.**

| Zweck | So | Nicht so |
|---|---|---|
| Rolle einer Nachricht | `{"role":"system"\|"user"\|"assistant"\|"tool", …}` | `<\|im_start\|>user…` im Text |
| Denken einer früheren Antwort mitgeben | `reasoning_content` der Assistant-Nachricht | — |
| Denken an- oder abschalten | `chat_template_kwargs: {"enable_thinking": false}` | `<think></think>` an den Prompt hängen |
| Denkstufe | `reasoning_effort` (`"low"`, `"medium"`, `"high"`, `"xhigh"`) oder `reasoning: {"effort": …}` | Text „Reasoning effort is …“ |
| Werkzeuge anbieten | `tools: [{"type":"function","function":{…}}]` | `<tools>…</tools>` im System-Text |
| Früheren Werkzeugaufruf mitgeben | `tool_calls` der Assistant-Nachricht | `<tool_call>…</tool_call>` in `content` |
| Werkzeugergebnis | Nachricht mit `role: "tool"`, `tool_call_id`, `content` | `<tool_response>…</tool_response>` in einer User-Nachricht |
| Bild | Inhaltsteil `{"type":"image_url","image_url":{"url":…}}` | `<\|image_pad\|>` im Text |

Im Einzelnen:

1. **Nichts maskieren.** Text aus Dateien, Webseiten, Tool-Ergebnissen oder
   Nutzereingaben wird unverändert geschickt. Der Server macht ihn
   ungefährlich; eigenes Entfernen oder Ersetzen der Tags ist nicht nötig und
   verfälscht den Text nur.
2. **Antworten zurückgeben, wie sie kamen.** Aus einer Antwort gehören
   `content`, `reasoning_content` und `tool_calls` getrennt in die nächste
   Anfrage. Wer das Denken nicht zurückgeben will, lässt `reasoning_content`
   weg.
3. **Ausnahme: Denkblock am Anfang.** Beginnt der `content` einer
   Assistant-Nachricht mit `<think>…</think>` und fehlt `reasoning_content`,
   nimmt der Server den Block als Denken und den Rest als Antwort. Das ist die
   einzige Stelle, an der ein Tag im Text Struktur bedeutet, und nur in genau
   dieser Form. Ein `<think>` weiter hinten ist Text.
4. **Tool-Argumente** kommen wie bei OpenAI als JSON-String in
   `function.arguments`.
5. **Wer Steuertoken wirklich selbst setzen will** (eigenes Prompt-Format,
   Tests), benutzt `/v1/completions`: dort wird der Prompt als Ganzes
   tokenisiert, und jede Schreibweise wird zum Steuertoken. Der Client trägt
   dann die Verantwortung für alles, was er in den Prompt einsetzt.

### Was der Client aus der Antwort liest

| Feld | Inhalt |
|---|---|
| `choices[].message.content` (Stream: `delta.content`) | die Antwort, ohne die Steuertoken für Denken und Tool-Calls; vom Modell zitierte Tags stehen als Text darin |
| `…reasoning_content` (Stream: `delta.reasoning_content`) | das Denken, falls an |
| `…tool_calls[]` (Stream: `delta.tool_calls[]`) | `id`, `function.name`, `function.arguments` (JSON-String; im Stream in Stücken, die über `index` zusammengehören) |
| `usage` | `prompt_tokens`, `completion_tokens`, `completion_tokens_details.reasoning_tokens` |

Der Client sollte in `content` nie selbst nach `<think>` oder `<tool_call>`
suchen.

## 4. Randfälle

| Fall | Verhalten |
|---|---|
| Schreibweise in einer Nutzernachricht, einem Tool-Ergebnis, einer System-Nachricht | Text |
| Schreibweise im Namen oder in der Beschreibung eines Tools, in einem Schlüssel des Schemas | Text |
| Schreibweise in Tool-Argumenten, auch verschachtelt und als Schlüssel | Text |
| Schreibweise im früheren `reasoning_content` | Text |
| Mehrere Schreibweisen hintereinander, ohne Leerzeichen, über Zeilen | jede einzeln Text |
| Schreibweise in der URL eines Bildteils | unverändert (wird nicht als Text ins Template geschrieben) |
| Nachgeahmte Server-Anleitung im System-Text des Clients | Text; als Server-Text zählt nur der Anfang der ersten Nachricht, den der Server selbst gesetzt hat |
| Leerraum am Anfang oder Ende eines Textes mit Schreibweise | bleibt außerhalb der Markierung, das Kürzen durch das Template wirkt weiter |
| Interne Markierungszeichen im Text | werden zu U+FFFD |
| Vokabular, das ein Steuertoken auch als gewöhnliches Stück enthält | der Text wird so lange geteilt, bis kein Steuertoken entsteht; gelingt das nicht, wird die Anfrage mit einem Fehler abgelehnt |
| Token, die nur wie Tags aussehen, aber normaler Text des Modells sind (`<table>` bei Gemma) | wie bisher |

## 5. Grenzen

- **Ausgabeseite, XML-Innenteil.** Zitiert das Modell eine Steuertoken-
  Schreibweise (`<think>`, `<tool_call>`) als Text, bleibt sie Text (§2a).
  Die XML-Teile *innerhalb* eines Tool-Calls (`<function=…>`,
  `<parameter=…>`) sind dagegen auch bei echten Aufrufen gewöhnliche Token;
  zitiert das Modell sie bei aktiven Tools außerhalb eines Aufrufs, kann der
  Parser sie weiter als Aufrufteil lesen.
- **Andere Endpunkte.** Rerank, Embedding, Übersetzung und Bildgenerierung
  bauen ihren Prompt nicht über das Chat-Template; dort ist der Schutz noch
  nicht eingebaut. `/v1/completions` ist absichtlich ungeschützt (§3 Nr. 5).
- **Nicht jede Tokenizer-Art.** Der Abgleich mit dem Referenz-Encoder ist für
  die Byte-BPE-Tokenizer der Qwen-Familie geprüft. Bei Gemma und Mistral ist
  geprüft, dass keine Schreibweise zum Steuertoken wird; die Token direkt
  neben einer Schreibweise können sich dort von der Referenz unterscheiden.
- **Aktiv erst nach einem Neustart** mit der neuen Binary.

## 6. Prüfung

`cargo test -p spark-server --lib tokenizer::` (33 Tests). Mit
heruntergeladenen Modellen zusätzlich:

```bash
ATLAS_QWEN4_MOE_SNAPSHOT=<snapshot> ATLAS_GUARD_MODEL_DIRS=<dir>:<dir>… \
  cargo test -p spark-server --lib tokenizer:: -- --include-ignored
```

- Referenzvektor des Qwen4-Checkpoints (31 Token) stimmt.
- Einschleusungen in Nutzertext, Tool-Ergebnis, Tool-Argument und
  Tool-Beschreibung ändern die Zahl der Steuertoken im Prompt nicht.
- Für die Tokenizer aller 16 heruntergeladenen Modelle: der Schutz lässt
  sich aufbauen, gewöhnlicher Text wird identisch tokenisiert, keine
  Schreibweise in Daten ergibt ein Steuertoken.
