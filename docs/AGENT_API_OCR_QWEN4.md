# Atlas-API für Agenten: Chandra-OCR und Qwen4-35B-A3B

Stand: 2026-12-05. Diese Seite beschreibt genau die zwei Bausteine, die ein
Dokumenten-Agent braucht: OCR mit `datalab-to/chandra-ocr-2` und Chat mit
`RadixArk/Qwen4-35B-A3B-NVFP4`. Alle übrigen Modelle und Endpunkte stehen in
[`MODELS_AND_ENDPOINTS.md`](MODELS_AND_ENDPOINTS.md). Was hier als „gemessen“
steht, wurde am 2026-12-05 am laufenden Server geprüft; was nicht geprüft ist,
steht in §7.

## 1. Zugang

| Zugriff | Basis-URL | Auth |
|---|---|---|
| Öffentlich (Reverse-Proxy) | `https://atlas.soliton-sh.net` | `Authorization: Bearer $ATLAS_TOKEN` (für `/convert` auch `X-API-Key`) |
| Lokal auf der Box | `http://127.0.0.1:11434` | keine |

- Der Proxy bricht Antworten ohne Daten nach etwa 60 s ab. Lange Anfragen
  deshalb streamen (Chat) oder asynchron einreichen (`/convert`).
- Body-Limit 32 MB. Jede Antwort trägt `X-Request-Id`.
- Fehlerformat: `{"error": {"message", "type", "code"}}`; `/convert` antwortet
  mit `{"success": false, "error", "error_code"}`.

## 2. Ein Modell zur Zeit

Der Server hält immer nur **ein** Modell im Speicher und wechselt nicht von
selbst (seit 2026-12-25). Der Agent wechselt mit
`POST /admin/models/switch` und `{"model": "<id>"}`; der Aufruf antwortet,
wenn alle Nodes das Modell geladen haben, und nennt in `concurrency`, wie
viele Anfragen gleichzeitig sinnvoll sind
([`MODELS_AND_ENDPOINTS.md`](MODELS_AND_ENDPOINTS.md) §2.4).
Für den Agenten folgt daraus:

- **OCR und Chat nicht mischen.** Erst alle Dokumente durch die OCR, dann die
  Chat-Phasen. Jeder Wechsel leert außerdem den Präfix-Cache von Qwen4 (§4.5).
- **Vor jeder Phase wechseln.** Eine Anfrage an ein nicht geladenes Modell
  wird mit `409 model_not_loaded` abgelehnt, während eines Wechsels mit
  `503 model_switching` und `Retry-After`. Der Wechsel wartet, bis alle
  laufenden und wartenden Anfragen fertig sind.
- **`X-Atlas-Session` zurückschicken.** Den Header aus der Antwort bei der
  nächsten Anfrage desselben Gesprächs mitsenden, damit sie auf dem Node mit
  dem passenden Cache landet.
- `GET /v1/models` zeigt je Modell unter `atlas.loaded`, ob es gerade geladen
  ist, dazu Kontextfenster, Sitzungen, Eingabearten und Sampling-Vorgaben.
  `GET /health` nennt das geladene Modell.

## 3. OCR mit Chandra

Zwei Oberflächen für dasselbe Modell. Für mehrseitige Dokumente ist
`/convert` die richtige Wahl.

### 3.1 Asynchron: `POST /convert` (Datalab-kompatibel)

```bash
# 1) Einreichen (multipart)
curl -s "$BASE/convert" -H "X-API-Key: $ATLAS_TOKEN" \
  -F file=@selbstauskunft.pdf -F page_range=0-99
# → {"success": true, "request_id": "<id>", "request_check_url": ".../convert/<id>",
#    "estimated_seconds": 37}

# 2) Abfragen, bis status "complete" oder "failed" ist
curl -s "$BASE/convert/<id>" -H "X-API-Key: $ATLAS_TOKEN"

# 3) Abbrechen (idempotent)
curl -s -X DELETE "$BASE/convert/<id>" -H "X-API-Key: $ATLAS_TOKEN"
```

Formfelder:

| Feld | Bedeutung |
|---|---|
| `file` | Pflicht. PDF oder Bild (PNG/JPEG/WebP). |
| `page_range` | 0-basiert, z. B. `0,2-5,9`. Ohne Angabe alle Seiten. |
| `max_pages` | Obergrenze der Seitenzahl (≥ 1). |
| `skip_cache` | `true`: Ergebnis-Cache umgehen. |
| `accepted_processing_time` | Sekunden, die der Client höchstens wartet (§5). |
| `mode`, `output_format`, `extras` u. a. | werden angenommen und ignoriert. |

Antworten von `GET /convert/<id>`:

| `status` | Inhalt |
|---|---|
| `pending`, `processing` | `{"status", "success": null, "request_id"}` |
| `complete` | Marker-Dokument: `markdown`, `html`, `json` (Blockbaum mit `block_type`, `bbox`, `polygon`, `children`, `section_hierarchy`), `images`, `metadata` (u. a. `failed_pages`), `atlas` |
| `failed` | `{"status": "failed", "success": false, "error", "error_code"}` |

- Unbekannte oder abgelaufene Jobs: `404`, `error_code: unknown_request`
  (auch nach einem Server-Neustart).
- Nur `error_code: unprocessable_document` bedeutet „das Dokument ist schuld“;
  alle anderen Codes (`capacity_exceeded`, `unavailable`, `internal_error`,
  `document_too_large`, `payload_too_large`, `invalid_request`) sind
  serverseitig oder betreffen die Anfrage.
- Einzelne fehlgeschlagene Seiten stehen in `metadata.failed_pages`; der Job
  ist dann trotzdem `complete`. Der Agent muss das Feld prüfen.
- Ergebnisse sind inhaltsadressiert gecacht: dasselbe Dokument liefert
  dieselben Block-IDs.
- Ein Job, den niemand abfragt, wird nach einer Leerlaufzeit abgebrochen.
  Regelmäßig pollen (alle 2–5 s).

### 3.2 Synchron: `POST /v1/ocr`

```bash
curl -s "$BASE/v1/ocr" -H "Authorization: Bearer $ATLAS_TOKEN" \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"data:application/pdf;base64,$(base64 -w0 seite.pdf)\",
       \"page_range\": \"0-1\", \"include_images\": false}"
```

| Feld | Standard | Bedeutung |
|---|---|---|
| `image` | Pflicht | `data:`-URI oder rohes Base64 eines Bildes oder PDFs |
| `page_range` | alle | nur PDF, 0-basiert |
| `prompt_type` | `ocr_layout` | oder `ocr` (ohne Layout) |
| `model` | das OCR-Modell | wenn gesetzt, muss es das OCR-Modell sein |
| `max_tokens` | 12384 | je Seite |
| `max_retries` | 6 | Wiederholungen bei entgleister Ausgabe; 0 schaltet sie ab |
| `include_headers_footers` | `false` | Kopf- und Fußzeilen behalten |
| `include_images` | `true` | Bild- und Abbildungsblöcke liefern |
| `accepted_processing_time` | keine | Sekunden (§5) |

Antwort: `{"model", "pages": [...], "usage": {"prompt_tokens", "completion_tokens"}}`.
Je Seite: `page`, `html`, `markdown`, `chunks` (Layout-Blöcke `{label, bbox:
[x0, y0, x1, y1], content}` in Pixeln des hochskalierten Seitenbilds),
`images` (WebP-Ausschnitte als Base64), `retries`.

### 3.3 Hinweise für den Agenten

- **Seitenanker selbst setzen.** Die OCR liefert Seiten getrennt (`pages[i]`
  bzw. den Blockbaum je Seite). Wer im Chat `[Seite N]` zitieren will, baut
  den Dokumenttext selbst aus den Seiten zusammen und setzt die Marke vor jede
  Seite. `page` und `page_range` zählen ab 0.
- **Das OCR-Markdown aufbewahren.** Es ist die Grundlage für die
  Zitatprüfung (§4.7) und für einen stabilen Präfix (§4.5).

## 4. Chat mit Qwen4-35B-A3B

`POST /v1/chat/completions`, OpenAI-kompatibel. Modell-ID:
`RadixArk/Qwen4-35B-A3B-NVFP4`. Das OpenAI-SDK funktioniert mit
`base_url=$BASE/v1`.

### 4.1 Eckdaten

| | |
|---|---|
| Kontextfenster | 1 048 576 Token je Sitzung, 4 Sitzungen |
| Eingaben | Text und Bild (`image_url` als `data:`-URI oder Base64, keine http-URLs) |
| Tempo (gemessen) | Einlesen etwa 600 Token/s; Ausgabe 21,5 Token/s, mit MTP 28–48 bei einer einzelnen Sitzung |
| Gleichzeitige Anfragen | bis 4 in einem gemeinsamen Rechenschritt. Gemessen ohne MTP, Token/s je Sitzung bei 1 / 2 / 3 / 4 Sitzungen: 21,5 / 17,5 / 15,0 / 12,6 (gesamt 21,5 / 35 / 45 / 50). MTP greift nur bei genau einer aktiven Sitzung |
| Schriften | chinesische, japanische und koreanische Zeichen kann das Modell auf diesem Server nicht ausgeben (`suppress_cjk_tokens`) |

### 4.2 Denken

Das Modell denkt ohne Angabe auf Stufe `high`. Die Gedanken kommen getrennt
als `message.reasoning_content` (Stream: `delta.reasoning_content`).

| Ziel | Feld |
|---|---|
| Stufe wählen | `"reasoning_effort": "low" \| "high" \| "xhigh"` (oder `"reasoning": {"effort": …}`) |
| Denken aus | `"chat_template_kwargs": {"enable_thinking": false}` (oder `"reasoning": {"effort": "none"}`) |
| Budget | `"thinking": {"budget_tokens": 1024}`; ohne Budget beendet das Modell sein Denken selbst |

- **Denk-Token zählen zu `max_tokens`.** Endet eine Antwort im Denken, ist
  `finish_reason: "length"`, `content` leer und der Text steht in
  `reasoning_content`. Dann mit größerem Limit wiederholen. Ohne `max_tokens`
  gilt der Rest des Kontextfensters.
- Auf niedrigen Stufen überspringt das Modell das Denken oft ganz;
  `reasoning_content` ist dann leer. Das ist kein Fehler.
- `usage.completion_tokens_details.reasoning_tokens` zählt die Denk-Token.

### 4.3 Sampling

Ohne Angabe gelten die Werte der Modellkarte, getrennt nach Modus:

| Modus | temperature | top_p | top_k | presence_penalty |
|---|---|---|---|---|
| mit Denken | 1,0 | 0,95 | 20 | 0 |
| ohne Denken | 0,7 | 0,80 | 20 | 1,5 |

Für Prüfläufe mit wörtlichen Zitaten ausdrücklich `"temperature": 0` und
`"presence_penalty": 0` mitschicken. Der Standardwert 1,5 ohne Denken bestraft
schon verwendete Wörter und verfälscht Zitate. `seed` wird unterstützt.

### 4.4 Tools und strukturierte Ausgabe

- **Tools:** `tools` und `tool_choice` wie bei OpenAI. Ein Tool-Aufruf je
  Zug (`parallel_tool_calls` wird angenommen, ändert nichts). Die Argumente
  sind durch das Schema des Tools erzwungen. Gemessen auf `low`, `medium`,
  `high` und ohne Denken. Im Stream kommen Aufrufe als `delta.tool_calls`.
- **JSON nach Schema:** `"response_format": {"type": "json_schema",
  "json_schema": {"name": …, "strict": true, "schema": {…}}}`. Die Antwort in
  `content` ist gültiges JSON nach dem Schema, mit und ohne Denken, gestreamt
  und nicht gestreamt (gemessen). `json_object` gibt es ebenfalls.
- Sind `tools` und `response_format` beide gesetzt, gilt die Tool-Grammatik.
  Für eine reine Schema-Antwort die Tools weglassen oder
  `"tool_choice": "none"` setzen.

### 4.5 Präfix-Cache: gleiche Dokumente nicht neu einlesen

Der Server merkt sich den Rechenzustand eines Prompts alle 512 Token und an
der letzten 16-Token-Grenze vor dem Prompt-Ende. Eine Anfrage mit gleichem
Anfang setzt am tiefsten gemeinsamen Punkt auf.

Gemessen mit 12 663 Token Prompt: erste Anfrage 21,5 s bis zum ersten Token,
identische Wiederholung 0,4 s, gleiches Dokument mit anderer Frage 1,3 s.

Regeln für den Client:

1. **Das Dokument an den Anfang, die wechselnde Frage ans Ende.** Der Cache
   greift nur auf einen gemeinsamen Anfang. Die Zuordnung hängt an den ersten
   1024 Token: Systemnachricht und Dokument müssen dort Byte für Byte gleich
   sein (keine Zeitstempel, keine Lauf-IDs, gleiche Denk-Einstellung, denn die
   Stufe steht in der ersten Systemzeile).
2. **Gleiche Tool-Liste und gleiche Systemnachricht** in allen Anfragen eines
   Laufs. Die Tool-Definitionen stehen im Prompt vor den Nachrichten; eine
   geänderte Liste verschiebt alles dahinter.
3. **Treffer prüfen:** `usage.prompt_tokens_details.cached_tokens`.
4. **Chat:** den Verlauf unverändert wieder mitschicken. Der Server setzt am
   Ende des vorigen Prompts auf und liest nur die letzte Antwort und die neue
   Nachricht ein.
5. Nach einem Modellwechsel (also auch nach einem OCR-Lauf) und nach einem
   Server-Neustart holt der Server die Sitzung von der NVMe zurück, wenn
   die Anfrage fertig gelaufen war. Gemessen mit 12 662 Token: 791 Blöcke in
   51 ms geladen, Antwort identisch. Sitzungen liegen dort 24 Stunden seit dem
   letzten Zugriff (länger mit `X-Atlas-Session-Retention-H`, bis 720). Die Wartezeit auf den Modellwechsel selbst bleibt.

### 4.6 Streaming

`"stream": true` liefert Server-Sent Events. Für die Token-Zahlen
`"stream_options": {"include_usage": true}` setzen; der letzte Datenblock
trägt dann `usage`. Der Stream endet mit `data: [DONE]`. `logprobs` und
`top_logprobs` werden unterstützt, auch für das erste Token.

### 4.7 Was der Client selbst sicherstellen muss

- **Zitate prüfen.** Der Server garantiert die JSON-Form, nicht den Inhalt.
  Jedes Zitat per Textvergleich gegen das OCR-Markdown der genannten Seite
  prüfen und Befunde ohne Treffer verwerfen oder nachlaufen lassen.
- **Abbruchgründe auswerten:** `finish_reason` `stop` (fertig), `length`
  (Limit, siehe §4.2), `tool_calls`.
- **Reproduzierbarkeit:** Bei `temperature: 0` ist eine Antwort mit
  Cache-Treffer nicht immer zeichengleich mit der frisch gerechneten (in etwa
  der Hälfte der Testläufe wich sie mitten im Text ab; Ursache offen). Mit
  `"logprobs": true` waren die Antworten in 15 von 15 Läufen identisch. Wer
  einen Prüflauf streng reproduzieren muss, schickt bis zur Behebung
  `logprobs` mit.

### 4.8 Beispiel: Prüffrage gegen ein Dokument

```python
from openai import OpenAI
client = OpenAI(base_url=f"{BASE}/v1", api_key=TOKEN)

SYSTEM = "Du prüfst eine Selbstauskunft gegen einen Prüfkatalog. Zitiere wörtlich mit [Seite N]."
DOKUMENT = "\n\n".join(f"[Seite {i + 1}]\n{md}" for i, md in enumerate(seiten_markdown))

def pruefe(frage: str, schema: dict) -> str:
    stream = client.chat.completions.create(
        model="RadixArk/Qwen4-35B-A3B-NVFP4",
        messages=[
            {"role": "system", "content": SYSTEM},            # in jedem Aufruf gleich
            {"role": "user", "content": DOKUMENT},            # in jedem Aufruf gleich
            {"role": "user", "content": frage},               # wechselt
        ],
        temperature=0, presence_penalty=0, max_tokens=4000,
        response_format={"type": "json_schema",
                         "json_schema": {"name": "befund", "strict": True, "schema": schema}},
        stream=True, stream_options={"include_usage": True},
    )
    text = ""
    for chunk in stream:
        if chunk.choices:
            text += chunk.choices[0].delta.content or ""
        if chunk.usage:
            print("cached:", chunk.usage.prompt_tokens_details.cached_tokens)
    return text
```

## 5. Fristen: `accepted_processing_time`

Atlas-Erweiterung, Sekunden als Zahl. Der Server schätzt die Dauer vorab und
lehnt mit `503 capacity_exceeded` ab, wenn er die Frist nicht halten kann. Bei
JSON-Endpunkten ein Body-Feld, bei `/convert` ein Formfeld. Die Schätzung
steht im Antwort-Header `X-Atlas-Estimated-Seconds` bzw. bei `/convert` in
`estimated_seconds`. Ein serverseitiges Zeitlimit je Anfrage gibt es sonst
nicht. Für Qwen4 beruht die Schätzung auf 652 Token/s Einlesen und 45,5 ms je
Ausgabe-Token bei einer Sitzung (ohne MTP und ohne Cache-Treffer gerechnet,
also vorsichtig).

## 6. Fehler, die der Client behandeln muss

| Status | `code` | Bedeutung | Reaktion |
|---|---|---|---|
| 409 | `model_not_loaded` | angefragtes Modell ist nicht das geladene | `POST /admin/models/switch`, dann erneut |
| 503 | `model_switching` | ein Modellwechsel läuft | nach `Retry-After` erneut |
| 503 | `capacity_exceeded` | Frist nicht haltbar oder Server ausgelastet | später erneut, Frist prüfen |
| 429 | `model_queue_full` | Warteschlange des Modells voll | nach `Retry-After` erneut |
| 400 | `context_length_exceeded` | Prompt größer als das Fenster | kürzen |
| 400 | `model_wrong_category` | z. B. das OCR-Modell am Chat-Endpunkt | richtigen Endpunkt nehmen |
| 404 | `model_not_found` | Modell-ID unbekannt | ID aus `/v1/models` nehmen |

## 7. Nicht geprüft (Stand 2026-12-05)

- Die OCR-Endpunkte wurden an diesem Tag nicht erneut getestet; die
  Beschreibung folgt dem Code und der bisherigen Doku.
- Der Präfix-Cache mit Dokumenten über 12 700 Token. Der Server hält 16
  Zustands-Schnappschüsse; bei sehr langen Dokumenten werden die ältesten
  verdrängt. Das tiefste gemeinsame Stück sollte erhalten bleiben, gemessen
  ist das nicht.
- Der Präfix-Cache mit Bildern im Prompt.
- Mehrere Tool-Züge hintereinander in einem langen Chat.
