# Atlas — verfügbare Modelle und Endpunkte

Stand: 2026-12-05, Deployment auf der GB10-Box (`serve.sh`, Commit `3df22a2a4`;
Kontext, Modalitäten und `max_tokens` in §2.3 an diesem Tag aus `GET /v1/models`
und den Ladezeilen des Servers übernommen).
Modellwechsel, Sessions, Cluster und Concurrency (§2.1, §2.4, §3, §4.11, §5)
am 2026-12-25 auf den Stand des Codes gebracht: Modelle wechseln nur noch
über die Wechsel-API. Dieser Teil ist durch Tests belegt, auf dem Cluster
noch nicht nachgemessen.
Quelle für die Modellliste ist der laufende Server (`GET /v1/models`),
Quelle für das Verhalten der Endpunkte ist `crates/spark-server/src/`.
Die vollständige Kompatibilitätsmatrix aller unterstützten Checkpoints steht
in [`GB10_DEPLOYMENT_GUIDE.md`](GB10_DEPLOYMENT_GUIDE.md) §2; dieses Dokument
beschreibt, was auf **diesem** Deployment konfiguriert ist und wie man es anspricht.

## 1. Basis-URL und Authentifizierung

| Zugriff | Basis-URL | Auth |
|---|---|---|
| Öffentlich (hinter Reverse-Proxy) | `https://atlas.soliton-sh.net` | `Authorization: Bearer $ATLAS_TOKEN` (alternativ `X-API-Key: $ATLAS_TOKEN` für Datalab-Clients) |
| Lokal auf der Box / im Dev-Container | `http://127.0.0.1:11434` | keine |

Hinweise:

- Der Reverse-Proxy hat ein Read-Timeout von ca. 60 s. Lange Anfragen
  (Bildgenerierung, große OCR-Dokumente, der Modellwechsel selbst)
  gehören auf die lokale URL oder in den asynchronen `/convert`-Pfad.
- `/health`, `/health/live` und `/metrics` sind nie auth-geschützt.
  Alles unter `/v1/`, `/admin`, `/internal`, `/cluster`, `/convert`, `/tokenize`,
  `/detokenize` ist es, sobald der Server mit `--require-auth` läuft bzw.
  der Proxy davor steht.
- Für den OpenAI-SDK-Client reicht `base_url=<BASE>/v1` und ein beliebiger
  `api_key` (lokal) bzw. der echte Token (öffentlich). Siehe
  [`examples/python/chat_completions.py`](../examples/python/chat_completions.py).

```bash
export ATLAS_BASE_URL=https://atlas.soliton-sh.net
export ATLAS_TOKEN=...   # nicht ins Repo
curl -s "$ATLAS_BASE_URL/v1/models" -H "Authorization: Bearer $ATLAS_TOKEN" | jq '.data[].id'
```

## 2. Modelle auf diesem Deployment

Die Modelle sind per Kategorie konfiguriert (`ATLAS_PRESEED_<KATEGORIE>` in
`serve.sh` / `.devpod/atlas-gb10.env`). Jedes Modell ist auf **eine** Kategorie
und damit auf **einen** Satz Endpunkte festgelegt. Ein Modell am falschen
Endpunkt ergibt `400 model_wrong_category`; ein unbekanntes Modell ergibt
`404 model_not_found` mit der Liste der verfügbaren Modelle im Body; ein
bekanntes, aber gerade nicht geladenes Modell ergibt `409 model_not_loaded`
(§2.4).

### 2.1 Generative Modelle (Chat, Completions, Responses, Anthropic Messages)

| Modell-ID (`model`) | Was es ist | Besonderheiten |
|---|---|---|
| `nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4` | 80B MoE (3B aktiv), Reasoning-Modell | Denkt immer (Template-forciert), `reasoning_content` wird separat ausgegeben. Schnellstes Modell im Set, ~75 tok/s Decode, mit MTP mehr. |
| `vincentzed-hf/Qwen3-Coder-Next-NVFP4` | 80B MoE (3B aktiv), Coding-Spezialist | Tool-Calling mit `qwen3_coder`-Parser. Agentische Qualität sinkt nach ca. 5–8 Tool-Runden (Modell-Eigenschaft). |
| `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | 30B MoE (3B aktiv), **Vision** | Bild-Eingabe über `image_url` in den Messages. Kein Thinking. |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | 95 GiB MoE, Reasoning, Architektur wie Qwen4 | Denkt per Default (Stufe `low`). Langsam: ~14 tok/s, mit MTP 14–23. Präfix-Cache wie Qwen4 (dort gemessen, hier nicht). |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 35B MoE (3B aktiv), Reasoning, 1M Kontext | Denkt per Default (Stufe `high`, `reasoning.effort` wählt die Stufe), NVFP4-KV, Text und Bild, Präfix-Cache. Client-Leitfaden: [`AGENT_API_OCR_QWEN4.md`](AGENT_API_OCR_QWEN4.md). |

**Ein Modell zur Zeit:** Es ist immer nur **ein** Modell im Speicher — über
alle Kategorien hinweg, Whisper und Qwen-Image eingeschlossen. Der Server
wechselt nicht von selbst: Welches Modell geladen ist, bestimmt allein
`POST /admin/models/switch` (§2.4). Nach einem Neustart lädt der Server das
zuletzt gewählte Modell wieder.

**MTP (Speculative Decoding)** ist je Modell in seiner `MODEL.toml`
freigegeben (`[behavior] speculative`), nicht über eine Server-Option:
derzeit Qwen4-35B-A3B, Qwen3-Next-80B-Thinking und Qwen3.8-Flash-Next. Es
wirkt nur, solange genau eine Sitzung aktiv ist. Eine Anfrage kann mit
`"speculative": false` verzichten.

### 2.2 Spezialmodelle (eigene Endpunkte)

| Modell-ID | Kategorie | Endpunkt(e) |
|---|---|---|
| `Qwen/Qwen3-Embedding-8B` | embed | `POST /v1/embeddings` (Text) |
| `Qwen/Qwen3-VL-Embedding-8B` | embed | `POST /v1/embeddings` (Text und/oder Bild) |
| `Qwen/Qwen3-Reranker-8B` | rerank | `POST /v1/rerank`, `POST /rerank` (Text) |
| `Qwen/Qwen3-VL-Reranker-8B` | rerank | `POST /v1/rerank` (Text und/oder Bild-Dokumente) |
| `google/translategemma-12b-it` | translate | `POST /v1/translate` |
| `datalab-to/chandra-ocr-2` | ocr | `POST /v1/ocr` (synchron), `POST /convert` (asynchron, Datalab-kompatibel) |
| `openai/whisper-large-v3` | transcribe | `POST /v1/audio/transcriptions` |
| `Qwen/Qwen-Image-2.1` | image | `POST /v1/images/generations`, `POST /v1/images/edits` |

Embed-, Rerank-, Translate- und OCR-Modelle laufen in derselben Arena wie die
generativen Modelle. Whisper und Qwen-Image sind **Sidecars** mit eigener
Pipeline, für den Speicher aber Wechselziele wie jedes andere Modell: Auch
sie werden über `POST /admin/models/switch` geladen und verdrängen dabei das
bisherige Modell.

### 2.3 Kontext, `max_tokens` und Modalitäten je Modell

Maßgeblich ist immer `GET /v1/models`: je Modell `context_length` (natives
Fenster), `architecture.input_modalities` / `output_modalities` und der
Block `atlas` (`concurrency_per_node`, `context.sessions`,
`context.per_session`, `inputs`, `sampling`, `reasoning`, `tools`,
`speculative`, `loaded`). Ein Agent sollte
diese Werte beim Start abfragen statt sie fest einzubauen.
`atlas.context.per_session` ist nur beim **geladenen** Modell gefüllt, weil
der Server das Fenster erst beim Laden aus dem freien Speicher bestimmt.

**Generative Modelle**

| Modell | Eingabe → Ausgabe | natives Fenster | Sitzungen | Fenster je Sitzung | Denken | Tools | MTP |
|---|---|---|---|---|---|---|---|
| `RadixArk/Qwen4-35B-A3B-NVFP4` | Text, Bild → Text | 1 048 576 | 4 | 1 048 576 (gemessen) | an, Stufe `high`, abschaltbar | ja | ja |
| `nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4` | Text → Text | 262 144 | 11 | ≈ 236 000–250 000 (gemessen, schwankt mit dem freien Speicher) | immer | ja | ja |
| `vincentzed-hf/Qwen3-Coder-Next-NVFP4` | Text → Text | 262 144 | 11 | ≈ 260 000 (gerechnet, heute nicht geladen) | nein | ja | nein (kein MTP-Kopf) |
| `Qwen/Qwen3-VL-30B-A3B-Instruct-FP8` | Text, Bild → Text | 262 144 | 6 | heute nicht geladen; `per_session` nach dem Laden lesen | nein | ja | nein |
| `nvidia/Qwen3.8-Flash-Next-FP4-Local` | Text → Text | 262 144 | 4 | 202 224 (gemessen, mit MTP-Kopf) | an, Stufe `low`, abschaltbar | ja | ja |

**Spezialmodelle**

| Modell | Eingabe → Ausgabe | natives Fenster | Sitzungen |
|---|---|---|---|
| `datalab-to/chandra-ocr-2` | Bild oder PDF → Text (HTML, Markdown, Layout-Blöcke) | 262 144 | 11 |
| `Qwen/Qwen3-Embedding-8B` | Text → Embedding | 40 960 | 26 |
| `Qwen/Qwen3-VL-Embedding-8B` | Text, Bild → Embedding | 262 144 | 4 |
| `Qwen/Qwen3-Reranker-8B` | Text → Scores | 40 960 | 26 |
| `Qwen/Qwen3-VL-Reranker-8B` | Text, Bild → Scores | 262 144 | 4 |
| `google/translategemma-12b-it` | Text → Text | 131 072 | 4 |
| `openai/whisper-large-v3` | Audio → Text | – | – |
| `Qwen/Qwen-Image-2.1` | Text (und Bild beim Bearbeiten) → Bild | – | – |

Video und Audio nimmt kein Chat-Modell an. Bilder gehen als `image_url` mit
`data:`-URI oder rohem Base64 (keine http-URLs), 262 144 bis 4 194 304 Pixel;
kleinere werden hochskaliert, größere verkleinert. Ein Bild kostet
`Breite × Höhe / 1024` Token (bei 1024 × 1024 also 1024). Bild-Eingaben an ein
Modell ohne Bild-Eingabe werden mit 400 abgelehnt, nicht stillschweigend
verworfen.

**Wie viel Kontext nutzen?**

- Obergrenze je Anfrage ist das Fenster je Sitzung: Prompt + `max_tokens`
  müssen hineinpassen, sonst `400 context_length_exceeded`.
- Das Einlesen kostet Zeit: Qwen4 etwa 600 Token/s (100 000 Token ≈ 3 min
  beim ersten Mal), das 80B etwa 890 Token/s. Bei gleichem Prompt-Anfang
  entfällt das beim nächsten Mal (Präfix-Cache; Treffer in
  `usage.prompt_tokens_details.cached_tokens`). Den Anfang deshalb stabil
  halten und Wechselndes ans Ende stellen.
- Ein Node rechnet bis zu 4 Anfragen gleichzeitig (`--max-batch-size 4`,
  gilt für alle Modelle); weitere warten in der Schlange und werden nicht
  abgelehnt. Wie viele Anfragen ein Client auf einmal schicken soll, nennt
  der Server je Modell (§2.4). Qwen4 rechnet bis zu 4
  Sitzungen in einem gemeinsamen Schritt (gemessen ohne MTP: 21,5 / 17,5 /
  15,0 / 12,6 Token/s je Sitzung bei 1 / 2 / 3 / 4 Sitzungen, gesamt bis
  50); MTP greift nur bei einer einzelnen Sitzung. Flash-Next nutzt
  denselben Code, dort nicht gemessen.

**Welches `max_tokens`?**

- Ohne `max_tokens` gilt der Rest des Fensters (`atlas.max_tokens_default:
  "rest_of_context"`). Ein Agent sollte immer einen Wert setzen.
- **Denk-Token zählen mit** (seit 2026-12-05, wie bei OpenAI und Anthropic).
  Der Wert muss Denken plus Antwort abdecken. Endet die Antwort im Denken,
  ist `finish_reason: "length"`, `content` leer und der Text steht in
  `reasoning_content`.
- Richtwerte aus den Messungen: Qwen4 dachte bei einfachen Aufgaben
  250–1000 Token (Stufe `low`: oft gar nicht), bei Stufe `high` bis etwa
  1000 Token für eine Ein-Satz-Bewertung. Das 80B denkt je Antwort typisch
  180–300 Token.

| Aufgabe | sinnvolles `max_tokens` |
|---|---|
| Tool-Aufruf oder kurze strukturierte Antwort ohne Denken | 300–800 |
| dasselbe mit Denken (`low`/`high`) | 2000–4000 |
| Analyse eines Prüfpunkts mit Zitaten als JSON | 4000–8000 |
| Berichtskapitel (Fließtext) | 4000–12 000 je Kapitel; lange Texte kapitelweise erzeugen |

  Die Dauer folgt aus dem Tempo: Qwen4 21,5 Token/s (mit MTP 28–48), das 80B
  etwa 75 Token/s, Flash-Next 14 Token/s. 8000 Token dauern mit Qwen4 also
  3–6 Minuten; solche Anfragen streamen (Proxy-Timeout, §1).
- `/v1/ocr`: `max_tokens` gilt je Seite, Standard 12 384.
  `/v1/translate`: Standard 1024, gedeckelt auf etwa das Doppelte der Eingabe.

### 2.4 Modellwechsel, Concurrency und Cluster

Vollständige Beschreibung: [`design/cluster-master.md`](design/cluster-master.md).

**Wechseln.** `POST /admin/models/switch` mit `{"model": "<id>"}` lädt das
Modell und antwortet erst, wenn der Wechsel abgeschlossen ist.

```bash
curl -s "$ATLAS_BASE_URL/admin/models/switch" \
  -H "Authorization: Bearer $ATLAS_TOKEN" -H "Content-Type: application/json" \
  -d '{"model": "datalab-to/chandra-ocr-2"}'
# → {"model": "datalab-to/chandra-ocr-2", "ok": true, "duration_ms": 21400,
#    "concurrency_per_node": 4, "concurrency": 8,
#    "nodes": [{"node": "dgx1", "ok": true, …}, {"node": "dgx002", "ok": true, …}]}
```

- Laufende und in der Schlange wartende Anfragen werden vorher vollständig
  abgearbeitet, auch eingereichte `/convert`-Jobs. Der Aufruf wartet so lange.
  Optional begrenzt `"drain_max_s": <Sekunden>` die Wartezeit; was dann noch
  läuft, endet mit `finish_reason: "model_swap"` und wird in
  `aborted_requests` gezählt.
- Während des Wechsels: neue Anfragen `503 model_switching` mit
  `Retry-After: 5`, ein zweiter Wechsel-Aufruf `409 switch_in_progress`.
- Anfrage an ein nicht geladenes Modell: `409 model_not_loaded`; der Body
  nennt `loaded_model`. Der Client muss erst wechseln.
- Antwort `200`, wenn alle Nodes gewechselt haben, sonst `502` mit der Liste
  je Node (`node`, `ok`, `duration_ms`, `aborted_requests`, `error`). Ein
  einzelner Node antwortet `200` oder `500`. Unbekanntes oder nicht ladbares
  Modell: `404 model_not_loadable`, nichts ändert sich.
- Der Wechsel dauert länger als das Proxy-Timeout aus §1, wenn noch lange
  Anfragen laufen. Der Wechsel läuft weiter, auch wenn der Aufrufer die
  Verbindung verliert; den Stand zeigt `GET /admin/models/switch`.

**Concurrency.** `concurrency` in der Wechsel-Antwort sagt, wie viele
Anfragen der Client gleichzeitig an das jetzt geladene Modell schicken soll:
`concurrency_per_node` (aus `[serving] concurrency` der `MODEL.toml`) mal
Anzahl der Nodes, die das Modell bedienen. Derselbe Wert steht in
`GET /cluster/state` und, je Modell und Node, in `GET /v1/models`
(`atlas.concurrency_per_node`). Eingetragen ist die kleinste Stufe, die
90 % des besten Durchsatzes eines Nodes erreicht (`tests/saturation_bench.py`,
2026-12-25): Embedding und Reranker 8, Qwen4, VL-30B und Flash-Next 4,
Chandra 2, das 80B, Whisper und TranslateGemma 1. Der Wert ist eine Empfehlung: Mehr Anfragen warten in der
Schlange und verlängern nur die Antwortzeit und einen Modellwechsel. Eine Priorisierung einzelner Anfragen gibt
es nicht (`X-Priority` wird ignoriert).

**Sidecars.** Neben einem Hauptmodell kann genau EIN kleineres Modell
zusätzlich im Speicher liegen. Das muss beim Einwechseln des Hauptmodells
bewusst verlangt werden; ohne die Angabe läuft das Hauptmodell allein und
hat seinen ganzen KV-Speicher. Beschreibung:
[`design/sidecar-models.md`](design/sidecar-models.md).

| Aufruf an `POST /admin/models/switch` | Ergebnis |
|---|---|
| `{"model": "<Hauptmodell>", "sidecars": true}` | Hauptmodell mit Sidecar-Betrieb, noch kein Sidecar geladen |
| `{"model": "<Hauptmodell>"}` | Hauptmodell allein; ein geladenes Sidecar wird entladen |
| `{"model": "<Sidecar>"}` bei Sidecar-Betrieb | Das Sidecar kommt neben das Hauptmodell; ein anderes Sidecar wird vorher entladen. Das Hauptmodell bleibt geladen und bedient weiter |
| `{"model": "<Sidecar>"}` ohne Sidecar-Betrieb | Das Modell wird Hauptmodell, wie jedes andere |
| `{"model": "<Sidecar>", "role": "main"}` | Das Modell wird auch bei Sidecar-Betrieb Hauptmodell |

- Welche Modelle neben einem Hauptmodell laufen dürfen, steht in dessen
  `MODEL.toml` (`[serving] sidecars`). Neben `RadixArk/Qwen4-35B-A3B-NVFP4`:
  `datalab-to/chandra-ocr-2`, `Qwen/Qwen3-Embedding-8B`,
  `Qwen/Qwen3-Reranker-8B`, `openai/whisper-large-v3`. Andere Hauptmodelle
  erlauben keine Sidecars; `"sidecars": true` für sie: `404
  model_not_loadable`.
- Im Sidecar-Betrieb ist der KV-Speicher des Hauptmodells kleiner (bei Qwen4
  um rund 18 GiB), also auch das Kontextfenster je Sitzung. Der Wechsel
  zwischen „mit“ und „ohne“ lädt das Hauptmodell neu.
- Ein Sidecar wird nie von selbst geladen oder entladen. Es geht, wenn ein
  anderes Sidecar eingewechselt wird oder wenn ein Hauptmodell eingewechselt
  wird (auch dasselbe).
- Anfragen an das Sidecar gehen an dessen gewohnten Endpunkt (`/v1/ocr`,
  `/convert`, `/v1/embeddings`, `/v1/rerank`, `/v1/audio/transcriptions`).
  Anfrage an ein Sidecar-Modell, das nicht geladen ist: `409
  model_not_loaded`.
- Antwort eines Sidecar-Wechsels: wie beim Hauptmodell, `model` nennt das
  Sidecar; ein einzelner Node antwortet mit `sidecar`, `replaced` (das
  entladene Sidecar) und `model` (das Hauptmodell). `GET /health`,
  `GET /admin/models/switch` und `GET /cluster/state` zeigen
  `sidecars_enabled` und das geladene `sidecar`.
- Hauptmodell und Sidecar teilen sich die GPU: Läuft das eine, wird das
  andere in der Zeit langsamer.

**Cluster.** Hinter der Basis-URL steht ein Master-Node, der die Anfragen
auf alle DGX Sparks verteilt und den Wechsel auf allen Nodes gleichzeitig
ausführt. Für den Client ist es ein Endpunkt. `GET /cluster/state` zeigt
Soll-Modell, laufenden Wechsel und je Node Erreichbarkeit, geladenes Modell
und laufende Anfragen.

**Sessions.** Jede Antwort auf `/v1/chat/completions`, `/v1/completions`,
`/v1/responses` und `/v1/messages` trägt `X-Atlas-Session: sess_<node>-<uuid>`.
Schickt der Client den Header bei der nächsten Anfrage desselben Gesprächs
mit, landet sie auf dem Node, der den Cache dieses Gesprächs hält. Ohne
Header ordnet der Master nach dem Gesprächsanfang zu (erste System- und
erste User-Nachricht). `X-Atlas-Session-Retention-H: <Stunden>` legt fest,
wie lange der gespeicherte Cache nach der letzten Nutzung bleibt (Standard
24, höchstens 720; andere Werte `400`).

## 3. Gemeinsame Konventionen

- **Fehlerformat:** OpenAI-Shape `{"error": {"message", "type", "code"}}`.
  Wichtige Codes: `model_not_found` (404), `model_wrong_category` (400),
  `model_not_loaded` (409), `model_switching` (503, mit `Retry-After`),
  `capacity_exceeded` (503), `context_length_exceeded` (400).
  409 und 503 aus dem Modellwechsel tragen den Code zusätzlich im Header
  `X-Atlas-Error-Code` — auch die Ablehnung eines zweiten Wechselaufrufs
  (`409 switch_in_progress`). `409 model_not_loaded` nennt das geladene
  Modell im Body (`loaded_model`) und im Header `X-Atlas-Loaded-Model`.
  `/convert` antwortet stattdessen Datalab-Shape `{"success": false, "error", "error_code"}`.
- **`accepted_processing_time`** (Atlas-Erweiterung, Sekunden als Float):
  Der Server schätzt die Bearbeitungsdauer vorab und lehnt mit
  `503 capacity_exceeded` ab, wenn er die Frist nicht halten kann. Bei
  JSON-Endpunkten als Body-Feld, bei Multipart-Endpunkten als Formfeld oder
  Header `X-Atlas-Accepted-Processing-Time`. Die Schätzung kommt immer im
  Antwort-Header `X-Atlas-Estimated-Seconds` zurück (bei `/convert` im Feld
  `estimated_seconds`). Details: [`design/deadline-admission.md`](design/deadline-admission.md).
- **Kontextfenster:** je Modell verschieden. Die `MODEL.toml` des Modells
  legt fest, wie viele Sessions parallel warm bleiben (`[serving] sessions`);
  der Server teilt den KV-Cache gleichmäßig auf sie auf. Der aktuelle Wert
  steht in `GET /v1/models` (`atlas.context.per_session`, §2.3) und in
  `GET /internal/state` (`capacity_profile.max_context_tokens`).
  Sessions, die ein Modellwechsel aus dem Speicher wirft, liegen im
  NVMe-Store und werden beim nächsten Request zurückgeholt (seit
  2026-12-07 auch bei Qwen4-35B-A3B und Qwen3.8-Flash-Next; bei
  Flash-Next nicht gemessen). Der Store hält sie 24 Stunden seit dem
  letzten Zugriff, oder so lange, wie der Client mit
  `X-Atlas-Session-Retention-H` verlangt (§2.4); wird der Platz knapp,
  gehen die am längsten unbenutzten zuerst. Überlaufende Chat-Historien werden komprimiert statt abgelehnt
  (siehe [`design/context-compaction.md`](design/context-compaction.md)).
- **Body-Limit:** 32 MB (`ATLAS_MAX_BODY_BYTES`).
- **Request-ID:** jede Antwort trägt `X-Request-Id`.

## 4. Endpunkte im Detail

### 4.1 Chat Completions — `POST /v1/chat/completions`

OpenAI-kompatibel inkl. Streaming (SSE), Tools, `response_format`
(`json_object`, `json_schema`), `logprobs`, `seed`, `stop`, `n` (nur blocking).

```bash
curl -s "$ATLAS_BASE_URL/v1/chat/completions" \
  -H "Authorization: Bearer $ATLAS_TOKEN" -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/Qwen3-Next-80B-A3B-Thinking-NVFP4",
    "messages": [{"role": "user", "content": "Erkläre in zwei Sätzen, was ein KV-Cache ist."}],
    "max_tokens": 512,
    "stream": false
  }'
```

Die Antwort enthält bei Reasoning-Modellen `choices[0].message.reasoning_content`
(und im Stream `delta.reasoning_content`) getrennt von `content`.
`usage.completion_tokens_details.reasoning_tokens` zählt die Denk-Tokens.

**Thinking steuern** (höchste Priorität zuerst, der Client gewinnt immer
gegen den Modell-Default aus `MODEL.toml`):

| Form | Beispiel |
|---|---|
| Anthropic-Stil | `"thinking": {"budget_tokens": 1024}` |
| vLLM-PR-Stil | `"thinking_token_budget": 1024` (Alias `max_thinking_tokens`) |
| OpenAI-Stil | `"reasoning": {"effort": "low"}` oder `"reasoning_effort": "low"` |
| vLLM-stable | `"chat_template_kwargs": {"enable_thinking": true, "thinking_budget": 1024}` |
| Atlas-legacy | `"enable_thinking": true` (Default-Budget 256 Tokens) |

Das 80B-Thinking-Modell denkt template-bedingt immer; ein Budget begrenzt
nur die Länge. Qwen4-35B-A3B denkt per Default, lässt sich aber mit
`"chat_template_kwargs": {"enable_thinking": false}` abschalten.

**Vision** (Qwen3-VL-30B): Bild als `image_url` im Content-Array,
**nur** als `data:`-URI oder rohes Base64 (JPEG/PNG). Externe http(s)-URLs
werden nicht abgerufen; der Client muss das Bild selbst einbetten.

```json
{"model": "Qwen/Qwen3-VL-30B-A3B-Instruct-FP8",
 "messages": [{"role": "user", "content": [
   {"type": "text", "text": "Was steht auf dem Schild?"},
   {"type": "image_url", "image_url": {"url": "data:image/png;base64,...."}}]}],
 "max_tokens": 300}
```

**Tool-Calling:** `tools` / `tool_choice` wie bei OpenAI; Atlas emittiert
derzeit einen Tool-Call pro Turn (`parallel_tool_calls` wird akzeptiert,
ändert aber nichts). Streaming liefert Tool-Calls live als `delta.tool_calls`.

Weitere Sampling-Parameter neben den OpenAI-Standardfeldern: `top_k`,
`min_p`, `top_n_sigma`, `repetition_penalty`, `min_tokens`,
`repetition_detection` (Loop-Watchdog-Override), `return_token_ids`.
Ohne Angabe gelten die Presets aus der jeweiligen `kernels/gb10/<modell>/MODEL.toml`.

Python mit dem OpenAI-SDK:

```python
from openai import OpenAI
client = OpenAI(base_url=f"{ATLAS_BASE_URL}/v1", api_key=ATLAS_TOKEN)
r = client.chat.completions.create(
    model="vincentzed-hf/Qwen3-Coder-Next-NVFP4",
    messages=[{"role": "user", "content": "Schreibe eine Rust-Funktion, die FizzBuzz ausgibt."}],
    max_tokens=800, stream=True)
for chunk in r:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

### 4.2 Weitere generative Oberflächen

| Endpunkt | Zweck |
|---|---|
| `POST /v1/completions` | Roh-Prompt ohne Chat-Template. `prompt` als String, String-Array, Token-ID-Array oder Batch von Token-ID-Arrays (letztere umgehen die Tokenisierung). |
| `POST /v1/responses`, `GET/DELETE /v1/responses/{id}`, `GET …/input_items`, `POST …/cancel` | OpenAI Responses API inkl. Streaming und gespeicherten Responses. |
| `POST /v1/conversations`, `GET/POST/DELETE /v1/conversations/{id}`, `…/items` | Conversation-Objekte zur Responses API. |
| `POST /v1/messages`, `POST /v1/messages/count_tokens` | **Anthropic Messages API** (Streaming und blocking). Für Clients, die das Anthropic-SDK sprechen: `base_url=$ATLAS_BASE_URL`, `api_key=$ATLAS_TOKEN`, `model` = eine der generativen IDs. |
| `GET /v1/chat/completions/{id}` | Abruf gespeicherter Completions. |
| `POST /tokenize`, `POST /detokenize` | `{"model", "prompt"}` oder `{"model", "messages"}` → `{"tokens", "count"}`. |

Beispiel Anthropic-Format:

```bash
curl -s "$ATLAS_BASE_URL/v1/messages" \
  -H "Authorization: Bearer $ATLAS_TOKEN" -H "Content-Type: application/json" \
  -d '{"model": "RadixArk/Qwen4-35B-A3B-NVFP4", "max_tokens": 400,
       "thinking": {"type": "enabled", "budget_tokens": 1024},
       "messages": [{"role": "user", "content": "Nenne drei Risiken bei FP8-KV-Caches."}]}'
```

### 4.3 Embeddings — `POST /v1/embeddings`

OpenAI-Shape. `input` ist ein String, ein String-Array oder ein Array aus
`{"text": …}` / `{"image": "<data-URI oder base64>"}` Objekten (Bilder nur
mit `Qwen/Qwen3-VL-Embedding-8B`). Vektoren sind L2-normalisiert.

- `dimensions` (optional): Matryoshka-Kürzung, 32…4096.
- `instruction` (optional, nicht-Standard): Task-Instruktion für Queries
  (`Instruct: {task}\nQuery: {text}`); Dokumente ohne Instruktion einbetten.
- Alternativ `multipart/form-data` mit `file`-Feldern für Bilder.

```bash
curl -s "$ATLAS_BASE_URL/v1/embeddings" \
  -H "Authorization: Bearer $ATLAS_TOKEN" -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-Embedding-8B",
       "input": ["Wie konfiguriere ich den KV-Pool?", "Atlas KV-Pool Dokumentation"],
       "dimensions": 1024,
       "instruction": "Given a web search query, retrieve relevant passages"}'
```

### 4.4 Rerank — `POST /v1/rerank` (Alias `POST /rerank`)

Jina/Cohere-kompatibel.

```bash
curl -s "$ATLAS_BASE_URL/v1/rerank" \
  -H "Authorization: Bearer $ATLAS_TOKEN" -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen3-Reranker-8B",
       "query": "Wie starte ich den Server neu?",
       "documents": ["serve.sh baut und startet spark serve", "Die Lizenz ist AGPL-3.0", "pkill beendet den Prozess"],
       "top_n": 2, "return_documents": true}'
```

Antwort: `results[] = {index, relevance_score, document?}`; `index` zeigt auf
die Position im Request-Array. `instruction` überschreibt die Default-Aufgabe.
Mit `Qwen/Qwen3-VL-Reranker-8B` dürfen Dokumente `{"image": …}`-Objekte sein
(oder Multipart mit `documents`-Dateifeldern).

### 4.5 Übersetzung — `POST /v1/translate`

Strukturierte Anfrage, **kein** Chat-Format (TranslateGemma lässt sich nicht
über `/v1/chat/completions` ansprechen). Prompt-Budget ca. 2K Tokens; längere
Texte werden mit 400 abgelehnt, Chunking liegt beim Client.

```bash
curl -s "$ATLAS_BASE_URL/v1/translate" \
  -H "Authorization: Bearer $ATLAS_TOKEN" -H "Content-Type: application/json" \
  -d '{"model": "google/translategemma-12b-it",
       "source_lang_code": "de", "target_lang_code": "en",
       "text": "Der Server lädt Modelle erst beim ersten Request."}'
```

Antwort: `{"text", "model", "source_lang", "target_lang", "usage"}`.
Sprachcodes entsprechen der `languages`-Map des Checkpoints (ISO-639-1-Stil).

### 4.6 OCR synchron — `POST /v1/ocr`

Chandra-OCR-2. `image` ist ein `data:`-URI oder Roh-Base64 eines Bildes
(PNG/JPEG/WebP) **oder eines PDFs** (wird serverseitig per pdfium gerendert).

```bash
curl -s "$ATLAS_BASE_URL/v1/ocr" \
  -H "Authorization: Bearer $ATLAS_TOKEN" -H "Content-Type: application/json" \
  -d "{\"model\": \"datalab-to/chandra-ocr-2\",
       \"image\": \"data:application/pdf;base64,$(base64 -w0 rechnung.pdf)\",
       \"page_range\": \"0-1\", \"include_images\": false}"
```

Felder: `page_range` (0-basiert, `"0,2-5,9"`), `prompt_type`
(`ocr_layout` Default | `ocr`), `max_tokens`, `max_retries`,
`include_headers_footers`, `include_images`, `accepted_processing_time`.
Antwort pro Seite: `html`, `markdown`, `chunks` (Layout-Blöcke mit Bounding
Boxes), `images` (WebP-Crops als Base64), `retries`.
Für mehrseitige Dokumente über den Proxy ist `/convert` die bessere Wahl.

### 4.7 OCR asynchron — `POST /convert` (Datalab-kompatibel)

Ein unveränderter Datalab/Marker-Client funktioniert, wenn er auf Atlas zeigt.
Auth über `X-API-Key` oder Bearer.

```bash
# 1) Einreichen (multipart)
curl -s "$ATLAS_BASE_URL/convert" -H "X-API-Key: $ATLAS_TOKEN" \
  -F file=@rechnung.pdf -F page_range=0-9 -F accepted_processing_time=120
# → {"success": true, "request_id": "...", "request_check_url": "https://.../convert/<id>", "estimated_seconds": 37}

# 2) Pollen
curl -s "$ATLAS_BASE_URL/convert/<id>" -H "X-API-Key: $ATLAS_TOKEN"
# → {"status": "pending" | "processing"} … → {"status": "complete", ...Marker-Dokument...}

# 3) Abbrechen (idempotent)
curl -s -X DELETE "$ATLAS_BASE_URL/convert/<id>" -H "X-API-Key: $ATLAS_TOKEN"
```

Akzeptierte Formfelder: `file` (Pflicht), `page_range`, `max_pages`,
`skip_cache`, `mode` (ignoriert), `output_format`, `extras` u. a. (ignoriert),
`accepted_processing_time`. Ergebnisse sind inhaltsadressiert gecacht
(gleiches Dokument ⇒ identische Block-IDs). Fehlgeschlagene Seiten stehen in
`metadata.failed_pages`; nur `error_code: unprocessable_document` bedeutet
„Dokument ist schuld“, alles andere ist serverseitig. Jobs, die niemand
abfragt, werden nach einer Idle-Zeit abgebrochen (`abandoned`).

### 4.8 Transkription — `POST /v1/audio/transcriptions`

Whisper-large-v3 als Sidecar, OpenAI-kompatibles Multipart.

```bash
curl -s "$ATLAS_BASE_URL/v1/audio/transcriptions" \
  -H "Authorization: Bearer $ATLAS_TOKEN" \
  -F file=@aufnahme.wav -F model=openai/whisper-large-v3 \
  -F language=de -F response_format=json
```

`response_format`: `json` (Default, `{"text"}`), `text`, `verbose_json`.
`prompt`, `temperature`, `timestamp_granularities` werden akzeptiert und
ignoriert. `/v1/audio/translations` und `/v1/audio/speech` antworten 501.

### 4.9 Bildgenerierung — `POST /v1/images/generations`

Qwen-Image-2.1 als Sidecar (ca. 27 GiB; muss wie jedes Modell vorher über
`POST /admin/models/switch` geladen sein). Eine Generierung läuft zur
Zeit; weitere Requests warten. 1024² mit 40 Schritten dauert ca. 60 s, 2048²
ca. 450 s. Über den Proxy (60 s Timeout) nur kleine Bilder; sonst lokal.

```bash
curl -s "$ATLAS_BASE_URL/v1/images/generations" \
  -H "Authorization: Bearer $ATLAS_TOKEN" -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen-Image-2.1",
       "prompt": "Ein Leuchtturm im Nebel, Ölgemälde",
       "size": "1024x1024", "num_inference_steps": 30, "seed": 42,
       "response_format": "b64_json", "output_format": "webp"}' \
  | jq -r '.data[0].b64_json // empty' | base64 -d > leuchtturm.webp
```

Felder: `prompt`, `n`, `size` (`"WxH"` oder `"auto"`), `aspect_ratio`
(`"16:9"`, wenn kein `size`), `response_format` (`b64_json` | `url`; `url`
liefert eine `data:`-URI, Atlas hostet keine Dateien), `output_format`
(`png` | `jpeg` | `webp`), `background` (`auto` | `opaque` | `transparent`),
`seed`, `num_inference_steps` (Alias `steps`), `accepted_processing_time`.
Reicht der Speicher trotz entladenem Chat-Modell nicht, antwortet der Server
503 statt in den OOM-Killer zu laufen.

### 4.10 Bildbearbeitung — `POST /v1/images/edits`

Bildkonditionierte Generierung (bis 10 Referenzbilder). OpenAI-Multipart
(`image`-Dateifelder + Textfelder) oder JSON mit `image` als Base64-String
bzw. Array. Zielgröße folgt dem Seitenverhältnis des letzten Bildes.

```bash
curl -s "$ATLAS_BASE_URL/v1/images/edits" \
  -H "Authorization: Bearer $ATLAS_TOKEN" \
  -F image=@wuerfel.png -F model=Qwen/Qwen-Image-2.1 \
  -F prompt="Mache den Würfel blau" -F response_format=b64_json
```

`/v1/images/variations` antwortet 501 (kein promptfreier Modus).

### 4.11 Betrieb und Diagnose

| Endpunkt | Inhalt |
|---|---|
| `GET /health` | `{"status": "ready", "model": "<aktives Modell>", "node", "role", "condition", "desired_model"}`; `condition` ist `ready`, `switching`, `no_model` oder `switch_failed`; während eines Wechsels ist `status` `draining` oder `swapping` und `model` `null` |
| `GET /health/live` | Liveness |
| `GET /metrics` | Prometheus |
| `GET /v1/models`, `GET /v1/models/{id}` | Modellliste (alle Kategorien inkl. Sidecars) |
| `POST /admin/models/switch` | Modell wechseln (§2.4); im Cluster auf allen Nodes |
| `GET /admin/models/switch` | Soll- und geladenes Modell, laufender Wechsel mit Phase, letztes Ergebnis, `concurrency`, laufende Anfragen |
| `GET /cluster/state` | Nur auf dem Master: Soll-Modell, `serving_nodes`, `concurrency`, Zustand je Node |
| `GET /admin/models` | Welches Modell resident ist, Snapshots, Arena-Belegung |
| `POST /admin/models/load` · `/unload` · `/snapshot` | Manuelles Laden/Entladen/Snapshotten auf diesem einen Node (Diagnose; im Betrieb `switch` verwenden) |
| `GET /v1/stats` | Speicher (CUDA vs. `/proc/meminfo`), KV-Budget, Residenz pro Modell |
| `GET /internal/state` | Arena, Sidecars, KV-Pool, Scheduler-Queues, Kompaktierungszähler, Kapazitätsprofil |
| `POST /v1/atlas/session/state` | Prüft, ob der Prompt-Präfix einer Session noch im RAM-/NVMe-Cache liegt |

Stubs mit 501 und OpenAI-Fehlerbody (damit Auto-Probing-Clients sauber
zurückfallen): `/v1/batches*`, `/v1/files*`, `/v1/moderations`.

## 5. Typische Stolpersteine

- **`409 model_not_loaded`.** Das angefragte Modell ist nicht das geladene.
  Der Server wechselt nicht von selbst: erst `POST /admin/models/switch`
  (§2.4), dann die Anfrage wiederholen.
- **`503 model_switching`.** Ein Wechsel läuft. Nach `Retry-After`
  wiederholen.
- **`model_wrong_category`.** Embedding-, Rerank-, Translate- oder OCR-Modell
  an `/v1/chat/completions` geschickt (oder umgekehrt). Tabelle in §2 prüfen.
- **TranslateGemma per Chat.** Geht nicht, nur `/v1/translate`.
- **Proxy-Timeout.** Alles, was länger als etwa 60 s dauert, über
  `/convert` (OCR) oder lokal fahren; `accepted_processing_time` setzen,
  damit der Server statt des Proxys ablehnt.
- **Thinking-Tokens zählen zu `max_tokens`.** Bei Reasoning-Modellen
  `max_tokens` für Denken plus Antwort wählen (§2.3) oder ein
  `thinking_token_budget` setzen; nur ein vom Client genanntes Budget wird
  durchgesetzt (`</think>` wird dann erzwungen), sonst beendet das Modell
  sein Denken selbst.
- **`jq` ohne `// empty`.** Bei einem 503 landet sonst der Fehler-JSON in
  der Bilddatei.
