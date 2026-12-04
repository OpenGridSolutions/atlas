# `GET /v1/models`: was jedes Modell kann (Client-Vertrag)

Stand: 2026-12-05. Code: `crates/spark-server/src/api/models.rs`,
`crates/spark-server/src/main_modules/model_card.rs`. Steuertoken und
Nachrichtenform: [control-tokens.md](control-tokens.md).

## 1. Grundsatz

Der Server meldet je Modell, was er wirklich anwendet. Die Werte werden bei
der Registrierung mit denselben Funktionen berechnet, die beim Laden und bei
jeder Anfrage gelten (Vision-Prüfung, Reasoning-Format, Tool-Parser,
Denkstufen der Vorlage, Sampling-Auswahl), aus `config.json`, der
kompilierten `MODEL.toml` und `generation_config.json`. Es gibt keine zweite,
von Hand gepflegte Liste.

`GET /v1/models` liefert alle Modelle, `GET /v1/models/{id}` eines (404, wenn
unbekannt). Die OpenAI-Felder `id`, `object`, `created`, `owned_by` bleiben.
Die Fähigkeiten tragen die Namen, die OpenRouters Modell-Liste benutzt;
was es dort nicht gibt, steht im Block `atlas`.

## 2. Felder

| Feld | Bedeutung |
|---|---|
| `context_length` | Kontextfenster je Sitzung in Token. Für das geladene Modell der genaue Wert, sonst das native Fenster des Checkpoints (Obergrenze). |
| `architecture.input_modalities` | `["text"]` oder `["text", "image"]`. Video und Audio nimmt der Chat-Endpunkt nicht an. |
| `architecture.output_modalities` | `["text"]`, bei Embedding-Modellen `["embeddings"]`, bei Rerankern `["scores"]`. |
| `architecture.modality` | Kurzform, z. B. `"text+image->text"`. |
| `top_provider.max_completion_tokens` | Höchstzahl erzeugter Token = Kontextfenster (ohne `max_tokens` darf das Modell bis zum Fensterende schreiben). |
| `supported_parameters` | Anfrage-Parameter, die das Modell beachtet (OpenRouter-Namen). `reasoning` nur bei Modellen, die denken; `tools`/`tool_choice` nur mit Tool-Parser. |
| `default_parameters` | Sampling-Werte, die ohne Angabe gelten, im Standardmodus des Modells (Denken an → Denk-Werte). |
| `reasoning` | Nur bei Modellen, die denken: `default_enabled` (Denken ohne Angabe an), `supported_efforts` (Stufen, die die Vorlage kennt; leer, wenn sie keine kennt), `default_effort`. |
| `endpoints` | Der Endpunkt, an dem das Modell angenommen wird. |

### Block `atlas`

| Feld | Bedeutung |
|---|---|
| `category` | `generative`, `embed`, `rerank`, `translate`, `ocr`, `transcribe`, `image`. |
| `loaded` | Das Modell ist gerade im Speicher. Ein anderes Modell wird bei der ersten Anfrage geladen (einige Sekunden bis Minuten). |
| `context.native` / `.sessions` / `.per_session` | Natives Fenster, gleichzeitige Sitzungen, genaues Fenster je Sitzung (nur wenn geladen, sonst `null`). |
| `inputs.image` | `supported`; wenn ja: `part_type` (`image_url`), `sources` (`data_url`, `base64`), `url_fetch: false`, `min_pixels`, `max_pixels`, `max_patches`, `max_images_per_request` (`null` = keine Grenze). |
| `inputs.video` / `inputs.audio` | `supported: false`. |
| `sampling.source` | `model_card_per_mode` (Werte je Modus aus der Modellkarte) oder `generation_config`. |
| `sampling.thinking` / `.non_thinking` / `.tools` | Standardwerte je Modus (`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`). `tools` nur, wenn das Modell für Tool-Anfragen eigene Werte nimmt. |
| `parameters` | Weitere Atlas-Felder der Anfrage (`top_n_sigma`, `reasoning_effort`, `chat_template_kwargs`, …). |
| `max_tokens_default` | `rest_of_context`: ohne `max_tokens` gilt das restliche Fenster. |
| `reasoning` | Schalter (`chat_template_kwargs.enable_thinking`, `reasoning.effort: "none"`), ob Stufen die Vorlage ändern, wann Denken erzwungen endet. |
| `tools` | `supported`, `parser`, erlaubte `tool_choice`, `parallel_tool_calls` (immer `false`: ein Aufruf je Antwort). |
| `speculative.available` / `.request_field` | Spekulatives Dekodieren (MTP) ist für das Modell gebaut; mit `"speculative": false` in der Anfrage schaltet der Client es für diese Anfrage ab (ohne Angabe: an, wo verfügbar). |

Modelle außerhalb der Arena (Whisper, Bildgenerierung) haben nur `id`,
`endpoints` und `atlas.category`.

## 3. Verhalten, das der Client kennen muss

- **Eingaben, die das Modell nicht kann, werden abgelehnt (HTTP 400)**, statt
  ohne sie zu antworten: ein Bild an ein Modell ohne `image` in
  `input_modalities`, Video-, Audio- und Datei-Teile, Bild-Links
  (`http(s)://…`; Bilder nur als `data:`-URL oder Base64). Vorher lesen,
  welches Modell was nimmt.
- **Denken endet, wenn das Modell fertig ist.** Der Server bricht nur ab, wenn
  der Client ein Budget nennt (`thinking.budget_tokens`,
  `thinking_token_budget`, `chat_template_kwargs.thinking_budget`) oder der
  Betreiber `--max-thinking-budget` setzt. `reasoning.effort` /
  `reasoning_effort` wählen die Stufe der Vorlage (`supported_efforts`), kein
  Budget; `"none"` schaltet das Denken ab.
- **Ohne `max_tokens`** darf das Modell bis zum Ende seines Fensters
  schreiben. Wer kürzere Antworten braucht, setzt `max_tokens`.
- **Sampling ohne Angabe** folgt `default_parameters` bzw. dem Modus in
  `atlas.sampling` (z. B. Qwen4 ohne Denken: 0.7 / 0.8 / 20, `min_p` 0.0,
  `presence_penalty` 1.5). Modelle ohne Kartenwerte je Modus nutzen
  `generation_config.json` und den Server-Standard `min_p` 0.08.

## 4. Beispiel (Qwen4, nicht geladen, gekürzt)

```json
{
  "id": "RadixArk/Qwen4-35B-A3B-NVFP4",
  "object": "model",
  "owned_by": "atlas-spark",
  "context_length": 1048576,
  "architecture": {"modality": "text->text", "input_modalities": ["text"],
                   "output_modalities": ["text"]},
  "top_provider": {"context_length": 1048576, "max_completion_tokens": 1048576},
  "supported_parameters": ["max_tokens", "temperature", "top_p", "top_k", "…",
                           "reasoning", "tools", "tool_choice"],
  "default_parameters": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "…": 0},
  "reasoning": {"mandatory": false, "default_enabled": true,
                "supported_efforts": ["high", "low", "max", "medium", "minimal", "xhigh"],
                "default_effort": "high"},
  "endpoints": ["/v1/chat/completions"],
  "atlas": {
    "category": "generative", "loaded": false,
    "context": {"native": 1048576, "sessions": 4, "per_session": null},
    "inputs": {"text": {"supported": true}, "image": {"supported": false},
               "video": {"supported": false}, "audio": {"supported": false}},
    "sampling": {"source": "model_card_per_mode",
                 "thinking": {"temperature": 1.0, "…": 0},
                 "non_thinking": {"temperature": 0.7, "presence_penalty": 1.5, "…": 0}},
    "tools": {"supported": true, "parser": "qwen3_xml", "parallel_tool_calls": false},
    "speculative": {"available": false}
  }
}
```

`supported_efforts` sind die Namen, die eine Anfrage nennen darf; die
Vorlage bildet sie auf ihre Stufen ab (Qwen4: `minimal`/`low`/`medium` →
`low`, `high` → `high`, `xhigh`/`max` → `xhigh`).

## 5. Grenzen

- `context_length` eines nicht geladenen Modells ist die Obergrenze; der
  genaue Wert steht erst nach dem Laden fest (er hängt vom freien Speicher
  ab).
- `speculative.available` vor dem Laden ist eine Vorhersage aus Flags und
  Checkpoint.
- Die geschätzte Wartezeit beim Modellwechsel fehlt noch.
