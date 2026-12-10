# Qwen4-35B-A3B (`qwen4_moe`) in Atlas

Stand: 2026-12-05 — Text läuft am Server: Volltest bestanden, Messwerte in
§5d. `/v1/models`-Vertrag umgesetzt (§5a). MTP am Server geprüft
(Ausgabe gleich Dekodieren, 1,3–2,2×, §5f). Bildeingabe, gruppierte
Blockauswahl im Prefill über 2051 Token und die CJK-Sperre sind geschrieben,
die Prüfung am Server steht aus (§5g). Offen: Schwächen aus §6. Ziel-Checkpoint:
`RadixArk/Qwen4-35B-A3B-NVFP4` (Revision `7d83fac3`, 11 Shards, 43,6 GiB,
124 267 Tensoren). Basismodell: `Qwen/Qwen4-35B-A3B` (Apache-2.0).

Das Modell rechnet wie Qwen3.8-Flash-Next (`qwen4_exp`,
[qwen4-exp-port.md](qwen4-exp-port.md)); dieses Dokument beschreibt nur die
Unterschiede und die Schritte. Alle Zahlen in §1 und §2 stammen aus
`config.json` und den safetensors-Headern des Checkpoints; §3 ist gerechnet,
nicht gemessen.

## 0. Kurzfassung

- Gleiche Familie wie Flash-Next: 3 × GDN + 1 × Sparse-Attention je Gruppe,
  vier Residualströme, QSA-Indexer, gehashte N-Gramm-Tabelle an Schicht 2,
  MoE mit geteiltem Experten, MTP-Kopf. Die Mathematik bleibt, die Größen
  und die Gewichtsformate ändern sich.
- Atlas lehnt den Checkpoint heute am Config-Parser und an der Loader-Fabrik
  ab (`qwen4_moe` unbekannt). Der `qwen4_exp`-Loader würde ihn außerdem an
  den Formatprüfungen abweisen (MXFP8 und csf erwartet).
- Der Speicher ist entspannt: ≈ 22 GiB Gewichte im Speicher, die
  N-Gramm-Tabelle (19,1 GiB) bleibt auf NVMe.
- Kein zweiter Loader und keine zweite Schicht: der vorhandene Familiencode
  bekommt Formatvarianten, die aus den Dtypes des Checkpoints folgen.

## 1. Unterschiede zu Flash-Next

### Größen (`text_config`)

| | Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| `model_type` | `qwen4_exp` | `qwen4_moe` |
| Schichten / Hidden | 48 / 2560 | 40 / 2048 |
| GDN / Attention | 36 / 12 | 30 / 10 |
| Experten / aktiv / Breite | 512 / 10 / 640 | 256 / 8 / 512 |
| Geteilter Experte | 640 | 512 |
| GDN-Köpfe (Key / Value) | 16 / 48 | 16 / 32 |
| Attention-Köpfe (Q / KV) | 24 / 2 | 16 / 2 |
| Mixer-Rang (`hc_lowrank`) | 320 | 256 |
| N-Gramm-Basis je Kopf | 20 000 000 | 10 000 000 |
| Tabellen-Teiler | 128 | 512 |
| Zeilenbreite der Tabelle | 160 | 128 |
| Kontext | 262 144 | 1 048 576 |

Unverändert: 4 Ströme, Kopf-Dimension 256, Indexer (4 Köpfe × 128, Budget
2048, Verhältnis 4), `ngram_size` 3, 8 Köpfe je N-Gramm-Ordnung, 128
Tabellenteile, PLE an Schicht 2 (Faltung Kern 4), RoPE (θ 10⁷, 64
Dimensionen, MRoPE verschachtelt 11/11/10), Vokabular 248 320, EOS 248044.

### Gewichtsformate

| Teil | Flash-Next | Qwen4 (RadixArk) |
|---|---|---|
| GDN, Attention, Indexer, geteilter Experte | MXFP8 (E4M3 + Exponent je 32) | BF16 |
| Geroutete Experten, Codes | U8, 2 Codes je Byte | gleich |
| Geroutete Experten, Skalen | csf (`nvfp4_csf_fixed` + Ausnahmen U32) | E4M3 `[N, K/16]` |
| `weight_scale_2`, `input_scale` | F32-Skalare | gleich |
| N-Gramm-Tabelle | NVFP4-Zeilen (80 B + 10 B Skala) | F8_E4M3 `[1250028, 128]` × 128, ein F32-Skalar `ngram_embedding.weight_scale` |
| Mixer-Norm, PLE-Normen | F32 | BF16 |
| Mixer, Router, Einbettung, `lm_head` | BF16 | gleich |
| MTP-Kopf | quantisiert | BF16, Experten gestapelt (`gate_up_proj [256, 1024, 2048]`) |
| Vision | MXFP8 | BF16 (27 Blöcke, Breite 1152, Merger 4608 → 2048) |

Größen im Checkpoint: Tabelle 19,07 GiB; Experten-Codes 15,0 GiB; Skalen
1,88 GiB; BF16 gesamt 7,69 GiB (davon MTP 1,6, Vision 0,85, Einbettung und
`lm_head` je 0,95).

Die Karte nennt das Rezept „W4A4“ und der Checkpoint enthält `input_scale`.
**Entscheidung des Betreibers (2026-12-04): Atlas rechnet die Experten mit
BF16-Aktivierungen** (wie bei Flash-Next); `input_scale` wird nicht geladen.

### Tokenizer und Template

- Im Wurzelverzeichnis liegen nur `tiktoken.model` und Python-Code
  (`tokenization_qwen4.py`, `encoding_qwen4.py`). `tokenizer.json` und
  `chat_template.jinja` liegen unter `tokenizer-compat/`. Atlas sucht beide
  im Modellverzeichnis → Rückfall auf `tokenizer-compat/` nötig.
- Die Karte warnt, dass der Jinja-Weg in zwei Punkten vom Referenz-Encoder
  abweicht: Text, der wie ein Steuertoken aussieht, wird dort nie zum
  Steuertoken; und die Reihenfolge von Tool-Ergebnissen wird nur im
  einfachen Fall sortiert. Prüfvektor für die IDs: `README-tokenizer.md`.
- Denkstufen des Templates: `xhigh`, `high` (Vorgabe), `low`, `off`; kein
  `medium`. `enable_thinking=false` entspricht `off`. `preserve_thinking`
  ist an. **Entscheidung des Betreibers: ohne Angabe im Request `high`.**
- Tool-Format: `<tool_call>\n<function=name>\n<parameter=key>\nwert\n
  </parameter>\n</function>\n</tool_call>` — das XML-Format, das Atlas für
  Flash-Next schon parst (`qwen3_xml`).

## 2. Was wiederverwendet wird

| Baustein | Stand | Für Qwen4 |
|---|---|---|
| Config-Parser `parsers/qwen4_exp.rs` | vorhanden | zweiter `model_type`, sonst unverändert |
| Mixer-Kernel (`gated_residual.cu`) | vorhanden, Rang ≤ 512 | Normgewicht BF16 → beim Laden nach F32 |
| QSA (`qsa.cu`), Index-Ebene im KV-Cache | vorhanden | unverändert |
| GDN-Gates, Ausgangsnorm (`gdn_split.cu`) | vorhanden | unverändert |
| PLE-Gate, Faltung, Zustand (`ple_layer.cu`) | vorhanden | neuer Zeilen-Dekoder für FP8 |
| N-Gramm-Hash, Zeilenquelle von NVMe | vorhanden | andere Kopfgrößen aus dem Checkpoint |
| MXFP8-GEMV, MXFP8-Entpacken | vorhanden | entfällt; BF16-GEMV/GEMM aus `common` |
| csf-Entpackung | vorhanden | entfällt; Skalen direkt aus dem Checkpoint |
| Experten-Kernel mit Zeigertabellen | vorhanden (`common`) | unverändert |
| Token-serieller Treiber, Stapel-Prefill | vorhanden | unverändert |

## 3. Speicher und Tempo (gerechnet)

- Im Speicher: 43,6 − 19,1 (Tabelle) − 1,6 (MTP) − 0,85 (Vision) − ≈ 0
  (`input_scale`) ≈ **22 GiB**.
- KV je Token (BF16): 10 Schichten × 2 KV-Köpfe × 256 × 2 (K, V) × 2 B =
  20 480 B, dazu Index-Ebene 10 × 5120 / 16 = 3200 B → ≈ 23,7 KB. Eine volle
  1M-Session ≈ 23 GiB.
- Gelesene Gewichte je Decode-Token ≈ 4,9 GiB (GDN 1,9; `lm_head` 0,95;
  Mixer 0,64; Attention 0,55; Experten 0,54; geteilter Experte 0,24).
  Flash-Next liest ≈ 6,5 GiB bei gemessenen 15 tok/s. Erwartung ohne MTP
  grob 20 tok/s — zu messen.

## 4. Einstellungen in `MODEL.toml`

- Sampling nach der Karte des Basismodells: Denken 1,0 / 0,95 / 20;
  ohne Denken 0,7 / 0,80 / 20 mit `presence_penalty` 1,5.
- Denken an, Stufe `high` ohne Angabe; `preserve_thinking` wie im Template.
- KV-Cache NVFP4, die Rand-Schichten BF16 (`default_kv_dtype = "nvfp4"`,
  Deployment `--kv-high-precision-layers 3`; §5b).
- Kontextfenster: nativ 1 048 576, der Server deckelt jede Session dort.
  `sessions = 4` (kleinste Zahl, die das Deployment mit `--max-batch-size 4`
  annimmt); gemessen passt das native Fenster 5,11× in den Pool (§5d), jede
  Session bekommt die vollen 1 048 576 Tokens.
- `speculative = true`, `default_num_drafts = 3` (MTP, vom Betreiber je Modell freigegeben; es gibt keinen globalen Schalter mehr), §5f.
- `suppress_cjk_tokens = true`, §5g.
- `max_thinking_budget = 16384`.

## 5. Schritte

1. **Config.** `qwen4_moe` im Dispatcher; der Parser behält den
   `model_type` des Checkpoints. Tests mit Fixture und echter `config.json`.
2. **Formate im Loader.** `Linear` = MXFP8 oder BF16, Experten-Skalen csf
   oder direkt, Tabelle NVFP4 oder FP8, Normgewichte F32 oder BF16 — erkannt
   am Dtype des Tensors, nicht am `model_type`.
3. **Kernel-Target** `kernels/gb10/qwen4-35b-a3b/nvfp4/`: FP8-Zeilen-Dekoder
   der Tabelle; Familien-Kernel gemeinsam mit Flash-Next (ohne Kopie).
4. **Schicht.** Decode und Stapel-Prefill über die Formatvarianten;
   Schichten-Microtest gegen die CPU-Referenz mit echten Gewichten.
5. **Server.** `MODEL.toml`, `tool_defaults.toml` (Parser, Denkstufen),
   Tokenizer-Rückfall, `serving_parse`-Liste, Preseed.
6. **Volltest am Server** (Neustart): kurze Frage, Code, langer Prompt hinter
   2051 Tokens, Denkmodus, Tool-Call; Speicher, Sessions, tok/s messen;
   Doku-Tabellen (`GB10_DEPLOYMENT_GUIDE.md` §2 u. a.) ergänzen.
7. **Danach, je eigener PR:** MTP (gemeinsam mit Flash-Next), Vision,
   FP8-KV, Präfix- und Sitzungs-Wiederverwendung.

## 5a. Einstellungen je Modell über `/v1/models` (Auftrag 2026-12-04)

Nach dem Einbau des Modells, eigener PR. Heute liefert `/v1/models` je Modell
nur `id`, `object`, `created`, `owned_by`. Ziel: Modell und Server sagen, was
möglich ist; ein Agent liest es aus und hält sich daran.

- Quelle ist ausschließlich, was der Server ohnehin anwendet (SSOT):
  `MODEL.toml` (`[sampling.*]`, `[behavior]`, `[serving]`),
  `tool_defaults.toml` (Tool- und Reasoning-Parser, Denkstufen) und
  `config.json` (natives Fenster). Keine zweite Liste.
- Felder je Modell (Entwurf, zusätzliche Schlüssel neben den
  OpenAI-Feldern, damit bestehende Clients nichts merken):
  - `context_window`, `max_output_tokens`, `sessions`;
  - `modalities` — vom Betreiber ausdrücklich verlangt (2026-12-05): für
    generative Modelle muss sichtbar sein, ob Bild- und Video-Eingaben
    möglich sind. Je Eingabeart (Text, Bild, Video, Audio) ein Eintrag mit
    dem, was der Server wirklich annimmt: ob unterstützt, Formate,
    Obergrenzen (Bilder je Anfrage, Auflösung bzw. Patches, Frames und
    Abtastrate bei Video), Token-Kosten je Bild. Quelle: was der Loader
    für das Modell tatsächlich gebaut hat (Vision-Turm geladen oder nicht),
    nicht `config.json` allein — Qwen4 hat einen Vision-Turm im Checkpoint,
    den Atlas noch nicht lädt, und muss deshalb „nur Text“ melden;
  - Art des Modells (generativ, Embedding, Reranker, OCR, …);
  - `sampling`: die Voreinstellungen je Modus (Denken Text/Code, ohne
    Denken, Tools) und die erlaubten Bereiche;
  - `reasoning`: ob vorhanden, Standard an/aus, wählbare Stufen und
    Standardstufe, Budget-Obergrenze, ob `preserve_thinking` gilt;
  - `tools`: ob unterstützt, parallele Aufrufe, Format (nur informativ);
  - `state`: geladen oder nicht, geschätzte Wartezeit beim Wechsel.
- Werte, die erst beim Laden feststehen (Fenster je Session), kommen aus dem
  letzten Ladevorgang; vorher der Wert aus `config.json`, als „nativ“
  gekennzeichnet.
- Anthropic-Pfad (`/v1/models` dort) bekommt dieselben Angaben.
- Offen: Feldnamen an einen bestehenden Standard anlehnen (z. B. die
  Modell-Metadaten von OpenRouter), damit Clients sie ohne Atlas-Wissen lesen.

## 5b. Stand der Prüfung (2026-12-04)

- Download vollständig; alle 14 LFS-Blobs stimmen mit ihrer SHA-256 überein.
- CPU-Tests grün: Config (Fixture und echte `config.json`), Loader-Formate,
  Denkstufen, Tokenizer-Rückfall; Workspace-Tests 44 Suites ohne Fehler.
- Template: `tokenizer-compat/chat_template.jinja` rendert in minijinja den
  Prompt aus `README-tokenizer.md` zeichengleich (Stufen `high` und `off`)
  und eine Tool-Runde im XML-Format.
- Tokenizer: `tokenizer-compat/tokenizer.json` liefert die Referenz-IDs des
  Prüfvektors. Abweichung wie von der Karte beschrieben: ein vom Nutzer
  getipptes `<think>` wird zum Steuertoken (248068) statt zu Klartext
  (361, 26003, 29). Offen (§7).
- Schichtentest mit echten Gewichten (`qwen4_layers_microtest`, Schichten
  0–3 = GDN, GDN + N-Gramm, GDN, Attention; 12 Tokens inkl. EOS) gegen die
  unabhängige CPU-Referenz: PASS. Decode: Cosinus ≥ 0,99999, rel. Fehler
  ≤ 4,4e-3. Prefill je Schicht gegen Decode ≥ 0,9989; Stückelung bitgleich;
  dasselbe mit einem Budget von einem Indexblock.
- Router-Gleichstände: an 3 von 48 Stellen wählt die GPU einen anderen
  achten Experten als die Referenz. Der Abstand der beiden Router-Logits ist
  dort genau ein BF16-Schritt; der Test meldet die Stelle und lässt sie nur
  bei ≤ 2 Schritten zu. Mit 8 statt 10 Experten je Token trägt jeder ≈ 1/8
  der MoE-Ausgabe (Gewicht ≈ 0,10 statt ≈ 0,04 bei Flash-Next), ein Tausch
  wirkt also stärker (Cosinus bis 0,996).
- Flash-Next-Regression mit demselben Code: 4 Schichten × 12 Tokens PASS
  (Decode Cosinus ≥ 0,99999, Prefill je Schicht ≥ 0,9991).

### Router in FP32 (umgesetzt 2026-12-04)

Die Router-Logits werden nicht mehr auf BF16 gerundet: Decode
`dense_gemv_bf16_fp32out` + `moe_topk_softmax_f32` (beide vorhanden), Prefill
`dense_gemm_bf16_pipelined_f32out` + neuer Kernel
`moe_topk_softmax_batched_f32`. Die CPU-Referenz rundet die Logits ebenfalls
nicht mehr. Ergebnis für Qwen4 (4 Schichten × 12 Tokens):

| | BF16-Logits | FP32-Logits |
|---|---|---|
| Prefill gegen Decode je Schicht, schlechtester Cosinus | 0,9989 | 0,99999 |
| Abweichende Auswahl gegen die Referenz | 3, Abstand je 1,0 BF16-Schritt | 2, Abstand 0,03 und 0,06 Schritt |

Decode und Prefill wählen jetzt dieselben Experten. Was gegen die Referenz
bleibt, sind echte Gleichstände (Logit-Abstand ≈ 0,001–0,002), bei denen die
letzten Bits der Eingänge entscheiden; der Test lässt eine erste Abweichung
nur bis 0,5 BF16-Schritt zu. Eine Abweichung in einer Folgeschicht desselben
Tokens ist die Folge der ersten und wird als solche gemeldet.

### KV-Cache je Schicht BF16 oder NVFP4 (umgesetzt 2026-12-04)

Jede Attention-Schicht der Familie liest jetzt BF16 oder NVFP4. Welche
Schichten BF16 bleiben, bestimmt der vorhandene Schalter
`--kv-high-precision-layers N` (die ersten und die letzten N
Attention-Schichten); `default_kv_dtype = "nvfp4"` steht in der `MODEL.toml`
von Qwen4, Flash-Next bleibt bei BF16.

- Schreiben: `reshape_and_cache_flash_nvfp4` (vorhanden). Je 16 Werte eine
  E4M3-Skala = Maximum / 6, Werte auf das FP4-Raster.
- Lesen bis 2051 Tokens im Prefill: `inferspark_prefill_paged_nvfp4`
  (vorhanden).
- Lesen über die Blockauswahl (Decode immer, Prefill dahinter): neuer Kernel
  `qsa_gather_nvfp4` entpackt die ausgewählten Tokens in den BF16-Arbeitscache,
  die Attention-Kernel bleiben dieselben.
- Attention liest immer, was der Cache hält, auch für das eben geschriebene
  Token.
- Index-Ebene (umgesetzt): je KV-Block nur noch die Roh-Keys der einen
  Vierergruppe, die gerade gefüllt wird (ein Roh-Key wird nur gebraucht, bis
  seine Gruppe vollständig ist), dahinter die Index-Keys. Bei NVFP4-KV liegen
  die Index-Keys in FP8 E4M3 (direkt, ohne Skala, wie vLLM mit
  `indexer_kv_dtype fp8`), bei BF16-KV in BF16. Je Block von 16 Tokens und
  Schicht 1536 B (FP8) bzw. 2048 B (BF16) statt 5120 B. Damit ist §6 Nr. 4
  (Index-Teil) erledigt.
- Rundung wie vLLM: der Speicher-Kernel von vLLM (`nvfp4_kv_cache_kernels.cu`,
  dtype `nvfp4`) rechnet Blockskala = E4M3(globale Skala × Maximum / 6) und
  rundet die Werte mit denselben Schwellen auf das FP4-Raster. Die globale
  Skala kommt dort aus `k_scale`/`v_scale` des Checkpoints; dieser Checkpoint
  enthält keine solchen Tensoren, also 1. Das ist die Rechnung von Atlas.
  Unterschied: vLLM nimmt einen genäherten Kehrwert. Die Variante
  `nvfp4_4over6` (Skalensuche) nutzt das Rezept nicht.

Speicher je Token (K/V von 10 Attention-Schichten + Index-Keys):

| BF16-Schichten | Index | je Token | 1M-Session | 4 × 1M |
|---|---|---|---|---|
| 10 (alles BF16) | BF16, 1280 B | 21,8 KB | 21,3 GiB | 85,0 GiB |
| 6 (N = 3, Deployment heute) | FP8, 960 B | 15,6 KB | 15,2 GiB | 60,7 GiB |
| 4 (N = 2) | FP8 | 12,6 KB | 12,3 GiB | 49,2 GiB |
| 2 (N = 1) | FP8 | 9,7 KB | 9,4 GiB | 37,7 GiB |
| 0 (alles NVFP4, wie vLLM) | FP8 | 6,7 KB | 6,6 GiB | 26,3 GiB |

Schichtentest mit NVFP4-KV (Qwen4, 4 Schichten × 12 Tokens, CPU-Referenz mit
derselben Quantisierung): PASS. Erstes Token Cosinus 0,9999999 (die
Entpackung stimmt exakt); über alle Tokens ≥ 0,99985 abseits von
Router-Gleichständen. Die Schranke ist für NVFP4 weiter (0,999 statt 0,9999),
weil kleine Eingangsunterschiede einzelne Werte über eine Rundungsschwelle
des 4-Bit-Rasters schieben. Prefill gegen Decode je Schicht ≥ 0,99988,
Stückelung bitgleich. Kernel-Test der Index-Ebene (`qwen4_qsa_microtest`)
mit BF16- und FP8-Keys: PASS.

## 5c. Abgleich mit vLLM (2026-12-04)

Quellen: Rezept `recipes.vllm.ai/Qwen/Qwen4-35B-A3B` und vLLM `main`
(`vllm/models/qwen4_exp/`, `vllm/model_executor/layers/fused_moe/router/`,
`rust/src/tokenizer/`). Nur gelesen; Atlas übernimmt keinen Code.

- **Router in FP32.** `GateLinear` rechnet die Router-Logits über eigene
  GEMM-Stufen „bf16 in, fp32 out“; die Top-k-Auswahl und die Gewichte sind
  FP32. Ein Runden der Logits auf BF16 vor der Auswahl gibt es auf diesen
  Wegen nicht. Atlas rundet heute (BF16-Ausgang des Router-GEMV) → auf FP32
  umstellen, in Decode und Prefill gleich. Nicht geprüft: die letzte
  Rückfallstufe (`F.linear`).
- **KV-Cache NVFP4, Index-Cache FP8.** Das Rezept startet mit
  `--kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8` und sagt,
  das Modell sei mit quantisierungsbewusstem Training für einen NVFP4-KV-Cache
  trainiert (≈ 3,6× kleiner als BF16). Für Atlas heißt das: NVFP4-KV ist hier
  kein Kompromiss, sondern der vorgesehene Betrieb, und er löst das
  1M-Fenster (≈ 20,5 KB → ≈ 5,7 KB K/V je Token). `default_kv_dtype = "bf16"`
  in `MODEL.toml` ist deshalb nur der Stand bis die Familie NVFP4-KV kann.
- **Steuertoken.** Der Rust-Tokenizer hat drei Stufen je Aufruf
  (`AddedTokens::{All, NonSpecial, None}`): Steuertoken erkennen, Steuertoken
  als Text zerlegen (wie `split_special_tokens`), nur Grundvokabular. Modelle
  mit eigenem Chat-Encoding (DeepSeek, GLM, Harmony) haben eigene Renderer,
  die Token-Folgen aus Stücken bauen. Ein eigener Qwen4-Renderer ist in `main`
  nicht zu finden; ob der Jinja-Weg dort Inhalte getrennt kodiert, ist nicht
  geprüft.
- **Denken aus.** vLLM nimmt `reasoning_effort = "none"` an und bildet es auf
  die Template-Stufe ab; Atlas reicht `off` an das Template (gleiches
  Ergebnis).
- **MTP.** 3 Entwurfstokens, Index-Auswahl über die Entwurfsschritte geteilt
  (`index_share_for_mtp_iteration`), optional FP8-`lm_head` für den Entwurf.
- **Speicher laut Rezept:** FP8-Checkpoint 39,7 GB auf der GPU, N-Gramm-
  Tabelle 20,5 GB im Host-RAM (bei Atlas auf NVMe).

## 5d. Volltest auf der GB10 (2026-12-04)

Produktionsserver, Modell über Preseed registriert, Lazy-Swap beim ersten
Request. Skript: `logs/qwen4_volltest.py` (nicht im Repo).

Antworten (Temperatur 0):

| Test | Ergebnis |
|---|---|
| Hauptstadt, Denken aus / Standard (`high`) | richtig; Denken getrennt als `reasoning_content` |
| Python-Funktion + Erklärung, Denken aus | richtig, 298 Tokens |
| Zeitrechnung, Stufe `low` | 17:05, richtig |
| Tool-Call (`get_weather`) | `{"city":"Kiel","unit":"c"}` |
| Nadel im ersten Satz, 1253 / 9053 / ≈ 36 000 Tokens Prompt | jeweils gefunden (die beiden langen hinter der Blockauswahl) |

Kein Template-Fehler im Log.

Tempo (eine Sitzung, ohne MTP):

| | Wert |
|---|---|
| Decode | 22,5–22,9 tok/s |
| Prefill, 1253 Tokens (volle Attention) | 674 tok/s (TTFT 1,8 s) |
| Prefill, 9053 Tokens | 336 tok/s (TTFT 26,9 s) |
| Prefill, ≈ 36 000 Tokens | ≈ 300 tok/s (TTFT 121 s) |
| Modellwechsel bis zum ersten Token (Snapshot 22,15 GiB) | 7,9 s |
| Preseed (Laden + Snapshot schreiben) | 45 s |

Hinter 2051 Tokens halbiert sich das Prefill-Tempo: die Blockauswahl läuft
dort je Token (§6 Nr. 7).

Speicher (Ladezeilen):

| | Wert |
|---|---|
| Gewichte in der Arena | 22,14 GiB (93 055 Tensoren) |
| Atlas-eigen vor dem KV-Pool | 25,5 GB |
| KV-Pool | 77,68 GiB = 335 214 Blöcke = 5 363 424 Tokens |
| davon K/V (6 von 10 Schichten BF16, Rest NVFP4) | 72,9 GB |
| davon Index-Ebene (1536 B je Block und Schicht) | 4,80 GB |
| Arbeitsspeicher der Familie | 158 MiB |
| Fenster | natives Fenster passt 5,11× → Regel 6 Sessions; `sessions = 4` → 1 048 576 Tokens je Session |
| frei im geladenen Zustand | 8,3 GiB |
| `late_alloc` | 0 |

Die Rechnung aus §5b (≈ 78 GiB Pool, 15,6 KB je Token) trifft zu:
77,68 GiB / 5 363 424 Tokens = 15,55 KB.

## 5e. MTP: Befund und Entwurf (2026-12-04, noch kein Code)

Referenz: vLLM `vllm/models/qwen4_exp/nvidia/mtp.py`. Atlas-Seite nur gelesen.

**Was der Kopf rechnet.** Eingänge: die Einbettung des zuletzt gewählten
Tokens und der Mehrstrom-Zustand `[4, H]` des Hauptmodells *vor* dem
Endmischer (beim ersten Entwurf), danach der Mehrstrom-Ausgang des vorigen
Entwurfsschritts.

1. `e = fc_embedding(rmsnorm(Einbettung))` (Norm über H, Gewicht 1 + w).
2. `s = fc_hidden(rmsnorm(Ströme))` — eine Norm über alle 4·H Werte, dann
   dieselbe Projektion je Strom.
3. Eine Decoder-Schicht vom Attention-Typ mit eigenem KV-Cache und eigenem
   Indexer; `e` wird als „vorige Blockausgabe“ mit Gewicht 1 auf jeden Strom
   addiert. Keine N-Gramm-Schicht.
4. Endmischer des Kopfes → `[H]` → `lm_head` des Hauptmodells; der
   Mehrstrom-Zustand davor geht an den nächsten Entwurfsschritt.

Rezept: 3 Entwurfstokens; die Blockauswahl des ersten Schritts wird in den
folgenden wiederverwendet.

**Was in Atlas fehlt** (Durchsicht von `speculative.rs`, `scheduler/mtp_step.rs`,
`model/trait_impl/verify_*.rs`):

| Punkt | Stand | Nötig |
|---|---|---|
| Kopf | `DraftProposer`-Trait passt; Loader überspringt `mtp.*` | Loader für `mtp.*`, neuer Proposer (Muster: DeepSeek-V4, nach dem Bau installiert) |
| Eingang | gesichert wird nur ein Vektor `[H]` nach der letzten Schicht | Mehrstrom-Zustand vor dem Endmischer sichern (16·H Bytes) |
| KV-Cache des Kopfes | — | eigene Attention-Ebene; der Kopf muss für jedes Token laufen (auch im Prefill), sonst fehlen seine K/V |
| Verifikation | ein gestapelter Vorwärtslauf über `[letztes Token, Entwürfe]`, Schicht für Schicht; Schichten müssen Zeilen an Versatz i·H annehmen | Die Familie rechnet nur Zeile 0 und hält einen Mehrstrom-Puffer für ein Token → Verifikation über den Stapel-Prefill der Familie mit Logits an jeder Position |
| Rücknahme | GDN-Zwischenzustände je Token, kopiert werden nur die GDN-Faltungsbytes | Zwischenzustände auch für die N-Gramm-Faltung, den Roh-Key-Ring und die Index-Keys; sonst driftet der Zustand nach einem abgelehnten Entwurf |
| Annahme | nur exakter Vergleich mit dem Argmax; läuft nur bei einer aktiven Sitzung und nicht im Denkabschnitt | prüfen, ob das für Qwen4 reicht (vLLM nimmt probabilistisch an) |

Risiken: stiller Zustandsfehler nach Ablehnung (N-Gramm-Verlauf), Host-Arbeit
der N-Gramm-Zeilen im aufgezeichneten Graphen, Speicher für die
Zwischenzustände. Aufwand: mehrere PRs; vor dem ersten Code braucht es den
Schichtentest um einen Fall „Entwurf abgelehnt → Zustand wie ohne Entwurf“.

## 5f. MTP: Umsetzung (2026-12-05)

Ziel: exakt dieselbe Ausgabe-Verteilung wie ohne Spekulation (Temperatur 0
und Sampling), auch im Denkabschnitt; je Anfrage abschaltbar
(`"speculative": false`). Die Annahme-Regel (Entwurf mit p(Entwurf)
behalten, sonst aus der Restverteilung ziehen) steckt in
`scheduler/verify_sampled.rs` und gilt für alle Modelle.

**Prüflauf.** Der Scheduler nimmt für die Familie immer den Weg mit freier
Entwurfslänge (`step_verify_dflash`). Das Modell rechnet `[letztes Token,
Entwürfe]` als einen Prefill-Abschnitt der Familie (`prefill_rows`) und gibt
die Logits jeder Zeile aus. Der Prefill-Weg skaliert mit der Zeilenzahl
(Experten-GEMM je belegtem Experten, Projektionen BF16 direkt gelesen).

**Rücknahme.** Rücknahme brauchen nur der GDN-Zustand und der
Faltungszustand samt N-Gramm-Verlauf (der liegt hinter dem Faltungszustand im
selben Slot). KV-Cache, Index-Keys und der Ring der Roh-Keys werden nach
Position geschrieben; jeder spätere Lauf über dieselbe Position überschreibt
sie, bevor eine Anfrage sie liest. Vor dem Prüflauf wird der Zustand aller
GDN-Schichten in einen Sicherungsplatz kopiert (≈ 62 MiB, einer für das
Modell, weil nur eine Sitzung spekuliert). Sind alle Entwürfe angenommen,
bleibt der Zustand; sonst wird er zurückkopiert und die angenommenen Token
laufen noch einmal durch denselben Prefill-Weg. Der Zustand ist danach der
eines Laufs, der nur die angenommenen Token gesehen hat (bis auf Rundung, wie
jeder Wechsel zwischen Prefill- und Dekodierweg). Kosten bei Teil-Ablehnung:
ein zweiter, kürzerer Lauf.

**Kopf.** Eine Schicht vom Attention-Typ (`Qwen4ExpLayer`, gleicher Code wie
die Hauptschichten, mit eigenem Endmischer), davor die Eingangs-Normen und
Projektionen (`pre_fc_norm_*`, `fc_embedding`, `fc_hidden`, Gewicht 1 + w).
Eingang eines Paares: Mehrstrom-Zustand des Hauptmodells an Position p (nach
der letzten Schicht, vor dem Endmischer) und das Token an p + 1; Position des
Paares = p (wie vLLM). Die Experten (BF16 im Checkpoint, 1,5 GiB) werden beim
Laden nach NVFP4 quantisiert (≈ 0,45 GiB); das betrifft nur die
Entwurfsqualität, nicht die Ausgabe. Alle `mtp.*`-Tensoren bleiben auf der
Platte und werden nur gelesen, wenn `MODEL.toml` MTP freigibt (`speculative`); Arena und Snapshot ändern
sich nicht.

**KV des Kopfes.** Eine zusätzliche Attention-Ebene im gemeinsamen KV-Cache
(gleiche Blocktabelle, Format = Standard-KV-Format), nur wenn der Kopf gebaut
wird. Der Kopf rechnet seine Ebene für jedes Token mit, das das Hauptmodell
verarbeitet (Prefill-Abschnitte, Dekodierschritte, angenommene Prüfzeilen);
Entwurfsschritte schreiben vorläufig an den Positionen dahinter. Kosten: eine
Schicht von 41 im Prefill und im Dekodieren, ≈ 4 % weniger Token im KV-Pool.

**Weitere Änderungen.** Das erste Token nach dem Start der Spekulation wird
wie im normalen Dekodierschritt gezogen (`process_seq_logits`: min_p, Seed,
Logit-Bias, Logprobs); bisher fehlten min_p und Seed. Der Weg mit freier
Entwurfslänge liefert Logprobs. Die Sperre im Denkabschnitt fällt. Die
Speicher-Vorabrechnung des Servers reserviert für die Familie keine
GDN-Zwischenzustände mehr (die Familie nutzt sie nicht).

**Einstellungen.** `MODEL.toml` `default_num_drafts = 3`; gilt je Modell,
auch nach einem Modellwechsel (der Scheduler übernimmt MTP-Schalter,
Entwurfszahl und Durchsatz-Gate jetzt je Modell; bisher galten die Werte des
Boot-Modells). Spekuliert wird nur bei Freigabe in `MODEL.toml` (`speculative`) und nur, solange eine
Sitzung aktiv ist; das Durchsatz-Gate (`mtp_gate`) schaltet MTP ab, wenn der
Prüflauf mehr kostet, als die Entwürfe sparen.

**Code.** `kernels/gb10/common/qwen4_mtp.cu` (Eingangs-Normen, Zusammenführen),
`layers/qwen4_exp/mtp.rs` (Kopf), `weight_loader/qwen4_exp/mtp.rs` (Laden,
Quantisieren der Experten), `serial_draft.rs` (Schnittstelle Modell–Kopf),
`model/serial_spec.rs` (Prüflauf, Rücknahme, Mitrechnen, Entwurfsschritte),
`model/token_serial.rs` (`prefill_rows` mit Logits je Zeile),
`scheduler/{mtp_step,verify_dflash_step}.rs`.

**Speicher.** Kopf ≈ 0,1 GiB BF16 (Attention, Mixer, Projektionen) + ≈ 0,45 GiB
NVFP4-Experten + ≈ 50 MiB Eingangs-Arbeitsspeicher + 62 MiB Sicherungsplatz,
alles vor der KV-Budgetierung angelegt (dazu 248 MiB Plätze je Token statt
des Sicherungsplatzes und ≈ 0,29 GiB NVFP4-Entwurfs-LM-Kopf); die KV-Ebene des Kopfs geht vom Pool
ab. Beim Laden werden 1,6 GiB `mtp.*` von der Platte gelesen und die 768
Experten-Matrizen quantisiert (geschätzt wenige Sekunden je Load, nicht
gemessen).

**Grenzen.** Ein Checkpoint der Familie mit anderen `mtp.*`-Formaten
(Flash-Next) baut keinen Kopf: der Bau bricht mit einer Warnung ab, der Server
läuft ohne Spekulation (die schon hochgeladenen Tensoren bleiben bis zum
Entladen belegt). Entwürfe sind greedy; die Blockauswahl des Indexers wird
nicht über die Entwurfsschritte geteilt (vLLM teilt sie).

**Erste Messung am Server und Optimierung (2026-12-05).** Mit dem
Prefill-Weg kostete ein Spekulationsschritt 336 ms gegen 48 ms je
Dekodierschritt; das Durchsatz-Gate schaltete MTP ab. Die Zeitmessung je
Teilschritt (`ATLAS_QWEN4_STAGE_TIMING=1`, `examples/qwen4_prefill_timing`,
4 Schichten) zeigte: 4 Token über den Prefill-Weg 19,9 ms gegen 4,1 ms für
einen Dekodierschritt, davon Mixer 36 %, gruppierter Experten-GEMM 33 %
(die Kachel-GEMMs sind für 64 Zeilen gebaut). Umgesetzt:

| Änderung | Wirkung (4 Schichten) |
|---|---|
| Abschnitte bis 4 Token: jede Gewichtszeile einmal gelesen (`qwen4_rows.cu`: BF16-GEMV für bis zu 4 Zeilen; Experten je (Token, Experte) im Dekodier-Kernel) | Prüflauf 19,9 → 3,6 ms (Dekodierschritt 3,2 ms) |
| GDN in solchen Abschnitten Token für Token mit den Dekodier-Kernels; Zustand nach jedem Token in Plätze der Sitzung (4 × 62 MiB) | Teil-Ablehnung übernimmt den Platz, kein zweiter Lauf (Test: bitgleich, `qwen4_verify_rows_microtest`) |
| Entwurfsschritte über eine NVFP4-Kopie des BF16-LM-Kopfs | ≈ 0,29 statt 1 GB je Entwurfsschritt |
| N-Gramm-Zeilen eines Prefill-Abschnitts vor dem Hochladen der Metadaten lesen | Lesen überlappt den vorigen Abschnitt (bisher 276 ms je 512 Token mit wartender GPU) |

Nicht umgesetzt: CUDA-Graph für den Prüflauf (der Attention-Prefill bekommt
Positionen als feste Kernel-Argumente), geteilte Indexer-Auswahl über die
Entwurfsschritte (nur Trefferquote ab ≈ 8000 Token).

**Ergebnis am Server (2026-12-05, `logs/spec_accept.py`, `logs/spec_drift.py`,
`logs/spec_check.py`).** Der Prüflauf rechnet jede Zeile wie ein
Dekodierschritt (Mixer FP32 mit den Dekodier-Kernels, GEMV mit derselben
Summenreihenfolge, Top-k/Zusammenführen/Attention je Token, LM-Kopf über den
Mehrzeilen-GEMV), wählt und meldet jede Position wie der Dekodierschritt
(`verify_tokens_exact`). Schichten-Test: Abschnitte mit 4 und mit 1 Token
gleich Dekodieren (Abweichung 0). Am Server: Temperatur 0 mit und ohne
Spekulation 3/3 identisch, Logprob-Abweichung 0,000 je Position (mit und
ohne `presence_penalty`), Temperatur 1.0 Chi² p = 0,73. Prüfschritt = 1,54
Dekodierschritte.

| Aufgabe (Temperatur 0) | Token je Prüfschritt | ohne MTP | mit MTP |
|---|---|---|---|
| Zählen bis 60 | 3,77 | 21,5 tok/s | 47,9 tok/s (2,23×) |
| Rechnen mit Denken (low) | 2,94 | 21,2 | 37,1 (1,75×) |
| Hash-Map mit Python-Beispiel | 2,36 | 21,4 | 31,7 (1,48×) |
| Absatz über Rom | 2,13 | 21,1 | 28,2 (1,33×) |

Behobener Fehler auf dem Weg: der Eingang des nächsten Entwurfs (die Ströme
der letzten Zeile) wurde gesichert, nachdem der Kopf den gemeinsamen
Prefill-Puffer überschrieben hatte (1,2 statt 2,1 Token je Schritt).


## 5g. Bildeingabe, langes Prefill, CJK-Sperre (2026-12-05)

Geschrieben ohne Neustart; CPU-Tests grün, GPU-Prüfung beim nächsten
Neustart (Liste am Ende).

**Prefill über 2051 Token.** Hinter dem Bereich der vollen Attention lief die
Blockauswahl (Bewertung, Auswahl, Sammeln, Attention) je Token mit je vier
Kernel-Starts: ≈ 2000 kleine Starts je Attention-Schicht und 512er-Stück,
das Prefill-Tempo halbierte sich (674 → 336 tok/s, §5d). Die QSA-Kernel
nehmen jetzt den Index der Abfrage aus `blockIdx.y` und Schrittweiten je
Abfrage; ein Satz Starts bedient bis zu 32 Abfragen (`qsa_buffers.rs`,
≈ 170 MiB im Prefill-Arbeitsspeicher). Der Dekodierschritt nutzt denselben
Code mit einer Abfrage. Jede Abfrage rechnet genau, was sie allein rechnet.

**Bildeingabe.** Der Turm ist der von Qwen3-VL (vLLM baut für die Familie
`Qwen3_VisionTransformer`): 27 Blöcke, Breite 1152, 2×2-Merger auf 2048,
kein Deepstack. Das beantwortet die offene Frage aus §7: gleiches Layout wie
Qwen3.5/3.6, Atlas lädt beide mit demselben Code
(`weight_loader/qwen3_vl_tower.rs`). Der token-serielle Prefill ersetzt die
Einbettungen der Bild-Platzhalter (`<|image_pad|>`, 248056) durch die Zeilen
des Turms, unskaliert, bevor die Schichten sie wie Token-Einbettungen in die
vier Ströme kopieren. Der k-te Platzhalter des Prompts nimmt Zeile k über den
ganzen Prompt gezählt, ein Bild darf also über 512er-Stücke reichen.
Positionen bleiben fortlaufend: vLLM gibt Bild-Tokens auf allen drei
MRoPE-Achsen dieselbe Position (`get_mrope_input_positions`), das ist 1-D
RoPE. Die N-Gramm-Schicht hasht die Platzhalter-IDs wie vLLM. Speicher:
Gewichte 0,85 GiB, Arbeitspuffer des Turms ≈ 0,5 GiB; der KV-Pool wird danach
bemessen, die 4 Sessions behalten das volle Fenster. Video nicht geprüft.
Grenze: der Entwurfskopf (MTP) sieht für Bild-Positionen die Einbettung des
Platzhalters, nicht die Bildzeile; das kostet höchstens Annahmequote im
Prefill-Anteil, nicht Ausgabequalität.

**CJK-Sperre.** Kein Atlas-Fehler: abwechselnd mit und ohne MTP gemessen
(`logs/cjk_ab2.py`, 36 + 36 deutsche Antworten ohne Denken) 4 bzw. 2 Treffer,
über alle Läufe 11 von 76 mit und 2 von 54 ohne MTP (nicht gesichert
verschieden); der Prüfweg baut die Verteilung wie das Dekodieren (gelesen),
die Logprob-Gleichheit aus §5f gilt. Vermutlich verstärkt der
`presence_penalty` 1,5 der Karte (ohne Denken) das Ausweichen auf unbestrafte
Synonyme („Codebasis … 代码basen“). Messung am Server (`logs/cjk_probe.py`, 20 Prompts je mit
und ohne Denken, Sampling nach Karte): 8 von 20 deutschen Antworten enthalten
chinesische Wörter mitten im Satz („überschaubarere 代码basen“,
„geologischer Zeit尺度“, „Semmelbrösel | 适量“), englisch 1 von 20 (im Denken).
`[behavior] suppress_cjk_tokens = true` nimmt jedes Token, dessen Text ein
CJK-Zeichen enthält (Han, Kana, Hangul, Bopomofo, CJK- und vollbreite
Zeichensetzung; 66 539 von 248 044 Tokens), an jeder Position aus der
Verteilung, in Antwort und Denken; das Token wird aus dem Rest gezogen, die
Verhältnisse der übrigen bleiben. Die Maske kommt aus den Bytes der Tokens
(auch Byte-Stücke, die nur ein CJK-Zeichen beginnen können), gilt in der
Logits-Pipeline (Dekodieren, Prüflauf), beim ersten Token nach dem Prefill
und in den GPU-Argmax-Abkürzungen (Rückfall auf den Host-Weg, wenn das
Argmax gesperrt ist). Bleibt an einer Stelle nichts übrig (eine Grammatik,
die nur CJK zulässt), bleibt die Stelle ungesperrt. Folge: das Modell kann
kein Chinesisch, Japanisch oder Koreanisch schreiben, auch nicht auf
Anfrage; Entscheidung des Betreibers (2026-12-05), fest je Modell.

**Ergebnisse nach dem Neustart (2026-12-05 mittags).**

- GPU, freies Fenster: `qwen4_layers_microtest` PASS (Stücke mit 4 und 1
  Token exakt gleich Dekodieren; Abschnitt mit einem Indexblock Budget über
  den gruppierten Langweg), `qwen4_verify_rows_microtest` PASS,
  `qwen4_qsa_microtest` PASS (Flash-Next-Target), Flash-Next
  `qwen4_layers_microtest` PASS (Stücke mit 4 und 1 Token exakt: der
  MXFP8-Mehrzeilen-GEMV rechnet je Zeile wie der Dekodier-Kernel).
- 40 Schichten (`qwen4_prefill_timing … 40`, GPU-Zeit in den Schichten mit
  Stufenmessung): Dekodieren 31,3 ms, Prüflauf (4 Token) 41,7 ms,
  Prefill 512 Token 468 ms, hinter 2560 Token 714 ms (Attention-Schicht
  35–40 statt 10–12 ms); CPU-Vorbereitung (N-Gramm-Zeilen) 2,7 / 3,4 /
  303 / 275 ms.
- Server: Prefill 10 400 Token **600 tok/s** (vorher 336); CJK 0 von 40
  (vorher 9 von 40); MTP Temperatur 0 3/3 gleich, Logprob-Abweichung 0,000,
  Chi² p = 0,31; erstes Token mit Logprobs; `max_tokens` 20 mit Denken →
  `length` nach 20 Token.
- MTP-Zeitmessung am Server (`ATLAS_MTP_TIMING=1`): Schritt ≈ 70–73 ms =
  Prüflauf 59–62 ms (davon Einreihen auf der CPU 26–27 ms, parallel zur
  GPU) + Auswertung 2 ms + Entwürfe 8,5–9 ms. Der Prüflauf ist GPU-gebunden;
  ein CUDA-Graph spart geschätzt höchstens 5–10 ms (nicht umgesetzt).
- Gefunden und behoben: der Arena-Snapshot von Qwen4 stammte von vor der
  Bildeingabe und enthielt den Turm nicht; der Server nahm Bilder trotzdem
  an und das Modell riet (8db9d368e: Snapshot-Schlüssel mit Lader-Layout;
  e7859d8f1: Bilder nur mit geladenem Turm). Eine im Denken abgeschnittene
  Antwort stand in `content` statt `reasoning_content` (b5fe53c17).

- MTP der anderen freigegebenen Modelle: 80B Temperatur 0 3/3 gleich,
  Logprob-Abweichung ≤ 0,07 (gestapelter Prüfweg, wie erwartet nicht
  bitgleich); Flash-Next allein 3/3 gleich, Abweichung 0,000 (Kopf mit
  NVFP4-Experten je Experte, Prüflauf decode-exakt), Gate: Prüfschritt
  1,96 Dekodierschritte bei 79 ms Dekodieren.
- **Übersprechen zwischen gleichzeitigen Sitzungen (gefunden, behoben in
  f8a35b551):** zwei gleichzeitige Anfragen an Qwen4 oder Flash-Next
  tauschten beim Hinzukommen der zweiten für einige Schritte ihre Tokens
  (auch ohne MTP, Temperatur 0): gemischte Schritte legten Decode- und
  Prefill-Logits in dieselben Zeilen. Prüfung nach dem Neustart:
  `logs/concurrent_both.py` → beide SAME.

- Nachtrag (2026-12-05 nachmittags, nach 43690b8eb): das Übersprechen kam
  nicht von der Zeilenbelegung, sondern vom Stream: `decode()` und der
  token-serielle Prefill rechnen auf dem Stream des Backends, die
  Logits-Kopien je Sitzung warteten auf den Stream des Aufrufers (im
  Prefill-Abschnitt des Schedulers ein anderer). `logs/concurrent_both.py`:
  Qwen4 und Flash-Next beide SAME. Bildeingabe Qwen4 mit neuem Snapshot
  richtig (Rot/Blau; grüner Kreis und gelbes Quadrat über zwei Stücke).
- Flash-Next mit MTP (3 Entwürfe): Temperatur 0 3/3 gleich, Logprob-
  Abweichung 0,000, Chi² p = 0,94; Prüfschritt = 2,34 Dekodierschritte
  (163 gegen 70 ms); 14 tok/s ohne, mit MTP 23,0 (Zählen, 1,64×), 21,0
  (Rechnen mit Denken, 1,52×), 17,2 (Hash-Map, 1,22×), 14,0 (Absatz,
  1,01×); Fenster 202 224 Token je Session (4 Sessions). Offen: warum der
  Prüflauf hier 2,3 statt 1,5 Dekodierschritte kostet (Qwen4: 1,5).

**Beim nächsten Neustart prüfen (ursprüngliche Liste):**

- `qwen4_layers_microtest` (Abschnitt mit einem Indexblock Budget: langer
  Weg gegen Dekodieren), `qwen4_qsa_microtest`, `qwen4_prefill_timing`
  (neues 512er-Stück hinter 2560 Token); Prefill-Tempo eines Prompts mit
  ≈ 9000 Token gegen 336 tok/s.
- Ein beschriebenes Bild; mehrere Bilder in einem Prompt über ein Stück
  hinaus; `/v1/models` meldet Bild als Eingabe.
- CJK: `logs/cjk_probe.py` → 0 Treffer; Ladezeile „CJK suppression:
  66539/…“; Logprob-Gleichheit mit und ohne MTP (`logs/spec_check.py`).
- Messung über alle 40 Schichten (`qwen4_prefill_timing` mit allen
  Schichten): Anteile Prefill/Prüflauf/Dekodieren.
- MTP je Modell (`[behavior] speculative`, kein globaler Schalter mehr):
  Ladezeilen der drei freigegebenen Modelle; `ATLAS_MTP_TIMING=1`
  (Einreihen gegen Gesamtzeit des Prüflaufs, entscheidet über einen
  CUDA-Graph).
- Flash-Next: `qwen4_layers_microtest` auf dem Flash-Next-Checkpoint
  (Stücke mit 4 und 1 Token gegen Dekodieren, prüft `mxfp8_gemv_rows`
  bitgleich), Laden mit Kopf (Experten NVFP4 je Experte), Annahmequote,
  Temperatur 0 mit und ohne Spekulation, KV-Pool und Fenster je Session.
- 80B: `logs/spec_check.py` (Temperatur 0, Logprobs je Position); der
  Prüfweg rechnet Zeilen gestapelt, erwartet: gleichwertig, nicht bitgleich.
- Erstes Token mit Logprobs; Denk-Tokens gegen `max_tokens`
  (`finish_reason: length` im Denken).

## 5h. NVMe-Auslagerung und parallele Sitzungen (2026-12-07, GPU-Prüfung offen)

**Auslagerung.** Bis hierher blieb die Familie aus dem NVMe-Tier heraus:
ein Block-Datensatz trug nur K und V, die Index-Ebene der Sparse-Attention
(Aux-Ebene des KV-Caches, 1536 Byte je Block und Schicht) fehlte, und die
Familie kann Zustand nicht über wiederhergestellte Blöcke nachrechnen.

- Der Datensatz eines Blocks ist jetzt K, V und Aux-Daten je Schicht
  (`export_kv_block_dispatch`, `import_cached_blocks_dispatch`,
  `PagedKvCache::{read_aux_block, write_aux_block_async}`). Für Modelle
  ohne Aux-Ebene ändert sich das Format nicht.
- `Model::restore_needs_state_point` (wahr für `token_serial`): eine
  Wiederherstellung lädt Blöcke nur bis zum tiefsten Zustands-Datensatz
  (`.ssm`) und ohne einen solchen nichts (`KvTier::probe_state_point`).
  Zustands-Datensätze liegen an Blockgrenzen: die Prefill-Checkpoints
  (jedes 512er-Stück, die letzte Blockgrenze vor dem Prompt-Ende), von
  denen der Snapshot-Pool die letzten 16 hält. Eine Folgeanfrage setzt am
  Prompt-Ende der Voranfrage auf und rechnet deren Antwort neu (bei
  Denken ohnehin, das Template lässt den Denkteil weg).
- Kein Tail-Datensatz für diese Modelle.
- Schreibweg (alle Modelle): die Schreibwarteschlange synchronisiert nicht
  mehr je Datensatz, sondern wenn sie leer läuft und nach jedem GiB.
  Gemessen auf der NVMe der GB10 mit 244-KiB-Dateien: 55 MB/s mit
  `fdatasync` je Datei, 1,2 GB/s ohne. Ein Qwen4-Block hat 242 KiB; die
  828 911-Token-Sitzung (13,5 GB, 55 800 Blöcke) hätte 4 Minuten gebraucht.
  Ein nach einem Absturz fehlender oder halber Datensatz ist ein
  Cache-Fehlgriff (Prüfsumme beim Lesen).
- Aufräumen (alle Modelle): `--session-ttl-hours` steht auf 720 (30 Tage
  seit dem letzten Zugriff) und gilt auch für die Verzeichnisse der nicht
  geladenen Modelle (`BlockStore::sweep_other_models`); bisher räumte der
  GC nur im Verzeichnis des geladenen Modells auf.

Offen daran: der Export läuft am Ende der Anfrage im Scheduler-Thread, je
Block 33 Kopien (11 Schichten × K, V, Aux). Für sehr große Sitzungen kann
das Sekunden dauern; messen, bei Bedarf zusammenhängende Blöcke in einem
Zug kopieren.

**Parallele Sitzungen** (§6 Nr. 1). `decode_batch` rechnete die Sitzungen
nacheinander, jede las alle Gewichte neu. Der Pfad für wenige Zeilen aus
dem Verify-Schritt (§5f) liest jedes Gewicht einmal für alle Zeilen und
rechnet jede Zeile wie ein Decode-Schritt. Seine Zeilen dürfen jetzt zu
verschiedenen Sitzungen gehören (`Qwen4ExpLayer::decode_multi_seq`,
`model/serial_batch.rs`): GDN-Zustand, n-Gramm-Historie, KV-Slot,
Blocktabelle und Position werden je Zeile adressiert, Index-Schreiben und
Blockauswahl laufen je Zeile durch die Blocktabelle ihrer Sitzung. 2 bis
4 Sitzungen nehmen den gemeinsamen Schritt; der Entwurfskopf bekommt die
Zeilen wie nach Einzelschritten. Erwartung aus den Verify-Messungen
(4 Zeilen ≈ 60 ms gegen 4 × 45 ms): bei 4 Sitzungen etwa 2,5-facher
Gesamtdurchsatz. MTP bleibt auf eine einzelne aktive Sitzung beschränkt.

Zu prüfen: `logs/concurrent_both.py` (Antworten bei Temperatur 0 gleich
denen der Einzelsitzung), Schrittzeiten für 2 und 4 Sitzungen, danach
`[estimate] decode_step_ms` neu messen.

### Messung auf der GB10 (2026-12-07)

- Gemeinsamer Schritt, ohne MTP (`logs/concurrent_speed.py`): 21,5 / 17,5 /
  15,0 / 12,6 tok/s je Sitzung bei 1 / 2 / 3 / 4 Sitzungen, gesamt 21,5 /
  35 / 45 / 50 (vorher bei 4: 5,7 je Sitzung). `[estimate] decode_step_ms`
  = 46,2 / 56,5 / 74,4 / 75,6 (vorher 45,5 / 88,6 / 174,4 / 175,9).
  Erwartet waren ≈ 60 ms bei 4; der Entwurfskopf wird weiter je Sitzung
  einzeln nachgeführt (nicht profiliert).
- `qwen4_multi_seq_microtest`: Ströme jeder Zeile nach jeder der ersten
  vier Schichten und die Zustände danach bitgleich zu den Einzelschritten
  (3 Sitzungen, 4 Schritte).
- **Fehler in der Präfix-Wiederverwendung vom 2026-12-05, hier gefunden:**
  Prompt und fertige Sequenz wurden mit ihrem angefangenen letzten Block
  als Tail-Eintrag in den Radix-Cache eingetragen. Der Cache hält auf
  Tail-Blöcke keine KV-Referenz; der Eintrag überlebte den Block. Die
  nächste Anfrage mit demselben Prompt traf den freigegebenen Block, nahm
  eine Referenz und gab ihn zurück (`serial_resume`): er stand zweimal in
  der Frei-Liste und ging später an zwei Besitzer. Eine Sitzung nullte
  dann beim Wechsel in einen neuen Block Blöcke ihres eigenen Kontexts
  (erste Abweichung immer bei Position % 16 = 0, Logprob-Sprünge bis 0,9).
  Einzeln selten, nach parallelen Sitzungen häufig. Behoben: keine
  Tail-Einträge für `token_serial` (`serial_cache_prompt`,
  `cache_sequence_dispatch`). Danach `logs/after_concurrency2.py`: zwei
  Runden mit 4 parallelen Sitzungen und die Einzelläufe danach gleich dem
  Einzellauf davor, Logprobs exakt. Der allgemeine Pfad der anderen
  Familien trug Tail-Blöcke genauso ohne KV-Referenz ein.
- **Derselbe Fehler im allgemeinen Pfad (alle Familien), 2026-12-07:**
  Ein Tail-Treffer übernahm den Block per `inc_ref`, auch wenn er längst
  frei oder neu vergeben war, und die neue Sequenz schrieb ihre eigenen
  Token hinter den geteilten Teil; die Eviction gab Tail-Blöcke über
  `return_evicted_block` ein zweites Mal frei. Nachgestellt mit
  `logs/tail_probe.py` (A mit kurzer Antwort → anderer Prompt → A erneut,
  Kontrolle: C zweimal direkt hintereinander): Qwen3-VL-30B erster Token
  in 3 von 4 Runden anders (Kontrolle gleich); Qwen3-Next-80B ein
  Tokenwechsel und Logprob-Sprünge bis 0,31 (Kontrolle ≤ 0,04). Behoben
  im Radix-Baum selbst (`radix_tree/inner.rs`): es gibt keine
  Tail-Einträge mehr, Treffer sind immer blockgenau. Eine wortgleiche
  Wiederholung rechnet die letzten `len % 16` Token neu; Hybrid-Modelle
  setzen am Prompt-Tail-Checkpoint der letzten Blockgrenze auf. Teilen
  angebrochener Blöcke bräuchte Copy-on-Write (KV-9). Lauf mit der
  Korrektur (2026-12-10): VL-30B alle Runden gleiche Token, Abweichung
  wie die Kontrolle (≤ 0,02). Beim 80B bleibt eine Abweichung, auch in
  der Kontrolle (C zweimal direkt hintereinander): Logprobs bis 0,35,
  in einzelnen Runden ein anderes erstes Token. Das ist nicht der
  Tail-Fehler, sondern der Unterschied zwischen kalter Rechnung und
  Wiederaufsetzen am Zustandspunkt (derselbe Weg wie jede Folgeanfrage
  eines Gesprächs) — offen, siehe §7.
- NVMe nach `f7e05bdb6` (2026-12-10): andere Frage zum selben Dokument
  nach dem Modellwechsel 1,5 s statt 22 s bis zum ersten Token.
- NVMe (`logs/nvme_roundtrip.py`, 12 662 Token, Wechsel zum 80B und
  zurück): 791 Blöcke in 51 ms importiert, Zustandspunkt bei 12 656,
  Antwort identisch. Eine andere Frage zum selben Dokument fand danach
  keinen Zustandspunkt (Blöcke im Speicher, nur der eine Punkt am
  Prompt-Ende) und rechnete neu; die Staging-Regel lädt jetzt den tiefsten
  Datensatz auch dann (Commit vom 2026-12-07, noch nicht gelaufen).

## 6. Schwächen der bisherigen Familien-Implementierung (Durchsicht 2026-12-04)

Durchsicht des `qwen4_exp`-Codes, nur gelesen, nichts gemessen. „belegt“ =
im Code nachgelesen, „geschätzt“ = gerechnet. Alles gilt für beide Modelle,
wenn nicht anders vermerkt.

| # | Befund | Wirkung | Aufwand |
|---|---|---|---|
| 1 | Mehrere Sitzungen werden nacheinander dekodiert, ohne Graph-Replay und mit Umweg der Logits über den Host (`model/trait_impl/decode_a2.rs`, `decode_b.rs`; belegt). **Geschrieben** (§5h), Messung offen. | Tempo: bei 4 parallelen Sitzungen geschätzt 2,6× Gesamtdurchsatz mit echtem Stapel, weil nur die gerouteten Experten je Sitzung verschieden sind. | M–L |
| 2 | Prefill-Stück 512 Zeilen; der gruppierte Experten-GEMM startet ≈ 246 000 Blöcke je Schicht, 7/8 leer, belegte Kacheln zu ≈ 84 % Füllung; Skala wird je Element neu dekodiert (belegt). | Tempo: erklärt ≈ 150 statt > 1500 tok/s. Stück auf 2048, kompakte (Experte, Kachel)-Liste, Skala je K-Schritt einmal. | M |
| 3 | Kein MTP-Kopf. **Erledigt** (§5f, Qwen4: 1,3–2,2×). | Tempo: andere Engines berichten 1,7–2,3×. | L |
| 4 | SSM-Snapshot-Pool wird angelegt, obwohl die Familie ihn nicht nutzt (geschätzt ≈ 6 GiB bei Flash-Next); die Index-Ebene hält die Roh-Keys aller Tokens, gebraucht werden nur die der letzten 4er-Gruppe (≈ 80 % der Ebene; bei Qwen4 ≈ 2,5 GiB je 1M-Session). | Speicher. | S–M |
| 5 | Nur BF16-KV. **Erledigt** für Qwen4 (NVFP4-KV, Rand-Schichten BF16; §5b). | Speicher: FP8 halbiert K/V. Für Qwen4 Voraussetzung für 4 × 1 048 576 Tokens. | M |
| 6 | `lm_head` und Mixer sind die großen BF16-Blöcke je Token (bei Qwen4 dazu die GDN-Projektionen). `--lm-head-dtype fp8` existiert. | Tempo: `lm_head` geschätzt ≈ 10 %, braucht einen Logit-Vergleich. | S |
| 7 | Hinter 2051 Tokens Blockauswahl je Token im Prefill (4 Starts je Token und Attention-Schicht). **Geschrieben** (Gruppen zu 32 Abfragen, §5g), Messung offen. | Tempo, sobald 2 behoben ist; entscheidend für lange Kontexte. | M–L |
| 8 | 32–40 Kernel-Starts je Schicht im Decode (Flash-Next: davon 6 csf-Entpackungen; bei Qwen4 entfallen sie). | Tempo: wenige Prozent. | S–M |
| 9 | Decode klemmt im GDN den Zerfall auf [1e-6, 1−1e-6] und die Zustandsnorm auf 1000, Prefill nicht (belegt). | Qualität: Decode und Prefill rechnen verschieden; bei langen Ausgaben verliert ein Kopf mit Zerfall ≈ 1 Zustand. Ungeklemmte Decode-Variante. | S |
| 10 | Prefill rundet Mixer-Logits, Faltung, L2-Norm und Rekurrenz-Ausgang auf BF16, Decode hält FP32 (belegt). | Qualität: kann den schwächsten gerouteten Experten kippen. Ein FP32-GEMM-Zwilling existiert. | S |
| 11 | Flash-Next: `max_thinking_budget = 4096` bei Stufe `xhigh`; dazu Deckel 90 % von `max_tokens`. | Qualität: langes Denken wird abgeschnitten. | S |
| 12 | `[estimate]` fehlt, `sessions` vorläufig. **`[estimate]` gemessen** (2026-12-05, ohne MTP: Prefill 652 tok/s, Schritt 45,5/88,6/174,4/175,9 ms bei 1/2/4/8 Sitzungen); `sessions = 4` gemessen (§5d); TTFT-Messwerte passen nicht zu „3,2 s je Stück“ (fester Anteil je Anfrage?). | Messen. | S |

Widerlegt: Ein-Sitzungs-Decode läuft unter Graph-Replay; die csf-Entpackung
ist nicht der Hauptposten im Prefill.

Reihenfolge nach Nutzen für Qwen4: 9 und 10 (Qualität, klein) → 5 und 4
(Speicher, 1M-Fenster) → 2 und 7 (Prefill) → 1 (parallele Sitzungen) → 3
(MTP) → 6, 8.

## 7. Offen

- Zustandspunkt-Nachladen bei Blöcken im Speicher (§5h) auf der GB10 prüfen;
  Export-Dauer am Anfrageende bei großen Sitzungen messen;
  80B: kalte Rechnung und Wiederaufsetzen am Zustandspunkt weichen
  voneinander ab (`logs/tail_probe.py`, Logprobs bis 0,35) — Ursache
  suchen.
- Präfix-Cache mit Dokumenten über 12 700 Token, mit Bildern und bei
  Flash-Next nicht gemessen.
- Prompt-Länge je Anfrage ist nicht gedeckelt: 828 911 Token liefen
  1 h 46 min im Prefill (385 tok/s am Anfang, 76 tok/s am Ende; die
  Blockauswahl bewertet alle Indexblöcke je Token).

Erledigt seit 2026-12-05: Tool-Aufrufe mit Denkstufe `low`/`medium`,
`response_format: json_schema` mit Denken, Wiederverwendung von Präfixen
im Speicher (12 663 Token: 21,5 s → 0,4 s).

- Ob eine Stelle in Atlas mehr als 262 144 Positionen nicht verträgt.
- Ob Atlas Nutzertext, der wie ein Steuertoken aussieht, als Steuertoken
  tokenisiert (betrifft alle Modelle, hier von der Karte ausdrücklich
  benannt).
