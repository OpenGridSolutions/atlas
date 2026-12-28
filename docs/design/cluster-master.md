# Cluster: one master, explicit model switch

Several DGX Sparks serve one endpoint. One of them is the **master**: it
takes every request, answers it with its own GPU or passes it on to a
**worker**, switches the model on all nodes at once, watches the workers and
sends the notifications of the whole cluster. The reverse proxy in front
(Traefik) only terminates TLS, checks the bearer token and knows one
upstream.

The master is a single point of failure by decision: when it is down the
cluster is not reachable, the workers keep their model and their stored
sessions and are in rotation again as soon as it is back.

## 1. Roles

Every node runs the same `spark serve`. The role comes from flags, which
`serve.sh` fills from the per-host `.devpod/host.env`:

| Flag | Environment (`host.env`) | Meaning |
|---|---|---|
| `--role single\|worker\|master` | `ATLAS_ROLE` | `single`: one node, no peers. `worker`: serves what the master sends. `master`: routes, coordinates, monitors. |
| `--node-name <name>` | `ATLAS_NODE_NAME` | Required. Name of the machine in ids, logs and notifications (1–32 characters of `A-Z a-z 0-9 -`). The container hostname is a container id and is not used. |
| `--peers a=http://ip:port,…` | `ATLAS_PEERS` | Master only, required there: its workers. A worker knows no master address. |
| `--cluster-state-file <path>` | – | Master and single: where the desired model is kept. Default `<snapshot-dir>/cluster-state.json`. |
| `--cluster-poll-s <n>` | – | Master: seconds between two rounds over the workers. Default 5. |

Requests between the nodes carry no token; the nodes' API port is open to
the cluster network only (firewall rule of `.devpod/cluster/provision.sh`).

## 2. Model switch

A node changes its model on one call only:

```
POST /admin/models/switch      {"model": "<id>", "drain_max_s": 120}
GET  /admin/models/switch      state: desired/loaded model, running switch, last result
```

There is no switch on request any more. A request for a model that is not
loaded is answered `409 model_not_loaded` (body names `loaded_model`); while
a switch runs, new work is answered `503 model_switching` with
`Retry-After: 5`. Both carry the reason in the header `X-Atlas-Error-Code`,
as does every refused switch call (`409 switch_in_progress` and the others);
the 409 also names the loaded model in `X-Atlas-Loaded-Model`.

Sequence on one node:

1. The node stops taking new work.
2. Requests in flight run to their end. A request is in flight from the
   moment the node accepted it — also while it waits in the queue for a
   free place in the batch — so the switch waits until the queue is empty.
   A `/convert` job is in flight from its submission until its result is
   stored. `drain_max_s` is optional: without it the node waits without a
   limit; with it, requests still waiting or running after that time are
   ended with `finish_reason: "model_swap"` and counted in
   `aborted_requests`.
3. Unload, load, back to serving. If the load fails, the previous model is
   loaded again and the answer says so.

The call answers when the switch is over (`200`, or `500` with the error);
it keeps running when the caller disconnects. A second call during a switch
gets `409 switch_in_progress`.

On the **master** the same call switches the cluster:

1. Checks that it can load the model itself (`404 model_not_loadable`
   otherwise, nothing changes), stores the model as the desired one and
   closes the cluster for new work (`503 model_switching`).
2. Switches all nodes in parallel, itself included.
3. Answers when every node has answered: `200` when all switched, `502`
   otherwise — in both cases with the list of nodes
   (`node`, `ok`, `duration_ms`, `aborted_requests`, `error`).

Nodes that switched serve the new model. A node that failed or did not
answer gets no requests until it holds the desired model; the master hands
it the model again with its monitoring round (one attempt per minute). When
no node at all switched, the desired model goes back to the previous one.

### Sidecars

A main model can be switched in with room for one sidecar model next to
it (`{"model": …, "sidecars": true}`), and one of the models its
`MODEL.toml` lists can then be switched in as that sidecar
(docs/design/sidecar-models.md). For the cluster this adds two things to
the desired state the master keeps and restores: the mode and the sidecar.

- A main switch carries the mode to every node and ends the sidecar
  everywhere. A sidecar switch goes to every node and touches no main
  model; a node where it fails stays in rotation for the main model.
- The monitor compares each worker's `/health` (`model`,
  `sidecars_enabled`, `sidecar`) with the desired state and hands a
  worker first its main model in the right mode, then the sidecar.
- After a restart a node loads the desired main model in the stored mode
  and brings the stored sidecar back in.

### How many requests at once

Every answer to a switch carries what the client may send at the same time
to the model that is now loaded:

```json
{ "model": "datalab-to/chandra-ocr-2", "ok": true,
  "concurrency_per_node": 4, "concurrency": 8, "nodes": [ … ] }
```

`concurrency_per_node` is `[serving].concurrency` of the model's
`MODEL.toml` — the number of simultaneous requests one node should be
given (16 for every served model until a model has its own measured
value). `concurrency` is that value times the
nodes that serve the model. A single node or worker answers with
`concurrency` for itself. The same values are in `GET /cluster/state`
(with `serving_nodes`), `GET /admin/models/switch` and, per model, in
`GET /v1/models` (`atlas.concurrency_per_node`). `null` means the model
declares none.

The value is a recommendation, not a limit: a client may send more in one
go. Each node computes up to `--max-batch-size` requests together and
queues the rest; nothing is refused for being too many, and there is no
priority among requests (`X-Priority` is ignored). Because queued requests
are requests in flight, a switch waits for the queue to empty.

The desired model is stored on the master. After a restart the master (and
a single node) loads it on its own; a worker that restarted is told by the
master.

## 3. Sessions

A session is a conversation whose cache lies on one node. The node that
serves a conversation issues the id and answers every request to
`/v1/chat/completions`, `/v1/completions`, `/v1/responses` and
`/v1/messages` with it:

```
X-Atlas-Session: sess_<node>-<uuid>
```

A client that sends this header back reaches the same node. A client that
does not is routed by the start of its conversation (first system and first
user message), which also holds a conversation on one node, as long as the
master runs.

```
X-Atlas-Session-Retention-H: 72
```

says how many hours the session's stored cache is kept after its last use.
It stays with the session until the client sends another value. Without it
the default applies (`--session-ttl-hours`, 24); the longest accepted value
is `--session-retention-max-hours` (720), anything else is a `400`.

- Data that several sessions share (a common system prompt) is kept as long
  as any of them needs it.
- The free-space floor of the NVMe store (`--nvme-min-free-pct`) takes
  precedence: below it the least recently used records go first, whatever
  their retention. The event `nvme_space_limit` reports that with the node
  name.
- An id that is unknown, expired or from another node is not an error: the
  request is computed from its history and the answer carries a new id,
  which the client uses from then on.
- Session records (`sessions.sqlite`) and cache lie in the NVMe store of
  the node and survive a restart and a model switch.

Every id a node issues carries its name (`chatcmpl-<node>-…`, `resp_…`,
`conv_…`, `/convert` job ids), so later calls for the object
(`GET /v1/responses/{id}`, `GET /convert/{id}`) reach the node that holds
it without the master keeping a table.

## 4. Routing on the master

For every request with a model behind it the master picks a node:

1. the node named in a path id, the session header or an id in the body
   (`previous_response_id`, `conversation`);
2. else the node this conversation start went to before;
3. else the node with the fewest requests in flight.

Only nodes that hold the desired model and are reachable are candidates.
If the chosen node cannot be reached, or answers that it does not hold the
model, it leaves rotation and the request starts over on another node — the
client pays a recompute, it sees no error. A `409` for a model the client
asked for although the cluster serves another one is the client's answer
and is passed on. When no node can serve: `503 no_node_available`.

The master forwards responses unchanged, streams included.

`GET /cluster/state` shows the desired model, a running switch, and per
node: reachable, serving, model, requests in flight, last error.

## 5. Monitoring and notifications

Every `--cluster-poll-s` seconds the master asks each worker for
`GET /health` (node, condition, model) and for its new events
(`GET /internal/events?after=<cursor>`). Only the master pushes to ntfy;
a worker records its events in its event store and sends nothing. Every
notification names the node it is about.

The master reports: a worker that became unreachable or came back, a failed
switch per node, a worker that needed the model handed again, and every
event of priority ≥ 3 a worker recorded (crashes, CUDA errors, stalls,
NVMe space). Client errors (4xx) are not reported.

## 6. Deployment

`.devpod/host.env` on each machine (not in git; `serve.sh` reads it on
every start, so a change needs only a restart of the unit):

```
# dgx1
ATLAS_PUBLISH_ADDR=127.0.0.1
ATLAS_NODE_NAME=dgx1
ATLAS_ROLE=master
ATLAS_PEERS=dgx002=http://192.168.4.56:11434

# dgx002 (written by .devpod/cluster/provision.sh --name dgx002)
ATLAS_PUBLISH_ADDR=0.0.0.0
ATLAS_NODE_NAME=dgx002
ATLAS_ROLE=worker
```

Traefik keeps TLS and the token check, with one upstream and neither sticky cookie nor health check:

```yaml
services:
  atlas:
    loadBalancer:
      servers:
        - url: "http://localhost:11434"
```

## 7. What a client has to do

- Keep the value of `X-Atlas-Session` from the answer and send it with the
  next request of the same conversation; replace it when the answer carries
  another one.
- Optionally send `X-Atlas-Session-Retention-H`.
- Send at most `concurrency` requests at the same time (from the switch
  answer or `GET /cluster/state`); more only wait in the queue.
- Ask only for the model the cluster serves (`GET /v1/models`,
  `GET /cluster/state`). `409 model_not_loaded` means: switch first.
- On `503` with `Retry-After`, repeat the request after that time.
