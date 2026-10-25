# Declarative Graph Agents & Fractal Autoregressive Decoding (`einsum.graph.*`, `einsum.agent.*`)

> **Operational Status:** Production-Ready & Verified on AMD Radeon RX 7900 XTX (`gfx1100`) (`einsum.graph.*`, `einsum.agent.*`).
> **Core Invariant:** Agent control flow, tool-calling state machines, verification gates, and token-level autoregressive decoding are homoiconic Hiccup dataflow graphs (`[:agent ...]`) executed by a pure Sans-IO Mealy runtime with SHA-256 hash-chained event logs and zero-capability deterministic CPU replay.

---

## 1. Overview & Motivation

Conventional LLM agent frameworks bury orchestration, prompt formatting, tool execution, and token generation loops inside imperative host callbacks and mutable state. That design has three structural flaws:

1. **Opaque Control Flow:** Multi-turn tool loops, retry policies, and stopping conditions cannot be statically inspected, validated for unguarded cycles, or serialized as data.
2. **Non-Deterministic Replay:** Re-running an agent trace requires re-invoking live GPUs or sandboxed shells, making cross-process auditing and P2P verification (`bitecho`) impossible without full model re-execution.
3. **Impedance Mismatch Between Turn-Level and Token-Level Loops:** Turn-level agent orchestration and token-level autoregressive decoding are treated as separate worlds rather than uniform dataflow graphs at two scales.

`clj-einsum` resolves all three by expressing **both** the outer multi-turn coding agent and the inner token-by-token autoregressive decoder in a single declarative Hiccup graph DSL (`einsum.graph.*`, `einsum.agent.*`):

- **Homoiconic Hiccup ASTs (`[:agent ...]`, `[:mealy ...]`, `[:verify ...]`, `[:conn ...]`)**: Validated at compile time via Malli schemas and Kahn topological cycle analysis (`einsum.graph.schema`).
- **Fail-Closed Capability Binding (`[:device ...]`, `[:cap ...]`)**: Pure agent graphs declare abstract capability requirements (`:compute/einsum`, `:eval/sci`, `:compute/state-tracker`, `:storage/cas`, `:io/terminal`) that are bound against concrete workstation or GPU devices via `einsum.graph.binder/bind-agent`.
- **Cryptographic Hash-Chained Event Logs & Pure-EDN Externalization**: Every message transition is recorded as an immutable `EventEnvelope` linked by SHA-256 (`:event/prev-hash` $\to$ `:event/hash`). Raw Java primitive arrays (`float[]` logits, `int[]` tokens) are automatically externalized into Content-Addressed Storage (`einsum.graph.cas`) via a zero-allocation thread-local 16 KB L1-cache `ByteOrder/LITTLE_ENDIAN` SHA-256 digest with `:cas/argmax` metadata, keeping event logs 100% pure, readable EDN (`0` `#object[...]` tags).
- **Zero-Capability Deterministic CPU Replay (`replay-graph`)**: Any serialized event log (including nested token-level `:sub-event-log` traces) can be replayed on CPU with **zero capabilities** and **zero raw logit blobs**, mathematically verifying every Mealy state transition, verification gate, and output port.

---

## 2. Core Namespace Architecture

```
src/einsum/
├── graph/
│   ├── schema.clj       # Malli AST schemas, CasPtr/EventEnvelope schemas & Kahn DAG cycle verification
│   ├── cas.clj          # Content-Addressed Storage (CAS), zero-alloc LITTLE_ENDIAN array hashing & externalization
│   ├── runtime.clj      # Pure Mealy graph compiler, FIFO stepper, SHA-256 hash chain & zero-cap replay-graph
│   ├── capability.clj   # Standard capability handlers (:compute/einsum, :eval/sci, :compute/state-tracker, etc.)
│   └── binder.clj       # Fail-closed capability matcher & binder (match-device, bind-agent)
└── agent/
    ├── core.clj         # Pure prompt formatting, SCI sandbox evaluation, tool extraction & telemetry
    └── graph.clj        # Declarative coding-agent-graph, autoregressive-decoder-graph & state-tracker-agent-graph
```

| Namespace | Responsibility |
| :--- | :--- |
| [`einsum.graph.schema`](../../src/einsum/graph/schema.clj) | Validates `[:agent ...]`, `[:device ...]`, `CasPtr`, and `EventEnvelope` structures; enforces `validate-dag-or-guarded-cycles!` so every feedback cycle passes through at least one `:verify` or `:cap/*` gate. |
| [`einsum.graph.cas`](../../src/einsum/graph/cas.clj) | Content-Addressed Pointer Store (`create-cas-store`, `put!`, `resolve-ptr`, `externalize-primitives!`, `resolve-payload`, `maybe-externalize!`). Hashes primitive arrays (`[F`, `[I`, `[J`, `[D`, `[S`, `[B`) in canonical `ByteOrder/LITTLE_ENDIAN` order via a thread-local 16 KB scratch buffer and records `:cas/argmax` for zero-blob replay. |
| [`einsum.graph.runtime`](../../src/einsum/graph/runtime.clj) | Compiles Hiccup ASTs into executable `GraphInstance` maps (`compile-graph`), steps FIFO message queues (`step-graph!`, `run-graph!`), maintains the SHA-256 hash chain (`compute-event-hash`, `verify-event-log-chain`), isolates nested `[:agent ...]` invocations across turns, and executes zero-capability deterministic replay (`replay-graph`). |
| [`einsum.graph.capability`](../../src/einsum/graph/capability.clj) | Implements the 5 standard capability types: `:compute/einsum` (`:generate` and `:forward` ports), `:compute/state-tracker` (`:step` and `:query` ports), `:eval/sci` (`:eval` port), `:storage/cas` (`:put` and `:get` ports), and `:io/terminal` (`:print` port). |
| [`einsum.graph.binder`](../../src/einsum/graph/binder.clj) | Matches an agent's `:requires` map against a `[:device ...]` specification (`match-device`) and binds concrete capability handlers (`bind-agent`), failing closed when any required capability or attribute is unsatisfied. |
| [`einsum.agent.graph`](../../src/einsum/agent/graph.clj) | Defines [`coding-agent-graph`](../../src/einsum/agent/graph.clj#L244-L341) (multi-turn tool-calling agent), [`autoregressive-decoder-graph`](../../src/einsum/agent/graph.clj#L347-L450) (fractal token-by-token decoder), [`state-tracker-agent-graph`](../../src/einsum/agent/graph.clj#L455-L467) (in-VRAM Datalog dependency tracker), and [`default-agent-device`](../../src/einsum/agent/graph.clj#L473-L502). |

---

## 3. Declarative Graph Primitives & Hiccup Grammar

### 3.1 Agent Container (`[:agent ...]`)
An agent is a pure, self-contained dataflow component declaring its input ports (`:ins`), output ports (`:outs`), and required capabilities (`:requires`):

```clojure
[:agent {:id :my-agent
         :ins [:prompt-in]
         :outs [:final-out]
         :requires {:llm {:type :compute/einsum}
                    :sandbox {:type :eval/sci :sandbox :agent}}}
 ;; Child nodes (:mealy, :verify, nested :agent) and :conn edges ...
 ]
```

### 3.2 Pure Mealy State Machines (`[:mealy ...]`)
Every stateful node is a pure Mealy transition function `(fn [state in-port payload] [state' {out-port [payloads]}])` with no side effects:

```clojure
[:mealy {:id :counter
         :init-state {:n 0}
         :ins [:inc :reset]
         :outs [:count]
         :step (fn [state in-port payload]
                 (case in-port
                   :reset [{:n 0} {}]
                   :inc   (let [n' (+ (:n state) (long payload))]
                            [{:n n'} {:count [n']}])))}]
```

### 3.3 Verification & Routing Gates (`[:verify ...]`)
A `:verify` node is a pure predicate/router `(fn [payload] ...)` that guards cycles and branches dataflow. `normalize-verify-output` supports four idiomatic return contracts:
1. **Boolean**: `true` routes `payload` to `(first (:outs node))`; `false` routes to `(second (:outs node))`.
2. **Tuple**: `[:port-kw transformed-payload]` routes `transformed-payload` to `:port-kw`.
3. **Map (`:port` / `:payload`)**: `{:port :port-kw :payload transformed-payload}`.
4. **Multi-Port Map**: `{:port-a [val1] :port-b [val2]}`.

### 3.4 Capability Declarations (`[:device ...]`)
Hardware and I/O side effects live exclusively inside `[:cap ...]` nodes declared on a `[:device ...]`:

```clojure
[:device {:id :local-workstation}
 [:cap {:id :storage-cas :type :storage/cas}]
 [:cap {:id :einsum-llm  :type :compute/einsum :backend :uop-rocm :session vram-session :decode :graph}]
 [:cap {:id :sci-sandbox :type :eval/sci :sandbox :agent :timeout-ms 5000}]
 [:cap {:id :terminal-out :type :io/terminal :quiet? false}]]
```

---

## 4. Fractal Composition: Outer Coding Agent & Inner Autoregressive Decoder

`clj-einsum` composes two declarative graphs across scales:

```mermaid
flowchart TD
  subgraph Outer["coding-agent-graph (Turn-Level Orchestration)"]
    In["[:agent/in :prompt-in]"] --> TC["[:mealy :turn-coordinator]"]
    TC -->|":llm-prompt"| LLM["[:cap/llm :generate]"]
    LLM -->|":reply"| TC
    TC -->|":check-reply"| RG["[:verify :response-gate]"]
    RG -->|":tool-call"| SB["[:cap/sandbox :eval]"]
    RG -->|":nudge"| TC
    RG -->|":complete"| Out["[:agent/out :final-out]"]
    SB -->|":result"| TC
  end

  subgraph Inner["autoregressive-decoder-graph (Token-Level Decode inside :cap/llm)"]
    TIn["[:agent/in :tokens-in]"] --> SS["[:mealy :seq-state]"]
    TIn -->|":reset"| LS["[:mealy :logits-sampler]"]
    SS -->|":step-in {:inputs :pos}"| GPU["[:cap/gpu :forward]"]
    GPU -->|":logits (CasPtr :tensor/f32)"| LS
    LS -->|":token"| SG["[:verify :stop-gate]"]
    SG -->|":continue"| SS
    SG -->|":eos"| SS
    SS -->|":final-seq"| TOut["[:agent/out :tokens-out]"]
  end

  LLM -. ":decode :graph (records :sub-event-log)" .-> Inner
```

### 4.1 Turn-Level Graph (`coding-agent-graph`)
- **`:turn-coordinator` (`:mealy`)**: Maintains immutable conversation `:history`, `:transcript`, `:turn-telemetry`, and error counts; formats prompts via `format-agent-chat-prompt`; and externalizes large prompts/outputs exceeding `:max-inline-chars` into `:cas-store`.
- **`:response-gate` (`:verify`)**: Inspects model replies, extracts balanced Clojure tool calls (`extract-tool-call`), evaluates `nudge-needed?`, and routes to `:tool-call`, `:nudge`, or `:complete`.
- **`:cap/sandbox` (`:eval/sci`)**: Executes candidate Clojure expressions inside an isolated SCI sandbox with timeout enforcement and optional public-test early-exit verification (`:public-test-code`).

### 4.2 Token-Level Graph (`autoregressive-decoder-graph`)
When `:decode :graph` is active (default for greedy `T = 0` agent sessions and custom `:sample-fn` policies), `:cap/llm :generate` delegates token generation to `einsum.models.gemma4.runtime/generate-new-tokens-and-text-graph`, which binds `autoregressive-decoder-graph` to the session's `session-forward-fn`:
1. **Prefill Step (`:pos = count(prompt-tokens)`)**: `:seq-state` emits `{:inputs prompt-tokens :pos n}` on `:step-in`. `session-forward-fn` runs `prefill-cached-kv-session!`, reusing the session's `:kv-state` prefix cache and pre-compiled `[64 32 16]` ROCm prefill tiles with zero runtime kernel compilations.
2. **Sampling & Stop Gate**: `:logits-sampler` receives the logits (or `:cas/argmax` during zero-blob replay), resets `:seen-tokens` at the start of each turn via `:reset`, and emits the next token ID to `:stop-gate`.
3. **Single-Token KV Step**: For each `:continue` token, `:seq-state` emits `{:inputs [token] :pos next-pos}` to `:cap/gpu :forward`, which executes one in-VRAM KV-cache step (`step-cached-kv-session!`) until `:stop-gate` routes a stop token (`GEMMA4-STOP-TOKEN-IDS` or `eos-id`) to `:eos` or `:max-new-tokens` is reached.
4. **Unified Decode Policy (`build-decode-policy`)**: Both the host KV decode loop (`run-host-kv-decode-loop!`) and `autoregressive-decoder-graph` share `build-decode-policy`, guaranteeing identical stop-token exclusion semantics (stop tokens terminate decoding before being appended to `:new-token-ids`).

---

## 5. Event-Sourced Hash Chains, Pure-EDN Externalization & Zero-Blob Replay

Every message enqueued during graph execution is wrapped in an `EventEnvelope` and appended to `:event-log`:

```clojure
{:event/tx 2
 :event/prev-hash "4b227777d4dd1fc61c6f884f48641d02b4d121d3fd328cb08b5531fcacdabf8a"
 :event/hash      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
 :event/source    [:cap/gpu :logits]
 :event/target    [:logits-sampler :logits]
 :event/payload   {:cas/cid "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
                   :cas/kind :tensor/f32
                   :cas/uri "mem://cas/9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
                   :cas/bytes 1048576
                   :cas/shape [262144]
                   :cas/argmax 105}}
```

### Key Determinism Guarantees
1. **100% Pure EDN (`0` `#object[...]` Tags)**:
   - `enqueue-message` automatically externalizes primitive Java arrays (`[F`, `[I`, `[J`, `[D`, `[S`, `[B`) via `cas/externalize-primitives!` into `CasPtr` maps.
   - Closure-bearing `:sub-hiccup` ASTs on capability envelopes are stored in `:cas-store` with pure-EDN `:cas/decoder-opts` (`{:max-new-tokens :eos-ids :eos-id :temperature}`), so `(pr-str (:event-log executed))` is 100% readable by `clojure.edn/read-string` across processes or `bitecho` P2P channels.
2. **Canonical Little-Endian Array Digests**:
   - `cas/put!` computes SHA-256 digests over primitive arrays in canonical `ByteOrder/LITTLE_ENDIAN` byte order using a zero-allocation thread-local 16 KB L1-cache scratch buffer, matching x86_64/ARM64 host memory, AMDGPU device memory, and `.safetensors` binary layout.
3. **Zero-Capability, Zero-Blob CPU Replay (`replay-graph`)**:
   - During `(replay-graph agent-hiccup event-log)`, capability calls are never re-executed; their recorded output envelopes in `event-log` are injected directly into downstream ports while pure `:mealy` and `:verify` nodes re-execute their transitions and assert hash-chain equality at every step.
   - When an envelope carries `:sub-event-log` in `:event/meta`, `replay-graph` recursively replays the inner sub-agent graph (storing results in `:sub-replays`) and fails loudly if `:sub-hiccup` is missing.
   - Even when replaying a deserialized EDN log with an **empty** `:cas-store` (where the 1 MB `float[]` logit blobs are not transmitted), `greedy-argmax` reads `:cas/argmax` directly from the `CasPtr` map and reproduces the exact token sequence.

### End-to-End REPL Example

```clojure
(require '[clojure.edn :as edn]
         '[einsum.agent.graph :as agent-graph]
         '[einsum.graph.runtime :as graph-rt])

;; 1. Build a standalone autoregressive decoder graph (stops on token 99, max 4 tokens)
(def decoder-ast
  (agent-graph/autoregressive-decoder-graph {:max-new-tokens 4 :eos-id 99}))

;; 2. Bind a mock GPU capability that emits float-array logits peaking at tokens 11, 12, 99
(let [step-idx (atom 0)
      scripted-peaks [11 12 99]
      mock-gpu (fn [_port _payload _cas-store]
                 (let [tok (nth scripted-peaks (dec (swap! step-idx inc)) 99)
                       logits (float-array 128)]
                   (aset logits (int tok) (float 42.0))
                   {:logits [logits]}))
      inst (-> (graph-rt/compile-graph decoder-ast {:capabilities {:gpu mock-gpu}})
               (graph-rt/enqueue-input :tokens-in [2 105])
               (graph-rt/run-graph!))
      edn-log (pr-str (:event-log inst))
      ;; 3. Deserialize pure EDN and replay on CPU with ZERO capabilities and ZERO float[] blobs
      replayed (graph-rt/replay-graph decoder-ast (edn/read-string edn-log))]
  {:generated-tokens (first (get-in inst [:outbox :tokens-out]))
   :replayed-tokens  (first (get-in replayed [:outbox :tokens-out]))
   :hash-chain-ok?   (graph-rt/verify-event-log-chain (:event-log inst))})
;; => {:generated-tokens [11 12], :replayed-tokens [11 12], :hash-chain-ok? true}
```

---

## 6. Hardware Verification on AMD Radeon RX 7900 XTX (`gfx1100`)

Measured on **AMD Radeon RX 7900 XTX (24 GB VRAM, `gfx1100`)** with persistent UOp ROCm sessions (`max-seq-len=512`, `T = 0.0`):

| Model & Prompt Case | Mode | Prompt Tok | New Tok | Prefill (ms) | Decode (ms) | Decode Speed (tok/s) | Graph / Host Ratio | Token & Text Parity | Pure-EDN Zero-Blob Replay |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemma 4 E2B (`BF16`)** — Agent Smoke (`(* 17 23)`) | `:host`<br>`:graph` | 205<br>205 | 23<br>23 | 155.03<br>151.56 | 259.94<br>272.06 | 88.48<br>84.54 | **95.5%** | `true` | `true` (`99` sub-events) |
| **Gemma 4 E2B (`BF16`)** — Plain Chat (`Explain monads`) | `:host`<br>`:graph` | 22<br>22 | 96<br>96 | 62.89<br>60.85 | 1034.71<br>1112.69 | 92.78<br>86.28 | **93.0%** | `true` | `true` (`387` sub-events) |
| **Gemma 4 E2B (`BF16`)** — Long Gen (`>=200 tok`) | `:host`<br>`:graph` | 28<br>28 | 210<br>210 | 64.62<br>60.81 | 2273.59<br>2417.45 | 92.36<br>86.87 | **94.0%** | `true` | `true` (`843` sub-events) |
| **Gemma 4 31B (`INT4`)** — Agent Smoke (`(* 17 23)`) | `:host`<br>`:graph` | 205<br>205 | 27<br>27 | 672.60<br>713.14 | 1385.05<br>1342.36 | 19.49<br>20.11 | **103.2%** | `true` | `true` |
