# @karume/gemma4-drafter-check

Private workspace package (not published): the draft-parity check of the Gemma 4 MTP drafter — its
drafts, teacher-forced along the golden continuation, against the torch drafter's — in one
implementation shared by

- case ⑤ of the QAT mirror e2e (`packages/e2e/tests/e2e_gemma4_qat_mirror_test.ts` — Dawn on the
  development machine, E2B / E4B / 12B; 26B A4B is held on a 12 GB GPU), and
- the workbench's `gemma4-draft-parity` entry (`apps/workbench` — in a browser, so the maintainer can
  run 26B A4B on a GPU that holds it, or under Node).

So the entry runs exactly the loop and the floors the e2e runs; there is no copy to drift.

| Part | Function | What it does |
| --- | --- | --- |
| The goldens | `drafterGoldenPath`, `parseDrafterGolden`, `DRAFTER_CASES` | Where a case's golden lies under the test-asset root (`goldens/gemma4-<model>-qat-drafter/drafter-golden.<case>.safetensors`), and the file read into `prompt [T]`, `tokens [cycles + k]` and `draft [cycles, k]`: a missing tensor, one that is not I32, an empty prompt, a draft that is not `[cycles, k]` with k = 3 and at least one cycle, and a continuation that is not `cycles + k` long are errors naming the case |
| The pair | `openDraftPair` | The target and drafter Sessions on the caller's GPU context, from two prepared containers: the pipeline's admission (`admitGemma4`, which runs `admitGemma4Drafter` with the hidden width and the capacity symbol read from the target graph), the target Session with the options given, the drafter Session with the same options plus the target's embedding table borrowed through `exportWeight`, and for a model with per-layer inputs the host PLE gather over the target container's assets with every block resident. `routedExperts` says whether the target graph routes rows to experts (it has `expert_linear` nodes — 26B A4B's does), which the judgement reads. `dispose` releases the drafter Session first, then the target's, then the PLE |
| One case | `runDraftCase` | The prompt prefilled in chunks of the model's `chunkLength`, then per cycle the target run one golden token further (after the first) and one `draftOnce` from the hidden of the row that produced the committed token, every draft compared with the torch drafter's; zero soft inputs on every run of a target graph that declares them; capacity max(`chunkLength`, T + cycles); one generation context at a time, the drafter's borrowing context disposed before the target's whatever ends the case. It takes an `AbortSignal` (checked before the context, every prefill chunk and every cycle), a progress callback, `keepHidden` (a copy of the hidden handed to the drafter at every cycle, returned as `hidden`: cycles × hidden size f32) and `keepStates` (the rows of the target's state slots the drafter reads, every row a cycle read, returned as `states`: per slot of the drafter graph its name, storage, whether it is sliding, the rows kept and their bytes as stored — a sliding slot's rows before the prompt's end are read once the prompt is prefilled, since the cycles outrun its ring), and returns counts — prompt length, capacity, cycles, per-step matches, total, drafts, every mismatching draft (cycle, step, the torch drafter's id, this run's), distinct drafts, the distinct floor, milliseconds — without judging them |
| The judgement | `judgeDraftParity`, `distinctHolds`, `MATCH_FLOOR`, `distinctFloorOf` | The cases together match in at least 99% of the positions (the regular E2B drafter's floor, which MUST NOT be moved to a measurement), and each case's drafts hold at least min(32, the golden's own distinct count) distinct ids (12B's short-en golden repeats itself). No case is no pass. For a target that routes experts (the pair's `routedExperts`) the rate is returned as a measurement and not judged (`rateJudged` false), and the distinct floors still are: where two router probabilities at the edge of the picked experts are closer than f32 summation-order noise the runtime picks another expert, every later row attends to that row, and the target's K/V the drafter reads leave torch's, so drafts whose top two candidates are close swap. 26B A4B's drafter is checked against the floor on the model cut after 12 layers (`packages/e2e/tests/e2e_gemma4_26b_cut_drafter_test.ts`) |

The caller opens the two containers, acquires the device, reads the golden files and owns the GPU
context; the package needs neither the test helpers (which read the mirrors from disk) nor the
workbench. The e2e asserts on the counts and the judgement and logs one line per case and one for the
total; the entry turns them into a record and a pass / fail verdict.

The check drives `@karume/models` internals (`src/gemma/speculative.ts`, `admission.ts`, `ple.ts`,
`ple-index.ts`, `src/generation/greedy.ts`) and, to read the state slots, one of `@karume/runtime`
(`src/runtime/generation-context.ts`) through relative imports, as `@karume/e2e` does; that is
why it is a private package and not a subpath of `@karume/models` (which would publish test
machinery). The modules are browser-safe: no `node:` imports, no assertion library, no WebGPU global
read at module scope, and no side effect at import. Only the e2e tests and the workbench may import it
(`packages/runtime/tests/verify_test_imports_test.ts`).

Its CPU tests (`tests/`: the golden's shape checks, the pair's admission and release order, the
loop's teacher forcing, capacity, soft and per-layer inputs and abort, and the floors with and without
routed experts, all on fakes)
run in the core lane. `tests/helpers/fake-pair.ts` is shared with the workbench's tests of the entry.
