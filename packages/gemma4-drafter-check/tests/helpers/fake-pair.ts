/**
 * Fakes of the draft-parity check's GPU side, shared by this package's tests and the workbench's
 * `gemma4-draft-parity` tests: a target and a drafter graph that pass the pipeline's admission, and
 * the two Sessions as plain objects that log what the check asks of them.
 *
 * The fake target writes, into the hidden of the row it selects, that row's position (element 0) and
 * its token (element 1); the fake drafter reads the position of its draft from the lender context's
 * row count and asks {@link FakePairSpec.draftFor} for the k tokens. The default answers the golden's
 * drafts only when the cycle's input is the teacher-forced one — the hidden of the row that produced
 * the committed token, and that token — so a loop that pairs them wrongly matches nothing.
 *
 * The fakes refuse what the runtime refuses: disposing a lender context while it is borrowed, a
 * lender Session while its table is lent out, and reading state rows past the context's rows or
 * overwritten in a sliding ring. The target context's state rows hold {@link fakeStateValue}.
 */

import type {
  GenerationContext,
  GpuContext,
  OpenedContainer,
  RunInputs,
  RunOutputs,
  Session,
  SessionOptions,
  SharedWeight,
  Tensor,
} from "@karume/runtime";
import { type PipelineConfig, parsePipelineConfig } from "@karume/models/gemma";

import { RUNTIME_INTERNAL } from "../../../runtime/src/gpu/device.ts";
import type { StateRows } from "../../../runtime/src/runtime/generation-context.ts";

import { writeSafetensors } from "../../../models/tests/helpers/safetensors-write.ts";
import type { DraftComponent, DraftTarget } from "../../src/pair.ts";
import type { DrafterGolden } from "../../src/golden.ts";

type Graph = DraftComponent["graph"];

/** Gemma 4 E2B's RoPE (the widths the drafter's inputs are checked against). */
const ROPE = {
  sliding_attention: { theta: 10000, headDim: 256, rotaryDim: 256 },
  full_attention: { theta: 1000000, headDim: 512, rotaryDim: 128 },
} as const;

/** A `pipelineConfig` with a 4-row prefill chunk. */
export const fakeConfig = (chunkLength = 4): PipelineConfig =>
  parsePipelineConfig({
    chunkLength,
    maxChunkLength: 64,
    maxPosition: 4096,
    capacity: 640,
    rope: ROPE,
  });

export const FAKE_VOCAB = 16;
export const FAKE_HIDDEN = 8;
export const SHARED_TABLE = "model.lm_head.weight";
export const DRAFT_EXITS = ["draft_0", "draft_1", "draft_2"] as const;

const ropeInputsOf = (rows: number | string): Graph["inputs"] =>
  (["sliding_attention", "full_attention"] as const).flatMap((layer) =>
    (["cos", "sin"] as const).map((part) => ({
      name: `rope_${layer}_${part}`,
      dtype: "f32" as const,
      shape: [1, rows, ROPE[layer].headDim],
    })),
  );

/** The window of the sliding slots `l0.*` (their ring is the window plus a slack of 8 rows). */
export const FAKE_WINDOW = 4;
const FAKE_RING = FAKE_WINDOW + 8;

/** The slots, sliding first (as a Gemma 4 drafter's are), then full. */
const SLOTS = {
  "l0.k": [1, 2, FAKE_RING, 8],
  "l0.v": [1, 2, FAKE_RING, 8],
  "l1.k": [1, 1, "C", 8],
  "l1.v": [1, 1, "C", 8],
} as const;

/** The value the fake target context holds at `slot`'s head, row and depth (exact in f16). */
export const fakeStateValue = (slot: string, head: number, row: number, d: number): number =>
  ((Object.keys(SLOTS).indexOf(slot) * 7 + head * 3 + row * 5 + d) % 256) / 4;

/**
 * The target graph: per-layer inputs, soft inputs and one `expert_linear` node (a target that
 * routes experts; the fake Session runs no node) as asked.
 */
export const fakeTargetGraph = (
  options: {
    readonly ple?: { layers: number; dim: number };
    readonly soft?: boolean;
    readonly routed?: boolean;
  } = {},
): Graph => ({
  format: "karume-ir",
  version: 2,
  requires: { ops: [] },
  symbols: ["C", "M"],
  inputs: [
    { name: "input_ids", dtype: "i32", shape: [1, "M"] },
    ...(options.ple === undefined
      ? []
      : [
          {
            name: "per_layer_inputs",
            dtype: "f32" as const,
            shape: [1, "M", options.ple.layers, options.ple.dim],
          },
        ]),
    ...ropeInputsOf("M"),
    { name: "last_row", dtype: "i32", shape: [1] },
    ...(options.soft === true
      ? [
          { name: "soft_embeds", dtype: "f32" as const, shape: [1, "M", FAKE_HIDDEN] },
          { name: "soft_mask", dtype: "bool" as const, shape: [1, "M", 1] },
        ]
      : []),
  ],
  outputs: ["logits", "hidden"],
  initializers: { [SHARED_TABLE]: { storage: { codec: "f32" } } },
  values: {
    logits: { dtype: "f32", shape: [1, 1, FAKE_VOCAB] },
    hidden: { dtype: "f32", shape: [1, 1, FAKE_HIDDEN] },
  },
  states: Object.fromEntries(
    Object.entries(SLOTS).map(([name, shape]) => [
      name,
      { dtype: "f32", shape: [...shape], external: false },
    ]),
  ),
  nodes:
    options.routed === true
      ? [
          {
            op: "expert_linear",
            ins: ["x", "picks", "experts.weight"],
            outs: ["y"],
            attrs: {},
            states: {},
          },
        ]
      : [],
});

/** The drafter graph that pairs with {@link fakeTargetGraph}. */
export const fakeDrafterGraph = (): Graph => ({
  format: "karume-ir",
  version: 2,
  requires: { ops: [] },
  symbols: ["C"],
  inputs: [
    { name: "token", dtype: "i32", shape: [1, 1] },
    { name: "hidden", dtype: "f32", shape: [1, FAKE_HIDDEN] },
    ...ropeInputsOf(1),
  ],
  outputs: [...DRAFT_EXITS],
  initializers: { [SHARED_TABLE]: { shared: true } },
  values: Object.fromEntries(
    DRAFT_EXITS.map((name) => [name, { dtype: "i32" as const, shape: [1, 1, 1] }]),
  ),
  states: Object.fromEntries(
    Object.entries(SLOTS).map(([name, shape]) => [
      name,
      { dtype: "f32", shape: [...shape], external: true },
    ]),
  ),
  // Only for the sliding window of the `l0.*` slots (the fake Session runs no node).
  nodes: [
    {
      op: "attention",
      ins: ["hidden"],
      outs: [DRAFT_EXITS[0]],
      attrs: { readonly: true, window: FAKE_WINDOW },
      states: { k: "l0.k", v: "l0.v" },
    },
  ],
});

/** One cycle's input as the fake drafter sees it. */
export type FakeDraftInput = {
  /** The lender context's rows when the draft is taken (the draft's position). */
  readonly position: number;
  readonly token: number;
  /** The position the hidden came from (its element 0). */
  readonly hiddenRow: number;
};

/** What one target run received. */
export type FakeTargetRun = {
  readonly queryLength: number;
  readonly rows: number;
  readonly inputs: readonly string[];
  readonly perLayerShape?: readonly number[];
  readonly softShape?: readonly number[];
};

export type FakePairSpec = {
  /** Every lifecycle event, in order. */
  readonly log: string[];
  /** The k tokens of one draft (default: {@link goldenDrafts} of `golden`). */
  readonly draftFor?: (input: FakeDraftInput) => readonly number[];
  readonly golden?: DrafterGolden;
  /** A target graph of its own (default {@link fakeTargetGraph}). */
  readonly targetGraph?: Graph;
  /** The target container's assets (only read for a graph with per-layer inputs). */
  readonly container?: DraftTarget["container"];
  /** Builds the drafter Session only to fail (a failure after the target Session was built). */
  readonly failDrafterSession?: boolean;
};

/**
 * The golden's drafts for a teacher-forced input; `[-1, -1, -1]` (no id) for any other input, or a
 * position past the golden.
 */
export const goldenDrafts =
  (golden: DrafterGolden) =>
  ({ position, token, hiddenRow }: FakeDraftInput): readonly number[] => {
    const cycle = position - golden.prompt.length;
    const forced =
      cycle >= 0 &&
      cycle < golden.cycles &&
      hiddenRow === position - 1 &&
      token === golden.tokens[cycle];
    return forced ? [...golden.draft.subarray(cycle * 3, cycle * 3 + 3)] : [-1, -1, -1];
  };

type FakeContext = {
  rows: number;
  borrowers: number;
  readonly lender?: FakeContext;
  dispose(): Promise<void>;
};

/** The fake target context's state rows: the runtime's refusals, {@link fakeStateValue}'s values. */
const fakeStateRows = (
  context: FakeContext,
  capacity: number,
  storage: "f32" | "f16",
  name: string,
  start: number,
  end: number,
): Promise<StateRows> => {
  const declared = Object.hasOwn(SLOTS, name) ? SLOTS[name as keyof typeof SLOTS] : undefined;
  if (declared === undefined) return Promise.reject(new Error(`fake: no state slot '${name}'`));
  const [, heads, ring, depth] = declared;
  const sliding = typeof ring === "number";
  if (end > context.rows || start < 0 || end <= start) {
    return Promise.reject(new Error(`fake: rows [${start}, ${end}) of ${context.rows}`));
  }
  if (sliding && start < context.rows - ring) {
    return Promise.reject(new Error(`fake: rows [${start}, ${end}) are overwritten in the ring`));
  }
  const values: number[] = [];
  for (let head = 0; head < heads; head += 1) {
    for (let row = start; row < end; row += 1) {
      for (let d = 0; d < depth; d += 1) values.push(fakeStateValue(name, head, row, d));
    }
  }
  const kept = sliding ? "f32" : storage;
  const typed =
    kept === "f16"
      ? new Float16Array(new ArrayBuffer(values.length * 2))
      : new Float32Array(new ArrayBuffer(values.length * 4));
  typed.set(values);
  return Promise.resolve({
    shape: [1, heads, sliding ? ring : capacity, depth],
    storage: kept,
    window: sliding ? FAKE_WINDOW : undefined,
    start,
    end,
    bytes: new Uint8Array(typed.buffer),
  });
};

const tensor = (data: Float32Array<ArrayBuffer>, shape: readonly number[]): Tensor => ({
  dtype: "f32",
  shape: [...shape],
  data,
});

/** A target and a drafter component over fake Sessions, and what their runs received. */
export const fakePair = (
  spec: FakePairSpec,
): {
  readonly target: DraftTarget;
  readonly drafter: DraftComponent;
  readonly targetRuns: FakeTargetRun[];
  /** The hidden each target run returned, in run order (the very arrays handed out). */
  readonly targetHiddens: Float32Array<ArrayBuffer>[];
  readonly drafts: FakeDraftInput[];
  readonly sessionOptions: SessionOptions[];
} => {
  const { log } = spec;
  const targetRuns: FakeTargetRun[] = [];
  const targetHiddens: Float32Array<ArrayBuffer>[] = [];
  const drafts: FakeDraftInput[] = [];
  const sessionOptions: SessionOptions[] = [];
  const draftFor =
    spec.draftFor ??
    (spec.golden === undefined ? (): readonly number[] => [0, 0, 0] : goldenDrafts(spec.golden));
  let lent = 0;
  let targetStorage: "f32" | "f16" = "f32";

  const targetSession = {
    exportWeight: (name: string): SharedWeight => {
      log.push(`export ${name}`);
      lent += 1;
      return { name } as unknown as SharedWeight;
    },
    createGenerationContext: (contextSpec: {
      bindings?: Readonly<Record<string, number>>;
      chunkLength: number;
    }): Promise<GenerationContext> => {
      log.push(`target context C=${contextSpec.bindings?.["C"]} chunk=${contextSpec.chunkLength}`);
      const capacity = contextSpec.bindings?.["C"] ?? 0;
      const storage = targetStorage;
      const context: FakeContext & {
        readonly [RUNTIME_INTERNAL]: Pick<
          GenerationContext[typeof RUNTIME_INTERNAL],
          "readStateRows"
        >;
      } = {
        rows: 0,
        borrowers: 0,
        dispose: () => {
          if (context.borrowers > 0) {
            return Promise.reject(new Error("fake: the target context is still borrowed"));
          }
          log.push("dispose target context");
          return Promise.resolve();
        },
        [RUNTIME_INTERNAL]: {
          readStateRows: (name, start, end) => {
            log.push(`read state ${name} [${start}, ${end})`);
            return fakeStateRows(context, capacity, storage, name, start, end);
          },
        },
      };
      return Promise.resolve(context as unknown as GenerationContext);
    },
    run: (
      inputs: RunInputs,
      _bindings: unknown,
      generation: { context: FakeContext; queryLength: number },
    ): Promise<RunOutputs> => {
      const { context, queryLength } = generation;
      const ids = inputs["input_ids"] as Tensor;
      const perLayer = inputs["per_layer_inputs"] as Tensor | undefined;
      const soft = inputs["soft_embeds"] as Tensor | undefined;
      targetRuns.push({
        queryLength,
        rows: ids.data.length,
        inputs: Object.keys(inputs).sort(),
        ...(perLayer === undefined ? {} : { perLayerShape: perLayer.shape }),
        ...(soft === undefined ? {} : { softShape: soft.shape }),
      });
      const row = context.rows + queryLength - 1;
      const hidden = new Float32Array(FAKE_HIDDEN);
      hidden[0] = row;
      hidden[1] = ids.data[queryLength - 1] ?? -1;
      targetHiddens.push(hidden);
      context.rows += queryLength;
      return Promise.resolve({
        logits: tensor(new Float32Array(FAKE_VOCAB), [1, 1, FAKE_VOCAB]),
        hidden: tensor(hidden, [1, 1, FAKE_HIDDEN]),
      });
    },
    dispose: (): Promise<void> => {
      if (lent > 0) return Promise.reject(new Error("fake: the target's table is lent out"));
      log.push("dispose target session");
      return Promise.resolve();
    },
  };

  const drafterSession = {
    createGenerationContext: (contextSpec: {
      chunkLength: number;
      borrow: FakeContext;
    }): Promise<GenerationContext> => {
      log.push(`drafter context chunk=${contextSpec.chunkLength}`);
      const lender = contextSpec.borrow;
      lender.borrowers += 1;
      let open = true;
      const context: FakeContext = {
        rows: 0,
        borrowers: 0,
        lender,
        dispose: () => {
          if (open) {
            open = false;
            lender.borrowers -= 1;
            log.push("dispose drafter context");
          }
          return Promise.resolve();
        },
      };
      return Promise.resolve(context as unknown as GenerationContext);
    },
    run: (
      inputs: RunInputs,
      _bindings: unknown,
      generation: { context: FakeContext },
    ): Promise<RunOutputs> => {
      const lender = generation.context.lender;
      if (lender === undefined) throw new Error("fake: the drafter ran without a borrowed context");
      const token = (inputs["token"] as Tensor).data[0] ?? -1;
      const hiddenRow = (inputs["hidden"] as Tensor).data[0] ?? -1;
      const input = { position: lender.rows, token, hiddenRow };
      drafts.push(input);
      const tokens = draftFor(input);
      return Promise.resolve(
        Object.fromEntries(
          DRAFT_EXITS.map((name, step) => [
            name,
            { dtype: "i32", shape: [1, 1, 1], data: Int32Array.of(tokens[step] ?? -1) },
          ]),
        ),
      );
    },
    dispose: (): Promise<void> => {
      lent = 0;
      log.push("dispose drafter session");
      return Promise.resolve();
    },
  };

  return {
    target: {
      graph: spec.targetGraph ?? fakeTargetGraph(),
      createContainerSession: (_gpu: GpuContext, options?: SessionOptions) => {
        log.push("target session");
        sessionOptions.push(options ?? {});
        targetStorage = options?.fullStateStorage ?? "f32";
        return Promise.resolve(targetSession as unknown as Session);
      },
      container:
        spec.container ??
        ({
          model: undefined,
          asset: (name: string) => {
            throw new Error(`fake: the target container has no asset '${name}'`);
          },
        } satisfies Pick<OpenedContainer, "model" | "asset">),
    },
    drafter: {
      graph: fakeDrafterGraph(),
      createContainerSession: (_gpu: GpuContext, options?: SessionOptions) => {
        log.push("drafter session");
        sessionOptions.push(options ?? {});
        if (spec.failDrafterSession === true) {
          lent = 0;
          return Promise.reject(new Error("fake: the drafter Session cannot be built"));
        }
        return Promise.resolve(drafterSession as unknown as Session);
      },
    },
    targetRuns,
    targetHiddens,
    drafts,
    sessionOptions,
  };
};

/** A GPU context the fakes never touch. */
export const FAKE_GPU = {} as unknown as GpuContext;

/**
 * A golden's file bytes: `prompt` ids 1..T, the continuation `tokens` (cycles + 3 ids from 100) and
 * `draft` (cycle c's step s is `200 + 3c + s` unless `draft` is given). `patch` replaces or removes
 * (undefined) tensors to make a malformed file.
 */
export const goldenFile = (
  spec: {
    readonly promptLength: number;
    readonly cycles: number;
    readonly draft?: readonly number[];
  },
  patch: Readonly<
    Record<string, { readonly shape: readonly number[]; readonly data: Int32Array } | undefined>
  > = {},
): Uint8Array<ArrayBuffer> => {
  const { promptLength, cycles } = spec;
  const tensors = new Map<
    string,
    { readonly dtype: "I32"; readonly shape: readonly number[]; readonly data: Int32Array }
  >([
    [
      "prompt",
      {
        dtype: "I32",
        shape: [promptLength],
        data: Int32Array.from({ length: promptLength }, (_, index) => index + 1),
      },
    ],
    [
      "tokens",
      {
        dtype: "I32",
        shape: [cycles + 3],
        data: Int32Array.from({ length: cycles + 3 }, (_, index) => 100 + index),
      },
    ],
    [
      "draft",
      {
        dtype: "I32",
        shape: [cycles, 3],
        data: Int32Array.from(spec.draft ?? Array.from({ length: cycles * 3 }, (_, i) => 200 + i)),
      },
    ],
  ]);
  for (const [name, replacement] of Object.entries(patch)) {
    if (replacement === undefined) tensors.delete(name);
    else tensors.set(name, { dtype: "I32", ...replacement });
  }
  return writeSafetensors(tensors, {});
};
