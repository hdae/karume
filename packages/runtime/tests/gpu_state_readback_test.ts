// `readStateRows` through real Sessions and real contexts: rows appended by real runs read back
// byte for byte, in logical order, for full slots in f32 and f16 storage and for a sliding ring that
// has wrapped; the reads a ring or the context cannot answer are refused.
//
// The appended values are multiples of 1/4 within ±16, so f16 holds them exactly and an f16 slot's
// expected bytes are those of a Float16Array of the same values (the read does not widen them).

import { describe, it } from "vite-plus/test";
import { assertEquals, assertRejects } from "@std/assert";
import { acquireGpu, type GpuContext } from "../src/gpu/device.ts";
import { createSessionFromContainer, type Session, type Tensor } from "../src/runtime/executor.ts";
import { type GenerationContext, readStateRows } from "../src/runtime/generation-context.ts";
import { ExecutionError } from "../src/runtime/plan.ts";
import type { SessionOptions } from "../src/runtime/session-types.ts";
import {
  FULL_STATE_WINDOW,
  fullStateBorrowerGraph,
  fullStateGraph,
  type FullStateShape,
} from "./helpers/full-state-graph.ts";
import { GPU_AVAILABLE } from "./helpers/gpu.ts";
import { type DeclarationJson, openGraphModel } from "./helpers/model-fixture.ts";

const HEADS = 2;
const KV_HEADS = 2;
const DEPTH = 4;

/** The value appended to slot `kind` at logical row `row`, head `head`, depth `d`. */
const appended = (kind: "k" | "v", row: number, head: number, d: number): number =>
  kind === "k"
    ? ((row * 31 + head * 7 + d) % 64) * 0.25 - 8
    : ((row * 13 + head * 5 + d * 3) % 64) * 0.5 - 16;

/** What pad rows carry (never appended, so never read back). */
const PAD = 999;

/** One run's inputs: `rows` physical rows from logical row `past`, the first `query` real. */
const stepInputs = (past: number, rows: number, query: number): Record<string, Tensor> => {
  const kv = (fill: (row: number, head: number, d: number) => number): Tensor => {
    const data = new Float32Array(new ArrayBuffer(KV_HEADS * rows * DEPTH * 4));
    for (let head = 0; head < KV_HEADS; head += 1) {
      for (let m = 0; m < rows; m += 1) {
        for (let d = 0; d < DEPTH; d += 1) {
          data[(head * rows + m) * DEPTH + d] = m < query ? fill(past + m, head, d) : PAD;
        }
      }
    }
    return { dtype: "f32", shape: [1, KV_HEADS, rows, DEPTH], data };
  };
  const zeros = (heads: number): Tensor => ({
    dtype: "f32",
    shape: [1, heads, rows, DEPTH],
    data: new Float32Array(new ArrayBuffer(heads * rows * DEPTH * 4)),
  });
  return {
    q: zeros(HEADS),
    k: zeros(KV_HEADS),
    v: zeros(KV_HEADS),
    append_k: kv((row, head, d) => appended("k", row, head, d)),
    append_v: kv((row, head, d) => appended("v", row, head, d)),
  };
};

/** The bytes `readStateRows` must return for rows `[start, end)` of a `kind` slot. */
const expectedBytes = (
  kind: "k" | "v",
  start: number,
  end: number,
  storage: "f32" | "f16",
): Uint8Array<ArrayBuffer> => {
  const values: number[] = [];
  for (let head = 0; head < KV_HEADS; head += 1) {
    for (let row = start; row < end; row += 1) {
      for (let d = 0; d < DEPTH; d += 1) values.push(appended(kind, row, head, d));
    }
  }
  const typed =
    storage === "f16"
      ? new Float16Array(new ArrayBuffer(values.length * 2))
      : new Float32Array(new ArrayBuffer(values.length * 4));
  typed.set(values);
  return new Uint8Array(typed.buffer);
};

type Opened = { readonly session: Session; readonly context: GenerationContext };

const shapeOf = (slots: FullStateShape["slots"]): FullStateShape => ({
  heads: HEADS,
  kvHeads: KV_HEADS,
  depth: DEPTH,
  slots,
});

/** One Session and one context for `body`, both released on the way out. */
const withContext = async (
  graph: DeclarationJson,
  options: SessionOptions,
  generation: { readonly chunkLength: number; readonly capacity: number },
  body: (opened: Opened, gpu: GpuContext) => Promise<void>,
): Promise<void> => {
  const gpu = await acquireGpu();
  try {
    const session = await createSessionFromContainer(
      gpu,
      await openGraphModel(graph),
      "model",
      options,
    );
    try {
      const context = await session.createGenerationContext({
        chunkLength: generation.chunkLength,
        bindings: { C: generation.capacity },
      });
      try {
        await body({ session, context }, gpu);
      } finally {
        await context.dispose();
      }
    } finally {
      await session.dispose();
    }
  } finally {
    gpu.destroy();
  }
};

/** Runs `queries` one after another, each in a chunk of `chunkLength` rows. */
const runAll = async (
  { session, context }: Opened,
  chunkLength: number,
  queries: readonly number[],
): Promise<void> => {
  for (const query of queries) {
    await session.run(
      stepInputs(context.pastLength, chunkLength, query),
      {},
      {
        context,
        queryLength: query,
      },
    );
  }
};

describe.skipIf(!GPU_AVAILABLE)("readStateRows (real GPU)", () => {
  for (const storage of ["f32", "f16"] as const) {
    it(`reads back the rows real runs appended to a full slot in ${storage} storage, as stored, in logical order`, async () => {
      const generation = { chunkLength: 4, capacity: 20 };
      await withContext(
        fullStateGraph(shapeOf("both")),
        { fullStateStorage: storage },
        generation,
        async (opened) => {
          await runAll(opened, generation.chunkLength, [4, 3, 4, 1, 4]);
          assertEquals(opened.context.pastLength, 16);
          const whole = await readStateRows(opened.context, "kf", 0, 16);
          assertEquals(whole.storage, storage);
          assertEquals(whole.window, undefined);
          assertEquals(whole.shape, [1, KV_HEADS, 20, DEPTH]);
          assertEquals([whole.start, whole.end], [0, 16]);
          assertEquals(whole.bytes, expectedBytes("k", 0, 16, storage));
          const middle = await readStateRows(opened.context, "vf", 3, 11);
          assertEquals(middle.bytes, expectedBytes("v", 3, 11, storage));
          // The sliding slot of the same context is never packed: f32 whatever the option.
          const sliding = await readStateRows(opened.context, "ks", 0, 16);
          assertEquals(sliding.storage, "f32");
          assertEquals(sliding.window, FULL_STATE_WINDOW);
          assertEquals(sliding.bytes, expectedBytes("k", 0, 16, "f32"));
        },
      );
    });
  }

  it("reads a wrapped sliding ring in logical order, as the call found it, and refuses the rows the ring overwrote", async () => {
    const generation = { chunkLength: 3, capacity: 12 };
    await withContext(fullStateGraph(shapeOf("sliding")), {}, generation, async (opened) => {
      const { session, context } = opened;
      await runAll(opened, generation.chunkLength, [3, 3, 3, 3, 3, 3, 3, 1]);
      assertEquals(context.pastLength, 22);
      // The ring of 12 rows holds the logical rows [10, 22): physical 10, 11, then 0..9.
      const read = readStateRows(context, "ks", 10, 22);
      // Issued right after the read, this run overwrites the logical rows 10, 11 and 12 in the ring.
      const next = session.run(stepInputs(22, 3, 3), {}, { context, queryLength: 3 });
      const [ring] = await Promise.all([read, next]);
      assertEquals(ring.window, FULL_STATE_WINDOW);
      assertEquals(ring.bytes, expectedBytes("k", 10, 22, "f32"));
      assertEquals(
        (await readStateRows(context, "vs", 13, 25)).bytes,
        expectedBytes("v", 13, 25, "f32"),
      );
      await assertRejects(
        () => readStateRows(context, "ks", 12, 25),
        ExecutionError,
        "rows below 13 are overwritten in the sliding ring of 12 rows",
      );
    });
  });

  it("counts the rows a deferred run wrote ahead and the commit rejected as overwriting the ring", async () => {
    const generation = { chunkLength: 3, capacity: 12 };
    await withContext(fullStateGraph(shapeOf("sliding")), {}, generation, async (opened) => {
      const { session, context } = opened;
      await runAll(opened, generation.chunkLength, [3, 3, 3, 3]);
      // Writes the logical rows 12, 13 and 14 into the physical rows 0, 1 and 2; only 12 is accepted,
      // so the logical rows 1 and 2 are lost though the logical length is 13.
      await session.run(stepInputs(12, 3, 3), {}, { context, queryLength: 3, commit: "deferred" });
      context.commit(1);
      assertEquals(context.pastLength, 13);
      assertEquals(
        (await readStateRows(context, "ks", 3, 13)).bytes,
        expectedBytes("k", 3, 13, "f32"),
      );
      await assertRejects(
        () => readStateRows(context, "ks", 2, 13),
        ExecutionError,
        "rows below 3 are overwritten",
      );
    });
  });

  it("refuses an unknown slot, an empty range, rows past the logical length and a run in flight", async () => {
    const generation = { chunkLength: 4, capacity: 16 };
    await withContext(fullStateGraph(shapeOf("full")), {}, generation, async (opened) => {
      const { session, context } = opened;
      await runAll(opened, generation.chunkLength, [4, 2]);
      await assertRejects(() => readStateRows(context, "kx", 0, 1), ExecutionError, "kf / vf");
      await assertRejects(
        () => readStateRows(context, "kf", 3, 3),
        ExecutionError,
        "not a non-empty range",
      );
      await assertRejects(
        () => readStateRows(context, "kf", 0, 7),
        ExecutionError,
        "committed logical length 6",
      );
      const running = session.run(stepInputs(6, 4, 1), {}, { context, queryLength: 1 });
      await assertRejects(
        () => readStateRows(context, "kf", 0, 6),
        ExecutionError,
        "a generation run or a batch is in progress",
      );
      await running;
      assertEquals(
        (await readStateRows(context, "kf", 0, 7)).bytes,
        expectedBytes("k", 0, 7, "f32"),
      );
    });
  });

  it("refuses a borrowing context (its slots are the lender's)", async () => {
    const generation = { chunkLength: 4, capacity: 16 };
    await withContext(fullStateGraph(shapeOf("full")), {}, generation, async (opened, gpu) => {
      await runAll(opened, generation.chunkLength, [4]);
      const drafter = await createSessionFromContainer(
        gpu,
        await openGraphModel(fullStateBorrowerGraph(shapeOf("full"))),
        "model",
      );
      try {
        const borrowed = await drafter.createGenerationContext({
          chunkLength: 1,
          borrow: opened.context,
        });
        try {
          await assertRejects(
            () => readStateRows(borrowed, "kf", 0, 4),
            ExecutionError,
            "read them from the lender context",
          );
        } finally {
          await borrowed.dispose();
        }
      } finally {
        await drafter.dispose();
      }
    });
  });
});
