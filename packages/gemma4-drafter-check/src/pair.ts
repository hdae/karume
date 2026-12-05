/**
 * The target + drafter pair the draft-parity check runs: two Sessions on one GPU context, built from
 * two prepared containers the caller opened, the drafter borrowing the target's embedding table (not
 * a byte is copied), and — for a model with per-layer inputs — the PLE gather over the target
 * container's assets with every block resident.
 *
 * The admission is the pipeline's own (`admitGemma4`, which runs `admitGemma4Drafter`): the hidden
 * width the drafter's `hidden` input must have and the capacity symbol of the full slots are read
 * from the target graph, not declared by the caller, so a drafter baked against another target fails
 * before any Session is built.
 *
 * MUST: zero module side effects (no execution at import, no global mutable state — CLAUDE.md).
 */

import type {
  GpuContext,
  OpenedContainer,
  PreparedModel,
  Session,
  SessionOptions,
  SharedWeight,
} from "@karume/runtime";
import type { PipelineConfig } from "@karume/models/gemma";

import {
  admitGemma4,
  GEMMA4_PER_LAYER_INPUTS,
  GEMMA4_SOFT_EMBEDS,
} from "../../models/src/gemma/admission.ts";
import { createGemma4Ple, type Gemma4Ple } from "../../models/src/gemma/ple.ts";
import {
  gemma4PleAssetSource,
  gemma4PleTotalBytes,
  readGemma4PleIndex,
} from "../../models/src/gemma/ple-index.ts";
import type { Gemma4Drafter } from "../../models/src/gemma/speculative.ts";

/** A prepared component: its graph's declaration and the Session it builds. */
export type DraftComponent = Pick<PreparedModel, "graph" | "createContainerSession">;

/** The target: its prepared graph and the opened container whose assets hold the PLE, if any. */
export type DraftTarget = DraftComponent & {
  readonly container: Pick<OpenedContainer, "model" | "asset">;
};

export type DraftPairOptions = {
  /** The context both Sessions are built on (the caller acquires and destroys it). */
  readonly gpu: GpuContext;
  readonly target: DraftTarget;
  readonly drafter: DraftComponent;
  /** The model's `pipelineConfig` (RoPE, chunk length). */
  readonly config: PipelineConfig;
  /**
   * The target Session's options. The drafter's are the same plus the borrowed table, as the
   * pipeline builds them.
   */
  readonly session: SessionOptions;
  /** The first words of every error message (the caller's name for the pair). */
  readonly where: string;
};

/** The opened pair. */
export type DraftPair = {
  readonly target: Session;
  readonly drafter: Gemma4Drafter;
  readonly config: PipelineConfig;
  /** The symbol of the full slots' capacity (bound when a generation context is created). */
  readonly capacitySymbol: string;
  /** The vocabulary of the target's logits exit (what the PLE index is checked against). */
  readonly vocabSize: number;
  /** The width of the target's hidden exit, which the drafter's `hidden` input takes. */
  readonly hiddenSize: number;
  /** The target graph's hidden exit (its output 1). */
  readonly hiddenOutput: string;
  /** Whether the target graph takes the soft (image) inputs on every run (12B's and 26B's do). */
  readonly softInputs: boolean;
  /**
   * Whether the target graph routes rows to experts — it has `expert_linear` nodes (26B A4B's
   * does). The judgement reads it: such a target's match rate is a measurement, not judged.
   */
  readonly routedExperts: boolean;
  /** The host PLE gather, every block resident (absent for a model without per-layer inputs). */
  readonly ple: Gemma4Ple | undefined;
  /**
   * Releases the pair: the drafter Session first (the target refuses to dispose while its table is
   * lent out), then the target Session, then the PLE's resident blocks.
   */
  dispose(): Promise<void>;
};

/** The PLE gather with every block of the target container's index resident. */
const openPle = async (
  target: DraftTarget,
  vocabSize: number,
  where: string,
): Promise<Gemma4Ple> => {
  const { container } = target;
  const index = await readGemma4PleIndex(where, gemma4PleAssetSource(container));
  return createGemma4Ple({
    index,
    openBlock: (asset) => container.asset(asset),
    vocabSize,
    maxResidentBytes: gemma4PleTotalBytes(index),
  });
};

/**
 * Opens the pair on `options.gpu`. A failure after a Session was built releases what was built, in
 * the order {@link DraftPair.dispose} releases it.
 */
export const openDraftPair = async (options: DraftPairOptions): Promise<DraftPair> => {
  const { gpu, target, drafter, config, session, where } = options;
  const admission = admitGemma4(target, config, drafter, where);
  const drafterAdmission = admission.drafter?.admission;
  if (drafterAdmission === undefined) throw new Error(`${where}: the drafter was not admitted`);
  const hasInput = (name: string): boolean =>
    target.graph.inputs.some((input) => input.name === name);
  const hiddenOutput = target.graph.outputs[1];
  if (hiddenOutput === undefined) throw new Error(`${where}: the target graph has no hidden exit`);
  const ple = hasInput(GEMMA4_PER_LAYER_INPUTS)
    ? await openPle(target, admission.vocabSize, where)
    : undefined;
  let lender: Session | undefined;
  try {
    lender = await target.createContainerSession(gpu, session);
    const sharedWeights: Record<string, SharedWeight> = {};
    for (const [borrower, name] of Object.entries(drafterAdmission.sharedWeights)) {
      sharedWeights[borrower] = lender.exportWeight(name);
    }
    const borrowerSession = await drafter.createContainerSession(gpu, {
      ...session,
      sharedWeights,
    });
    const targetSession = lender;
    return {
      target: targetSession,
      drafter: {
        session: borrowerSession,
        graph: drafter.graph,
        outputs: drafterAdmission.outputs,
        rope: config.rope,
        hiddenSize: drafterAdmission.hiddenSize,
      },
      config,
      capacitySymbol: admission.capacitySymbol,
      vocabSize: admission.vocabSize,
      hiddenSize: drafterAdmission.hiddenSize,
      hiddenOutput,
      softInputs: hasInput(GEMMA4_SOFT_EMBEDS),
      routedExperts: target.graph.nodes.some((node) => node.op === "expert_linear"),
      ple,
      dispose: async () => {
        try {
          // MUST: the borrower first (the lender refuses while its table is lent out).
          await borrowerSession.dispose();
          await targetSession.dispose();
        } finally {
          ple?.dispose();
        }
      },
    };
  } catch (error) {
    try {
      await lender?.dispose();
    } catch (release) {
      throw new AggregateError(
        [error, release],
        `${where}: opening the pair failed, and so did releasing the target Session`,
      );
    } finally {
      ple?.dispose();
    }
    throw error;
  }
};
