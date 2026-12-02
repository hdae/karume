/**
 * Which route a `dit` run of Irodori took, read from its planned dispatches
 * (`SessionDiagnostics.lastRunPipelines`, filled whatever the timing): how many dispatches were
 * integer dot-product GEMMs (the linears of `linearCompute: "a8"`), how many `quantize_rows` (the
 * per-token int8 quantization of the activations each of them reads) and how many float linear
 * kernels (the reference route).
 *
 * The predicates spell the runtime's pipeline keys as the repository's census does
 * (`packages/runtime/tests/helpers/pipeline-census.ts`): a key's family is the part before the
 * first `:` and its dtype the third field — `linear:v4:i8a8:…` is an integer GEMM, any other
 * `linear:…` a float linear, `quantize_rows:…` the quantization. A renamed key makes the practical
 * route count no integer GEMM, which the verdict reads as a fail, never as a pass.
 */

/** The dispatch counts of one run that tell its route. */
export type RouteCounts = {
  /** Integer dot-product GEMMs (`linear` keys of dtype `i8a8`). */
  readonly integerGemm: number;
  readonly quantizeRows: number;
  /** Every other `linear` key: the float kernels of the reference route. */
  readonly floatLinear: number;
};

/** One row of `lastRunPipelines`. */
export type PipelineRow = { readonly key: string; readonly dispatchCount: number };

const familyOf = (key: string): string => {
  const colon = key.indexOf(":");
  return colon < 0 ? key : key.slice(0, colon);
};

const LINEAR_FAMILY = "linear";
const INTEGER_DTYPE = "i8a8";
const QUANTIZE_ROWS_FAMILY = "quantize_rows";

/** An integer dot-product GEMM: family `linear`, dtype `i8a8`. */
export const isIntegerGemm = (key: string): boolean =>
  familyOf(key) === LINEAR_FAMILY && key.split(":")[2] === INTEGER_DTYPE;

/** A float linear kernel: family `linear`, any other dtype. */
export const isFloatLinear = (key: string): boolean =>
  familyOf(key) === LINEAR_FAMILY && !isIntegerGemm(key);

/** The per-token quantization of the activations. */
export const isQuantizeRows = (key: string): boolean => familyOf(key) === QUANTIZE_ROWS_FAMILY;

/**
 * The route counts of one run. A run without rows, or with none, is an error naming `where`: read
 * as zero dispatches it would make "no float linear" true of a run nobody saw.
 */
export const routeCounts = (
  rows: readonly PipelineRow[] | undefined,
  where: string,
): RouteCounts => {
  if (rows === undefined || rows.length === 0) {
    throw new Error(`${where}: the run's diagnostics list no planned dispatch`);
  }
  let integerGemm = 0;
  let quantizeRows = 0;
  let floatLinear = 0;
  for (const { key, dispatchCount } of rows) {
    if (isIntegerGemm(key)) integerGemm += dispatchCount;
    else if (isFloatLinear(key)) floatLinear += dispatchCount;
    else if (isQuantizeRows(key)) quantizeRows += dispatchCount;
  }
  return { integerGemm, quantizeRows, floatLinear };
};
