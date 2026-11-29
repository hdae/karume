/**
 * The runtime's warnings during a load: `console.warn` replaced while `body` runs (awaited) and
 * restored after, whatever `body` does. The runtime tells a device switch through it once per
 * device (`applyDeviceSwitches` of `@karume/runtime`), so a test reads what a load told and when.
 */

/** One warning: its text, and what `observe` returned when it was given. */
export type CapturedWarning<Observed> = {
  readonly message: string;
  readonly observed: Observed;
};

/**
 * Runs `body` with `console.warn` recording each call (its arguments joined with a space) and
 * `observe()` at that moment — what had happened by then (the paths fetched so far, for example).
 * Returns the warnings in order. `body`'s rejection propagates after `console.warn` is restored.
 */
export const capturedWarnings = async <Observed = undefined>(
  body: () => Promise<unknown>,
  observe?: () => Observed,
): Promise<readonly CapturedWarning<Observed | undefined>[]> => {
  const original = console.warn;
  const warnings: CapturedWarning<Observed | undefined>[] = [];
  console.warn = (...args: unknown[]) => {
    warnings.push({ message: args.map(String).join(" "), observed: observe?.() });
  };
  try {
    await body();
  } finally {
    console.warn = original;
  }
  return warnings;
};
