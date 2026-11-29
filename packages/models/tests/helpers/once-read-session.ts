/**
 * Options whose `session` is read through a getter, for the entry-level checks that the caller's
 * settings are read once: the getter of `options.session` and the getter of one setting count their
 * reads, and the setting answers `first` on its first read and `later` on every read after. An
 * entry that reads its `session` once, into the copy every later step reads, leaves both counts at
 * one, and its later steps see `first`.
 */

import type { SessionSettings } from "../../src/session/options.ts";

/** What {@link onceReadSession} returns: the options to pass, and the live read counts. */
export type OnceReadSession<Options> = {
  /** `options` with `session` as an enumerable getter (a spread of them reads it). */
  readonly options: Options;
  /** How many times `options.session` and the setting have been read so far. */
  readonly reads: { readonly session: number; readonly setting: number };
};

/**
 * `options` with a `session` getter that answers one session object, whose `key` is a getter that
 * answers `first` on its first read and `later` after it.
 *
 * MUST: pass the returned options as they are — a spread of them in the test would read the getter
 * itself.
 */
export const onceReadSession = <Options extends object>(
  options: Options,
  key: keyof SessionSettings,
  first: unknown,
  later: unknown,
): OnceReadSession<Options> => {
  const reads = { session: 0, setting: 0 };
  const session: SessionSettings = {};
  Object.defineProperty(session, key, {
    enumerable: true,
    get: () => {
      reads.setting += 1;
      return reads.setting === 1 ? first : later;
    },
  });
  const given = { ...options };
  Object.defineProperty(given, "session", {
    enumerable: true,
    get: () => {
      reads.session += 1;
      return session;
    },
  });
  return { options: given, reads };
};
