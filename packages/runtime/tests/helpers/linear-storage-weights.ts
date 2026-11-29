/**
 * Linear weights `[n, k]` in every storage the GEMM skeleton reads (f32 / f16 / bf16 / i8 / i4 with
 * its group length / i2), as the kernels bind them: the weights of the GEMM grid check
 * (`gpu_gemm_grid_test.ts`), values of mixed signs, about ±0.5, so the sums cancel and round.
 *
 * The layouts are written out here from the storage rules (src/kernels/weight-storage.ts documents
 * them), not taken from the runtime's code: two halves of the flat index per f16 / bf16 word
 * (element 2i in the low half), four i8 codes per word (element i in byte i), eight i4 codes per
 * word (element 2i in the low nibble of byte i, stored `q + 8`), sixteen i2 codes per word (element
 * i at bits 2·(i mod 16), stored `q + 2`). The scale is per output channel for i8 and i2 and per
 * group of `groupSize` elements along k for i4.
 */

import { f32ToBf16Bits } from "./bf16.ts";
import { f32ToF16Bits } from "./f16.ts";

/** A weight storage and, for i4, its group length. */
export type LinearWeightStorage =
  | { readonly storage: "f32" | "f16" | "bf16" | "i8" | "i2"; readonly groupSize?: undefined }
  | { readonly storage: "i4"; readonly groupSize: number };

export type EncodedLinearWeight = LinearWeightStorage & {
  /** The weight buffer's words as the kernels bind them (padded to 16 bytes). */
  readonly words: Uint32Array<ArrayBuffer>;
  /** The scale buffer of i8 / i4 / i2 (`[n]`, or `[n, k / groupSize]` for i4); absent otherwise. */
  readonly scale: Float32Array<ArrayBuffer> | undefined;
};

/** Words of a byte array, padded to a whole number of 16-byte quads. */
const wordsOf = (bytes: Uint8Array<ArrayBuffer>): Uint32Array<ArrayBuffer> => {
  const padded = new Uint8Array(Math.max(16, Math.ceil(bytes.length / 16) * 16));
  padded.set(bytes);
  return new Uint32Array(padded.buffer);
};

/** The float value of element `i` (before any rounding to the storage). */
const floatValue = (i: number): number => Math.cos(i * 0.011 + 0.3) * 0.5;

/** The integer code of element `i` (in the storage's range). */
const integerCode = (storage: "i8" | "i4" | "i2", i: number): number => {
  const unit = Math.cos(i * 0.011 + 0.3);
  if (storage === "i8") return Math.max(-127, Math.min(127, Math.round(unit * 127)));
  if (storage === "i4") return Math.max(-7, Math.min(7, Math.round(unit * 7)));
  return Math.max(-2, Math.min(1, Math.floor(unit * 2)));
};

/**
 * The scale of channel `column` (and, for i4, group `group`): values off powers of two (decoded
 * weights about ±0.5).
 */
const scaleOf = (storage: "i8" | "i4" | "i2", column: number, group: number): number => {
  const spread = 0.5 + ((column * 7 + group * 3) % 5) / 8;
  return Math.fround((storage === "i8" ? 0.5 / 127 : storage === "i4" ? 0.5 / 7 : 0.25) * spread);
};

/** The weights `[n, k]` of a storage. */
export const encodeLinearWeight = (
  { storage, groupSize }: LinearWeightStorage,
  n: number,
  k: number,
): EncodedLinearWeight => {
  const count = n * k;
  if (storage === "f32") {
    const values = new Float32Array(count);
    for (let i = 0; i < count; i += 1) values[i] = floatValue(i);
    return { storage, words: wordsOf(new Uint8Array(values.buffer)), scale: undefined };
  }
  if (storage === "f16" || storage === "bf16") {
    const bytes = new Uint8Array(count * 2);
    for (let i = 0; i < count; i += 1) {
      const bits = storage === "f16" ? f32ToF16Bits(floatValue(i)) : f32ToBf16Bits(floatValue(i));
      bytes[2 * i] = bits & 0xff;
      bytes[2 * i + 1] = bits >>> 8;
    }
    return { storage, words: wordsOf(bytes), scale: undefined };
  }
  if (storage === "i4" && (groupSize === undefined || k % groupSize !== 0)) {
    throw new Error(`encodeLinearWeight: i4 needs a group length that divides k = ${k}`);
  }
  const group = storage === "i4" ? groupSize : k;
  const groups = k / group;
  const scale = new Float32Array(storage === "i4" ? n * groups : n);
  for (let column = 0; column < n; column += 1) {
    for (let g = 0; g < (storage === "i4" ? groups : 1); g += 1) {
      scale[column * (storage === "i4" ? groups : 1) + g] = scaleOf(storage, column, g);
    }
  }
  const perByte = storage === "i8" ? 1 : storage === "i4" ? 2 : 4;
  const bytes = new Uint8Array(Math.ceil(count / perByte));
  for (let i = 0; i < count; i += 1) {
    const q = integerCode(storage, i);
    if (storage === "i8") bytes[i] = q & 0xff;
    else if (storage === "i4") bytes[i >> 1] |= (q + 8) << ((i & 1) * 4);
    else bytes[i >> 2] |= (q + 2) << ((i & 3) * 2);
  }
  return storage === "i4"
    ? { storage, groupSize: group, words: wordsOf(bytes), scale }
    : { storage, words: wordsOf(bytes), scale };
};

/** The name of a storage in a case label (`i4 g32`). */
export const storageLabel = ({ storage, groupSize }: LinearWeightStorage): string =>
  storage === "i4" ? `i4 g${groupSize}` : storage;
