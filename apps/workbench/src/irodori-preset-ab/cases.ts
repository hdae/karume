/**
 * The input of an Irodori preset A/B (`irodori-preset-ab`): the two cases of the repository's self
 * A/B check of Irodori (`packages/e2e/tests/e2e_irodori_ab_test.ts`) — the same texts, the same
 * caption, the same seed and utterance length — so a record of this entry and a run of that check
 * observe the same step-1 latent. The texts are Japanese by nature (the inputs of a Japanese TTS);
 * this file holds them and nothing else that is Japanese (tools/lang/language-allow-list.ts).
 */

/** The case names (the e2e check's). */
export const CASE_NAMES = ["no-ref", "caption"] as const;
export type CaseName = (typeof CASE_NAMES)[number];

/** One case: the text, and the caption of the voice-design case. No reference speaker. */
export type AbCase = {
  readonly name: CaseName;
  readonly text: string;
  readonly caption?: string;
};

export const CASES: readonly AbCase[] = [
  { name: "no-ref", text: "本日はお越しいただき、誠にありがとうございます。" },
  {
    name: "caption",
    text: "今日は近くの店まで歩いて行きました。とても良い天気でしたね。",
    caption:
      "若く元気な女性の声。カフェの店員のように、明るくハキハキとした少し高めのトーンで話している。",
  },
];

/** The seed of every observation. */
export const SEED = 1235;

/** The utterance length in seconds: it fixes the latent's length, so the `duration` graph does not run. */
export const DURATION_SECONDS = 3;
