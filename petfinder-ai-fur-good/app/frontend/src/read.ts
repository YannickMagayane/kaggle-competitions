// Understands what each sentence of a description says, on the shelter's own device: no outside AI service.
import { Tensor } from "onnxruntime-web/wasm";
import model from "../../shared/text_model.json";
import { openNetwork } from "./network";
import { pieces } from "./pieces";

export type Topic = "character" | "people" | "animals" | "care" | "habits" | "home" | "story" | "warn_health" | "warn_behaviour";
const KEYWORDS = model.keywords.map((k) => new RegExp(k, "i"));

/** Chance, from 0 to 1, that a sentence talks about each topic. vector: what the network made of it. */
function topics(sentence: string, vector: ArrayLike<number>): number[] {
  return model.weights.map((weights, t) => {
    let sum = model.bias[t];
    for (let i = 0; i < vector.length; i++) sum += weights[i] * vector[i];
    KEYWORDS.forEach((word, k) => { if (word.test(sentence)) sum += weights[vector.length + k] * model.keywordWeight; });
    return 1 / (1 + Math.exp(-sum));
  });
}

/** Scores of one sentence. */
export async function scores(sentence: string, onPart: (share: number) => void): Promise<number[]> {
  const session = await openNetwork(model.network, 22_972_370, onPart);
  const ids = pieces(sentence);
  const row = (values: number[]) => new Tensor("int64", BigInt64Array.from(values, BigInt), [1, ids.length]);
  const out = await session.run({ input_ids: row(ids), attention_mask: row(ids.map(() => 1)), token_type_ids: row(ids.map(() => 0)) });
  const all = out.last_hidden_state.data as Float32Array, size = all.length / ids.length;
  const vector = Array.from({ length: size }, (_, i) => ids.reduce((sum, _id, t) => sum + all[t * size + i], 0) / ids.length);
  const length = Math.hypot(...vector);
  return topics(sentence, vector.map((v) => v / length));
}

/** Parts of a sentence that says several things: "a gentle dog who loves children and long walks". */
export const parts = (sentence: string) => sentence.split(/[,;:]|\b(?:and|but|who|which|because)\b/).map((p) => p.trim()).filter((p) => p.split(/\s+/).length > 1);
const FACTS = 5, SURER = 0.15; // the first five topics may come from a part, when the model is surer

async function understand(sentence: string, onPart: (share: number) => void): Promise<Topic[]> {
  const over = (values: number[], more: number) => values.map((v, i) => v > Math.min(0.95, model.limits[i] + more));
  const found = over(await scores(sentence, onPart), 0);
  const pieces = parts(sentence);
  // A warning needs the whole sentence: "not good with children and dogs" must not become "good with dogs".
  if (pieces.length > 1 && !found.slice(7).includes(true)) {
    for (const piece of pieces) over(await scores(piece, onPart), SURER).forEach((yes, i) => { if (yes && i < FACTS) found[i] = true; });
  }
  return (model.labels as Topic[]).filter((_, i) => found[i]);
}

const seen = new Map<string, Topic[]>();

/** For each topic, the sentences that talk about it. Sentences already read are not read again. */
export async function read(text: string, onPart: (share: number) => void): Promise<Partial<Record<Topic, string[]>>> {
  const found: Partial<Record<Topic, string[]>> = {};
  for (const sentence of text.split(/(?<=[.!?])\s+|\n+/).map((s) => s.trim()).filter((s) => s.length > 3)) {
    if (!seen.has(sentence)) {
      const topics = await understand(sentence, onPart);
      if (seen.size > 500) seen.clear();
      seen.set(sentence, topics);
    }
    for (const topic of seen.get(sentence)!) (found[topic] ??= []).push(sentence);
  }
  return found;
}
