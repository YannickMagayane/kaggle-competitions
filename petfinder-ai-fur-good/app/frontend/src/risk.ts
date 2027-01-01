// Risk of waiting more than 100 days. Same computation as backend/pets/risk.py: shared/risk_cases.json checks both.
import breeds from "../../shared/breeds.json";
import model from "../../shared/risk_model.json";

export type Facts = {
  name: string; species: number; age_months: number; gender: number; size: number; fur: number; color: number;
  colors: number; breed: number; mixed_breed: boolean; vaccinated: number; dewormed: number; sterilized: number; health: number;
  quantity: number; fee: number; photos: number; has_video: boolean; description: string;
};

const KNOWN = new Set(model.words);

/** Different real words of a text: those that many rescuers use. Repeated or random letters count for nothing. */
export const realWords = (text: string) => [...new Set(text.toLowerCase().match(/[a-z]{2,}/g))].filter((w) => KNOWN.has(w)).length;

export const BREEDS: Record<string, Record<string, string>> = breeds;
export const MIXED = 307;

/** A split is [input, limit, left, right, mean score of the listings that reach it]. A leaf is its score. */
export type Node = number | [string, number | number[], Node, Node, number];
const TREES = model.trees as unknown as Node[];
const mean = (node: Node) => (typeof node === "number" ? node : node[4]);

/** The pet as the model sees it, with the names used in training. */
function inputs(pet: Facts): Record<string, number> {
  const name = pet.name.trim().toLowerCase();
  return {
    Type: pet.species, Gender: pet.gender, MaturitySize: pet.size, FurLength: pet.fur, Vaccinated: pet.vaccinated, Dewormed: pet.dewormed,
    Sterilized: pet.sterilized, Health: pet.health, Color1: pet.color, Age: pet.age_months, Fee: pet.fee, Photos: pet.photos,
    has_video: +pet.has_video, Quantity: pet.quantity, mixed_breed: +(pet.mixed_breed || pet.breed === MIXED),
    named: +([...name].length > 1 && !name.includes("no name")), KnownWords: realWords(pet.description), n_colors: pet.colors, breed: pet.breed,
  };
}

/** Follows every tree. visit gets each input met on the way, and how much it moved the score. */
function score(pet: Facts, visit?: (input: string, change: number) => void, instead: Record<string, number> = {}, trees = TREES): number {
  const values = { ...inputs(pet), ...instead };
  let total = 0;
  for (let node of trees) {
    while (typeof node !== "number") {
      const [input, limit, left, right, before] = node;
      node = (Array.isArray(limit) ? limit.includes(values[input]) : values[input] <= limit) ? left : right;
      visit?.(input, mean(node) - before);
    }
    total += node;
  }
  return total;
}

/** What each input adds to the score, before it is turned into a probability. */
function parts(pet: Facts) {
  const out: Record<string, number> = {};
  score(pet, (input, change) => { out[input] = (out[input] ?? 0) + change; });
  return out;
}

/** Probability, from 0 to 1, that the pet still waits after 100 days. instead: inputs to replace, to try a change. */
export const risk = (pet: Facts, instead?: Record<string, number>) => 1 / (1 + Math.exp(-score(pet, undefined, instead)));

/** The same with other trees, which also read what the photo shows (see look.ts). */
export const riskWith = (trees: Node[], pet: Facts, more: Record<string, number>) => 1 / (1 + Math.exp(-score(pet, undefined, more, trees)));

const COATS = ["", "Black", "Brown", "Golden", "Yellow", "Cream", "Gray", "White"];
const SIZES = ["", "Small", "Medium", "Large", "Extra large"];
const FURS = ["", "Short", "Medium", "Long"];

const REASONS: [string[], (p: Facts) => string][] = [
  [["Age"], (p) => (p.age_months > 3 ? "No longer a baby" : "Very young")],
  [["Photos"], (p) => (p.photos === 0 ? "No photo" : "Few photos")],
  [["KnownWords"], () => "Short description"],
  [["named"], () => "No name yet"],
  [["Quantity"], () => "Several pets in one listing"],
  [["breed", "mixed_breed"], (p) => (p.mixed_breed || p.breed === MIXED ? "Mixed breed" : BREEDS[p.species][p.breed] ?? "Breed")],
  [["FurLength"], (p) => `${FURS[p.fur]} coat`],
  [["MaturitySize"], (p) => `${SIZES[p.size]} size`],
  [["Health"], (p) => (p.health === 1 ? "Healthy" : "Injured")],
  [["Vaccinated", "Dewormed", "Sterilized"], (p) => (p.sterilized === 1 ? "Already sterilised" : "Care not complete")],
  [["Fee"], (p) => (p.fee > 0 ? "Adoption fee" : "No fee")],
  [["has_video"], () => "No video"],
  [["Gender"], (p) => ["", "Male", "Female", "Mixed group"][p.gender]],
  [["Color1", "n_colors"], (p) => `${COATS[p.color]} coat color`],
];

/** The facts that raise this pet's risk the most. */
export function reasons(pet: Facts, most = 3): string[] {
  const p = parts(pet);
  return REASONS.map(([keys, label]) => ({ label: label(pet), weight: keys.reduce((s, k) => s + (p[k] ?? 0), 0) }))
    .filter((r) => r.weight > 0.08).sort((a, b) => b.weight - a.weight).slice(0, most).map((r) => r.label);
}

/** Changes a shelter can make to the listing, with the risk of similar listings. Best first. */
export function ideas(pet: Facts): { label: string; risk: number }[] {
  const now = risk(pet);
  const options: [string, boolean, Partial<Facts>, Record<string, number>?][] = [
    ["Add photos, up to five", pet.photos < 5, { photos: 5 }],
    ["Write about 40 more different words", realWords(pet.description) < 60, {}, { KnownWords: realWords(pet.description) + 40 }],
    ["Give a name", pet.name.trim().length < 2, { name: "Milo" }],
    ["Add a short video", !pet.has_video, { has_video: true }],
    ["Ask for no fee", pet.fee > 0, { fee: 0 }],
  ];
  return options.filter(([, possible]) => possible).map(([label, , change, instead]) => ({ label, risk: risk({ ...pet, ...change }, instead) }))
    .filter((i) => i.risk < now - 0.005).sort((a, b) => a.risk - b.risk);
}
