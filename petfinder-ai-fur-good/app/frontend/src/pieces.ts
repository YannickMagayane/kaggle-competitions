// Cuts a text into the pieces of words that the text network knows (BERT's WordPiece, small letters).
import list from "./words.txt?raw";

const IDS = new Map(list.split("\n").map((piece, id) => [piece, id]));
const START = IDS.get("[CLS]")!, END = IDS.get("[SEP]")!, UNKNOWN = IDS.get("[UNK]")!;
const MOST = 128;

export function pieces(text: string): number[] {
  const words = text.toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "").replace(/[\p{P}$+<=>^`|~\p{Script=Han}]/gu, " $& ").split(/\s+/).filter(Boolean);
  const ids = [START];
  for (const word of words) {
    const found: number[] = [];
    for (let from = 0; from < word.length;) {
      let to = word.length;
      const piece = () => (from ? "##" : "") + word.slice(from, to);
      while (to > from && !IDS.has(piece())) to--;
      if (to === from) { found.length = 0; break; }
      found.push(IDS.get(piece())!);
      from = to;
    }
    ids.push(...(found.length ? found : [UNKNOWN]));
  }
  return [...ids.slice(0, MOST - 1), END];
}
