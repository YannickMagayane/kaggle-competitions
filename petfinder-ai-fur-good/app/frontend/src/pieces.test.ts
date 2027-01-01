import { expect, test } from "vitest";
import { pieces } from "./pieces";
import cases from "./read.cases.json";

test("texts are cut as in the training of the text model", () => {
  for (const { text, ids } of cases) expect(pieces(text), text).toEqual(ids);
});
