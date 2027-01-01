import { expect, test } from "vitest";
import { keysIn } from "./mine";

const [a, b] = ["3f2b8c1e-0000-4000-8000-00000000000a", "3f2b8c1e-0000-4000-8000-00000000000b"];

test("finds keys in a link and drops repeats and anything else", () => {
  expect(keysIn(`#/my/${a},${b.toUpperCase()},${a},<script>`)).toEqual([a, b]);
  expect(keysIn("#/my")).toEqual([]);
});

test("keeps the twenty newest keys", () => {
  const many = Array.from({ length: 25 }, (_, i) => a.slice(0, -2) + String(i).padStart(2, "0"));
  expect(keysIn(many.join(" "))).toEqual(many.slice(0, 20));
});
