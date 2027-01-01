import { expect, test } from "vitest";
import { amounts, goalReached } from "./goal";

test("the goal is reached at the exact amount, and never in an empty preview", () => {
  expect([249, 250, 350].map((raised) => goalReached({ raised, goal: 250 }))).toEqual([false, true, true]);
  expect(goalReached({ raised: 0, goal: 0 })).toBe(false);
});

test("never offers more than what is missing", () => {
  const left = (n: number) => amounts({ raised: 250 - n, goal: 250 });
  expect(left(250)).toEqual([10, 25, 50]);
  expect(left(50)).toEqual([10, 25, 50]);
  expect(left(30)).toEqual([10, 25, 30]);
  expect(left(10)).toEqual([10]);
  expect(left(2)).toEqual([5]);
});
