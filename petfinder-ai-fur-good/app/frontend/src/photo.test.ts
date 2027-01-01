import { expect, test } from "vitest";
import { fit } from "./photo";

test("photos keep their shape and are never enlarged", () => {
  expect(fit(3000, 2000)).toEqual([1200, 800]);
  expect(fit(2000, 4000)).toEqual([600, 1200]);
  expect(fit(640, 480)).toEqual([640, 480]);
  expect(fit(90000, 10)).toEqual([1200, 1]);
});
