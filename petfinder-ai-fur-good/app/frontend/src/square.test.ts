import { expect, test } from "vitest";
import cases from "./square.cases.json";
import { square } from "./square";

test("photos are resized as in the notebook (Pillow, bicubic)", () => {
  for (const { width, height, side, rgb, square: wanted } of cases) {
    const rgba = Array.from({ length: width * height * 4 }, (_, i) => (i % 4 === 3 ? 255 : rgb[Math.floor(i / 4) * 3 + (i % 4)]));
    const got = square(rgba, width, height, side);
    expect(Math.max(...wanted.map((v, i) => Math.abs(v - got[i])))).toBeLessThanOrEqual(1);
  }
});
