import { expect, test } from "vitest";
import cases from "../../shared/risk_cases.json";
import { ideas, reasons, risk } from "./risk";

test("same risk as the server", () => {
  for (const c of cases) expect(risk(c.pet)).toBeCloseTo(c.risk, 9);
});

test("every idea lowers the risk, best first", () => {
  const pet = { ...cases[0].pet, photos: 0, description: "", name: "" };
  const found = ideas(pet);
  expect(found.length).toBeGreaterThan(0);
  expect(found.every((i) => i.risk < risk(pet))).toBe(true);
  expect(found.map((i) => i.risk)).toEqual(found.map((i) => i.risk).sort((a, b) => a - b));
});

test("more photos or words never raise the risk", () => {
  for (const c of cases) {
    const pet = { ...c.pet, photos: 0, description: "" };
    for (let photos = 1; photos <= 30; photos++) expect(risk({ ...pet, photos })).toBeLessThanOrEqual(risk({ ...pet, photos: photos - 1 }) + 1e-9);
    expect(risk({ ...pet, description: "word ".repeat(80) })).toBeLessThanOrEqual(risk(pet) + 1e-9);
  }
});

test("reasons are short and limited", () => {
  for (const c of cases) expect(reasons(c.pet).length).toBeLessThanOrEqual(3);
});
