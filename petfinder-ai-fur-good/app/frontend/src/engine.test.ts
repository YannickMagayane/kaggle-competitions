// @ts-expect-error the types of Node are not installed: only this test uses it
import { createHash } from "node:crypto";
// @ts-expect-error the types of Node are not installed: only this test uses it
import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { ENGINE } from "./network";

test("the engine of the CDN is the one of the installed package", () => {
  const { version } = JSON.parse(readFileSync("node_modules/onnxruntime-web/package.json", "utf8"));
  const file = readFileSync("node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm");
  expect(ENGINE.address).toContain(`onnxruntime-web@${version}/`);
  expect(ENGINE.integrity).toBe("sha384-" + createHash("sha384").update(file).digest("base64"));
});
