/** Weights of the source pixels for each pixel of a resized line: bicubic, widened when the picture gets smaller, as Pillow does. */
function weights(from: number, to: number, first: number, count: number) {
  const scale = from / to, spread = Math.max(1, scale), a = -0.5;
  const curve = (x: number) => (x < 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * a : 0);
  return Array.from({ length: count }, (_, i) => {
    const center = (first + i + 0.5) * scale;
    const start = Math.max(0, Math.trunc(center - 2 * spread + 0.5)), end = Math.min(from, Math.trunc(center + 2 * spread + 0.5));
    const line = Array.from({ length: end - start }, (_, j) => curve(Math.abs(start + j + 0.5 - center) / spread));
    const sum = line.reduce((s, v) => s + v, 0);
    return { start, line: line.map((v) => v / sum) };
  });
}

/** The middle square of a picture, its shortest side brought to `side`. Takes RGBA, gives RGB. */
export function square(data: ArrayLike<number>, width: number, height: number, side: number): Uint8ClampedArray {
  const short = Math.min(width, height);
  const [w, h] = [width, height].map((v) => Math.max(side, Math.floor((v * side) / short)));
  const across = weights(width, w, Math.floor((w - side) / 2), side), down = weights(height, h, Math.floor((h - side) / 2), side);
  const lines = new Uint8ClampedArray(height * side * 3), out = new Uint8ClampedArray(side * side * 3);
  for (let y = 0; y < height; y++) for (let x = 0; x < side; x++) for (let c = 0; c < 3; c++) {
    const { start, line } = across[x];
    let sum = 0;
    for (let k = 0; k < line.length; k++) sum += line[k] * data[(y * width + start + k) * 4 + c];
    lines[(y * side + x) * 3 + c] = sum;
  }
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) for (let c = 0; c < 3; c++) {
    const { start, line } = down[y];
    let sum = 0;
    for (let k = 0; k < line.length; k++) sum += line[k] * lines[((start + k) * side + x) * 3 + c];
    out[(y * side + x) * 3 + c] = sum;
  }
  return out;
}
