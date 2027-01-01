// Photos are made smaller on the shelter's own device: quicker to send, and the server never gets the original.
export const MOST_PHOTOS = 5;
const SIDE = 1200;

/** Size of a picture once its longest side is at most SIDE. Never enlarged. */
export function fit(width: number, height: number): [number, number] {
  const ratio = Math.min(1, SIDE / Math.max(width, height));
  return [Math.max(1, Math.round(width * ratio)), Math.max(1, Math.round(height * ratio))];
}

/** The photo as a small JPEG. */
export async function shrink(file: Blob): Promise<Blob> {
  const image = await createImageBitmap(file).catch(() => { throw new Error("This file is not a photo that we can read. Use JPEG, PNG or WebP."); });
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = fit(image.width, image.height);
  const pen = canvas.getContext("2d")!;
  pen.fillStyle = "#fff"; // behind transparent pictures
  pen.fillRect(0, 0, canvas.width, canvas.height);
  pen.drawImage(image, 0, 0, canvas.width, canvas.height);
  image.close();
  return new Promise((done, fail) => canvas.toBlob((b) => (b ? done(b) : fail(new Error("This photo could not be prepared. Try another one."))), "image/jpeg", 0.85));
}
