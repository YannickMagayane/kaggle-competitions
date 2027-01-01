// Looks at a photo on the shelter's own device: nothing is sent. Same steps as kernel_risk/risk.py in the Kaggle notebook.
import { Tensor } from "onnxruntime-web/wasm";
import model from "../../shared/photo_model.json";
import { openNetwork } from "./network";
import { type Facts, type Node, riskWith } from "./risk";
import { square } from "./square";

const MEAN = [0.48145466, 0.4578275, 0.40821073], STD = [0.26862954, 0.26130258, 0.27577711], SIDE = 224;
const TREES = model.trees as unknown as Node[];

const open = (onPart: (share: number) => void) => openNetwork(model.network, 89_117_001, onPart);

async function pixels(photo: Blob) {
  const image = await createImageBitmap(photo);
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  const pen = canvas.getContext("2d", { willReadFrequently: true })!;
  pen.drawImage(image, 0, 0);
  image.close();
  return pen.getImageData(0, 0, canvas.width, canvas.height);
}

/** What a photo shows, as the 24 numbers that the trees use. */
export async function look(photo: Blob, onPart: (share: number) => void): Promise<number[]> {
  const session = await open(onPart);
  const { data, width, height } = await pixels(photo);
  const colors = square(data, width, height, SIDE);
  const input = Float32Array.from({ length: 3 * SIDE * SIDE }, (_, i) => {
    const channel = Math.floor(i / (SIDE * SIDE));
    return (colors[(i % (SIDE * SIDE)) * 3 + channel] / 255 - MEAN[channel]) / STD[channel];
  });
  const out = await session.run({ [session.inputNames[0]]: new Tensor("float32", input, [1, 3, SIDE, SIDE]) });
  const vector = out.image_embeds.data as Float32Array;
  const length = Math.hypot(...vector);
  return model.axes.map((axis) => axis.reduce((sum, weight, i) => sum + weight * (vector[i] / length - model.mean[i]), 0));
}

/** Risk of the pet when this photo comes first in its listing. */
export const riskWithPhoto = (pet: Facts, seen: number[]) => riskWith(TREES, pet, Object.fromEntries(seen.map((v, i) => [`small_${i}`, v])));
