// Loads a small public network and runs it on the visitor's own device. Nothing that the visitor types or chooses is sent.
import { env, InferenceSession } from "onnxruntime-web/wasm";
import wasm from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";

type OnPart = (share: number) => void;

/** The network's file, kept by the browser after the first time. onPart gets the share already received. */
async function download(address: string, size: number, onPart: OnPart): Promise<ArrayBuffer> {
  const shelf = await caches.open("photo-network").catch(() => null); // not available in some private windows
  const kept = await shelf?.match(address);
  if (kept) return kept.arrayBuffer();
  const answer = await fetch(address);
  if (!answer.ok || !answer.body) throw new Error();
  const parts: Uint8Array<ArrayBuffer>[] = [];
  let received = 0;
  for (const reader = answer.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    onPart(Math.min(1, (received += value.length) / size));
  }
  const file = new Blob(parts);
  await shelf?.put(address, new Response(file)).catch(() => undefined); // no room left: it will be downloaded again
  return file.arrayBuffer();
}

const ready = new Map<string, Promise<InferenceSession>>();

/** network: repository, file and fixed version on Hugging Face. */
export function openNetwork([repository, file, version]: string[], size: number, onPart: OnPart): Promise<InferenceSession> {
  const address = `https://huggingface.co/${repository}/resolve/${version}/${file}`;
  env.wasm.numThreads = 1;
  env.wasm.wasmPaths = { wasm };
  let session = ready.get(address);
  if (!session) {
    session = download(address, size, onPart).then((data) => InferenceSession.create(data)).catch(() => {
      ready.delete(address); // the next click tries again
      throw new Error("The model could not be loaded. Check your connection, then try again.");
    });
    ready.set(address, session);
  }
  return session;
}
