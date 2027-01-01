// Loads a small public network and runs it on the visitor's own device. Nothing that the visitor types or chooses is sent.
import { env, InferenceSession } from "onnxruntime-web/wasm";

// The engine that runs the networks comes from a public CDN, which is much faster than our small server. The browser refuses
// any file that differs from the one of the npm package. After an update of onnxruntime-web, `engine.test.ts` asks for new values.
export const ENGINE = {
  address: "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm",
  integrity: "sha384-bQJgW/bZhNOlc9KU45Zu0dyd0EFfNpkOZjfHyH/90dkZQSBBGkFTsAJaabSyYA4Z",
};

type OnPart = (share: number) => void;

/** The network's file, kept by the browser after the first time. onPart gets the share already received. */
async function download(address: string, size: number, onPart: OnPart, integrity = ""): Promise<ArrayBuffer> {
  const shelf = await caches.open("photo-network").catch(() => null); // not available in some private windows
  const kept = await shelf?.match(address);
  if (kept) return kept.arrayBuffer();
  const answer = await fetch(address, { integrity });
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

let engine: Promise<void> | undefined;

/** Gets the engine once. */
function openEngine(): Promise<void> {
  env.wasm.numThreads = 1;
  engine ??= download(ENGINE.address, 1, () => undefined, ENGINE.integrity).then((file) => { env.wasm.wasmBinary = file; });
  engine.catch(() => { engine = undefined; }); // the next click tries again
  return engine;
}

const ready = new Map<string, Promise<InferenceSession>>();

/** network: repository, file and fixed version on Hugging Face. */
export function openNetwork([repository, file, version]: string[], size: number, onPart: OnPart): Promise<InferenceSession> {
  const address = `https://huggingface.co/${repository}/resolve/${version}/${file}`;
  let session = ready.get(address);
  if (!session) {
    session = Promise.all([download(address, size, onPart), openEngine()]).then(([data]) => InferenceSession.create(data)).catch(() => {
      ready.delete(address); // the next click tries again
      throw new Error("The model could not be loaded. Check your connection, then try again.");
    });
    ready.set(address, session);
  }
  return session;
}
