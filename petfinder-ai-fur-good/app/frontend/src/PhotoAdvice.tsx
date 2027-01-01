import { useEffect, useRef, useState } from "react";
import type { Facts } from "./risk";

type Photo = { url: string; photo: Blob };
const CLEAR = 0.05; // two devices can differ by a few points on the same photo: a smaller gap says nothing
const percent = (v: number) => `${Math.round(v * 100)} %`;

/** Looks at the chosen photos on this device, and says which one should come first. */
export function PhotoAdvice({ pet, photos, onFirst }: { pet: Facts; photos: Photo[]; onFirst: (url: string) => void }) {
  const [seen, setSeen] = useState<Record<string, number[]>>({});
  const [tools, setTools] = useState<typeof import("./look") | null>(null);
  const [step, setStep] = useState("");
  const [error, setError] = useState("");
  const on = useRef(true);
  useEffect(() => { on.current = true; return () => { on.current = false; }; }, []);

  async function analyse() {
    setError("");
    setStep("Loading the photo model…");
    try {
      const look = await import("./look");
      if (on.current) setTools(look);
      for (const [i, { url, photo }] of photos.entries()) {
        if (seen[url]) continue;
        const values = await look.look(photo, (share) => on.current && setStep(share < 1 ? `Loading the photo model, ${percent(share)}` : "Starting, a few seconds…"));
        if (!on.current) return;
        setStep(`Photo ${i + 1} of ${photos.length} read`);
        setSeen((old) => ({ ...old, [url]: values }));
      }
    } catch (e) { if (on.current) setError((e as Error).message); }
    if (on.current) setStep("");
  }

  const risks = tools ? photos.filter((p) => seen[p.url]).map((p) => ({ url: p.url, n: photos.indexOf(p) + 1, risk: tools.riskWithPhoto(pet, seen[p.url]) })) : [];
  const waiting = photos.some((p) => !seen[p.url]);
  const best = risks.reduce<(typeof risks)[number] | null>((a, b) => (a && a.risk <= b.risk ? a : b), null);
  const useful = best && best.n > 1 && risks[0].risk - best.risk >= CLEAR;

  return (
    <div className="advice" aria-live="polite">
      {risks.length > 0 && <>
        <p><strong>Risk with each photo first</strong></p>
        <ul>{risks.map((r) => (
          <li key={r.url}><img src={r.url} alt="" /><span>Photo {r.n}</span><strong>{percent(r.risk)}</strong></li>))}</ul>
        {!waiting && (useful
          ? <p>Listings that open with a picture like photo {best.n} waited less. <button type="button" onClick={() => onFirst(best.url)}>Put photo {best.n} first</button></p>
          : <p>{photos.length > 1 ? "Your first photo is a good choice." : "Add another photo to compare them."}</p>)}
      </>}
      {waiting && <button type="button" disabled={step !== ""} onClick={() => void analyse()}>{step || (risks.length ? "Look at the new photos" : "Look at my photos")}</button>}
      {error && <p className="error">{error}</p>}
      {waiting && !risks.length && !step && <small>The model runs on your device: your photos are not sent. First use loads 89 MB.</small>}
    </div>
  );
}
