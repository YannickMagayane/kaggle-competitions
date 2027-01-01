import { type ChangeEvent, useState } from "react";
import { MOST_PHOTOS, shrink } from "./photo";

/** Small previews with a button to add photos, and one to remove each of them. */
export function PhotoPicker({ urls, name, onAdd, onRemove }: {
  urls: string[]; name: string; onAdd: (photos: Blob[]) => Promise<void> | void; onRemove: (url: string) => Promise<void> | void;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const room = MOST_PHOTOS - urls.length;

  async function run(action: () => Promise<void> | void) {
    setBusy(true);
    setError("");
    try { await action(); } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }
  function choose(event: ChangeEvent<HTMLInputElement>) {
    const files = [...(event.target.files ?? [])].slice(0, room);
    event.target.value = "";
    if (files.length) void run(async () => onAdd(await Promise.all(files.map(shrink))));
  }

  return (
    <div className="picker">
      <ul>
        {urls.map((url, i) => (
          <li key={url}><img src={url} alt={`${name}, photo ${i + 1}`} />
            <button type="button" disabled={busy} aria-label={`Remove photo ${i + 1}`} onClick={() => void run(() => onRemove(url))}>×</button></li>))}
        {room > 0 && <li><label className="add">{busy ? "Preparing…" : urls.length ? "Add more" : "Add photos"}
          <input type="file" accept="image/jpeg,image/png,image/webp" multiple disabled={busy} onChange={choose} /></label></li>}
      </ul>
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  );
}
