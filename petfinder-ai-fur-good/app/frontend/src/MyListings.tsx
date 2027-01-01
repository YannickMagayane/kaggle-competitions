import { type FormEvent, useEffect, useState } from "react";
import { addNews, addPhoto, getListings, type Listing, removePhoto, setAdopted } from "./api";
import { PhotoPicker } from "./PhotoPicker";

/** For a signed-in shelter: writes news and says when a pet has found a home. */
export function MyListings() {
  const [pets, setPets] = useState<Listing[]>([]);
  const [chosen, setChosen] = useState(0);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const fail = (e: unknown) => setMessage({ ok: false, text: (e as Error).message });
  useEffect(() => { getListings().then((list) => { setPets(list); setChosen(list[0]?.id ?? 0); }, fail); }, []);
  const pet = pets.find((p) => p.id === chosen);
  if (!pet) return message ? <p className="error">{message.text}</p> : null;

  async function run(action: () => Promise<string>) {
    setBusy(true);
    setMessage(null);
    try { setMessage({ ok: true, text: await action() }); } catch (e) { fail(e); }
    setBusy(false);
  }
  function write(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = event.currentTarget;
    void run(async () => {
      await addNews(pet!.id, String(new FormData(form).get("text")));
      form.reset();
      return `The sponsors of ${pet!.name} can read it now.`;
    });
  }
  const toggle = () => run(async () => {
    await setAdopted(pet.id, !pet.adopted);
    setPets((old) => old.map((p) => (p.id === pet.id ? { ...p, adopted: !p.adopted } : p)));
    return pet.adopted ? `${pet.name} is waiting again.` : `${pet.name} has found a home. Sponsors will see another pet to help.`;
  });

  const pictures = (change: (old: string[]) => string[]) => setPets((old) => old.map((p) => (p.id === pet.id ? { ...p, pictures: change(p.pictures) } : p)));

  return (
    <section className="panel stack">
      <h2>Your pets</h2>
      <label className="field">Pet<select value={chosen} onChange={(e) => { setChosen(Number(e.target.value)); setMessage(null); }}>
        {pets.map((p) => <option key={p.id} value={p.id}>{p.name}{p.adopted ? " (adopted)" : ""}</option>)}</select></label>
      <div className="stack tight"><p>Photos of {pet.name}. <a href={`/p/${pet.id}/`}>See its page</a></p>
        <PhotoPicker key={pet.id} urls={pet.pictures} name={pet.name}
          onAdd={async (photos) => { for (const photo of photos) { const { url } = await addPhoto(pet.id, photo); pictures((old) => [...old, url]); } }}
          onRemove={async (url) => { await removePhoto(url); pictures((old) => old.filter((u) => u !== url)); }} /></div>
      <form className="stack" onSubmit={write}>
        <label className="field">News for its sponsors<textarea name="text" required maxLength={500} rows={3} placeholder="Ate well this week and met a family." /></label>
        <div className="row"><button className="primary" disabled={busy}>Send the news</button>
          <button type="button" disabled={busy} onClick={() => void toggle()}>{pet.adopted ? "Back to waiting" : "Mark as adopted"}</button></div>
      </form>
      <div aria-live="polite">{message && <p className={message.ok ? "ok" : "error"}>{message.text}</p>}</div>
    </section>
  );
}
