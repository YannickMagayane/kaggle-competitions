import { type FormEvent, useEffect, useState } from "react";
import { dropPhoto, getOverview, getSession, getShelterPets, type ManagedPet, type ManagedShelter, type Overview, setActive, signIn, signOut } from "./api";

/** The pets of one shelter, with their photos. */
function Pets({ shelter, onError }: { shelter: ManagedShelter; onError: (e: unknown) => void }) {
  const [pets, setPets] = useState<ManagedPet[] | null>(null);
  useEffect(() => { getShelterPets(shelter.id).then(setPets, onError); }, [shelter.id]);
  async function drop(pet: ManagedPet, url: string) {
    if (!confirm(`Remove this photo of ${pet.name}? It cannot be brought back.`)) return;
    try {
      await dropPhoto(url);
      setPets((old) => old!.map((p) => (p.id === pet.id ? { ...p, pictures: p.pictures.filter((u) => u !== url) } : p)));
    } catch (e) { onError(e); }
  }
  if (!pets) return <p>Loading…</p>;
  if (!pets.length) return <p>No pet yet.</p>;
  return (
    <ul className="managed">{pets.map((p) => (
      <li key={p.id}>
        <a href={`/p/${p.id}/`}>{p.name}</a><span>{p.adopted ? "Adopted" : `Risk ${Math.round(p.risk * 100)} %`}</span><span>RM {p.raised} of {p.goal}</span>
        {p.pictures.length > 0 && <div className="picker"><ul>{p.pictures.map((url, i) => (
          <li key={url}><img src={url} alt={`${p.name}, photo ${i + 1}`} loading="lazy" />
            <button type="button" aria-label={`Remove photo ${i + 1} of ${p.name}`} onClick={() => void drop(p, url)}>×</button></li>))}</ul></div>}
      </li>))}
    </ul>
  );
}

/** Page of the site's managers. No link leads here, and the server answers only to staff accounts. */
export function Manage() {
  const [manager, setManager] = useState<boolean | null>(null);
  const [data, setData] = useState<Overview | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [seen, setSeen] = useState(new Set<number>()); // shelters opened once: their pets are loaded
  const fail = (e: unknown) => setError((e as Error).message);
  useEffect(() => { getSession().then((s) => setManager(s.manager), fail); }, []);
  useEffect(() => { if (manager) getOverview().then(setData, fail); }, [manager]);

  async function enter(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      const s = await signIn(String(form.get("username")), String(form.get("password")));
      setManager(s.manager);
      if (!s.manager) setError("This account cannot manage the site.");
    } catch (e) { fail(e); }
    setBusy(false);
  }
  async function toggle(shelter: ManagedShelter) {
    if (shelter.active && !confirm(`Suspend ${shelter.name}? Its pets disappear from the site and it cannot publish until you restore it.`)) return;
    setError("");
    try {
      const saved = await setActive(shelter.id, !shelter.active);
      setData((old) => old && { ...old, shelters: old.shelters.map((s) => (s.id === saved.id ? saved : s)) });
    } catch (e) { fail(e); }
  }
  const leave = () => signOut().then(() => { setManager(false); setData(null); }, fail);

  return (
    <main className="manage">
      <section className="hero small"><h1>Manage the site</h1>{manager && <button onClick={() => void leave()}>Sign out</button>}</section>
      <div aria-live="polite">{error && <p className="error">{error}</p>}</div>
      {manager === false && (
        <form className="panel stack gate" onSubmit={enter}>
          <label className="field">Email or account name<input name="username" required autoCapitalize="none" autoComplete="username" /></label>
          <label className="field">Password<input name="password" type="password" required autoComplete="current-password" /></label>
          <button className="primary" disabled={busy}>Sign in</button>
        </form>)}
      {manager && !data && !error && <p>Loading…</p>}
      {data && <>
        <dl className="totals">{([["Shelters", data.shelters.length], ["Pets", data.pets], ["Adopted", data.adopted], ["Photos", data.photos], ["Gifts", data.gifts], ["Raised, simulated", `RM ${data.raised}`]] as const)
          .map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
        <ul className="shelters">{data.shelters.map((s) => (
          <li key={s.id} className="panel">
            <span className={`initial tone${s.id % 4}`} aria-hidden="true">{s.name.trim()[0]?.toUpperCase()}</span>
            <div className="who"><h2>{s.name}</h2><p>{s.city}, {s.pets} {s.pets === 1 ? "pet" : "pets"}</p><p className="soft">{s.account}, since {new Date(s.created).toLocaleDateString("en", { dateStyle: "medium" })}</p></div>
            <p className={s.active ? "state" : "state off"}>{s.active ? "Active" : "Suspended"}</p>
            <button className={s.active ? "" : "primary"} onClick={() => void toggle(s)}>{s.active ? "Suspend" : "Restore"}</button>
            <details onToggle={(e) => { if (e.currentTarget.open) setSeen((old) => new Set(old).add(s.id)); }}><summary>Pets and photos</summary>{seen.has(s.id) && <Pets shelter={s} onError={fail} />}</details>
          </li>))}</ul></>}
    </main>
  );
}
