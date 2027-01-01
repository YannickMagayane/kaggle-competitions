import { type FormEvent, useEffect, useState } from "react";
import { addPet, getSession, signIn, signOut } from "./api";
import { MyListings } from "./MyListings";
import { PetCard } from "./PetCard";
import { BREEDS, type Facts, ideas, MIXED, reasons, risk } from "./risk";

const START: Facts = { name: "", species: 1, age_months: 12, gender: 2, size: 2, fur: 1, color: 2, colors: 1, breed: 307, mixed_breed: false, vaccinated: 3,
  dewormed: 3, sterilized: 2, health: 1, quantity: 1, fee: 0, photos: 1, has_video: false, description: "" };
const YES_NO = ["Yes", "No", "Not sure"];
type Key = { [K in keyof Facts]: Facts[K] extends number ? K : never }[keyof Facts];
const CHOICES: [Key, string, string[]][] = [
  ["species", "Kind", ["Dog", "Cat"]], ["gender", "Sex", ["Male", "Female", "Group of both"]],
  ["size", "Adult size", ["Small", "Medium", "Large", "Extra large"]], ["fur", "Coat", ["Short", "Medium", "Long"]],
  ["color", "Main color", ["Black", "Brown", "Golden", "Yellow", "Cream", "Gray", "White"]], ["vaccinated", "Vaccinated", YES_NO],
  ["dewormed", "Dewormed", YES_NO], ["sterilized", "Sterilised", YES_NO], ["health", "Health", ["Healthy", "Minor injury", "Serious injury"]],
];
const NUMBERS: [Key, string, number, number][] = [["age_months", "Age in months", 0, 255], ["colors", "Number of colors", 1, 3],
  ["quantity", "Pets in this listing", 1, 20], ["fee", "Adoption fee, RM", 0, 3000], ["photos", "Photos", 0, 30]];
const percent = (v: number) => `${Math.round(v * 100)} %`;

/** Signs a shelter in, then adds the described pet to the home page. */
function Publish({ pet }: { pet: Facts }) {
  const [shelter, setShelter] = useState<string | null>(null);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { getSession().then((s) => setShelter(s.shelter), () => undefined); }, []);

  async function run(action: () => Promise<string>) {
    setBusy(true);
    setMessage(null);
    try { setMessage({ ok: true, text: await action() }); } catch (e) { setMessage({ ok: false, text: (e as Error).message }); }
    setBusy(false);
  }
  const submit = (action: (form: FormData) => Promise<string>) => (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    void run(() => action(form));
  };

  return (<>
    {shelter !== null && <MyListings key={shelter} />}
    <section className="panel stack">
      <h2>{shelter ? "Publish this pet" : "Shelter account"}</h2>
      {shelter === null ? (
        <form key="sign-in" className="stack" onSubmit={submit(async (f) => {
          const s = await signIn(String(f.get("username")), String(f.get("password")));
          setShelter(s.shelter);
          return s.shelter ? `Signed in as ${s.shelter}.` : "This account has no shelter.";
        })}>
          <p>An account lets a shelter add real pets to the home page. It keeps fake listings out.</p>
          <label className="field">Account name<input name="username" required autoComplete="username" /></label>
          <label className="field">Password<input name="password" type="password" required autoComplete="current-password" /></label>
          <button className="primary" disabled={busy}>Sign in</button>
        </form>
      ) : (
        <form key="publish" className="stack" onSubmit={submit(async (f) => {
          const saved = await addPet({ ...pet, need: String(f.get("need")), goal: Number(f.get("goal")) });
          return `${saved.name} is now on the home page.`;
        })}>
          <p>Signed in as {shelter}.</p>
          <label className="field">What the money pays for<input name="need" required maxLength={80} placeholder="Food for a month" /></label>
          <label className="field">Goal, RM<input name="goal" type="number" required min={10} max={5000} defaultValue={120} /></label>
          <div className="row"><button className="primary" disabled={busy}>{busy ? "Publishing…" : "Publish pet"}</button>
            <button type="button" className="quiet" onClick={() => run(async () => { await signOut(); setShelter(null); return "Signed out."; })}>Sign out</button></div>
        </form>
      )}
      <div aria-live="polite">{message && <p className={message.ok ? "ok" : "error"}>{message.text}</p>}</div>
    </section>
  </>);
}

/** Page for shelters: the estimate runs here, in the browser. */
export function ShelterSpace() {
  const [pet, setPet] = useState(START);
  const set = <K extends keyof Facts>(key: K, value: Facts[K]) => setPet((old) => ({ ...old, [key]: value }));
  // A dog breed makes no sense for a cat: changing the kind goes back to the most common breed.
  const choose = (key: Key, value: number) => setPet((old) => ({ ...old, [key]: value, ...(key === "species" && { breed: value === 1 ? 307 : 266 }) }));
  const choice = ([key, label, options]: (typeof CHOICES)[number]) => (
    <label className="field" key={key}>{label}
      <select value={pet[key]} onChange={(e) => choose(key, Number(e.target.value))}>{options.map((o, i) => <option key={o} value={i + 1}>{o}</option>)}</select>
    </label>);
  const [publishing, setPublishing] = useState(false);
  const now = risk(pet);
  const why = reasons(pet);
  const tips = ideas(pet);

  return (
    <main>
      <section className="hero small">
        <h1>Will this pet wait long?</h1>
        <p>Describe a pet. The estimate updates as you type, on your own device: nothing is sent. No account needed.</p>
      </section>
      <div className="live" aria-hidden="true"><span>Risk now</span><div className="scale"><i style={{ left: `${now * 100}%` }} /></div><strong>{percent(now)}</strong></div>
      <div className="split">
        <section className="panel" aria-label="The pet">
          <label className="field wide">Name<input value={pet.name} maxLength={40} onChange={(e) => set("name", e.target.value)} /></label>
          <div className="fields">
            {choice(CHOICES[0])}
            <label className="field">Breed
              <select value={pet.breed} onChange={(e) => set("breed", Number(e.target.value))}>
                {Object.entries(BREEDS[pet.species]).sort((a, b) => a[1].localeCompare(b[1])).map(([id, name]) => <option key={id} value={id}>{name}</option>)}
                <option value={0}>Other breed</option>
              </select>
            </label>
            {CHOICES.slice(1).map(choice)}
            {NUMBERS.map(([key, label, min, max]) => (
              <label className="field" key={key}>{label}
                <input type="number" min={min} max={max} value={pet[key]}
                  onChange={(e) => set(key, Math.min(max, Math.max(min, Math.round(Number(e.target.value) || 0))))} />
              </label>))}
          </div>
          {pet.breed !== MIXED && <label className="check"><input type="checkbox" checked={pet.mixed_breed} onChange={(e) => set("mixed_breed", e.target.checked)} />Mixed with another breed</label>}
          <label className="check"><input type="checkbox" checked={pet.has_video} onChange={(e) => set("has_video", e.target.checked)} />The listing has a video</label>
          <label className="field wide">Description<textarea rows={5} maxLength={3000} value={pet.description} onChange={(e) => set("description", e.target.value)} /></label>
        </section>
        <div className="stack side">
          <section className="panel result" aria-live="polite">
            <h2>Risk of waiting over 100 days</h2>
            <p className="big">{percent(now)}</p>
            <div className="scale"><i style={{ left: `${now * 100}%` }} /><b style={{ left: "28%" }}>average 28 %</b></div>
            {why.length > 0 && <><h3>What raises it</h3><ul className="tags">{why.map((r) => <li key={r}>{r}</li>)}</ul></>}
            <h3>What could help</h3>
            {tips.length ? <ul className="tips">{tips.map((t) => <li key={t.label}><span>{t.label}</span><strong>{percent(t.risk)}</strong></li>)}</ul>
              : <p>The listing is already complete.</p>}
            <small>Based on similar past listings. It shows a link, not a promise.</small>
          </section>
          <section className="stack">
            <h2>What sponsors will see</h2>
            <PetCard pet={{ ...pet, id: 0, need: "Food for a month", goal: 120, raised: 0, adopted: false, risk: now, shelter: "", city: "Your city" }} />
          </section>
          {publishing ? <Publish pet={pet} /> : <button onClick={() => setPublishing(true)}>I have a shelter account: publish or write news</button>}
        </div>
      </div>
    </main>
  );
}
