import { type FormEvent, useEffect, useState } from "react";
import { addPet, addPhoto, getSession, register, type Session, signIn, signOut } from "./api";
import { LiveRisk, useLastChange } from "./LiveRisk";
import { MyListings } from "./MyListings";
import { PetCard } from "./PetCard";
import { TextAdvice } from "./TextAdvice";
import { MOST_PHOTOS } from "./photo";
import { PhotoAdvice } from "./PhotoAdvice";
import { PhotoPicker } from "./PhotoPicker";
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
  ["quantity", "Pets in this listing", 1, 20], ["fee", "Adoption fee, RM", 0, 3000], ["photos", "Number of photos", 0, 30]];
const percent = (v: number) => `${Math.round(v * 100)} %`;

/** A photo chosen on this device, not sent yet. */
type Chosen = { url: string; photo: Blob };

/** Signs a shelter in or up, then adds the described pet with its photos. */
function Publish({ pet, chosen, onPublished }: { pet: Facts; chosen: Chosen[]; onPublished: () => void }) {
  const [session, setSession] = useState<Session | null>(null);
  const [joining, setJoining] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string; link?: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const [published, setPublished] = useState(0);
  useEffect(() => { getSession().then(setSession, () => undefined); }, []);
  const shelter = session?.shelter;

  async function run(action: () => Promise<{ text: string; link?: number }>) {
    setBusy(true);
    setMessage(null);
    try { setMessage({ ok: true, ...(await action()) }); } catch (e) { setMessage({ ok: false, text: (e as Error).message }); }
    setBusy(false);
  }
  const submit = (action: (field: (name: string) => string) => Promise<{ text: string; link?: number }>) => (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    void run(() => action((name) => String(form.get(name) ?? "")));
  };
  const enter = submit(async (field) => {
    if (joining && field("password") !== field("again")) throw new Error("The two passwords are not the same.");
    const s = joining
      ? await register({ email: field("username"), password: field("password"), shelter: field("shelter"), city: field("city"), website: field("website") })
      : await signIn(field("username"), field("password"));
    setSession(s);
    return { text: s.shelter ? `Welcome, ${s.shelter}.` : "This account has no shelter." };
  });
  const publish = submit(async (field) => {
    const saved = await addPet({ ...pet, photos: chosen.length || pet.photos, need: field("need"), goal: Number(field("goal")) });
    let sent = 0;
    try { for (const { photo } of chosen) { await addPhoto(saved.id, photo); sent++; } } catch { /* the pet is saved: say below what is missing */ }
    setPublished((n) => n + 1);
    onPublished();
    const missing = chosen.length - sent;
    return { link: saved.id, text: `${saved.name} ${session?.active ? "is now on the home page" : "is saved"}.`
      + (missing ? ` ${missing} of ${chosen.length} photos could not be sent. Add them again under "Your pets".` : "") };
  });

  return (<>
    {shelter && <MyListings key={`${shelter}-${published}`} />}
    <section className="panel stack">
      <h2>{shelter ? "Publish this pet" : joining ? "Create a shelter account" : "Shelter account"}</h2>
      {!shelter ? (<>
        <div className="choices" role="group" aria-label="Account">
          <button type="button" aria-pressed={!joining} onClick={() => { setJoining(false); setMessage(null); }}>Sign in</button>
          <button type="button" aria-pressed={joining} onClick={() => { setJoining(true); setMessage(null); }}>Create an account</button></div>
        <form key={joining ? "join" : "sign-in"} className="stack" onSubmit={enter}>
          {joining && <>
            <p>It is free. Your pets appear on the home page as soon as you publish them.</p>
            <label className="field">Name of the shelter<input name="shelter" required minLength={2} maxLength={80} autoComplete="organization" /></label>
            <label className="field">City<input name="city" required minLength={2} maxLength={60} autoComplete="address-level2" /></label>
            <input className="trap" name="website" tabIndex={-1} autoComplete="off" aria-hidden="true" /></>}
          <label className="field">Email<input name="username" type={joining ? "email" : "text"} inputMode="email" required maxLength={150} autoCapitalize="none" autoComplete="username" />
            {joining && <small>You sign in with it. Only our team sees it.</small>}</label>
          <label className="field">{joining ? "Password, 8 characters or more" : "Password"}
            <input name="password" type="password" required minLength={joining ? 8 : undefined} maxLength={128} autoComplete={joining ? "new-password" : "current-password"} /></label>
          {joining && <label className="field">Confirm the password<input name="again" type="password" required maxLength={128} autoComplete="new-password" /></label>}
          <button className="primary" disabled={busy}>{busy ? "One moment…" : joining ? "Create the account" : "Sign in"}</button>
        </form></>
      ) : (
        <form key="publish" className="stack" onSubmit={publish}>
          <p>Signed in as {shelter}.</p>
          {!session.active && <p className="notice">Your shelter is suspended. Visitors do not see your pets, and you cannot publish for now.</p>}
          <label className="field">What the money pays for<input name="need" required maxLength={80} placeholder="Food for a month" /></label>
          <label className="field">Goal, RM<input name="goal" type="number" required min={10} max={5000} defaultValue={120} /></label>
          <div className="row"><button className="primary" disabled={busy || !session.active}>{busy ? "Publishing…" : "Publish pet"}</button>
            <button type="button" className="quiet" onClick={() => run(async () => { setSession(await signOut()); return { text: "Signed out." }; })}>Sign out</button></div>
        </form>
      )}
      <div aria-live="polite">{message && <p className={message.ok ? "ok" : "error"}>{message.text}{message.link && <> <a href={`/p/${message.link}/`}>See its page</a></>}</p>}</div>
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
  const [chosen, setChosen] = useState<Chosen[]>([]);
  // Real photos set the number that the model uses.
  function choosePhotos(next: Chosen[]) {
    setChosen(next);
    set("photos", next.length);
  }
  const forget = (gone: Chosen[]) => gone.forEach((c) => URL.revokeObjectURL(c.url));
  const last = useLastChange(pet);
  const now = risk(pet);
  const why = reasons(pet);
  const tips = ideas(pet);

  return (
    <main>
      <section className="hero small">
        <h1>Will this pet wait long?</h1>
        <p>Describe a pet. The estimate updates as you type, on your own device: nothing is sent. No account needed.</p>
      </section>
      <LiveRisk pet={pet} last={last} short />
      <div className="split">
        <section className="panel" aria-label="The pet">
          <label className="field wide">Name<input value={pet.name} maxLength={40} onChange={(e) => set("name", e.target.value)} /></label>
          <label className="field wide">Description<textarea rows={4} maxLength={3000} value={pet.description} onChange={(e) => set("description", e.target.value)} /></label>
          <div className="field wide"><TextAdvice text={pet.description} /></div>
          <div className="field wide">Photos<PhotoPicker urls={chosen.map((c) => c.url)} name={pet.name.trim() || "Your pet"}
            onAdd={(photos) => choosePhotos([...chosen, ...photos.map((photo) => ({ photo, url: URL.createObjectURL(photo) }))].slice(0, MOST_PHOTOS))}
            onRemove={(url) => { forget(chosen.filter((c) => c.url === url)); choosePhotos(chosen.filter((c) => c.url !== url)); }} />
            {chosen.length > 0 && <PhotoAdvice pet={pet} photos={chosen}
              onFirst={(url) => setChosen([...chosen.filter((c) => c.url === url), ...chosen.filter((c) => c.url !== url)])} />}</div>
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
                <input type="number" min={min} max={max} value={pet[key]} disabled={key === "photos" && chosen.length > 0}
                  onChange={(e) => set(key, Math.min(max, Math.max(min, Math.round(Number(e.target.value) || 0))))} />
              </label>))}
          </div>
          {pet.breed !== MIXED && <label className="check"><input type="checkbox" checked={pet.mixed_breed} onChange={(e) => set("mixed_breed", e.target.checked)} />Mixed with another breed</label>}
          <label className="check"><input type="checkbox" checked={pet.has_video} onChange={(e) => set("has_video", e.target.checked)} />The listing has a video</label>
        </section>
        <div className="stack side">
          <section className="panel result" aria-live="polite">
            <h2>Risk of waiting over 100 days</h2>
            <LiveRisk pet={pet} last={last} />
            {why.length > 0 && <><h3>What raises it</h3><ul className="tags">{why.map((r) => <li key={r}>{r}</li>)}</ul></>}
            <h3>What could help</h3>
            {tips.length ? <ul className="tips">{tips.map((t) => <li key={t.label}><span>{t.label}</span><strong>{percent(t.risk)}</strong></li>)}</ul>
              : <p>The listing is already complete.</p>}
            <small>This number uses your answers and how many photos you add. "Look at my photos" also reads what they show. Both come from similar past listings: a link, not a promise.</small>
          </section>
          <section className="stack">
            <h2>What sponsors will see</h2>
            <PetCard pet={{ ...pet, id: 0, need: "Food for a month", goal: 120, raised: 0, adopted: false, risk: now, shelter: "", city: "Your city", pictures: chosen.map((c) => c.url) }} />
          </section>
          {publishing ? <Publish pet={pet} chosen={chosen} onPublished={() => { forget(chosen); setChosen([]); setPet(START); }} /> : <button onClick={() => setPublishing(true)}>Publish this pet or manage your shelter</button>}
        </div>
      </div>
    </main>
  );
}
