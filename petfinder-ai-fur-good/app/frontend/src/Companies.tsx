import { type FormEvent, useEffect, useRef, useState } from "react";
import facts from "../../shared/facts.json";
import { getGroups, type Group, pledge, type Pledged } from "./api";
import { saveKeys } from "./mine";

const percent = (v: number) => `${Math.round(v * 100)} %`;

/** Page for companies: one payment, shared out between the pets of a group, highest risk first. */
export function Companies() {
  const [groups, setGroups] = useState<Group[] | null>(null);
  const [slug, setSlug] = useState("");
  const [asked, setAsked] = useState(500);
  const [done, setDone] = useState<Pledged | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const key = useRef(crypto.randomUUID());
  const load = () => getGroups().then((g) => { setGroups(g); setSlug((old) => old || (g.find((x) => x.pets)?.slug ?? "")); }, (e: Error) => setError(e.message));
  useEffect(() => { void load(); }, []);
  const group = groups?.find((g) => g.slug === slug);
  const past = facts.money.groups[slug as keyof typeof facts.money.groups];
  // Another choice is another payment, so it needs a new key. A retry keeps the key.
  const change = (action: () => void) => { key.current = crypto.randomUUID(); action(); };

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      const used = key.current;
      setDone(await pledge({ key: used, group: slug, asked, company: String(form.get("company")), website: String(form.get("website")) }));
      saveKeys(used);
      key.current = crypto.randomUUID();
      void load();
    } catch (e) { setError((e as Error).message); }
    setBusy(false);
  }

  return (
    <main>
      <section className="hero small"><h1>Sponsor a whole group</h1>
        <p>Pay once. The money goes to the pets that risk waiting the longest first, each up to its goal. You pay only for what is missing.</p></section>
      <div className="split">
        <section className="panel stack" aria-label="Choose a group">
          <h2>Who do you want to help?</h2>
          {!groups && !error && <p>Loading the groups…</p>}
          <div className="options">{groups?.map((g) => (
            <label key={g.slug}><input type="radio" name="group" checked={slug === g.slug} disabled={!g.pets} onChange={() => change(() => { setSlug(g.slug); setDone(null); })} />
              <span><strong>{g.label}</strong><small>{g.pets ? `${g.pets} ${g.pets === 1 ? "pet" : "pets"}, RM ${g.missing} missing. First: ${g.first.join(", ")}` : "Every goal is reached"}</small></span></label>))}
          </div>
          {past && <p>In past listings, {percent(past.share)} of these pets waited over 100 days. Among those our model puts first, {percent(past.top)}.</p>}
        </section>
        {done ? (
          <section className="panel stack" aria-live="polite">
            <h2>Thank you</h2>
            <p>RM {done.used} shared between {done.gifts.length} {done.gifts.length === 1 ? "pet" : "pets"}. This is a demo, so no money moved.</p>
            <ul className="tips">{done.gifts.map((g) => <li key={g.id}><a href={`/p/${g.id}/`}>{g.pet}</a><strong>RM {g.amount}</strong></li>)}</ul>
            <div className="row"><a className="button primary" href="/#/my">Follow these pets</a><button onClick={() => setDone(null)}>Sponsor another group</button></div>
          </section>
        ) : (
          <form className="panel stack" onSubmit={send}>
            <h2>Your gift</h2>
            <label className="field">Company name<input name="company" required maxLength={60} autoComplete="organization" /></label>
            <label className="field">Most you want to give, RM<input type="number" required min={50} max={20000} value={asked || ""} onChange={(e) => change(() => setAsked(Math.round(Number(e.target.value))))} /></label>
            {group && <p>{asked >= group.missing ? `This covers the whole group. You pay RM ${group.missing}.` : `This covers ${Math.round((asked / group.missing) * 100)} % of what the group needs.`}</p>}
            <label className="trap" aria-hidden="true">Website<input name="website" tabIndex={-1} autoComplete="off" /></label>
            {error && <p role="alert" className="error">{error}</p>}
            <button className="primary" disabled={busy || !group?.pets}>{busy ? "Sending…" : "Sponsor this group"}</button>
            <small>Demo: the payment is simulated. Do not type real card details anywhere.</small>
          </form>
        )}
      </div>
    </main>
  );
}
