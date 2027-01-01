import { type FormEvent, useEffect, useRef, useState } from "react";
import { type Pet, sponsorPet } from "./api";
import { amounts } from "./goal";
import { saveKeys } from "./mine";

/** Form for a simulated payment. */
export function SponsorDialog({ pet, onClose, onPaid }: { pet: Pet; onClose: () => void; onPaid: (raised: number) => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const key = useRef(crypto.randomUUID());
  const [offers] = useState(() => amounts(pet));
  const [amount, setAmount] = useState(offers.includes(25) ? 25 : offers[offers.length - 1]);
  const [monthly, setMonthly] = useState(true);
  const [state, setState] = useState<"ready" | "sending" | "done">("ready");
  const [error, setError] = useState("");
  useEffect(() => dialog.current?.showModal(), []);

  // Another amount is another payment, so it needs a new key. A retry keeps the key.
  function change<T>(set: (v: T) => void) {
    return (v: T) => { key.current = crypto.randomUUID(); set(v); };
  }

  async function send(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setState("sending");
    setError("");
    try {
      const { raised } = await sponsorPet(pet.id, { key: key.current, amount, monthly, sponsor: String(form.get("sponsor")), website: String(form.get("website")) });
      saveKeys(key.current);
      onPaid(raised);
      setState("done");
    } catch (e) {
      setError((e as Error).message);
      setState("ready");
    }
  }

  return (
    <dialog ref={dialog} onClose={onClose} aria-labelledby="sponsor-title">
      {state === "done" ? (
        <div className="stack">
          <h2 id="sponsor-title">{pet.name} has a new sponsor</h2>
          <p>RM {amount}{monthly ? " a month" : ""} goes to {pet.shelter} for: {pet.need.toLowerCase()}. This is a demo, so no money moved.</p>
          <p>The shelter writes news about {pet.name}. You can read it without an account.</p>
          <div className="row"><a className="button primary" href="/#/my">Follow {pet.name}</a><button onClick={() => dialog.current?.close()}>Back to the pets</button></div>
        </div>
      ) : (
        <form onSubmit={send} className="stack">
          <h2 id="sponsor-title">Sponsor {pet.name}</h2>
          <p>{pet.need}, RM {pet.goal}. RM {pet.raised} raised so far.</p>
          <fieldset><legend>Amount</legend>
            <div className="choices">{offers.map((a) => (
              <label key={a}><input type="radio" name="amount" checked={amount === a} onChange={() => change(setAmount)(a)} /><span>RM {a}</span></label>))}
            </div>
          </fieldset>
          <fieldset><legend>How often</legend>
            <div className="choices">{[true, false].map((m) => (
              <label key={String(m)}><input type="radio" name="monthly" checked={monthly === m} onChange={() => change(setMonthly)(m)} /><span>{m ? "Every month" : "Once"}</span></label>))}
            </div>
          </fieldset>
          <label className="field">First name, optional<input name="sponsor" maxLength={40} autoComplete="given-name" /></label>
          <label className="trap" aria-hidden="true">Website<input name="website" tabIndex={-1} autoComplete="off" /></label>
          {error && <p role="alert" className="error">{error}</p>}
          <div className="row">
            <button className="primary" disabled={state === "sending"}>{state === "sending" ? "Sending…" : `Give RM ${amount}${monthly ? " a month" : ""}`}</button>
            <button type="button" className="quiet" onClick={() => dialog.current?.close()}>Cancel</button>
          </div>
          <small>Demo: the payment is simulated. Do not type real card details anywhere.</small>
        </form>
      )}
    </dialog>
  );
}
