import { useEffect, useState } from "react";
import { getMine, type Mine } from "./api";
import { goalReached } from "./goal";
import { keysIn, privateLink, savedKeys, saveKeys } from "./mine";
import { News } from "./News";
import { Portrait } from "./Portrait";

function Sponsored({ mine: { pet, amount, monthly, next } }: { mine: Mine }) {
  const ended = pet.adopted || goalReached(pet);
  return (
    <li className="panel mine">
      <div className={`portrait tone${pet.color % 4}`}><Portrait {...pet} /></div>
      <div className="stack tight">
        <h2><a href={`/p/${pet.id}/`}>{pet.name}</a></h2>
        <p className="meta">You gave RM {amount}{monthly ? " a month" : ""} for: {pet.need.toLowerCase()}. RM {Math.min(pet.raised, pet.goal)} of {pet.goal} raised.</p>
        {pet.adopted && <p className="ok">{pet.name} has found a home.{monthly && " Your monthly gift has stopped."}</p>}
        {!pet.adopted && ended && <p className="ok">The goal is reached, thanks to you and others.</p>}
        <News items={pet.updates} />
        {next && <p className="next"><span><strong>{next.name}</strong> needs help now: {Math.round(next.risk * 100)} in 100 similar pets still wait after 100 days.</span><a className="button primary" href={`/p/${next.id}/`}>Meet {next.name}</a></p>}
      </div>
    </li>
  );
}

/** News of the pets sponsored from this browser, or from a private link. */
export function MyPets({ path }: { path: string }) {
  const [list, setList] = useState<Mine[] | null>(null);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState("");
  const [keys] = useState(() => {
    const linked = keysIn(path);
    if (linked.length) saveKeys(linked.join(" "));
    return keysIn([...linked, ...savedKeys()].join(" "));
  });
  useEffect(() => { if (keys.length) getMine(keys).then(setList, (e: Error) => setError(e.message)); else setList([]); }, [keys]);
  const link = privateLink(keys);

  return (
    <main>
      <section className="hero small"><h1>Your pets</h1><p>News of the pets you sponsor. No account and no e-mail: this browser remembers them.</p></section>
      <div aria-live="polite" className="status">
        {error ? <p className="error">{error}</p> : !list ? <p>Loading your pets…</p>
          : !list.length && <><p>You have not sponsored a pet from this browser yet.</p><a className="button primary" href="/#pets">Meet the pets</a></>}
      </div>
      {!!list?.length && <>
        <ul className="stack">{list.map((m) => <Sponsored key={m.id} mine={m} />)}</ul>
        <section className="panel stack tight keep"><h2>Keep this list</h2><p>This private link opens it on another device. Anyone who has the link can see the list.</p>
          <div className="row"><button onClick={() => void navigator.clipboard.writeText(link).then(() => setCopied("Link copied."), () => setCopied(link))}>Copy my private link</button></div>
          <p aria-live="polite" className="ok wrap">{copied}</p></section>
      </>}
    </main>
  );
}
