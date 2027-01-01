import { useEffect, useState } from "react";
import { getPets, type Pet } from "./api";
import { HundredPets, WhatWeLearned, WhyTheOrder } from "./Facts";
import { PetCard } from "./PetCard";
import { SponsorDialog } from "./SponsorDialog";

const KINDS = [["", "All"], ["1", "Dogs"], ["2", "Cats"]];
/** Page for sponsors: pets by risk, then what the data shows. */
export function Home() {
  const [species, setSpecies] = useState("");
  const [page, setPage] = useState(1);
  const [pets, setPets] = useState<Pet[]>([]);
  const [more, setMore] = useState(false);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [chosen, setChosen] = useState<Pet | null>(null);

  useEffect(() => {
    let current = true;
    setState("loading");
    getPets(species, page).then((data) => {
      if (!current) return;
      setPets((old) => (page === 1 ? data.results : [...old, ...data.results]));
      setMore(data.next !== null);
      setState("ready");
    }, (e: Error) => { if (current) { setError(e.message); setState("error"); } });
    return () => { current = false; };
  }, [species, page, retry]);

  return (
    <main>
      <section className="hero">
        <div>
          <h1>Some pets wait and wait. Sponsor them first.</h1>
          <p>We estimate which shelter pets risk staying more than 100 days, and put them at the top. Your sponsorship pays for their food and care until someone takes them home.</p>
          <div className="row"><a className="button primary" href="#pets">Meet the pets</a><a className="button ghost" href="#/shelter">I run a shelter</a></div>
        </div>
        <HundredPets />
      </section>
      <div className="bar" id="pets">
        <h2>Likely to wait the longest</h2>
        <div className="choices" role="group" aria-label="Kind of pet">{KINDS.map(([value, label]) => (
          <button key={value} aria-pressed={species === value} onClick={() => { setSpecies(value); setPage(1); }}>{label}</button>))}
        </div>
      </div>
      <ul className="grid">{pets.map((p) => <li key={p.id}><PetCard pet={p} onSponsor={() => setChosen(p)} /></li>)}</ul>
      <div aria-live="polite" className="status">
        {state === "loading" && <p>Loading pets…</p>}
        {state === "error" && <><p className="error">{error}</p><button onClick={() => setRetry(retry + 1)}>Try again</button></>}
        {state === "ready" && pets.length === 0 && <p>No pet is waiting right now.</p>}
        {state === "ready" && more && <button onClick={() => setPage(page + 1)}>Show more pets</button>}
      </div>
      <section className="steps">
        <h2>How your money helps</h2>
        <ol>
          <li><h3>Pick a pet</h3><p>The ones likely to wait the longest come first, with the reasons.</p></li>
          <li><h3>Fund one need</h3><p>Food, a vaccine, a sterilisation: each pet has one goal, and you see it fill up.</p></li>
          <li><h3>Stay until the adoption</h3><p>You read news from the shelter. When the pet finds a home, your monthly gift stops and we show you who needs help next.</p></li>
        </ol>
      </section>
      <WhyTheOrder />
      <section className="panel company"><div><h2>You run a company?</h2><p>Sponsor a whole group at once, such as every pet that is not vaccinated yet.</p></div><a className="button primary" href="/#/companies">See the groups</a></section>
      <WhatWeLearned />
      {chosen && <SponsorDialog pet={chosen} onClose={() => setChosen(null)}
        onPaid={(raised) => setPets((old) => old.map((p) => (p.id === chosen.id ? { ...p, raised } : p)))} />}
    </main>
  );
}
