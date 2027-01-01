import { useEffect, useState } from "react";
import { getPet, type PetWithNews } from "./api";
import { News } from "./News";
import { PetCard } from "./PetCard";
import { Share } from "./Share";
import { SponsorDialog } from "./SponsorDialog";

/** The page of one pet, made to be shared. */
export function PetPage({ id }: { id: number }) {
  const [pet, setPet] = useState<PetWithNews | null>(null);
  const [error, setError] = useState("");
  const [open, setOpen] = useState(false);
  useEffect(() => { getPet(id).then(setPet, (e: Error) => setError(e.message)); }, [id]);

  if (!pet) return <main><div className="status" aria-live="polite">{error ? <><p className="error">{error}</p><a href="/#pets">See the pets that are waiting</a></> : <p>Loading the pet…</p>}</div></main>;
  return (
    <main>
      <div className="split page">
        <div className="alone"><PetCard pet={pet} onSponsor={pet.adopted || !pet.public ? undefined : () => setOpen(true)} title="h1" /></div>
        <div className="stack">
          {pet.pictures.length > 1 && <section className="panel stack tight"><h2>More photos</h2>
            <ul className="gallery">{pet.pictures.slice(1).map((url, i) => <li key={url}><a href={url}><img src={url} alt={`${pet.name}, photo ${i + 2}`} loading="lazy" /></a></li>)}</ul></section>}
          {!pet.public && <p className="notice">This shelter is suspended: visitors do not see this page.</p>}
          {pet.adopted && <section className="panel stack tight"><h2>{pet.name} has found a home</h2><p>Other pets are still waiting. <a href="/#pets">See who needs help first</a></p></section>}
          <section className="panel stack tight"><h2>News from {pet.shelter}</h2><News items={pet.updates} /></section>
          {!pet.adopted && pet.public && <section className="panel stack tight"><h2>Help without paying</h2><p>Each person who sees {pet.name} is a chance to find a home.</p>
            <Share url={`${location.origin}/p/${pet.id}/`} text={`${pet.name} is waiting for a home in ${pet.city}.`} /></section>}
        </div>
      </div>
      {open && <SponsorDialog pet={pet} onClose={() => setOpen(false)} onPaid={(raised) => setPet({ ...pet, raised })} />}
    </main>
  );
}
