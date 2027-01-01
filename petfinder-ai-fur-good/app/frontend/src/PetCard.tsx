import type { Pet } from "./api";
import { goalReached } from "./goal";
import { Portrait } from "./Portrait";
import { BREEDS, reasons } from "./risk";

const age = (m: number) => (m < 12 ? `${m} ${m === 1 ? "month" : "months"}` : `${Math.floor(m / 12)} ${m < 24 ? "year" : "years"}`);

/** A pet as sponsors see it. Without onSponsor, it is a preview and has no button. */
export function PetCard({ pet, onSponsor, title: Title = "h3" }: { pet: Pet; onSponsor?: () => void; title?: "h1" | "h3" }) {
  const funded = Math.min(100, Math.round((pet.raised / pet.goal) * 100));
  const reached = goalReached(pet);
  const name = pet.name.trim() || "No name yet";
  return (
    <article className="card">
      <div className={`portrait tone${pet.color % 4}`}><Portrait {...pet} /></div>
      <div className="body">
        <Title>{pet.id && Title === "h3" ? <a href={`/p/${pet.id}/`}>{name}</a> : name}</Title>
        <p className="meta">{BREEDS[pet.species][pet.breed] ?? "Other breed"} {pet.species === 1 ? "dog" : "cat"}, {age(pet.age_months)}, {pet.city}</p>
        <p className="wait"><strong>{Math.round(pet.risk * 100)}</strong><span>in 100 similar pets still wait after 100 days</span></p>
        <ul className="tags">{reasons(pet).map((r) => <li key={r}>{r}</li>)}</ul>
        <p className="story">{pet.description || "No description yet."}</p>
        <div className="need"><span>{pet.need}</span><span>{reached ? `Goal reached, RM ${pet.goal}` : `RM ${pet.raised} of ${pet.goal}`}</span></div>
        <progress max={100} value={funded} aria-label={`${funded} % of the goal for ${name}`} />
        {onSponsor && (reached ? <p className="ok">Thank you, {name} is fully funded.</p> : <button className="primary" onClick={onSponsor}>Sponsor {name}</button>)}
      </div>
    </article>
  );
}
