import { Portrait } from "./Portrait";

/** The first real photo of a pet, or its drawing when it has none. */
export function Picture({ pet }: { pet: { name: string; species: number; color: number; colors: number; pictures: string[] } }) {
  const [first] = pet.pictures;
  return (
    <div className={`portrait tone${pet.color % 4}`}>
      {first ? <img src={first} alt={`Photo of ${pet.name.trim() || "the pet"}`} loading="lazy" /> : <Portrait {...pet} />}
    </div>
  );
}
