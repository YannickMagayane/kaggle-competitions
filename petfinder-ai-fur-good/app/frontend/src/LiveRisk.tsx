import { useState } from "react";
import facts from "../../shared/facts.json";
import { type Facts, realWords, risk } from "./risk";

const percent = (v: number) => `${Math.round(v * 100)} %`;
const NAMES: Partial<Record<keyof Facts, string>> = { name: "the name", species: "the kind", age_months: "the age", gender: "the sex", size: "the size", fur: "the coat",
  color: "the color", colors: "the colors", breed: "the breed", mixed_breed: "the mix of breeds", vaccinated: "the vaccine", dewormed: "the deworming",
  sterilized: "the sterilisation", health: "the health", quantity: "the number of pets", fee: "the fee", photos: "the photos", has_video: "the video", description: "the description" };
type Row = { label: string; share: number };
const count = (text: string) => text.split(/\s+/).filter(Boolean).length;

/** What the past listings of the notebook say about the answer that just changed. */
function history(key: keyof Facts, pet: Facts): string | null {
  const say = (rows: Row[], i: number, who: string) => `In past listings, ${percent(rows[i].share)} of pets ${who} waited over 100 days.`;
  const band = (limits: number[], value: number) => limits.filter((l) => value > l).length;
  if (key === "photos") return say(facts.photos, band([0, 1, 3, 5], pet.photos), ["without a photo", "with one photo", "with 2 or 3 photos", "with 4 or 5 photos", "with 6 photos or more"][band([0, 1, 3, 5], pet.photos)]);
  if (key === "description") return `${realWords(pet.description)} different real words read, out of ${count(pet.description)} typed. Repeated or random words do not count.`;
  return null;
}

/** Follows the answers: which one changed last, and the risk just before that change. */
export function useLastChange(pet: Facts) {
  const [state, setState] = useState<{ pet: Facts; key: keyof Facts | null; before: number }>({ pet, key: null, before: risk(pet) });
  if (state.pet === pet) return state;
  const key = (Object.keys(pet) as (keyof Facts)[]).find((k) => pet[k] !== state.pet[k]) ?? state.key;
  const next = { pet, key, before: key === state.key ? state.before : risk(state.pet) };
  setState(next);
  return next;
}

/** The bar: the risk now, where it was before the last answer, and why it moved. */
export function LiveRisk({ pet, last, short }: { pet: Facts; last: ReturnType<typeof useLastChange>; short?: boolean }) {
  const now = risk(pet);
  const points = Math.round(now * 100) - Math.round(last.before * 100);
  const bar = (
    <div className="scale">
      {points !== 0 && <em className={points < 0 ? "better" : "worse"} style={{ left: `${Math.min(now, last.before) * 100}%`, width: `${Math.abs(now - last.before) * 100}%` }} />}
      <i style={{ left: `${now * 100}%` }} />{!short && <b style={{ left: `${facts.share * 100}%` }}>average {percent(facts.share)}</b>}
    </div>);
  const move = last.key && (points === 0 ? `Changing ${NAMES[last.key]} does not move the risk.` : `${Math.abs(points)} ${Math.abs(points) === 1 ? "point" : "points"} ${points < 0 ? "lower" : "higher"} with ${NAMES[last.key]}.`);
  if (short) return <div className="live" aria-hidden="true"><span>Risk now</span>{bar}<strong>{percent(now)}</strong>{move && <small>{move}</small>}</div>;
  const past = last.key && history(last.key, pet);
  return (<>
    <p className="big">{percent(now)}</p>
    {bar}
    {move && <p className="move"><strong className={points < 0 ? "better" : points > 0 ? "worse" : ""}>{move}</strong>{past && <> {past}</>}</p>}
  </>);
}
