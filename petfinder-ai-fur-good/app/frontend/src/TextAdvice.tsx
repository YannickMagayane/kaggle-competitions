import { useEffect, useState } from "react";
import type { Topic } from "./read";

const ASKED: [Topic, string, string][] = [
  ["character", "Character", "Is it calm, playful, shy?"],
  ["people", "Children and people", "How is it with children?"],
  ["animals", "Other animals", "Does it accept dogs or cats?"],
  ["care", "Health care", "Vaccines, deworming, sterilisation?"],
  ["habits", "Habits", "Is it house trained? Does it walk on a leash?"],
  ["home", "The right home", "Which family would suit it?"],
];
const ALERTS: [Topic, string][] = [["warn_behaviour", "Behaviour that a family must know about. Say when it happens and what helps."], ["warn_health", "A health problem. Say how it is treated and what it costs."]];
type Found = Partial<Record<Topic, string[]>>;
const quote = (sentence: string) => (sentence.length > 70 ? `“${sentence.slice(0, 67).trim()}…”` : `“${sentence}”`);

/** Reads the description while the shelter types, and says what families will find in it, and what is missing. */
export function TextAdvice({ text }: { text: string }) {
  const [on, setOn] = useState(false);
  const [found, setFound] = useState<Found | null>(null);
  const [step, setStep] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (!on) return;
    let current = true;
    const wait = setTimeout(() => {
      import("./read").then((m) => m.read(text, (share) => current && setStep(share < 1 ? `Loading the reader, ${Math.round(share * 100)} %` : "Starting, a few seconds…")))
        .then((f) => { if (current) { setFound(f); setStep(""); } })
        .catch((e: Error) => { if (current) { setError(e.message); setStep(""); setOn(false); } });
    }, 350);
    return () => { current = false; clearTimeout(wait); };
  }, [on, text]);

  if (!on || !found) return (
    <div className="advice">
      <button type="button" disabled={on} onClick={() => { setError(""); setStep("Loading the reader…"); setOn(true); }}>{step || "Help me write"}</button>
      {error ? <p className="error">{error}</p> : <small>A small model reads your text on your device: nothing is sent. First use loads 23 MB.</small>}
    </div>);
  const said = ASKED.filter(([topic]) => found[topic]).length;
  return (
    <div className="advice reader">
      <p aria-live="polite"><strong>Your text answers {said} of the {ASKED.length} questions families ask</strong></p>
      <ul className="asked">{ASKED.map(([topic, label, question]) => (
        <li key={topic} className={found[topic] ? "said" : ""}><b aria-hidden="true">{found[topic] ? "✓" : "+"}</b><span><strong>{label}</strong> {found[topic] ? quote(found[topic]![0]) : question}</span></li>))}</ul>
      {ALERTS.filter(([topic]) => found[topic]).map(([topic, advice]) => <p key={topic} className="notice"><strong>{quote(found[topic]![0])}</strong> {advice}</p>)}
      <small>The reader can be wrong, and works in English. It does not change the risk.</small>
    </div>
  );
}
