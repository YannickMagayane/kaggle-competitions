import facts from "../../shared/facts.json";
import scores from "../../shared/scores.json";

const percent = (v: number) => `${Math.round(v * 100)} %`;
const waiting = Math.round(facts.share * 100);
const PAW = "M8 9.2c-2.6 0-4.6 2.2-4.6 4 0 1.3 1 1.9 2.2 1.9.9 0 1.6-.4 2.4-.4s1.5.4 2.4.4c1.2 0 2.2-.6 2.2-1.9 0-1.8-2-4-4.6-4zM2.6 6.2c-.9.2-1.4 1.3-1.1 2.4.3 1 1.2 1.7 2.1 1.5.9-.3 1.3-1.3 1-2.4-.2-1-1.1-1.7-2-1.5zm10.8 0c-.9-.2-1.8.5-2 1.5-.3 1.1.1 2.1 1 2.4.9.2 1.8-.5 2.1-1.5.3-1.1-.2-2.2-1.1-2.4zM5.9 2.4c-1 .1-1.6 1.2-1.5 2.5.2 1.2 1 2.1 2 2 .9-.1 1.5-1.2 1.4-2.5-.2-1.2-1-2.1-1.9-2zm4.2 0c-.9-.1-1.7.8-1.9 2-.1 1.3.5 2.4 1.4 2.5 1 .1 1.8-.8 2-2 .1-1.3-.5-2.4-1.5-2.5z";

/** One paw for each pet out of 100. The lit ones are still waiting after 100 days. */
export function HundredPets() {
  return (
    <figure className="hundred">
      <svg viewBox="0 0 200 200" role="img" aria-label={`Of 100 pets listed, ${waiting} are still waiting after 100 days.`}>
        {Array.from({ length: 100 }, (_, i) => (
          <path key={i} d={PAW} className={i >= 100 - waiting ? "lit" : ""} style={{ animationDelay: `${i * 9}ms` }}
            transform={`translate(${(i % 10) * 20 + 2} ${Math.floor(i / 10) * 20 + 1})`} />))}
      </svg>
      <figcaption>Of 100 pets listed, <strong>{waiting} are still waiting</strong> after 100 days.</figcaption>
    </figure>
  );
}

function Bars({ title, rows }: { title: string; rows: { label: string; share: number; listings?: number }[] }) {
  return (
    <div>
      <h3>{title}</h3>
      <ul className="bars">{rows.map((r) => (
        <li key={r.label} title={r.listings === undefined ? undefined : `${r.listings.toLocaleString("en")} listings`}>
          <span>{r.label}</span><i><b style={{ width: `${r.share * 100}%` }} /></i><strong>{percent(r.share)}</strong>
        </li>))}
      </ul>
    </div>
  );
}

const { reach, site, funded } = facts.money;
const ORDERS = [["In random order", reach.random], ["Oldest pets first", reach["oldest first"]], ["In our order", reach.app]] as const;

/** What the model changes for the money, measured on past listings. */
export function WhyTheOrder() {
  return (
    <section className="learned why">
      <div className="intro">
        <h2>Our order helps {(reach.app.mean / reach.random.mean).toFixed(1)} times more pets that really wait</h2>
        <p>Take {site} pets and money for {funded}. In random order, {reach.random.mean.toFixed(1)} of the {funded} would wait over 100 days. In our order, {reach.app.mean.toFixed(1)}. Measured on past listings that the model had not seen.</p>
      </div>
      <Bars title={`Pets that really wait, among the ${funded} helped`} rows={ORDERS.map(([label, o]) => ({ label, share: o.mean / funded }))} />
    </section>
  );
}

export function WhatWeLearned() {
  const none = facts.photos[0];
  const many = facts.photos[facts.photos.length - 1];
  return (
    <section className="learned">
      <div className="intro">
        <h2>Pets with more photos wait less</h2>
        <p>{percent(none.share)} of pets without a photo were still waiting after 100 days. With six photos or more, {percent(many.share)}. These are totals from {facts.listings.toLocaleString("en")} past listings: they show what goes together, not what causes it.</p>
        <p><a href={scores.notebook}>See how the estimate works on Kaggle</a></p>
      </div>
      <div className="charts">
        <Bars title="Photos in the listing" rows={facts.photos} />
        <Bars title="Words in the description" rows={facts.words} />
        <Bars title="Age of the pet" rows={facts.age} />
      </div>
    </section>
  );
}
