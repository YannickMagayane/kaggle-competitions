import type { News as Item } from "./api";

const day = (date: string) => new Date(date).toLocaleDateString("en", { day: "numeric", month: "long" });

/** What the shelter wrote about a pet, newest first. */
export function News({ items }: { items: Item[] }) {
  if (!items.length) return <p className="meta">No news yet. The shelter will write here.</p>;
  return <ul className="news">{items.map((n) => <li key={n.created}><time dateTime={n.created}>{day(n.created)}</time><p>{n.text}</p></li>)}</ul>;
}
