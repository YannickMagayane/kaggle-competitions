import { useState } from "react";

/** Buttons that share a link. The phone's own menu is offered when there is one. */
export function Share({ url, text }: { url: string; text: string }) {
  const [message, setMessage] = useState("");
  const copy = () => navigator.clipboard.writeText(url).then(() => setMessage("Link copied."), () => setMessage(`Copy this link: ${url}`));
  const query = encodeURIComponent;
  return (
    <div className="stack tight">
      <div className="row">
        {"share" in navigator && <button onClick={() => void navigator.share({ url, text }).catch(() => undefined)}>Share</button>}
        <a className="button line" href={`https://wa.me/?text=${query(`${text} ${url}`)}`} target="_blank" rel="noreferrer">WhatsApp</a>
        <a className="button line" href={`https://www.facebook.com/sharer/sharer.php?u=${query(url)}`} target="_blank" rel="noreferrer">Facebook</a>
        <button onClick={() => void copy()}>Copy link</button>
      </div>
      <p aria-live="polite" className="ok">{message}</p>
    </div>
  );
}
