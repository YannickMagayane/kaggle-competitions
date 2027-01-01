import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import scores from "../../shared/scores.json";
import { Home } from "./Home";
import { Portrait } from "./Portrait";
import { ShelterSpace } from "./ShelterSpace";
import "@fontsource-variable/bricolage-grotesque";
import "@fontsource-variable/figtree";
import "./style.css";

const QUEUE = [{ species: 1, color: 3, colors: 1 }, { species: 2, color: 7, colors: 2 }, { species: 1, color: 6, colors: 2 }, { species: 2, color: 1, colors: 1 }, { species: 1, color: 2, colors: 1 }];

function App() {
  const [path, setPath] = useState(location.hash);
  useEffect(() => {
    const update = () => {
      if (location.hash === "#pets") return;
      setPath(location.hash);
      scrollTo(0, 0);
    };
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  const shelter = path === "#/shelter";
  return (
    <>
      <header>
        <a className="brand" href="#/">Long Wait Club</a>
        <nav><a href="#/" aria-current={shelter ? undefined : "page"}>Sponsor</a><a href="#/shelter" aria-current={shelter ? "page" : undefined}>For shelters</a></nav>
      </header>
      {shelter ? <ShelterSpace /> : <Home />}
      <div className="queue" aria-hidden="true">{QUEUE.map((p) => <Portrait key={p.color} {...p} />)}</div>
      <footer>
        <p>Demo with made-up pets and simulated payments.</p>
        <p>The estimate comes from <a href={scores.notebook}>our Kaggle notebook</a>, trained on 14,993 past listings. Among the pets it judges most at risk, {Math.round(scores.app_top * 100)} % really waited over 100 days, against 28 % on average.</p>
      </footer>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
