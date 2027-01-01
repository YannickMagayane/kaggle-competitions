import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import scores from "../../shared/scores.json";
import { Companies } from "./Companies";
import { Home } from "./Home";
import { MyPets } from "./MyPets";
import { PetPage } from "./PetPage";
import { Manage } from "./Manage";
import { Portrait } from "./Portrait";
import { ShelterSpace } from "./ShelterSpace";
import "@fontsource-variable/bricolage-grotesque";
import "@fontsource-variable/figtree";
import "./style.css";

const QUEUE = [{ species: 1, color: 3, colors: 1 }, { species: 2, color: 7, colors: 2 }, { species: 1, color: 6, colors: 2 }, { species: 2, color: 1, colors: 1 }, { species: 1, color: 2, colors: 1 }];

// Address, name, and icon of the tab on phones.
const PAGES = [
  ["/", "Sponsor", "M12 20s-7.5-4.6-9.2-9A5 5 0 0 1 12 6.700a5 5 0 0 1 9.200 4.300C19.500 15.400 12 20 12 20z"],
  ["/#/my", "Your pets", "M12 12c-3 0-5.300 2.500-5.300 4.700 0 1.500 1.200 2.300 2.600 2.300 1 0 1.800-.5 2.700-.5s1.700.5 2.700.5c1.400 0 2.600-.8 2.600-2.300C17.300 14.500 15 12 12 12zM5 9.500v1M9.500 5v1.500M14.500 5v1.500M19 9.500v1"],
  ["/#/companies", "Companies", "M4 20V6l8-2.500V20M12 9h8v11M3 20h18M7.500 8.500h1M7.500 12h1M7.500 15.500h1M15.500 12.500h1M15.500 16h1"],
  ["/#/shelter", "For shelters", "M3.500 11.500 12 4l8.500 7.500M6 9.500V20h12V9.500M10 20v-5.500h4V20"],
] as const;
const petId = Number(location.pathname.match(/^\/p\/(\d+)\/?$/)?.[1] ?? 0);

function App() {
  const [path, setPath] = useState(location.hash);
  useEffect(() => {
    const update = () => {
      setPath(location.hash);
      if (location.hash === "#pets") setTimeout(() => document.getElementById("pets")?.scrollIntoView());
      else scrollTo(0, 0);
    };
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  const current = petId ? "" : ["/#/my", "/#/companies", "/#/shelter", "/#/manage"].find((p) => `/${path}`.startsWith(p)) ?? "/";
  return (
    <>
      <header>
        <a className="brand" href="/">Long Wait Club</a>
        <nav>{PAGES.map(([to, label, icon]) => (
          <a key={to} href={to} aria-current={current === to ? "page" : undefined}><svg viewBox="0 0 24 24" aria-hidden="true"><path d={icon} /></svg>{label}</a>))}</nav>
      </header>
      {petId ? <PetPage id={petId} /> : current === "/#/my" ? <MyPets path={path} /> : current === "/#/companies" ? <Companies /> : current === "/#/shelter" ? <ShelterSpace /> : current === "/#/manage" ? <Manage /> : <Home />}
      <div className="queue" aria-hidden="true">{QUEUE.map((p) => <Portrait key={p.color} {...p} />)}</div>
      <footer>
        <p>Demo with made-up pets and simulated payments.</p>
        <p>The estimate comes from <a href={scores.notebook}>our Kaggle notebook</a>, trained on 14,993 past listings. Among the pets it judges most at risk, {Math.round(scores.app_top * 100)} % really waited over 100 days, against 28 % on average.</p>
      </footer>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
