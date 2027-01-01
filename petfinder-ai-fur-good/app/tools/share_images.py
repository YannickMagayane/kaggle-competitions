"""Draws the images that WhatsApp and Facebook show for a shared link: one per kind, color and number of colors.

Run it after a change of Portrait.tsx, with `npm run dev` started in frontend/:
uv run --no-project --with playwright --with pillow python tools/share_images.py [path to Chrome]
"""
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "frontend/public/share"
DRAW = """async ([pets, title]) => {
  const { Portrait } = await import("/src/Portrait.tsx");
  await import("/src/style.css");
  await import("/node_modules/@fontsource-variable/bricolage-grotesque/index.css");
  const load = async (url) => (await import(url)).default;
  const source = await (await fetch("/src/main.tsx")).text();
  const dep = (name) => source.match(new RegExp(`"(/node_modules/.vite/deps/${name}[^"]*)"`))[1];
  const { createRoot } = await load(dep("react-dom_client.js"));
  const { jsx } = await load(dep("react_jsx-dev-runtime.js")).then((m) => ({ jsx: m.jsxDEV }));
  document.body.innerHTML = `<div id="image"><div id="row"></div><p>${title}</p></div>`;
  const tones = ["#ffd98a", "#b9dfd3", "#f5c3b4", "#c9d6f2"];
  document.getElementById("image").style.cssText = `position:fixed;inset:0;z-index:9;background:${tones[pets[0].color % 4]}`;
  document.getElementById("row").style.cssText = "position:absolute;inset:40px 40px 0;display:flex;align-items:end;justify-content:center";
  document.querySelector("#image p").style.cssText =
    "position:absolute;left:48px;top:36px;font:800 44px 'Bricolage Grotesque Variable';letter-spacing:-.02em;color:#16302b";
  createRoot(document.getElementById("row")).render(pets.map((p, i) => jsx(Portrait, p, i)));
  await new Promise((r) => setTimeout(r, 150));
  const wide = pets.length > 1 ? 100 / pets.length + "%" : "100%";
  document.querySelectorAll("#row svg").forEach((s) => { s.style.width = wide; s.style.height = pets.length > 1 ? "auto" : "100%"; });
  await document.fonts.load("800 44px 'Bricolage Grotesque Variable'");
}"""

OUT.mkdir(parents=True, exist_ok=True)
images = {f"{s}-{c}-{n}": [{"species": s, "color": c, "colors": n}] for s in (1, 2) for c in range(1, 8) for n in (1, 2)}
images["home"] = [{"species": 1 + i % 2, "color": c, "colors": 1 + i % 2} for i, c in enumerate((3, 1, 6, 2, 5))]
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=sys.argv[1] if len(sys.argv) > 1 else None)
    tab = browser.new_page(viewport={"width": 1200, "height": 630})
    for name, pets in images.items():
        tab.goto("http://127.0.0.1:5173/")
        tab.evaluate(DRAW, [pets, "Long Wait Club"])
        picture = Image.open(io.BytesIO(tab.screenshot())).convert("RGB").quantize(64)
        picture.save(OUT / f"{name}.png", optimize=True)
    browser.close()
print(len(images), "images")
