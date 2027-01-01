"""Connects the app to the public Kaggle notebook: takes the model, the scores and the data totals of its latest run.

Usage: python shared/sync_model.py   (no Kaggle account needed)
Nothing is replaced unless the new files hold every input that the app computes.
"""
import json
import math
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = {"not_vaccinated", "not_sterilised", "over_one_year", "dogs", "cats"}  # same names as in backend/pets/groups.py
OWNER, SLUG = "yannickmagayane", "petfinder-adoption-risk"
sys.path.insert(0, str(HERE.parent / "backend"))


# The photo network that the browser loads. A notebook that names another file is refused.
NETWORK = ["Xenova/clip-vit-base-patch32", "onnx/vision_model_quantized.onnx", "6b7c523703ae26e39be4b03774966f8571c7f523"]


def fetch(url):
    if not url.startswith("https://"):
        sys.exit("Refused: not an HTTPS address.")
    with urllib.request.urlopen(url, timeout=60) as answer:
        return json.loads(answer.read(5_000_000))


def notebook_files():
    """The notebook's files, or None while it is running."""
    listing = fetch(f"https://www.kaggle.com/api/v1/kernels/output?userName={OWNER}&kernelSlug={SLUG}")
    urls = {f["fileName"]: f["url"] for f in listing.get("files", [])}
    if not {"model.json", "metrics.json"} <= set(urls):
        return None
    return {name: fetch(urls[name]) for name in ("model.json", "metrics.json", "facts.json", "photo_model.json") if name in urls}


def check(model):
    """Refuses a model that the app could not compute."""
    from pets.risk import BREEDS, inputs
    known = set(inputs(json.loads((HERE / "risk_cases.json").read_text())[0]["pet"]))
    if set(model["inputs"]) != known or set(model["breeds"]) != {b for names in BREEDS.values() for b in names}:
        sys.exit("The notebook's model uses other inputs than the app: update pets/risk.py, risk.ts and breeds.json first.")

    words = model.get("words", [])
    if not 500 <= len(words) <= 10_000 or not all(isinstance(w, str) and re.fullmatch(r"[a-z]{2,30}", w) for w in words):
        sys.exit("The notebook's word list is invalid.")

    if not valid_trees(model["trees"], known):
        sys.exit("The notebook's model is invalid.")


def check_photo(photo):
    """Refuses a photo model that the browser could not compute."""
    from pets.risk import inputs
    known = {*inputs(json.loads((HERE / "risk_cases.json").read_text())[0]["pet"]), *(f"small_{i}" for i in range(24))}
    rows = [photo["mean"], *photo["axes"]]
    numbers = all(len(row) == 512 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in row) for row in rows)
    if photo["network"] != NETWORK or len(rows) != 25 or not numbers or not valid_trees(photo["trees"], known):
        sys.exit("The notebook's photo model is invalid.")


def valid_trees(trees, known):
    def valid(node, depth=0):
        if not isinstance(node, list):
            return isinstance(node, (int, float)) and math.isfinite(node)
        if len(node) != 5 or depth > 20:
            return False
        name, limit, left, right, mean = node
        limits = limit if isinstance(limit, list) else [limit]
        return name in known and all(math.isfinite(v) for v in (*limits, mean)) and valid(left, depth + 1) and valid(right, depth + 1)

    return bool(trees) and all(valid(t) for t in trees)


def check_facts(facts):
    shares = [facts["share"], *(g["share"] for k in ("photos", "words", "age") for g in facts[k])]
    money = facts["money"]
    shares += [g[k] for g in money["groups"].values() for k in ("share", "top")] + [o["mean"] / money["funded"] for o in money["reach"].values()]
    if set(money["groups"]) != GROUPS or not all(0 <= s <= 1 for s in shares):
        sys.exit("The notebook's totals are invalid.")


def write(name, content):
    (HERE / name).write_text(json.dumps(content, indent=1) + "\n")


def main():
    files = notebook_files()
    if files is None:
        print("The notebook is still running: the app keeps its current model.")
        return
    model, metrics = files["model.json"], files["metrics.json"]
    if "trees" not in model:
        print("The latest finished run is older than the app's model: the app keeps its current one.")
        return
    check(model)
    if "photo_model.json" in files:
        check_photo(files["photo_model.json"])
        (HERE / "photo_model.json").write_text(json.dumps(files["photo_model.json"], separators=(",", ":")) + "\n")
    app, blend = metrics["models"]["app"], metrics["models"][metrics["best"]]
    if "facts.json" in files:
        # Runs older than version 6 have no "money": keep the app's own.
        facts = {"money": json.loads((HERE / "facts.json").read_text())["money"], **files["facts.json"]}
        check_facts(facts)
        write("facts.json", facts)
    (HERE / "risk_model.json").write_text(json.dumps(model, separators=(",", ":")) + "\n")
    write("scores.json", {
        "notebook": f"https://www.kaggle.com/code/{OWNER}/{SLUG}", "app_auc": app["auc"], "app_top": app["precision_top_10pct"],
        "photo_auc": metrics["models"].get("app_photo", {}).get("auc"),
        "best_auc": blend["auc"], "best_top": blend["precision_top_10pct"]})
    subprocess.run([sys.executable, str(HERE / "make_cases.py")], check=True)
    print(f"Model updated from {OWNER}/{SLUG}: AUC {app['auc']:.3f} in the app, {blend['auc']:.3f} for the full blend.")


if __name__ == "__main__":
    main()
