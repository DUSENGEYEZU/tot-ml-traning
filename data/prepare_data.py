"""Rebuild the two teaching datasets from their public sources.

    python prepare_data.py student
    python prepare_data.py maize /path/to/PlantVillage-Dataset

You do NOT need to run this to follow the labs: the prepared files are already
in this folder. It is here so that every number in the labs can be traced back
to a public source and reproduced.

student   data/student/student-por.csv   (the original UCI file, untouched)
        → data/student/student_raw.csv   (same rows, with deliberate defects
                                          added for the data-quality lab)
maize     PlantVillage raw/color/Corn_(maize)___*   (256x256 JPEG)
        → data/maize_leaves/<class>/*.jpg  (200 per class, 128x128)
        + data/maize_leaves.csv            (file, label, photo_id)
"""
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import csv, os, re, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 2026


def student():
    import pandas as pd
    src = os.path.join(HERE, "student", "student-por.csv")
    df = pd.read_csv(src, sep=";")
    assert df.shape == (649, 33), df.shape
    rng = np.random.default_rng(SEED)
    log = []

    def pick(n, exclude=()):
        pool = np.setdiff1d(np.arange(len(df)), np.array(list(exclude), dtype=int))
        return rng.choice(pool, size=n, replace=False)

    # 1. missing values, in four columns of three different kinds
    df = df.astype({"absences": "float", "Medu": "float", "famrel": "float"})
    for col, n in [("absences", 26), ("Medu", 19), ("famrel", 13), ("internet", 20)]:
        idx = pick(n)
        df.loc[idx, col] = np.nan
        log.append(f"{n} missing values in '{col}'")

    # 2. inconsistent spelling of categories
    idx = pick(12)
    df.loc[idx, "school"] = df.loc[idx, "school"].str.lower()          # GP -> gp
    log.append("12 rows with lower-case school code (gp / ms)")
    idx = pick(10)
    df.loc[idx, "Mjob"] = " " + df.loc[idx, "Mjob"] + " "               # stray spaces
    log.append("10 rows with stray spaces around 'Mjob'")
    idx = pick(9)
    df.loc[idx, "sex"] = df.loc[idx, "sex"].map({"F": "Female", "M": "Male"})
    log.append("9 rows with sex written out (Female / Male)")

    # 3. impossible values
    a, b = pick(2)
    df.loc[a, "age"] = 180
    df.loc[b, "absences"] = -4
    log.append("1 row with age = 180, 1 row with absences = -4")

    # 4. exact duplicate rows
    dup = df.iloc[pick(7, exclude=(a, b))]
    df = pd.concat([df, dup], ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    log.append("7 exact duplicate rows")

    out = os.path.join(HERE, "student", "student_raw.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}  {df.shape}")
    for line in log:
        print("   -", line)


CLASSES = {
    "Corn_(maize)___healthy": "healthy",
    "Corn_(maize)___Common_rust_": "common_rust",
    "Corn_(maize)___Northern_Leaf_Blight": "northern_leaf_blight",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "gray_leaf_spot",
}
PER_CLASS, SIZE = 200, 128


def photo_id(fname):
    """'<uuid>___RS_NLB 3853 copy 2.jpg' -> 'rs_nlb_3853'.

    PlantVillage holds several crops of the same photograph ('copy', 'copy 2').
    They share a photo_id here, so a split can keep them on the same side."""
    s = os.path.splitext(fname)[0].split("___")[-1]
    s = re.sub(r"\s+copy(\s+\d+)?$", "", s, flags=re.I)
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def maize(pv_root):
    from PIL import Image
    rng = np.random.default_rng(SEED)
    out_root = os.path.join(HERE, "maize_leaves")
    rows = []
    for src_name, label in CLASSES.items():
        src = os.path.join(pv_root, "raw", "color", src_name)
        groups = collections.defaultdict(list)
        for f in sorted(os.listdir(src)):
            groups[photo_id(f)].append(f)
        order = sorted(groups)
        rng.shuffle(order)
        chosen = []
        for g in order:                       # whole photos, until the class is full
            if len(chosen) + len(groups[g]) > PER_CLASS:
                continue
            chosen += [(g, f) for f in groups[g]]
            if len(chosen) == PER_CLASS:
                break
        assert len(chosen) == PER_CLASS, (label, len(chosen))
        os.makedirs(os.path.join(out_root, label), exist_ok=True)
        counter = collections.Counter()
        for g, f in sorted(chosen):
            counter[g] += 1
            name = f"{g}_{counter[g]}.jpg"
            im = Image.open(os.path.join(src, f)).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)
            im.save(os.path.join(out_root, label, name), quality=90)
            rows.append((f"{label}/{name}", label, g))
        print(f"{label:22s} {PER_CLASS} images from {len(counter)} photographs")
    with open(os.path.join(HERE, "maize_leaves.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "label", "photo_id"])
        w.writerows(sorted(rows))
    print("wrote maize_leaves.csv", len(rows))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "student":
        student()
    elif len(sys.argv) >= 3 and sys.argv[1] == "maize":
        maize(sys.argv[2])
    else:
        sys.exit(__doc__)
