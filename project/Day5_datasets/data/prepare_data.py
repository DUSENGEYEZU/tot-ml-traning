"""Rebuild the teaching datasets from their public sources.

    python prepare_data.py student
    python prepare_data.py maize /path/to/PlantVillage-Dataset
    python prepare_data.py dropout
    python prepare_data.py tomato /path/to/PlantVillage-Dataset

You do NOT need to run this to follow the labs: the prepared files are already
in this folder. It is here so that every number in the labs can be traced back
to a public source and reproduced.

student   data/student/student-por.csv   (the original UCI file, untouched)
        → data/student/student_raw.csv   (same rows, with deliberate defects
                                          added for the data-quality lab)
maize     PlantVillage raw/color/Corn_(maize)___*   (256x256 JPEG)
        → data/maize_leaves/<class>/*.jpg  (200 per class, 128x128)
        + data/maize_leaves.csv            (file, label, photo_id)

The two datasets of the Day 5 project, made in the same way:

dropout   data/dropout/dropout_original.csv   (the original UCI file, untouched)
        → data/dropout/dropout_students.csv   (same rows and values; readable
                                               column names, a column `dropout`)
tomato    PlantVillage raw/color/Tomato___*   (256x256 JPEG, four classes)
        → data/tomato_leaves/<class>/*.jpg  (200 per class, 128x128)
        + data/tomato_leaves.csv            (file, label, photo_id)
"""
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


# ── Day 5: the student dropout table ────────────────────────────────────────────
COURSES = {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
           8014: "Social Service (evening attendance)", 9003: "Agronomy", 9070: "Communication Design",
           9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture", 9147: "Management",
           9238: "Social Service", 9254: "Tourism", 9500: "Nursing", 9556: "Oral Hygiene",
           9670: "Advertising and Marketing Management", 9773: "Journalism and Communication",
           9853: "Basic Education", 9991: "Management (evening attendance)"}
MARITAL = {1: "single", 2: "married", 3: "widower", 4: "divorced", 5: "facto union", 6: "legally separated"}
APPLICATION_MODE = {
    1: "1st phase - general contingent", 2: "Ordinance No. 612/93", 5: "1st phase - special contingent (Azores Island)",
    7: "Holders of other higher courses", 10: "Ordinance No. 854-B/99", 15: "International student (bachelor)",
    16: "1st phase - special contingent (Madeira Island)", 17: "2nd phase - general contingent",
    18: "3rd phase - general contingent", 26: "Ordinance No. 533-A/99, item b2 (different plan)",
    27: "Ordinance No. 533-A/99, item b3 (other institution)", 39: "Over 23 years old", 42: "Transfer",
    43: "Change of course", 44: "Technological specialization diploma holders", 51: "Change of institution/course",
    53: "Short cycle diploma holders", 57: "Change of institution/course (international)"}
NATIONALITY = {1: "Portuguese", 2: "German", 6: "Spanish", 11: "Italian", 13: "Dutch", 14: "English", 17: "Lithuanian",
               21: "Angolan", 22: "Cape Verdean", 24: "Guinean", 25: "Mozambican", 26: "Santomean", 32: "Turkish",
               41: "Brazilian", 62: "Romanian", 100: "Moldova (Republic of)", 101: "Mexican", 103: "Ukrainian",
               105: "Russian", 108: "Cuban", 109: "Colombian"}
# One list for the student's previous qualification and for both parents: where a code occurs in more than one
# of the three UCI tables, it has the same meaning in each.
QUALIFICATION = {
    1: "Secondary education (12th year)", 2: "Higher education - bachelor's degree", 3: "Higher education - degree",
    4: "Higher education - master's", 5: "Higher education - doctorate", 6: "Frequency of higher education",
    9: "12th year of schooling - not completed", 10: "11th year of schooling - not completed", 11: "7th year (old)",
    12: "Other - 11th year of schooling", 13: "2nd year complementary high school course", 14: "10th year of schooling",
    15: "10th year of schooling - not completed", 18: "General commerce course",
    19: "Basic education 3rd cycle (9th/10th/11th year)", 20: "Complementary high school course",
    22: "Technical-professional course", 25: "Complementary high school course - not concluded",
    26: "7th year of schooling", 27: "2nd cycle of the general high school course",
    29: "9th year of schooling - not completed", 30: "8th year of schooling",
    31: "General course of administration and commerce", 33: "Supplementary accounting and administration",
    34: "Unknown", 35: "Cannot read or write", 36: "Can read without having a 4th year of schooling",
    37: "Basic education 1st cycle (4th/5th year)", 38: "Basic education 2nd cycle (6th/7th/8th year)",
    39: "Technological specialization course", 40: "Higher education - degree (1st cycle)",
    41: "Specialized higher studies course", 42: "Professional higher technical course",
    43: "Higher education - master (2nd cycle)", 44: "Higher education - doctorate (3rd cycle)"}
OCCUPATION = {
    0: "Student", 1: "Legislative and executive representatives, directors and executive managers",
    2: "Specialists in intellectual and scientific activities", 3: "Intermediate level technicians and professions",
    4: "Administrative staff", 5: "Personal services, security and safety workers and sellers",
    6: "Farmers and skilled workers in agriculture, fisheries and forestry",
    7: "Skilled workers in industry, construction and craftsmen",
    8: "Installation and machine operators and assembly workers", 9: "Unskilled workers",
    10: "Armed forces professions", 90: "Other situation", 99: "(blank)", 101: "Armed forces officers",
    102: "Armed forces sergeants", 103: "Other armed forces personnel",
    112: "Directors of administrative and commercial services", 114: "Hotel, catering, trade and other services directors",
    121: "Specialists in physical sciences, mathematics, engineering and related techniques", 122: "Health professionals",
    123: "Teachers", 124: "Specialists in finance, accounting, administrative organization, public and commercial relations",
    125: "Specialists in information and communication technologies",
    131: "Intermediate level science and engineering technicians", 132: "Intermediate level health technicians and professionals",
    134: "Intermediate level technicians from legal, social, sports, cultural and similar services",
    135: "Information and communication technology technicians",
    141: "Office workers, secretaries and data processing operators",
    143: "Data, accounting, statistical, financial services and registry-related operators",
    144: "Other administrative support staff", 151: "Personal service workers", 152: "Sellers",
    153: "Personal care workers and the like", 154: "Protection and security services personnel",
    161: "Market-oriented farmers and skilled agricultural and animal production workers",
    163: "Subsistence farmers, livestock keepers, fishermen, hunters and gatherers",
    171: "Skilled construction workers and the like, except electricians",
    172: "Skilled workers in metallurgy, metalworking and similar",
    173: "Skilled workers in printing, precision instruments, jewellery, crafts and the like",
    174: "Skilled workers in electricity and electronics",
    175: "Workers in food processing, woodworking, clothing and other industries and crafts",
    181: "Fixed plant and machine operators", 182: "Assembly workers", 183: "Vehicle drivers and mobile equipment operators",
    191: "Cleaning workers", 192: "Unskilled workers in agriculture, animal production, fisheries and forestry",
    193: "Unskilled workers in extractive industry, construction, manufacturing and transport",
    194: "Meal preparation assistants", 195: "Street vendors (except food) and street service providers"}
NAMES = {"Marital status": "marital_status", "Application mode": "application_mode", "Application order": "application_order",
         "Course": "course", "Daytime/evening attendance": "attendance", "Previous qualification": "previous_qualification",
         "Previous qualification (grade)": "previous_qualification_grade", "Nacionality": "nationality",
         "Mother's qualification": "mother_qualification", "Father's qualification": "father_qualification",
         "Mother's occupation": "mother_occupation", "Father's occupation": "father_occupation",
         "Admission grade": "admission_grade", "Displaced": "displaced", "Educational special needs": "special_needs",
         "Debtor": "debtor", "Tuition fees up to date": "tuition_up_to_date", "Gender": "sex",
         "Scholarship holder": "scholarship", "Age at enrollment": "age_at_enrolment", "International": "international",
         "Unemployment rate": "unemployment_rate", "Inflation rate": "inflation_rate", "GDP": "gdp", "Target": "outcome"}
for _sem in ("1st", "2nd"):
    for _old, _new in [("credited", "credited"), ("enrolled", "enrolled"), ("evaluations", "evaluations"), ("approved", "approved"),
                       ("grade", "grade"), ("without evaluations", "without_evaluations")]:
        NAMES[f"Curricular units {_sem} sem ({_old})"] = f"sem{_sem[0]}_{_new}"


def dropout():
    """The UCI file, with nothing changed but the form: no row is added, removed or altered.

    Columns get short names, category codes are written as the words of the UCI variables table, and one column
    is added: dropout = 1 where the outcome is "Dropout"."""
    import pandas as pd
    src = os.path.join(HERE, "dropout", "dropout_original.csv")
    df = pd.read_csv(src, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]                 # one name ends in a tab in the original file
    assert df.shape == (4424, 37), df.shape
    assert set(df.columns) == set(NAMES), "unexpected columns"
    df = df.rename(columns=NAMES)
    df["course"] = df["course"].map(COURSES)
    df["marital_status"] = df["marital_status"].map(MARITAL)
    df["application_mode"] = df["application_mode"].map(APPLICATION_MODE)
    df["nationality"] = df["nationality"].map(NATIONALITY)
    for col in ["previous_qualification", "mother_qualification", "father_qualification"]:
        df[col] = df[col].map(QUALIFICATION)
    for col in ["mother_occupation", "father_occupation"]:
        df[col] = df[col].map(OCCUPATION)
    df["attendance"] = df["attendance"].map({1: "daytime", 0: "evening"})
    df["sex"] = df["sex"].map({1: "M", 0: "F"})
    for col in ["displaced", "special_needs", "debtor", "tuition_up_to_date", "scholarship", "international"]:
        df[col] = df[col].map({1: "yes", 0: "no"})
    assert not df.isna().any().any(), "a code without a name"
    df["dropout"] = (df["outcome"] == "Dropout").astype(int)
    out = os.path.join(HERE, "dropout", "dropout_students.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}  {df.shape}")
    print("   outcome:", df["outcome"].value_counts().to_dict())
    print(f"   dropout = 1 for {df['dropout'].sum()} of {len(df)} students ({df['dropout'].mean():.1%})")


# ── Day 5: tomato leaves ────────────────────────────────────────────────────────
TOMATO = {
    "Tomato___healthy": "healthy",
    "Tomato___Early_blight": "early_blight",
    "Tomato___Late_blight": "late_blight",
    "Tomato___Leaf_Mold": "leaf_mold",
}


def leaf_id(fname):
    """'<uuid>___GHLB_PS Leaf 46.2 Day 18.JPG' -> 'ghlb_ps_leaf_46'.

    For tomato, PlantVillage holds several shots of the same leaf: 'Leaf 46', 'Leaf 46.1', 'Leaf 46.2',
    and the same leaf on another day. They share an id here, so a split can keep them on the same side.
    The first letters say where the photograph was taken (RS, GH, Crnl)."""
    s = os.path.splitext(fname)[0].split("___")[-1]
    s = re.sub(r"\s+copy(\s+\d+)?$", "", s, flags=re.I)
    s = re.sub(r"\s+Day\s+\d+$", "", s, flags=re.I)
    s = re.sub(r"(?<=\d)\.\d+$", "", s)
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def tomato(pv_root):
    from PIL import Image
    rng = np.random.default_rng(SEED)
    out_root = os.path.join(HERE, "tomato_leaves")
    rows = []
    for src_name, label in TOMATO.items():
        src = os.path.join(pv_root, "raw", "color", src_name)
        groups = collections.defaultdict(list)
        for f in sorted(os.listdir(src)):
            groups[leaf_id(f)].append(f)
        order = sorted(groups)
        rng.shuffle(order)
        chosen = []
        for g in order:                       # whole leaves, until the class is full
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
        print(f"{label:22s} {PER_CLASS} images of {len(counter)} leaves")
    with open(os.path.join(HERE, "tomato_leaves.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "label", "photo_id"])
        w.writerows(sorted(rows))
    print("wrote tomato_leaves.csv", len(rows))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "student":
        student()
    elif len(sys.argv) >= 3 and sys.argv[1] == "maize":
        maize(sys.argv[2])
    elif len(sys.argv) >= 2 and sys.argv[1] == "dropout":
        dropout()
    elif len(sys.argv) >= 3 and sys.argv[1] == "tomato":
        tomato(sys.argv[2])
    else:
        sys.exit(__doc__)
