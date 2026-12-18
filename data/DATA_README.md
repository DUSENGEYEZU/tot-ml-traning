# The two datasets used in this training

Both are small on purpose: every lab runs on an ordinary laptop without a GPU
and without an internet connection.

| | Student performance | Maize leaves |
|---|---|---|
| Kind | table | images |
| Used on | Day 1, Day 2, Day 4, Day 5 | Day 3 |
| Size | 656 rows × 33 columns | 800 JPEG images, 128 × 128 pixels |
| Task | predict whether a student passes | recognise the disease on a leaf (4 classes) |
| Files | `student/student_raw.csv` | `maize_leaves/<class>/*.jpg`, `maize_leaves.csv` |

---

## 1. Student performance

### Where it comes from

P. Cortez (2008). *Student Performance* [Dataset]. UCI Machine Learning
Repository. <https://doi.org/10.24432/C5TG7T>. Licence: CC BY 4.0.

Described in: P. Cortez and A. Silva, "Using Data Mining to Predict Secondary
School Student Performance", *Proc. 5th Future Business Technology
Conference (FUBUTEC 2008)*, pp. 5–12.

Records of 649 students of two Portuguese secondary schools, Portuguese
language course: 30 background and school-life attributes plus three grades.

### The files

| file | what it is |
|---|---|
| `student/student-por.csv` | The original file, **unchanged**. 649 rows, 33 columns, separated by `;`. |
| `student/student_raw.csv` | The file the labs start from. Same students, separated by `,`, **with defects added on purpose** so that Lab 1 has real cleaning work to do. |
| `student/student_clean.csv` | What Lab 1 produces from `student_raw.csv`: duplicates removed, spelling made consistent, the two impossible values turned into missing values, and a column `passed` added. 649 rows, 34 columns. Labs 2 onwards start from this file. It is included ready-made, so a later lab does not depend on having finished Lab 1; running Lab 1 writes the same file again. |

`student_raw.csv` is not the original data. It was produced by
`prepare_data.py student`, which adds the following and nothing else:

| defect | where | how many |
|---|---|---|
| missing values | `absences`, `internet`, `Medu`, `famrel` | 27, 20, 19, 13 cells |
| inconsistent spelling | `school` written `gp` / `ms` instead of `GP` / `MS` | 12 rows |
| | `sex` written `Female` / `Male` instead of `F` / `M` | 9 rows |
| | spaces around the value in `Mjob` (`" teacher "`) | 10 rows |
| impossible values | `age` = 180; `absences` = -4 | 1 row each |
| duplicate rows | exact copies of existing rows | 7 rows |

After Lab 1 has removed the duplicates you are back to the 649 real students.

### The columns

| column | meaning | values |
|---|---|---|
| `school` | school | `GP` (Gabriel Pereira), `MS` (Mousinho da Silveira) |
| `sex` | sex | `F`, `M` |
| `age` | age in years | 15–22 |
| `address` | home address | `U` urban, `R` rural |
| `famsize` | family size | `LE3` ≤ 3, `GT3` > 3 |
| `Pstatus` | parents' cohabitation status | `T` together, `A` apart |
| `Medu`, `Fedu` | mother's, father's education | 0 none, 1 primary (4th grade), 2 5th–9th grade, 3 secondary, 4 higher |
| `Mjob`, `Fjob` | mother's, father's job | `teacher`, `health`, `services`, `at_home`, `other` |
| `reason` | reason for choosing this school | `home`, `reputation`, `course`, `other` |
| `guardian` | guardian | `mother`, `father`, `other` |
| `traveltime` | home-to-school travel time | 1 < 15 min, 2 15–30 min, 3 30–60 min, 4 > 1 h |
| `studytime` | weekly study time | 1 < 2 h, 2 2–5 h, 3 5–10 h, 4 > 10 h |
| `failures` | number of past class failures | 0–3 (3 means three or more) |
| `schoolsup` | extra educational support | `yes`, `no` |
| `famsup` | family educational support | `yes`, `no` |
| `paid` | extra paid classes in the subject | `yes`, `no` |
| `activities` | extra-curricular activities | `yes`, `no` |
| `nursery` | attended nursery school | `yes`, `no` |
| `higher` | wants to take higher education | `yes`, `no` |
| `internet` | internet access at home | `yes`, `no` |
| `romantic` | in a romantic relationship | `yes`, `no` |
| `famrel` | quality of family relationships | 1 very bad – 5 excellent |
| `freetime` | free time after school | 1 very low – 5 very high |
| `goout` | going out with friends | 1 very low – 5 very high |
| `Dalc`, `Walc` | workday, weekend alcohol consumption | 1 very low – 5 very high |
| `health` | current health status | 1 very bad – 5 very good |
| `absences` | number of school absences | 0–32 |
| `G1`, `G2` | first-period, second-period grade | 0–20 |
| `G3` | **final grade** | 0–20 (0–19 occur) |

### The task we set

**Target:** `passed` = 1 if `G3` ≥ 10 (the Portuguese pass mark), otherwise 0.
556 rows pass and 100 fail in `student_raw.csv` (549 and 100 among the 649
real students): the classes are **imbalanced**, about 85% to 15%. Day 2 uses
this.

**`G1` and `G2` are not used as features.** They are earlier grades in the
same course and predict `G3` almost perfectly. A model meant to warn a teacher
*at the start of the year* cannot know them yet. Using them would be target
leakage, which is the subject of Lab 1.

---

## 2. Maize leaves

### Where it comes from

A subset of the **PlantVillage** dataset: D. P. Hughes and M. Salathé (2015),
"An open access repository of images on plant health to enable the
development of mobile disease diagnostics", arXiv:1511.08060; used in
S. P. Mohanty, D. P. Hughes and M. Salathé (2016), "Using Deep Learning for
Image-Based Plant Disease Detection", *Frontiers in Plant Science* 7:1419,
<https://doi.org/10.3389/fpls.2016.01419>.

Taken from <https://github.com/spMohanty/PlantVillage-Dataset>, folder
`raw/color`, commit `7f7ecc7e`, the four `Corn_(maize)___*` classes.

**Licence note.** PlantVillage is published as an open-access research
dataset; the GitHub repository itself carries no licence file. The subset is
included here for teaching, with the citation above. Check the terms before
redistributing it outside this training.

### What is in the subset

`prepare_data.py maize` picked 200 images per class at random (fixed seed) and
resized them from 256 × 256 to 128 × 128 pixels.

| class (folder name) | images | different photographs |
|---|---|---|
| `healthy` | 200 | 98 |
| `common_rust` | 200 | 200 |
| `northern_leaf_blight` | 200 | 182 |
| `gray_leaf_spot` | 200 | 175 |

`maize_leaves.csv` lists every image:

| column | meaning |
|---|---|
| `file` | path under `maize_leaves/`, for example `healthy/r_s_hl_0598_1.jpg` |
| `label` | the class |
| `photo_id` | identifies the original photograph |

### Two things to know before training on it

**Several images can come from one photograph.** PlantVillage contains
different crops of the same photograph (the original files are named
`… copy`, `… copy 2`). They share a `photo_id`. If one crop lands in the
training set and another in the test set, the test is no longer a test of
unseen leaves. Split by `photo_id`, not by image. Day 3 shows the difference.

**The backgrounds differ between classes.** Healthy leaves fill the whole
frame; 170 of the 200 `common_rust` images have a black background; most
images of the two other diseases (173 and 161 of 200) show a grey surface
behind the leaf. A network can score well by
looking at the background instead of the leaf. Day 3 uses Grad-CAM to see
whether it does.

---

## Rebuilding the files

```
python prepare_data.py student
python prepare_data.py maize /path/to/PlantVillage-Dataset
```

The first command needs only `student/student-por.csv`. The second needs a
copy of the PlantVillage repository. Both use a fixed random seed: the first reproduces `student_raw.csv` byte for
byte, the second selects the same 800 images.
