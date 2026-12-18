# The datasets used in this training

All are small on purpose: every lab runs on an ordinary laptop without a GPU
and without an internet connection. Sections 1 and 2 describe the two datasets
of the labs; section 3 describes two more, prepared for the Day 5 project.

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

## 3. Two more datasets, for the Day 5 project

Made for the teams of Day 5, in the same way as the two datasets above: one
table and one set of leaf photographs, small enough for a laptop, ready to
load. `project/Day5_datasets.md` shows the first cells to run.

| | Student dropout | Tomato leaves |
|---|---|---|
| Kind | table | images |
| Size | 4,424 rows × 38 columns | 800 JPEG images, 128 × 128 pixels |
| Task | predict whether a student leaves without a degree | recognise the disease on a leaf (4 classes) |
| Files | `dropout/dropout_students.csv` | `tomato_leaves/<class>/*.jpg`, `tomato_leaves.csv` |
| Like | the student table of Days 1, 2 and 4 | the maize leaves of Day 3 |

Neither has been through a lab: nobody has written the guide for them yet.
That is the work of the teams. What is written below is what was found while
the files were prepared; it is a start, not a complete list.

### 3.1 Student dropout

#### Where it comes from

V. Realinho, M. Vieira Martins, J. Machado and L. Baptista (2021). *Predict
Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning
Repository. <https://doi.org/10.24432/C5MC89>. Licence: CC BY 4.0.

Described in: V. Realinho, J. Machado, L. Baptista and M. V. Martins,
"Predicting Student Dropout and Academic Success", *Data* 7(11):146, 2022,
<https://doi.org/10.3390/data7110146>.

Records of 4,424 students of the Polytechnic Institute of Portalegre
(Portugal), enrolled between 2008/09 and 2018/19 in 17 undergraduate degrees:
what the institute knew on the day of enrolment, the results of the first two
semesters, and what had become of the student at the end of the normal
duration of the course.

#### The files

| file | what it is |
|---|---|
| `dropout/dropout_original.csv` | The file `data.csv` of the UCI repository, **unchanged**. 4,424 rows, 37 columns, separated by `;`, categories written as code numbers. |
| `dropout/dropout_students.csv` | The file to work from. The same 4,424 students in the same order, separated by `,`. |

`dropout_students.csv` was produced by `prepare_data.py dropout`. It changes
the form and nothing else:

- the columns have short names without spaces (`Curricular units 1st sem (approved)` → `sem1_approved`);
- the category codes are written as the words of the UCI variables table (`9500` → `Nursing`, `1` → `yes`);
- the column `Target` is called `outcome`, and one column is added: `dropout` = 1 where `outcome` is `Dropout`, otherwise 0.

No row was added, removed or changed, and **no defects were added** (unlike
`student_raw.csv`). There are no empty cells and no duplicate rows.

`dropout_original.csv` was not downloaded from the UCI server, which could
not be reached while the files were prepared, but from a public copy. It has
the size that UCI lists for `data.csv` (520.7 KB), and the 4,424 rows, 37
columns and the three class counts published for the dataset. Its SHA-256 checksum begins
`3ef126de5cefff26`. To be certain, download `data.csv` from the DOI above and
compare.

#### The columns

**Known on the day of enrolment** (24 columns)

| column | meaning | values |
|---|---|---|
| `marital_status` | marital status | `single` (3,919), `married`, `divorced`, `facto union`, `legally separated`, `widower` |
| `application_mode` | the route by which the student applied | 18 values, for example `1st phase - general contingent`, `Over 23 years old`, `Transfer` |
| `application_order` | which choice this course was | 0 first choice … 9 last choice |
| `course` | the degree | 17 values, from `Nursing` (766 students) to `Biofuel Production Technologies` (12) |
| `attendance` | daytime or evening classes | `daytime`, `evening` |
| `previous_qualification` | highest qualification before enrolment | 17 values; `Secondary education (12th year)` for 3,717 students |
| `previous_qualification_grade` | grade of that qualification | 95–190 (scale 0–200) |
| `nationality` | nationality | 21 values; `Portuguese` for 4,314 students |
| `mother_qualification`, `father_qualification` | parents' highest qualification | 29 and 34 values; `Unknown` for 130 and 112 students |
| `mother_occupation`, `father_occupation` | parents' occupation | 32 and 46 values; `(blank)` for 17 and 19 students, `Other situation` for 70 and 65 |
| `admission_grade` | admission grade | 95–190 (scale 0–200) |
| `displaced` | displaced student: the source does not define the word; in Portugal it usually means living away from the family home to study | `yes` (2,426), `no` |
| `special_needs` | educational special needs | `yes` (51), `no` |
| `debtor` | has a debt (the source does not say more) | `yes` (503), `no` |
| `tuition_up_to_date` | tuition fees paid up to date | `yes`, `no` (528) |
| `sex` | sex | `F` (2,868), `M` (1,556) |
| `scholarship` | holds a scholarship | `yes` (1,099), `no` |
| `age_at_enrolment` | age in years at enrolment | 17–70, median 20 |
| `international` | international student | `yes` (110), `no` |
| `unemployment_rate`, `inflation_rate`, `gdp` | the economy of the country at the time: unemployment (%), inflation (%), and "GDP" (the source says no more; the values look like growth in %) | 7.6–16.2, −0.8–3.7, −4.06–3.51 |

**Known after the first semester** (6 columns), **and after the second** (6 columns)

| column | meaning | values |
|---|---|---|
| `sem1_credited`, `sem2_credited` | curricular units credited from earlier studies | 0–20, 0–19 |
| `sem1_enrolled`, `sem2_enrolled` | units the student enrolled in | 0–26, 0–23 |
| `sem1_evaluations`, `sem2_evaluations` | number of evaluations (examinations) taken | 0–45, 0–33 |
| `sem1_approved`, `sem2_approved` | units passed | 0–26, 0–20 |
| `sem1_grade`, `sem2_grade` | average grade of the semester | 0–18.9, 0–18.6 (scale 0–20) |
| `sem1_without_evaluations`, `sem2_without_evaluations` | units without any evaluation | 0–12 |

**The result**

| column | meaning | values |
|---|---|---|
| `outcome` | the student's situation at the end of the normal duration of the course | `Graduate` 2,209, `Dropout` 1,421, `Enrolled` 794 |
| `dropout` | **the target we suggest**: 1 = `Dropout` | 1 for 1,421 students (32.1%), 0 for 3,003 |

The names of the categories are the English of the source, kept as they are
(`facto union`, `Frequency of higher education`). The complete code tables
are in `prepare_data.py`.

#### The task we suggest

**Target:** `dropout`. The user is a course director who wants to know, early,
which students to offer support to.

**Which columns may the model use? That depends on the day on which it
speaks.** This is the question of `G1` and `G2` again (Lab 1, Part 3), and
here the answer changes the result even more:

| the model may use | columns | ROC-AUC |
|---|---|---|
| what is known on the day of enrolment | 24 | 0.821 (standard deviation 0.011) |
| … and the first semester | 30 | 0.904 (0.009) |
| … and both semesters | 36 | 0.920 (0.008) |

Measured with the leakage-free pipeline of Lab 1 around a logistic regression
with its default settings, three times 5-fold cross-validation on 3,539
training students (split 80/20, stratified, `random_state=42`). No test set
has been opened. These are starting points to improve on, not results to
reach.

#### Five things to know before training on it

**There are three outcomes, not two.** 794 students were still enrolled when
the data were collected: they have neither graduated nor left. `dropout`
counts them as 0. A team may also remove them (3,630 students remain, 39.1%
dropouts) or predict three classes. Each choice answers a different question;
say in the report which one you took.

**Two payment columns may be consequences, not causes.** Of the 528 students
whose tuition fees are not up to date, 457 are dropouts. The source does not
say on which day `tuition_up_to_date` and `debtor` were recorded. If it was
at the end, a student who has left has stopped paying, and the column tells
the model the answer. Without these two columns the enrolment-day model has a
ROC-AUC of 0.765 (0.012), not 0.821. Decide, and write down why.

**A zero is not always a grade.** `sem1_grade` is 0 for 718 students; they
passed no unit, or took no evaluation. 180 students are enrolled in 0 units
in both semesters, and 75 of these are graduates. The source does not explain
them. Look at such rows before a model learns from them.

**"Unknown" is written in words.** The file has no empty cells, so
`isna()` finds nothing and the imputer has nothing to do. The missing
information is there all the same: `Unknown`, `(blank)`, `Other situation`.
And many categories are rare: 32 of the 46 values of `father_occupation`
occur fewer than 10 times.

**The groups differ, and a model will repeat it.** 45.1% of the men are
dropouts and 25.1% of the women; 12.2% of the scholarship holders and 38.7%
of the others; 15% in `Nursing` and 55% in `Equinculture` (and 8 of the 12
students of `Biofuel Production Technologies`); 21.2% of those
enrolled at 20 or younger and 54.1% of those enrolled at 30 or older. Check
the errors of your model group by group (Lab 6, Part 1), and think about
what a flag means for a student of each group.

One more remark: the three economy columns have only 10 different
combinations. They say in which year a student enrolled more than anything
about the student.

### 3.2 Tomato leaves

#### Where it comes from

The same source as the maize leaves, with the same citation and the same
licence note (section 2): the PlantVillage dataset, from
<https://github.com/spMohanty/PlantVillage-Dataset>, folder `raw/color`,
commit `7f7ecc7e`. Four of its ten tomato classes: `Tomato___healthy` (1,591
images in the source), `Tomato___Early_blight` (1,000), `Tomato___Late_blight`
(1,909) and `Tomato___Leaf_Mold` (952).

#### What is in the subset

`prepare_data.py tomato` picked 200 images per class at random (fixed seed),
always all the images of a leaf together, and resized them from 256 × 256 to
128 × 128 pixels. Nothing else was done to them.

| class (folder name) | images | different leaves |
|---|---|---|
| `healthy` | 200 | 171 |
| `early_blight` | 200 | 200 |
| `late_blight` | 200 | 158 |
| `leaf_mold` | 200 | 200 |

`tomato_leaves.csv` has the same three columns as `maize_leaves.csv`: `file`
(for example `late_blight/ghlb2_leaf_154_2.jpg`), `label` and `photo_id`.

#### Three things to know before training on it

**Several images can show the same leaf.** In the source, some leaves were
photographed more than once, and some again on a later day (`Leaf 46`,
`Leaf 46.1`, `Leaf 46.2 Day 18`). They share a `photo_id`: 27 healthy and
20 late-blight leaves have more than one image, one of them nine. Split by
`photo_id`, not by image, as in Lab 5.

**The classes were not photographed in the same way.** The first letters of a
file name say which series of photographs an image comes from:

| class | `rs` | `gh` | `ghlb…` | `crnl` |
|---|---|---|---|---|
| `healthy` | 128 | 72 | | |
| `early_blight` | 200 | | | |
| `late_blight` | 90 | | 110 | |
| `leaf_mold` | | | | 200 |

All 200 images of leaf mold come from a series that contains no other class,
and so do 110 of the late-blight images. The backgrounds follow the series:
20 late-blight images have a black background (all of the series `ghlb_ps`),
and the surface under the leaf is clearly bluish in 47 of the 200 leaf-mold
images and in 7 of the 600 others; elsewhere it is grey. A network can
learn the series instead of the disease. It is the problem of Day 3 again, in
a less obvious form.

**Measured, not guessed.** The notebook of Lab 5 was run on these images with
three lines changed, and nothing else:

| | tomato leaves | maize leaves (Day 3) |
|---|---|---|
| final network of Lab 5, validation accuracy | 0.900 | 0.913 |
| the same network, test accuracy | 0.875 | 0.925 |
| test images with a black frame of 2 pixels (Lab 6, Part 3) | 0.831 | 0.263 |
| a random forest that sees only the four corner pixels (Lab 6b, Part 1) | 0.681 | 0.800 |

Four corner pixels, where there is no leaf, give the right class for two
images in three; guessing gives one in four. The black frame hurts much less
than on the maize leaves, and it pushes images towards `late_blight`, the
class that has the black backgrounds: of the 160 validation images the
network calls 43 late blight without the frame and 59 with it. So a shortcut
is there, and it is not the same one as on Day 3. Finding out what this
network looks at, and whether the repair of Lab 6b works here, is a project.
The test images have now been used once, for the table above.

These are laboratory photographs of single leaves on a plain surface, as for
maize. A network trained on them has not seen a leaf on a plant.

---

## Rebuilding the files

```
python prepare_data.py student
python prepare_data.py maize /path/to/PlantVillage-Dataset
python prepare_data.py dropout
python prepare_data.py tomato /path/to/PlantVillage-Dataset
```

The first command needs only `student/student-por.csv`, the third only
`dropout/dropout_original.csv`. The second and the fourth need a copy of the
PlantVillage repository. All use a fixed random seed where they choose: the
first reproduces `student_raw.csv` byte for byte, the second and the fourth
select the same 800 images each.
