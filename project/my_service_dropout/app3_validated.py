"""Step 3: the same service, with an input contract and clear error messages."""
import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from local_docs import use_local_docs

MODELS = Path(__file__).parent / "models"
try:
    pipeline = joblib.load(MODELS / "student_risk.joblib")
    info = json.loads((MODELS / "student_risk.json").read_text())
except FileNotFoundError:
    pipeline, info = None, None             # the service still starts, and /health says what is wrong


class Student(BaseModel):
    """One student, as known at the end of the first semester."""
    model_config = ConfigDict(extra="forbid")          # an unknown field is an error, not something to ignore

    marital_status: Literal['divorced', 'facto union', 'legally separated', 'married', 'single', 'widower']
    application_mode: Literal['1st phase - general contingent', '1st phase - special contingent (Azores Island)', '1st phase - special contingent (Madeira Island)', '2nd phase - general contingent', '3rd phase - general contingent', 'Change of course', 'Change of institution/course', 'Change of institution/course (international)', 'Holders of other higher courses', 'International student (bachelor)', 'Ordinance No. 533-A/99, item b2 (different plan)', 'Ordinance No. 533-A/99, item b3 (other institution)', 'Ordinance No. 612/93', 'Ordinance No. 854-B/99', 'Over 23 years old', 'Short cycle diploma holders', 'Technological specialization diploma holders', 'Transfer']
    application_order: int = Field(ge=0, le=9)
    course: Literal['Advertising and Marketing Management', 'Agronomy', 'Animation and Multimedia Design', 'Basic Education', 'Biofuel Production Technologies', 'Communication Design', 'Equinculture', 'Informatics Engineering', 'Journalism and Communication', 'Management', 'Management (evening attendance)', 'Nursing', 'Oral Hygiene', 'Social Service', 'Social Service (evening attendance)', 'Tourism', 'Veterinary Nursing']
    attendance: Literal['daytime', 'evening']
    previous_qualification: Literal['10th year of schooling', '10th year of schooling - not completed', '11th year of schooling - not completed', '12th year of schooling - not completed', 'Basic education 2nd cycle (6th/7th/8th year)', 'Basic education 3rd cycle (9th/10th/11th year)', 'Frequency of higher education', "Higher education - bachelor's degree", 'Higher education - degree', 'Higher education - degree (1st cycle)', 'Higher education - doctorate', 'Higher education - master (2nd cycle)', "Higher education - master's", 'Other - 11th year of schooling', 'Professional higher technical course', 'Secondary education (12th year)', 'Technological specialization course']
    previous_qualification_grade: float = Field(ge=0, le=200)
    nationality: Literal['Angolan', 'Brazilian', 'Cape Verdean', 'Colombian', 'Cuban', 'Dutch', 'English', 'German', 'Guinean', 'Italian', 'Lithuanian', 'Mexican', 'Moldova (Republic of)', 'Mozambican', 'Portuguese', 'Romanian', 'Russian', 'Santomean', 'Spanish', 'Turkish', 'Ukrainian']
    mother_qualification: Literal['10th year of schooling', '11th year of schooling - not completed', '12th year of schooling - not completed', '2nd cycle of the general high school course', '7th year (old)', '7th year of schooling', '8th year of schooling', '9th year of schooling - not completed', 'Basic education 1st cycle (4th/5th year)', 'Basic education 2nd cycle (6th/7th/8th year)', 'Basic education 3rd cycle (9th/10th/11th year)', 'Can read without having a 4th year of schooling', 'Cannot read or write', 'Frequency of higher education', 'General commerce course', "Higher education - bachelor's degree", 'Higher education - degree', 'Higher education - degree (1st cycle)', 'Higher education - doctorate', 'Higher education - doctorate (3rd cycle)', 'Higher education - master (2nd cycle)', "Higher education - master's", 'Other - 11th year of schooling', 'Professional higher technical course', 'Secondary education (12th year)', 'Specialized higher studies course', 'Technical-professional course', 'Technological specialization course', 'Unknown']
    father_qualification: Literal['10th year of schooling', '11th year of schooling - not completed', '12th year of schooling - not completed', '2nd cycle of the general high school course', '2nd year complementary high school course', '7th year (old)', '7th year of schooling', '8th year of schooling', '9th year of schooling - not completed', 'Basic education 1st cycle (4th/5th year)', 'Basic education 2nd cycle (6th/7th/8th year)', 'Basic education 3rd cycle (9th/10th/11th year)', 'Can read without having a 4th year of schooling', 'Cannot read or write', 'Complementary high school course', 'Complementary high school course - not concluded', 'Frequency of higher education', 'General commerce course', 'General course of administration and commerce', "Higher education - bachelor's degree", 'Higher education - degree', 'Higher education - degree (1st cycle)', 'Higher education - doctorate', 'Higher education - doctorate (3rd cycle)', 'Higher education - master (2nd cycle)', "Higher education - master's", 'Other - 11th year of schooling', 'Professional higher technical course', 'Secondary education (12th year)', 'Specialized higher studies course', 'Supplementary accounting and administration', 'Technical-professional course', 'Technological specialization course', 'Unknown']
    mother_occupation: Literal['(blank)', 'Administrative staff', 'Armed forces professions', 'Cleaning workers', 'Data, accounting, statistical, financial services and registry-related operators', 'Farmers and skilled workers in agriculture, fisheries and forestry', 'Health professionals', 'Installation and machine operators and assembly workers', 'Intermediate level health technicians and professionals', 'Intermediate level science and engineering technicians', 'Intermediate level technicians and professions', 'Intermediate level technicians from legal, social, sports, cultural and similar services', 'Legislative and executive representatives, directors and executive managers', 'Meal preparation assistants', 'Office workers, secretaries and data processing operators', 'Other administrative support staff', 'Other situation', 'Personal care workers and the like', 'Personal service workers', 'Personal services, security and safety workers and sellers', 'Sellers', 'Skilled construction workers and the like, except electricians', 'Skilled workers in industry, construction and craftsmen', 'Skilled workers in printing, precision instruments, jewellery, crafts and the like', 'Specialists in information and communication technologies', 'Specialists in intellectual and scientific activities', 'Student', 'Teachers', 'Unskilled workers', 'Unskilled workers in agriculture, animal production, fisheries and forestry', 'Unskilled workers in extractive industry, construction, manufacturing and transport', 'Workers in food processing, woodworking, clothing and other industries and crafts']
    father_occupation: Literal['(blank)', 'Administrative staff', 'Armed forces officers', 'Armed forces professions', 'Armed forces sergeants', 'Assembly workers', 'Data, accounting, statistical, financial services and registry-related operators', 'Directors of administrative and commercial services', 'Farmers and skilled workers in agriculture, fisheries and forestry', 'Fixed plant and machine operators', 'Health professionals', 'Hotel, catering, trade and other services directors', 'Information and communication technology technicians', 'Installation and machine operators and assembly workers', 'Intermediate level health technicians and professionals', 'Intermediate level science and engineering technicians', 'Intermediate level technicians and professions', 'Intermediate level technicians from legal, social, sports, cultural and similar services', 'Legislative and executive representatives, directors and executive managers', 'Market-oriented farmers and skilled agricultural and animal production workers', 'Meal preparation assistants', 'Office workers, secretaries and data processing operators', 'Other administrative support staff', 'Other armed forces personnel', 'Other situation', 'Personal care workers and the like', 'Personal service workers', 'Personal services, security and safety workers and sellers', 'Protection and security services personnel', 'Sellers', 'Skilled construction workers and the like, except electricians', 'Skilled workers in electricity and electronics', 'Skilled workers in industry, construction and craftsmen', 'Skilled workers in metallurgy, metalworking and similar', 'Specialists in finance, accounting, administrative organization, public and commercial relations', 'Specialists in intellectual and scientific activities', 'Specialists in physical sciences, mathematics, engineering and related techniques', 'Street vendors (except food) and street service providers', 'Student', 'Subsistence farmers, livestock keepers, fishermen, hunters and gatherers', 'Teachers', 'Unskilled workers', 'Unskilled workers in agriculture, animal production, fisheries and forestry', 'Unskilled workers in extractive industry, construction, manufacturing and transport', 'Vehicle drivers and mobile equipment operators', 'Workers in food processing, woodworking, clothing and other industries and crafts']
    admission_grade: float = Field(ge=0, le=200)
    displaced: Literal['no', 'yes']
    special_needs: Literal['no', 'yes']
    sex: Literal['F', 'M']
    scholarship: Literal['no', 'yes']
    age_at_enrolment: int = Field(ge=15, le=80)
    international: Literal['no', 'yes']
    sem1_credited: int = Field(ge=0, le=30)
    sem1_enrolled: int = Field(ge=0, le=30)
    sem1_evaluations: int = Field(ge=0, le=60)
    sem1_approved: int = Field(ge=0, le=30)
    sem1_grade: float = Field(ge=0, le=20)
    sem1_without_evaluations: int = Field(ge=0, le=30)
    unemployment_rate: float = Field(ge=0, le=30)
    inflation_rate: float = Field(ge=-5, le=15)
    gdp: float = Field(ge=-10, le=10)


class Prediction(BaseModel):
    risk: float = Field(description="Estimated probability of leaving without a degree, from 0 to 1")
    flagged: bool = Field(description="True if the risk reaches the threshold agreed with the course director")
    threshold: float


app = FastAPI(title="Student risk service", version="1.0", docs_url=None, redoc_url=None)
use_local_docs(app)


@app.get("/")
def home():
    return {"service": app.title, "version": app.version, "documentation": "/docs"}


@app.get("/health")
def health():
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The model file is missing. Run Part 1 of Lab 7 to create it.")
    return {"status": "ok", **info}


@app.post("/predict", response_model=Prediction)
def predict(student: Student):
    if pipeline is None:
        raise HTTPException(status_code=503, detail="The model file is missing. Run Part 1 of Lab 7 to create it.")
    row = pd.DataFrame([student.model_dump()]).replace({None: np.nan})
    risk = float(pipeline.predict_proba(row)[0, 1])
    return Prediction(risk=round(risk, 3), flagged=risk >= info["threshold"], threshold=info["threshold"])
