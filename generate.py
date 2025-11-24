import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 5000

print("Generating realistic dataset (without income column)...")
print(f"Number of samples: {n_samples}")

# ===== GENERATE ID AND NAME =====

# Generate unique IDs
employee_id = [f"EMP{str(i).zfill(6)}" for i in range(1, n_samples + 1)]

# Generate realistic names
first_names = ['James', 'Mary', 'John', 'Patricia', 'Robert', 'Jennifer', 'Michael', 'Linda', 
               'William', 'Barbara', 'David', 'Elizabeth', 'Richard', 'Susan', 'Joseph', 'Jessica',
               'Thomas', 'Sarah', 'Charles', 'Karen', 'Christopher', 'Nancy', 'Daniel', 'Lisa',
               'Matthew', 'Betty', 'Anthony', 'Margaret', 'Mark', 'Sandra', 'Donald', 'Ashley',
               'Steven', 'Kimberly', 'Paul', 'Emily', 'Andrew', 'Donna', 'Joshua', 'Michelle',
               'Kenneth', 'Carol', 'Kevin', 'Amanda', 'Brian', 'Dorothy', 'George', 'Melissa',
               'Edward', 'Deborah', 'Ronald', 'Stephanie', 'Timothy', 'Rebecca', 'Jason', 'Sharon',
               'Jeffrey', 'Laura', 'Ryan', 'Cynthia', 'Jacob', 'Kathleen', 'Gary', 'Amy',
               'Nicholas', 'Shirley', 'Eric', 'Angela', 'Jonathan', 'Helen', 'Stephen', 'Anna',
               'Larry', 'Brenda', 'Justin', 'Pamela', 'Scott', 'Nicole', 'Brandon', 'Emma',
               'Benjamin', 'Samantha', 'Samuel', 'Katherine', 'Raymond', 'Christine', 'Gregory', 'Debra',
               'Frank', 'Rachel', 'Alexander', 'Catherine', 'Patrick', 'Carolyn', 'Raymond', 'Janet',
               'Jack', 'Ruth', 'Dennis', 'Maria', 'Jerry', 'Heather', 'Tyler', 'Diane']

last_names = ['Smith', 'Johnson', 'Williams', 'Brown', 'Jones', 'Garcia', 'Miller', 'Davis',
              'Rodriguez', 'Martinez', 'Hernandez', 'Lopez', 'Gonzalez', 'Wilson', 'Anderson', 'Thomas',
              'Taylor', 'Moore', 'Jackson', 'Martin', 'Lee', 'Perez', 'Thompson', 'White',
              'Harris', 'Sanchez', 'Clark', 'Ramirez', 'Lewis', 'Robinson', 'Walker', 'Young',
              'Allen', 'King', 'Wright', 'Scott', 'Torres', 'Nguyen', 'Hill', 'Flores',
              'Green', 'Adams', 'Nelson', 'Baker', 'Hall', 'Rivera', 'Campbell', 'Mitchell',
              'Carter', 'Roberts', 'Gomez', 'Phillips', 'Evans', 'Turner', 'Diaz', 'Parker',
              'Cruz', 'Edwards', 'Collins', 'Reyes', 'Stewart', 'Morris', 'Morales', 'Murphy',
              'Cook', 'Rogers', 'Gutierrez', 'Ortiz', 'Morgan', 'Cooper', 'Peterson', 'Bailey',
              'Reed', 'Kelly', 'Howard', 'Ramos', 'Kim', 'Cox', 'Ward', 'Richardson',
              'Watson', 'Brooks', 'Chavez', 'Wood', 'James', 'Bennett', 'Gray', 'Mendoza',
              'Ruiz', 'Hughes', 'Price', 'Alvarez', 'Castillo', 'Sanders', 'Patel', 'Myers']

# Generate full names
full_name = [f"{np.random.choice(first_names)} {np.random.choice(last_names)}" for _ in range(n_samples)]

# ===== GENERATE BASE FEATURES =====

# Age (18-65)
age = np.random.randint(18, 66, n_samples)

# Gender
gender = np.random.choice(['Male', 'Female'], n_samples, p=[0.52, 0.48])

# Marital Status (age-dependent)
marital_status = []
for a in age:
    if a < 25:
        marital_status.append(np.random.choice(['Single', 'Married'], p=[0.8, 0.2]))
    elif a < 35:
        marital_status.append(np.random.choice(['Single', 'Married', 'Divorced'], p=[0.4, 0.55, 0.05]))
    else:
        marital_status.append(np.random.choice(['Single', 'Married', 'Divorced'], p=[0.15, 0.75, 0.1]))

# Number of dependents
dependents = np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.35, 0.25, 0.25, 0.10, 0.05])

# Education Level (age-dependent)
education_level = []
for a in age:
    if a < 22:
        education_level.append(np.random.choice(['High School', 'Bachelor'], p=[0.6, 0.4]))
    elif a < 30:
        education_level.append(np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], p=[0.2, 0.5, 0.25, 0.05]))
    else:
        education_level.append(np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], p=[0.3, 0.4, 0.2, 0.1]))

# Field of Study
field_of_study = np.random.choice(
    ['Computer Science', 'Engineering', 'Business', 'Healthcare', 'Education', 'Arts', 'Sciences', 'Other'],
    n_samples,
    p=[0.15, 0.15, 0.20, 0.12, 0.10, 0.08, 0.12, 0.08]
)

# Years of Experience (based on age)
years_experience = []
for a in age:
    max_exp = max(0, a - 18)
    years_experience.append(np.random.randint(0, min(max_exp + 1, 45)))

# Occupation
occupation = np.random.choice(
    ['Software Engineer', 'Manager', 'Doctor', 'Nurse', 'Teacher', 'Sales Representative', 
     'Accountant', 'Marketing Specialist', 'Data Analyst', 'Consultant', 'Designer', 'Technician'],
    n_samples,
    p=[0.12, 0.10, 0.06, 0.08, 0.09, 0.11, 0.08, 0.09, 0.08, 0.07, 0.06, 0.06]
)

# Industry
industry = np.random.choice(
    ['Technology', 'Finance', 'Healthcare', 'Retail', 'Manufacturing', 'Education', 
     'Consulting', 'Government', 'Media', 'Real Estate'],
    n_samples,
    p=[0.18, 0.14, 0.15, 0.12, 0.10, 0.10, 0.08, 0.06, 0.04, 0.03]
)

# Employment Type
employment_type = np.random.choice(
    ['Full-time', 'Part-time', 'Contract', 'Self-employed'],
    n_samples,
    p=[0.75, 0.12, 0.08, 0.05]
)

# Company Size
company_size = np.random.choice(
    ['Small (1-50)', 'Medium (51-500)', 'Large (501-5000)', 'Enterprise (5000+)'],
    n_samples,
    p=[0.30, 0.35, 0.25, 0.10]
)

# Hours per Week
hours_per_week = []
for emp_type in employment_type:
    if emp_type == 'Full-time':
        hours_per_week.append(np.random.randint(35, 55))
    elif emp_type == 'Part-time':
        hours_per_week.append(np.random.randint(15, 35))
    else:
        hours_per_week.append(np.random.randint(20, 50))

# Location
location = np.random.choice(
    ['New York', 'San Francisco', 'Los Angeles', 'Chicago', 'Boston', 'Seattle', 
     'Austin', 'Denver', 'Atlanta', 'Phoenix', 'Dallas', 'Miami', 'Other'],
    n_samples,
    p=[0.10, 0.09, 0.08, 0.07, 0.06, 0.07, 0.06, 0.05, 0.05, 0.05, 0.05, 0.04, 0.23]
)

# Region Type
region_type = np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples, p=[0.45, 0.40, 0.15])

# Job Level (experience-dependent)
job_level = []
for exp in years_experience:
    if exp < 3:
        job_level.append(np.random.choice(['Entry-level', 'Junior'], p=[0.7, 0.3]))
    elif exp < 7:
        job_level.append(np.random.choice(['Junior', 'Mid-level'], p=[0.3, 0.7]))
    elif exp < 15:
        job_level.append(np.random.choice(['Mid-level', 'Senior'], p=[0.4, 0.6]))
    else:
        job_level.append(np.random.choice(['Senior', 'Lead', 'Executive'], p=[0.4, 0.4, 0.2]))

# Years with Current Employer
years_current_employer = []
for exp in years_experience:
    max_tenure = min(exp, 20)
    years_current_employer.append(np.random.randint(0, max_tenure + 1) if max_tenure > 0 else 0)

# Number of Job Changes
job_changes = []
for exp in years_experience:
    if exp < 5:
        job_changes.append(np.random.randint(0, 3))
    elif exp < 15:
        job_changes.append(np.random.randint(1, 6))
    else:
        job_changes.append(np.random.randint(2, 10))

# Professional Certifications
certifications = np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.35, 0.30, 0.20, 0.10, 0.04, 0.01])

# Remote Work
remote_work = np.random.choice(['Yes', 'No', 'Hybrid'], n_samples, p=[0.25, 0.45, 0.30])

# Secondary Income
has_secondary_income = np.random.choice(['Yes', 'No'], n_samples, p=[0.30, 0.70])

# ===== CREATE DATAFRAME (WITHOUT INCOME) =====
df = pd.DataFrame({
    'employee_id': employee_id,
    'name': full_name,
    'age': age,
    'gender': gender,
    'marital_status': marital_status,
    'dependents': dependents,
    'education_level': education_level,
    'field_of_study': field_of_study,
    'years_experience': years_experience,
    'occupation': occupation,
    'industry': industry,
    'employment_type': employment_type,
    'company_size': company_size,
    'hours_per_week': hours_per_week,
    'location': location,
    'region_type': region_type,
    'job_level': job_level,
    'years_current_employer': years_current_employer,
    'job_changes': job_changes,
    'certifications': certifications,
    'remote_work': remote_work,
    'has_secondary_income': has_secondary_income
})

# ===== SAVE DATASET =====
import os
output_path = '/opt/airflow/data/income_dataset.csv'
os.makedirs(os.path.dirname(output_path), exist_ok=True)
df.to_csv(output_path, index=False)
print(f"✅ Dataset saved to: {output_path}")
print("\n✅ Dataset saved as 'income_dataset.csv'")

# ===== DISPLAY STATISTICS =====
print("\n" + "="*60)
print("DATASET STATISTICS")
print("="*60)

print(f"\nDataset Shape: {df.shape}")
print(f"Total Features: {df.shape[1]}")
print(f"Total Records: {df.shape[0]}")

print("\n--- Feature Summary ---")
print(df.describe(include='all').T)

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Sample Data (First 10 rows) ---")
print(df.head(10))

print("\n--- Categorical Feature Distribution ---")
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
categorical_cols.remove('employee_id')
categorical_cols.remove('name')

for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())

print("\n" + "="*60)
print("Dataset generation complete!")
print("Note: Income column has been removed - only feature columns included.")
print("="*60)