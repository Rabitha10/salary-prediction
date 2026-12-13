from pathlib import Path
from datetime import date
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Salary Predictor', page_icon='', layout='wide')
st.title(' Salary Package Prediction')
st.caption('Estimate annual salary using job and company information')

@st.cache_resource
def load_model():
    folder = Path(__file__).resolve().parent
    for name in ['salary_prediction_model.pkl', 'salary_prediction_model.pkl']:
        path = folder / name
        if path.exists():
            return joblib.load(path)
    raise FileNotFoundError('Place your trained salary prediction model beside app.py.')

try:
    model = load_model()
except Exception as exc:
    st.error(f'Model loading failed: {exc}')
    st.info('Use scikit-learn==1.6.1, the version used to save this model.')
    st.stop()

# Read the actual training categories from the fitted encoder.
preprocessor = model.named_steps['preprocessor']
cat_columns = next(cols for name, _, cols in preprocessor.transformers_ if name == 'cat')
encoder = preprocessor.named_transformers_['cat'].named_steps['encoder']
categories = {col: [str(v) for v in values if pd.notna(v)]
              for col, values in zip(cat_columns, encoder.categories_)}

with st.sidebar:
    st.header('Model information')
    st.write('Algorithm:', type(model.named_steps['model']).__name__)
    st.write('Target: salary_lpa')
    st.metric('Test R²', '0.0068')
    st.metric('Test MAE', '2.28 LPA')
    st.metric('Test RMSE', '2.66 LPA')
    st.caption('Metrics from the uploaded training notebook.')
    st.warning('Low predictive performance. Educational use only.')

with st.form('salary_form'):
    st.subheader('Job and company details')
    left, right = st.columns(2)
    with left:
        job_role = st.selectbox('Job role', categories['job_role'])
        company_location = st.selectbox('Company location', categories['company_location'])
        required_skills = st.selectbox('Required skills', categories['required_skills'])
        allowances_benefits = st.selectbox('Allowances and benefits', categories['allowances_benefits'])
        work_from_home_opportunity = st.selectbox('Work arrangement', categories['work_from_home_opportunity'])
        experience_level = st.selectbox('Experience level', categories['experience_level'])
        employment_type = st.selectbox('Employment type', categories['employment_type'])
    with right:
        no_of_current_employees = st.number_input('Current employees', min_value=0, value=500, step=1)
        employee_left_count = st.number_input('Employees who left', min_value=0, value=20, step=1)
        company_rating = st.slider('Company rating', 0.0, 5.0, 4.0, 0.1)
        no_of_branches = st.number_input('Number of branches', min_value=0, value=5, step=1)
        company_started_year = st.number_input('Company started year', min_value=1800, max_value=date.today().year, value=2010, step=1)
    submitted = st.form_submit_button('Predict Salary', type='primary', use_container_width=True)

if submitted:
    input_data = pd.DataFrame([{
        'job_role': job_role,
        'company_location': company_location,
        'required_skills': required_skills,
        'allowances_benefits': allowances_benefits,
        'work_from_home_opportunity': work_from_home_opportunity,
        'no_of_current_employees': float(no_of_current_employees),
        'employee_left_count': float(employee_left_count),
        'company_rating': float(company_rating),
        'no_of_branches': float(no_of_branches),
        'experience_level': experience_level,
        'employment_type': employment_type,
        'company_started_year': float(company_started_year)
    }])
    try:
        input_data = input_data[list(model.feature_names_in_)]
        salary = float(model.predict(input_data)[0])
        st.subheader('Prediction result')
        a, b, c = st.columns(3)
        a.metric('Salary package', f'₹{salary:,.2f} LPA')
        b.metric('Annual salary', f'₹{salary * 100000:,.0f}')
        c.metric('Monthly salary', f'₹{salary * 100000 / 12:,.0f}')
        st.caption('Monthly amount is annual package divided by 12, not take-home pay.')
        with st.expander('View prediction inputs'):
            st.dataframe(input_data, hide_index=True)
        result = input_data.assign(predicted_salary_lpa=salary)
        st.download_button('Download prediction CSV', result.to_csv(index=False), 'salary_prediction.csv', 'text/csv')
    except Exception as exc:
        st.error(f'Prediction failed: {exc}')
