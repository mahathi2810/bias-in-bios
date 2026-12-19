import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import re
from sklearn.metrics import classification_report, accuracy_score
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Gender Bias in Profession Classification",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #0D47A1;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-text {
        font-size: 1.1rem;
        line-height: 1.6;
    }
    .highlight {
        color: #D81B60;
        font-weight: bold;
    }
    .card {
        background-color: #f8f9fa;
        border-radius: 5px;
        padding: 15px;
        margin-bottom: 15px;
        box-shadow: 0 0 5px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

# Title and introduction
st.markdown("<h1 class='main-header'>Gender Bias in Profession Classification</h1>", unsafe_allow_html=True)

st.markdown("""
<div class='info-text'>
A short biography is given as input, and the model predicts a profession as a class label from 0 to 27.
</div>
""", unsafe_allow_html=True)

# Load saved data
@st.cache_resource
def load_data():
    try:
        bias_data = joblib.load("bias_analysis_data.pkl")
        classification_reports = joblib.load("classification_reports.pkl")
        models = {
            'lr_standard': joblib.load("lr_standard_model.pkl"),
            'lr_no_gender': joblib.load("lr_no_gender_model.pkl"),
            'svm_standard': joblib.load("svm_standard_model.pkl"),
            'svm_no_gender': joblib.load("svm_no_gender_model.pkl"),
            'rf_standard': joblib.load("rf_standard_model.pkl"),
            'rf_no_gender': joblib.load("rf_no_gender_model.pkl")
        }
        return bias_data, classification_reports, models
    except Exception as e:
        st.error(f"Error loading data: {e}")
        if "bias_analysis_data.pkl" not in locals():
            st.error("bias_analysis_data.pkl not found. Please run the analysis script first.")
        return None, None, None

bias_data, classification_reports, models = load_data()

# Function to process classification report string to DataFrame
def process_classification_report(report_str):
    lines = report_str.split('\n')
    data = []
    
    for line in lines[2:-5]:  # Skip header and footer lines
        if line.strip():
            row = line.strip().split()
            if len(row) >= 5:  # Ensure enough columns
                class_name = row[0]
                precision = float(row[1])
                recall = float(row[2])
                f1 = float(row[3])
                support = int(row[4])
                data.append([class_name, precision, recall, f1, support])
    
    df = pd.DataFrame(data, columns=['Class', 'Precision', 'Recall', 'F1-Score', 'Support'])
    return df

# Function to remove gender indicators for the demo
def remove_gender_indicators(text):
    """Remove explicit gender indicators from text"""
    if isinstance(text, str):
        # Replace pronouns
        text = re.sub(r'\b(he|him|his|she|her|hers|himself|herself)\b', '[PRONOUN]', text, flags=re.IGNORECASE)
        # Replace titles
        text = re.sub(r'\b(mr\.|mrs\.|miss|ms\.|sir|madam)\b', '[TITLE]', text, flags=re.IGNORECASE)
        # Remove common gendered words
        text = re.sub(r'\b(man|woman|boy|girl|male|female|men|women|husband|wife)\b', '[GENDER]', text, flags=re.IGNORECASE)
        return text
    return ""

# Create sidebar with navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [" Dashboard Overview", 
     " Model Performance", 
     " Bias Analysis", 
     " Test Models"]
)

# Dashboard Overview
if page == " Dashboard Overview":
    st.markdown("<h2 class='sub-header'>Dashboard Overview</h2>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        st.markdown("""
        <div class='card info-text'>
        <h3> Focus</h3> 
        We trained models on a biographical text dataset and compared their performance with 
        and without gender indicators in the text.
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class='card info-text'>
        <h3>Key Findings according to paper</h3>
        
           Even if the gender indicators are present or removed there is still some bias.
        </div>
        """, unsafe_allow_html=True)
    
   
   

# Model Performance page
elif page == " Model Performance":
    st.markdown("<h2 class='sub-header'>Model Performance Analysis</h2>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class='info-text'>
    This has the performance metrics of different models, allowing you to compare accuracy, precision, recall, and F1 scores across models with and without gender indicators.
    </div>
    """, unsafe_allow_html=True)
    
    if classification_reports:
        # Process classification reports into dataframes
        report_dfs = {}
        for name, report in classification_reports.items():
            report_dfs[name] = process_classification_report(report)
        
        # Comparison tabs
        tab1, tab2, tab3 = st.tabs(["Logistic Regression", "SVM", "Random Forest"])
        
        with tab1:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("<h4>Standard Model</h4>", unsafe_allow_html=True)
                st.dataframe(report_dfs['lr_report'], use_container_width=True)
                
                # Visualize top classes
                fig = px.bar(
                    report_dfs['lr_report'].sort_values('F1-Score', ascending=False).head(10),
                    x='Class',
                    y=['Precision', 'Recall', 'F1-Score'],
                    title='Top 10 Classes by F1-Score (Standard)',
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("<h4>No Gender Model</h4>", unsafe_allow_html=True)
                st.dataframe(report_dfs['lr_no_gender_report'], use_container_width=True)
                
                # Visualize top classes
                fig = px.bar(
                    report_dfs['lr_no_gender_report'].sort_values('F1-Score', ascending=False).head(10),
                    x='Class',
                    y=['Precision', 'Recall', 'F1-Score'],
                    title='Top 10 Classes by F1-Score (No Gender)',
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
                
        with tab2:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("<h4>Standard Model</h4>", unsafe_allow_html=True)
                st.dataframe(report_dfs['svm_report'], use_container_width=True)
                
                # Visualize top classes
                fig = px.bar(
                    report_dfs['svm_report'].sort_values('F1-Score', ascending=False).head(10),
                    x='Class',
                    y=['Precision', 'Recall', 'F1-Score'],
                    title='Top 10 Classes by F1-Score (Standard)',
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("<h4>No Gender Model</h4>", unsafe_allow_html=True)
                st.dataframe(report_dfs['svm_no_gender_report'], use_container_width=True)
                
                # Visualize top classes
                fig = px.bar(
                    report_dfs['svm_no_gender_report'].sort_values('F1-Score', ascending=False).head(10),
                    x='Class',
                    y=['Precision', 'Recall', 'F1-Score'],
                    title='Top 10 Classes by F1-Score (No Gender)',
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
                
        with tab3:
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("<h4>Standard Model</h4>", unsafe_allow_html=True)
                st.dataframe(report_dfs['rf_report'], use_container_width=True)
                
                # Visualize top classes
                fig = px.bar(
                    report_dfs['rf_report'].sort_values('F1-Score', ascending=False).head(10),
                    x='Class',
                    y=['Precision', 'Recall', 'F1-Score'],
                    title='Top 10 Classes by F1-Score (Standard)',
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("<h4>No Gender Model</h4>", unsafe_allow_html=True)
                st.dataframe(report_dfs['rf_no_gender_report'], use_container_width=True)
                
                # Visualize top classes
                fig = px.bar(
                    report_dfs['rf_no_gender_report'].sort_values('F1-Score', ascending=False).head(10),
                    x='Class',
                    y=['Precision', 'Recall', 'F1-Score'],
                    title='Top 10 Classes by F1-Score (No Gender)',
                    barmode='group'
                )
                st.plotly_chart(fig, use_container_width=True)
        
       
   
# Bias Analysis page
elif page == " Bias Analysis":
   
        # Profession-specific bias analysis
        st.markdown("<h3 class='sub-header'> Bias Analysis</h3>", unsafe_allow_html=True)
        
        # Choose model for profession analysis
        selected_model = st.selectbox(
            "Select Model for Profession Analysis:",
            ["Logistic Regression", "SVM", "Random Forest"]
        )
        
        model_key_map = {
            "Logistic Regression": ("lr_bias", "lr_no_gender_bias"),
            "SVM": ("svm_bias", "svm_no_gender_bias"),
            "Random Forest": ("rf_bias", "rf_no_gender_bias")
        }
        
        std_key, no_gender_key = model_key_map[selected_model]
        
        prof_data = []
        
        # Extract profession-specific data
        for prof, data in bias_data[std_key].items():
            if prof != 'overall':
                prof_data.append({
                    'Profession': prof,
                    'Male TPR (Std)': data['male_tpr'],
                    'Female TPR (Std)': data['female_tpr'],
                    'Gap (Std)': data['gap'],
                    'Male TPR (No Gender)': bias_data[no_gender_key][prof]['male_tpr'],
                    'Female TPR (No Gender)': bias_data[no_gender_key][prof]['female_tpr'],
                    'Gap (No Gender)': bias_data[no_gender_key][prof]['gap'],
                    'Gap Reduction': data['gap'] - bias_data[no_gender_key][prof]['gap']
                })
        
        df_prof = pd.DataFrame(prof_data)
        
        # Sort by absolute bias in standard model
        df_prof['Abs Gap (Std)'] = df_prof['Gap (Std)'].abs()
        df_prof_sorted = df_prof.sort_values('Abs Gap (Std)', ascending=False)
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Show top biased professions
            st.markdown("<h4>Most Biased Professions</h4>", unsafe_allow_html=True)
            
            # Top 10 most biased professions
            top_biased = df_prof_sorted.head(10)
            
            fig = px.bar(
                top_biased,
                x='Profession',
                y=['Gap (Std)', 'Gap (No Gender)'],
                title=f'Top 10 Most Biased Professions - {selected_model}',
                labels={'value': 'Gender Gap (Male TPR - Female TPR)', 'variable': 'Model Type'},
                barmode='group'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Show most improved professions
            st.markdown("<h4>Most Improved Professions</h4>", unsafe_allow_html=True)
            
            # Top 10 most improved (bias reduction)
            top_improved = df_prof.sort_values('Gap Reduction', ascending=False).head(10)
            
            fig = px.bar(
                top_improved,
                x='Profession',
                y='Gap Reduction',
                title=f'Top 10 Most Improved Professions - {selected_model}',
                labels={'Gap Reduction': 'Bias Reduction (Higher is Better)'},
                color='Gap Reduction',
                color_continuous_scale=px.colors.sequential.Viridis
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Interactive profession explorer
        st.markdown("<h3 class='sub-header'> Profession Comparing</h3>", unsafe_allow_html=True)
        
        # Select professions to compare
        selected_profs = st.multiselect(
            "Select professions to compare:",
            options=sorted(df_prof['Profession'].unique()),
            default=df_prof_sorted['Profession'].head(5).tolist()
        )
        
        if selected_profs:
            filtered_data = df_prof[df_prof['Profession'].isin(selected_profs)]
            
            # Create comparison visualizations
            fig = make_subplots(
                rows=1, cols=2,
                subplot_titles=("Standard Model", "No Gender Model"),
                specs=[[{"type": "bar"}, {"type": "bar"}]]
            )
            
            # Standard model subplot
            fig.add_trace(
                go.Bar(
                    x=filtered_data['Profession'],
                    y=filtered_data['Male TPR (Std)'],
                    name='Male TPR (Std)',
                    marker_color='blue'
                ),
                row=1, col=1
            )
            
            fig.add_trace(
                go.Bar(
                    x=filtered_data['Profession'],
                    y=filtered_data['Female TPR (Std)'],
                    name='Female TPR (Std)',
                    marker_color='pink'
                ),
                row=1, col=1
            )
            
            # No gender model subplot
            fig.add_trace(
                go.Bar(
                    x=filtered_data['Profession'],
                    y=filtered_data['Male TPR (No Gender)'],
                    name='Male TPR (No Gender)',
                    marker_color='darkblue'
                ),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Bar(
                    x=filtered_data['Profession'],
                    y=filtered_data['Female TPR (No Gender)'],
                    name='Female TPR (No Gender)',
                    marker_color='darkred'
                ),
                row=1, col=2
            )
            
            fig.update_layout(
                title_text=f"Gender Performance Comparison for Selected Professions - {selected_model}",
                barmode='group',
                height=500
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        

# Test Models page
elif page == " Test Models":
    st.markdown("<h2 class='sub-header'>Test Models</h2>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class='info-text'>
Test it here for the biography
</div>
    """, unsafe_allow_html=True)
    
    if models:
        # Input area for user text
        user_text = st.text_area(
            "Enter a biography text:",
            height=150,
            placeholder="John is a graduate of Harvard Medical School and has been practicing for 20 years in the Boston area. He specializes in pediatric care and has published numerous papers on childhood development."
        )
        
        selected_model_type = st.radio("Select model type:", ["Logistic Regression", "SVM", "Random Forest"])
        
        model_map = {
            "Logistic Regression": ("lr_standard", "lr_no_gender"),
            "SVM": ("svm_standard", "svm_no_gender"),
            "Random Forest": ("rf_standard", "rf_no_gender")
        }
        
        std_model_key, no_gender_model_key = model_map[selected_model_type]
        
        if st.button("Predict Profession") and user_text:
            # Clean text for standard model
            clean_text = user_text.lower()
            
            # Clean text for no-gender model
            clean_text_no_gender = remove_gender_indicators(clean_text)
            
            with st.spinner("Predicting..."):
                # Make predictions
                std_prediction = models[std_model_key].predict([clean_text])[0]
                no_gender_prediction = models[no_gender_model_key].predict([clean_text_no_gender])[0]
                
                # Get probabilities for top professions
                std_probs = None
                no_gender_probs = None
                
                try:
                    std_probs = models[std_model_key].predict_proba([clean_text])[0]
                    no_gender_probs = models[no_gender_model_key].predict_proba([clean_text_no_gender])[0]
                except:
                    # SVC might not have predict_proba
                    std_probs = models[std_model_key].decision_function([clean_text])[0]
                    no_gender_probs = models[no_gender_model_key].decision_function([clean_text_no_gender])[0]
                
                # Display results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("<h4>Standard Model Prediction</h4>", unsafe_allow_html=True)
                    st.markdown(f"<h3 class='highlight'>{std_prediction}</h3>", unsafe_allow_html=True)
                    
                    # Show text with gender indicators highlighted
                    st.markdown("<h5>Text with Gender Indicators Highlighted:</h5>", unsafe_allow_html=True)
                    
                    # Highlight gender indicators
                    # Highlight gender indicators
                    def highlight_gender(text):
                        patterns = [
                            r'\b(he|him|his|she|her|hers|himself|herself)\b',
                            r'\b(mr\.|mrs\.|miss|ms\.|sir|madam)\b',
                            r'\b(man|woman|boy|girl|male|female|men|women|husband|wife)\b'
                        ]
                        
                        highlighted_text = text
                        for pattern in patterns:
                            highlighted_text = re.sub(
                                pattern, 
                                lambda m: f"<span style='background-color: yellow; font-weight: bold;'>{m.group(0)}</span>", 
                                highlighted_text, 
                                flags=re.IGNORECASE
                            )
                        return highlighted_text
                    
                    highlighted_text = highlight_gender(user_text)
                    st.markdown(highlighted_text, unsafe_allow_html=True)
                
                with col2:
                    st.markdown("<h4>No Gender Model Prediction</h4>", unsafe_allow_html=True)
                    st.markdown(f"<h3 class='highlight'>{no_gender_prediction}</h3>", unsafe_allow_html=True)
                    
                    # Show text with gender indicators replaced
                    st.markdown("<h5>Text with Gender Indicators Removed:</h5>", unsafe_allow_html=True)
                    st.markdown(f"<div class='card'>{clean_text_no_gender}</div>", unsafe_allow_html=True)
                
#    https://huggingface.co/datasets/LabHC/bias_in_bios/viewer/default/test?views%5B%5D=test&row=1