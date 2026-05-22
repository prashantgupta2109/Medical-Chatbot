import os
import sys

# Resolve the absolute directory of this script so ALL file references
# work correctly regardless of which directory the user runs the app from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Fix for Streamlit module watcher bug with PyTorch custom C++ bindings
os.environ["STREAMLIT_SERVER_ENABLE_FILE_WATCHER"] = "false"

import streamlit as st
import json
import torch

# Fix for PyTorch Custom C++ Classes registration introspection in Streamlit
try:
    torch.classes.__path__ = []
except Exception:
    pass

import nltk
import pickle
import random
import numpy as np
import pandas as pd
from datetime import datetime

from nnet import NeuralNet
from nltk_utils import bag_of_words

# Seed random number generator
random.seed(datetime.now().timestamp())

# Offline NLTK Resource Initialization
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Page Configuration for Premium App Look
st.set_page_config(
    page_title="Medical Symptom Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling & CSS Injection
st.markdown("""
<style>
    /* Styling for the application */
    .stApp {
        background-color: #fafbfc;
    }
    .stSidebar {
        background-color: #f1f5f9;
        border-right: 1px solid #e2e8f0;
    }
    .sidebar-title {
        font-size: 1.4rem;
        font-weight: 700;
        color: #1e3c72;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .symptom-tag {
        display: inline-block;
        background-color: #e2e8f0;
        color: #334155;
        padding: 4px 10px;
        border-radius: 16px;
        font-size: 0.85rem;
        font-weight: 500;
        margin: 4px 2px;
        border: 1px solid #cbd5e1;
    }
    /* Scrollbars */
    ::-webkit-scrollbar {
        width: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #f1f5f9; 
    }
    ::-webkit-scrollbar-thumb {
        background: #cbd5e1; 
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: #94a3b8; 
    }
</style>
""", unsafe_allow_html=True)

# 1. Offline Initialization with Caching
@st.cache_resource
def load_medical_assets():
    device = torch.device('cpu')
    
    # Load PyTorch NLP model
    FILE = os.path.join(BASE_DIR, "models", "data.pth")
    model_data = torch.load(FILE, map_location=device)
    
    input_size = model_data['input_size']
    hidden_size = model_data['hidden_size']
    output_size = model_data['output_size']
    all_words = model_data['all_words']
    tags = model_data['tags']
    model_state = model_data['model_state']
    
    nlp_model = NeuralNet(input_size, hidden_size, output_size).to(device)
    nlp_model.load_state_dict(model_state)
    nlp_model.eval()
    
    # Load symptoms list (Pickle)
    with open(os.path.join(BASE_DIR, 'data', 'list_of_symptoms.pickle'), 'rb') as data_file:
        symptoms_list = pickle.load(data_file)
        
    # Load disease prediction model (Pickle)
    with open(os.path.join(BASE_DIR, 'models', 'fitted_model.pickle'), 'rb') as modelFile:
        prediction_model = pickle.load(modelFile)
        
    # Load CSV data
    diseases_description = pd.read_csv(os.path.join(BASE_DIR, "data", "symptom_Description.csv"))
    diseases_description['Disease'] = diseases_description['Disease'].apply(lambda x: x.lower().strip(" "))
    
    disease_precaution = pd.read_csv(os.path.join(BASE_DIR, "data", "symptom_precaution.csv"))
    disease_precaution['Disease'] = disease_precaution['Disease'].apply(lambda x: x.lower().strip(" "))
    
    symptom_severity = pd.read_csv(os.path.join(BASE_DIR, "data", "Symptom-severity.csv"))
    # Clean severity data mapping
    try:
        symptom_severity = symptom_severity.map(lambda s: s.lower().strip(" ").replace(" ", "") if type(s) == str else s)
    except AttributeError:
        symptom_severity = symptom_severity.applymap(lambda s: s.lower().strip(" ").replace(" ", "") if type(s) == str else s)
    
    # Load intents.json
    with open(os.path.join(BASE_DIR, 'intents.json'), 'r', encoding='utf-8') as f:
        intents = json.load(f)
        
    return {
        'nlp_model': nlp_model,
        'all_words': all_words,
        'tags': tags,
        'symptoms_list': symptoms_list,
        'prediction_model': prediction_model,
        'diseases_description': diseases_description,
        'disease_precaution': disease_precaution,
        'symptom_severity': symptom_severity,
        'intents': intents
    }

# Safe Asset Loading
assets = None
try:
    assets = load_medical_assets()
except Exception as e:
    st.error(f"⚠️ Error loading medical models/data files: {e}")
    st.info("Please make sure all necessary dataset files and models exist in 'data/' and 'models/' directories.")

# Title Banner
st.markdown("""
<div style="text-align: center; padding: 1.5rem; background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); border-radius: 12px; margin-bottom: 2rem; color: white; box-shadow: 0 4px 15px rgba(0,0,0,0.1);">
    <h1 style="margin: 0; font-family: 'Inter', sans-serif; font-size: 2.5rem; font-weight: 700; color: white;">🩺 Medical Symptom Assistant</h1>
    <p style="margin: 5px 0 0 0; opacity: 0.9; font-size: 1.1rem; color: #f1f5f9;">Offline Medical Symptom Classifier & Diagnosis System</p>
</div>
""", unsafe_allow_html=True)

# 2. Session State Initialization
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Welcome! I'm your virtual **Medical Symptom Assistant**. I can help you analyze your symptoms and suggest potential conditions offline.\n\n👉 **How to use me:**\n1. Describe the symptoms you are experiencing (e.g., *'I have abdominal pain and a mild fever'*).\n2. I will identify the symptoms and add them to your log.\n3. You can also manually add/remove symptoms in the sidebar.\n4. When you're ready, write **'Done'** or click the **'🔬 Run Diagnosis'** button in the sidebar!"
        }
    ]

if "user_symptoms" not in st.session_state:
    # We use a list to preserve insertion order, but keep elements unique
    st.session_state.user_symptoms = []

def add_symptom(s):
    if s not in st.session_state.user_symptoms:
        st.session_state.user_symptoms.append(s)

def remove_symptom(s):
    if s in st.session_state.user_symptoms:
        st.session_state.user_symptoms.remove(s)

# Helper function to run the disease classification model
def run_diagnosis():
    if not st.session_state.user_symptoms:
        return {
            'error': "No symptoms have been added yet. Please specify your symptoms first!"
        }
        
    prediction_model = assets['prediction_model']
    symptoms_list = assets['symptoms_list']
    diseases_description = assets['diseases_description']
    disease_precaution = assets['disease_precaution']
    symptom_severity = assets['symptom_severity']
    
    # 1. Build binary symptom representation
    x_test = []
    for each in symptoms_list:
        if each in st.session_state.user_symptoms:
            x_test.append(1)
        else:
            x_test.append(0)
            
    x_test = np.asarray(x_test).reshape(1, -1)
    
    # 2. Predict disease using trained machine learning model
    disease = prediction_model.predict(x_test)[0]
    disease_clean = disease.strip().lower()
    
    # 3. Retrieve description
    desc_rows = diseases_description.loc[diseases_description['Disease'] == disease_clean]
    description = desc_rows['Description'].iloc[0] if not desc_rows.empty else "No description available for this disease."
    
    # 4. Retrieve precautions
    prec_rows = disease_precaution.loc[disease_precaution['Disease'] == disease_clean]
    if not prec_rows.empty:
        row = prec_rows.iloc[0]
        precautions = [
            str(row.get('Precaution_1', '')),
            str(row.get('Precaution_2', '')),
            str(row.get('Precaution_3', '')),
            str(row.get('Precaution_4', ''))
        ]
        # Clean precautions list
        precautions = [p for p in precautions if p.strip() and p.lower() != 'nan']
    else:
        precautions = ["No specific precautions found."]
        
    # 5. Retrieve severities
    severity_weights = []
    for each in st.session_state.user_symptoms:
        clean_s = each.lower().strip().replace(" ", "")
        sev_rows = symptom_severity.loc[symptom_severity['Symptom'] == clean_s]
        if not sev_rows.empty:
            severity_weights.append(sev_rows['weight'].iloc[0])
        else:
            severity_weights.append(1) # Default weight
            
    avg_severity = np.mean(severity_weights) if severity_weights else 0
    max_severity = np.max(severity_weights) if severity_weights else 0
    
    return {
        'disease': disease,
        'description': description,
        'precautions': precautions,
        'avg_severity': avg_severity,
        'max_severity': max_severity
    }

# 3. Sidebar UI Layout
if assets:
    st.sidebar.markdown('<div class="sidebar-title">🩺 Symptom Log</div>', unsafe_allow_html=True)
    
    # Display Status Indicators
    st.sidebar.caption("🟢 **Offline System Loaded Successfully**")
    st.sidebar.divider()
    
    # Display Current Symptom Log
    st.sidebar.markdown("### 📋 Identified Symptoms")
    if not st.session_state.user_symptoms:
        st.sidebar.info("No symptoms logged yet. Write in the chat or add manually below.")
    else:
        for sym in list(st.session_state.user_symptoms):
            col_sym, col_del = st.sidebar.columns([5, 1])
            col_sym.markdown(f"• {sym.replace('_', ' ').title()}")
            if col_del.button("❌", key=f"del_{sym}", help="Remove this symptom"):
                remove_symptom(sym)
                st.rerun()
                
    st.sidebar.divider()
    
    # Interactive Manual Symptom Adder
    st.sidebar.markdown("### ➕ Add Symptoms Manually")
    slist = assets['symptoms_list']
    available_symptoms = [s for s in slist if s not in st.session_state.user_symptoms]
    
    if available_symptoms:
        selected_manual = st.sidebar.selectbox(
            "Select symptom to add:",
            ["-- Select from list --"] + sorted([s.replace('_', ' ').title() for s in available_symptoms]),
            label_visibility="collapsed"
        )
        if selected_manual != "-- Select from list --":
            # Convert back to internal snake_case format
            snake_symptom = selected_manual.lower().replace(" ", "_")
            add_symptom(snake_symptom)
            st.rerun()
    else:
        st.sidebar.info("All available symptoms are already logged!")
        
    st.sidebar.divider()
    
    # Run Diagnosis Button
    if st.session_state.user_symptoms:
        if st.sidebar.button("🔬 Run Diagnosis", use_container_width=True, type="primary"):
            report = run_diagnosis()
            if 'error' not in report:
                # Add to chat history
                user_msg = "Run Diagnosis (Manual)"
                st.session_state.messages.append({"role": "user", "content": user_msg})
                
                # Format precaution bullet points
                prec_html = "".join([f"<li>{p.strip().title()}</li>" for p in report['precautions']])
                
                # Severity alert if necessary
                severity_alert = ""
                if report['avg_severity'] > 4 or report['max_severity'] > 5:
                    severity_alert = """
                    <div style="background-color: #fef2f2; color: #b91c1c; padding: 12px; border-radius: 8px; margin-top: 15px; border-left: 5px solid #ef4444; font-weight: 500;">
                        ⚠️ WARNING: Your symptoms are severe. As an AI assistant, this system is not a replacement for professional clinical care. We highly recommend talking to a qualified doctor!
                    </div>
                    """
                
                assistant_html = f"""
                <div style="background-color: #f8fafc; color: #0f172a; padding: 20px; border-radius: 10px; border: 1px solid #e2e8f0; margin-top: 10px;">
                    <h4 style="margin: 0 0 10px 0; color: #1e3c72; font-size: 1.3rem;">🔬 Diagnostic Report</h4>
                    <p style="margin-bottom: 12px;">Based on your symptom history, the system predicts the following potential condition:</p>
                    <div style="background-color: #eff6ff; padding: 10px 15px; border-radius: 6px; border-left: 4px solid #3b82f6; margin-bottom: 15px;">
                        <strong style="font-size: 1.25rem; color: #1d4ed8;">{report['disease'].title()}</strong>
                    </div>
                    <p style="font-style: italic; color: #475569; margin-bottom: 15px;">
                        <strong>Description:</strong> {report['description']}
                    </p>
                    <div style="margin-bottom: 10px;">
                        <strong>Recommended Precautions:</strong>
                        <ul style="margin: 5px 0 0 0; padding-left: 20px; line-height: 1.5;">
                            {prec_html}
                        </ul>
                    </div>
                    <div style="font-size: 0.85rem; color: #64748b; margin-top: 10px;">
                        Average Severity: <strong>{report['avg_severity']:.2f}/7</strong> | Max Severity: <strong>{report['max_severity']}/7</strong>
                    </div>
                    {severity_alert}
                </div>
                """
                st.session_state.messages.append({"role": "assistant", "content": assistant_html, "is_html": True})
                st.rerun()
    else:
        st.sidebar.button("🔬 Run Diagnosis", use_container_width=True, disabled=True, help="Add symptoms first to run diagnosis.")
        
    # Clear Chat and Symptoms button
    if st.sidebar.button("🧹 Clear Conversation", use_container_width=True):
        st.session_state.user_symptoms = []
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Welcome! I'm your virtual **Medical Symptom Assistant**. I can help you analyze your symptoms and suggest potential conditions offline.\n\n👉 **How to use me:**\n1. Describe the symptoms you are experiencing (e.g., *'I have abdominal pain and a mild fever'*).\n2. I will identify the symptoms and add them to your log.\n3. You can also manually add/remove symptoms in the sidebar.\n4. When you're ready, write **'Done'** or click the **'🔬 Run Diagnosis'** button in the sidebar!"
            }
        ]
        st.rerun()

# 4. Main Chat Interface
if assets:
    # Display Chat Messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("is_html", False):
                st.markdown(msg["content"], unsafe_allow_html=True)
            else:
                st.markdown(msg["content"])
                
    # Capture User Input
    if prompt := st.chat_input("Enter your symptoms or write 'Done'..."):
        # 1. Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # 2. Check if user typed 'done' to trigger diagnosis
        clean_prompt = prompt.replace(".", "").replace("!", "").lower().strip()
        if clean_prompt == "done":
            if not st.session_state.user_symptoms:
                response = "I can't predict a disease if you haven't entered any symptoms yet! Please describe your symptoms first."
                st.session_state.messages.append({"role": "assistant", "content": response})
            else:
                report = run_diagnosis()
                
                prec_html = "".join([f"<li>{p.strip().title()}</li>" for p in report['precautions']])
                
                severity_alert = ""
                if report['avg_severity'] > 4 or report['max_severity'] > 5:
                    severity_alert = """
                    <div style="background-color: #fef2f2; color: #b91c1c; padding: 12px; border-radius: 8px; margin-top: 15px; border-left: 5px solid #ef4444; font-weight: 500;">
                        ⚠️ WARNING: Your symptoms are severe. As an AI assistant, this system is not a replacement for professional clinical care. We highly recommend talking to a qualified doctor!
                    </div>
                    """
                
                assistant_html = f"""
                <div style="background-color: #f8fafc; color: #0f172a; padding: 20px; border-radius: 10px; border: 1px solid #e2e8f0; margin-top: 10px;">
                    <h4 style="margin: 0 0 10px 0; color: #1e3c72; font-size: 1.3rem;">🔬 Diagnostic Report</h4>
                    <p style="margin-bottom: 12px;">Based on your symptom history, the system predicts the following potential condition:</p>
                    <div style="background-color: #eff6ff; padding: 10px 15px; border-radius: 6px; border-left: 4px solid #3b82f6; margin-bottom: 15px;">
                        <strong style="font-size: 1.25rem; color: #1d4ed8;">{report['disease'].title()}</strong>
                    </div>
                    <p style="font-style: italic; color: #475569; margin-bottom: 15px;">
                        <strong>Description:</strong> {report['description']}
                    </p>
                    <div style="margin-bottom: 10px;">
                        <strong>Recommended Precautions:</strong>
                        <ul style="margin: 5px 0 0 0; padding-left: 20px; line-height: 1.5;">
                            {prec_html}
                        </ul>
                    </div>
                    <div style="font-size: 0.85rem; color: #64748b; margin-top: 10px;">
                        Average Severity: <strong>{report['avg_severity']:.2f}/7</strong> | Max Severity: <strong>{report['max_severity']}/7</strong>
                    </div>
                    {severity_alert}
                </div>
                """
                st.session_state.messages.append({"role": "assistant", "content": assistant_html, "is_html": True})
        else:
            # 3. Run symptom classification using PyTorch model
            nlp_model = assets['nlp_model']
            all_words = assets['all_words']
            tags = assets['tags']
            
            # Preprocessing input
            tokens = nltk.word_tokenize(prompt)
            X = bag_of_words(tokens, all_words)
            X = X.reshape(1, -1)
            X = torch.from_numpy(X)
            
            # NLP Model inference
            output = nlp_model(X)
            _, predicted = torch.max(output, dim=1)
            symptom_tag = tags[predicted.item()]
            
            # Calculate classification probability
            probs = torch.softmax(output, dim=1)
            prob = probs[0][predicted.item()].item()
            
            # Threshold Check
            if prob > 0.5:
                # Add predicted symptom
                add_symptom(symptom_tag)
                symptom_name_display = symptom_tag.replace("_", " ").title()
                
                response = f"Hmm, I am **{(prob * 100):.2f}%** sure you are experiencing: **{symptom_name_display}**.\n\n" \
                           f"I have added this to your logged symptoms. Do you have any other symptoms? " \
                           f"When you are ready, please write **'Done'** or click the **'🔬 Run Diagnosis'** button in the sidebar."
            else:
                response = "I couldn't confidently classify a specific symptom from your query. Could you please try rephrasing your symptom, or select it directly from the sidebar?"
                
            st.session_state.messages.append({"role": "assistant", "content": response})
            
        st.rerun()
else:
    st.warning("Please address the load error before using the application.")
