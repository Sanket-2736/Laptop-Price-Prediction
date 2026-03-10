import streamlit as st
import numpy as np
import pandas as pd
import pickle
import sklearn

# Show sklearn version (optional debug)
print("Sklearn Version:", sklearn.__version__)

# Load data and model
df = pickle.load(open('df.pkl', 'rb'))
pipe = pickle.load(open('pipe.pkl', 'rb'))

st.title("💻 Laptop Price Predictor")

# ================= INPUT SECTION =================

company = st.selectbox('Brand', df['Company'].unique())

type_name = st.selectbox('Type', df['TypeName'].unique())

ram = st.selectbox('RAM (GB)', [2, 4, 6, 8, 12, 16, 24, 32, 64])

weight = st.number_input(
    'Weight (kg)',
    min_value=0.5,
    max_value=5.0,
    value=1.5,
    step=0.1
)

touchscreen = st.selectbox('Touchscreen', ['No', 'Yes'])
ips = st.selectbox('IPS Display', ['No', 'Yes'])

screen_size = st.number_input(
    'Screen Size (inches)',
    min_value=10.0,
    max_value=20.0,
    value=15.6,
    step=0.1
)

resolution = st.selectbox(
    'Resolution',
    [
        '1920x1080',
        '1366x768',
        '1600x900',
        '2560x1440',
        '3840x2160',
        '3200x1800',
        '2880x1800',
        '2560x1600',
        '2304x1440'
    ]
)

cpu = st.selectbox(
    'CPU',
    [
        'Intel Core i3',
        'Intel Core i5',
        'Intel Core i7',
        'AMD Processor',
        'Other Intel Processor'
    ]
)

gpu = st.selectbox('GPU Brand', ['Intel', 'AMD', 'Nvidia'])

os = st.selectbox('Operating System', df['os'].unique())

hdd = st.selectbox('HDD (GB)', [0, 128, 256, 512, 1024, 2048])

ssd = st.selectbox('SSD (GB)', [0, 8, 128, 256, 512, 1024])

# ================= PREDICTION =================

if st.button('Predict Price'):

    # Convert categorical binary inputs
    touchscreen = 1 if touchscreen == 'Yes' else 0
    ips = 1 if ips == 'Yes' else 0

    # Extract resolution values
    x_res = int(resolution.split('x')[0])
    y_res = int(resolution.split('x')[1])

    # Safe PPI calculation
    if screen_size <= 0:
        st.error("Screen size must be greater than 0")
        st.stop()

    ppi = ((x_res ** 2 + y_res ** 2) ** 0.5) / screen_size

    # Hybrid Feature
    hybrid = 1 if (hdd > 0 and ssd > 0) else 0

    # Create DataFrame EXACTLY matching training features
    query = pd.DataFrame([[
        company,
        type_name,
        ram,
        weight,
        touchscreen,
        ips,
        ppi,
        cpu,
        gpu,
        os,
        hdd,
        ssd,
        hybrid
    ]], columns=[
        'Company',
        'TypeName',
        'Ram',
        'Weight',
        'Touchscreen',
        'Ips',
        'ppi',
        'Cpu brand',
        'Gpu brand',
        'os',
        'HDD',
        'SSD',
        'Hybrid'
    ])

    prediction = pipe.predict(query)[0]

    # Convert log price back to normal price
    final_price = np.exp(prediction)

    st.success(f"💰 Predicted Price: ₹{int(final_price):,}")