# =========================
# app.py
# =========================

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Konfigurasi halaman (HARUS di awal)
st.set_page_config(page_title="Prediksi Profit Menu", page_icon="🍽️")

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    with open("best_model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# =========================
# JUDUL
# =========================
st.title("🍽️ Restaurant Menu Optimization")
st.write("Aplikasi ini memprediksi profitabilitas menu berdasarkan kategori dan harga.")

# =========================
# INPUT USER
# =========================
st.sidebar.header("Input Data")

def user_input_features():
    restaurant_id = st.sidebar.selectbox('Restaurant ID', ['R001','R002','R003'])
    menu_category = st.sidebar.selectbox('Menu Category', ['Appetizer', 'Beverages', 'Dessert', 'Main Course'])
    menu_item = st.sidebar.selectbox('Menu Item', [
        'Bruschetta','Caprese Salad','Spinach Artichoke Dip','Stuffed Mushrooms',
        'Coffee','Iced Tea','Lemonade','Soda',
        'Chocolate Lava Cake','Fruit Tart','New York Cheesecake','Tiramisu',
        'Chicken Alfredo','Grilled Steak','Shrimp Scampi','Vegetable Stir-Fry'
    ])
    price = st.sidebar.number_input('Price ($)', min_value=0.0, value=10.0, step=0.5, format='%f')
    return {
        'RestaurantID': restaurant_id,
        'MenuCategory': menu_category,
        'MenuItem': menu_item,
        'Price': price
    }

input_data = user_input_features()

# Mapping ke angka sesuai training
restoID = {'R001': 0, 'R002': 1, 'R003': 2}
categories = {'Appetizer': 0, 'Beverages': 1, 'Dessert': 2, 'Main Course': 3}
items = {
    'Bruschetta': 0,'Caprese Salad': 1,'Spinach Artichoke Dip': 2,'Stuffed Mushrooms': 3,
    'Coffee': 4,'Iced Tea': 5,'Lemonade': 6,'Soda': 7,
    'Chocolate Lava Cake': 8,'Fruit Tart': 9,'New York Cheesecake': 10,'Tiramisu': 11,
    'Chicken Alfredo': 12,'Grilled Steak': 13,'Shrimp Scampi': 14,'Vegetable Stir-Fry': 15
}

features = np.array([[
    restoID[input_data['RestaurantID']],
    categories[input_data['MenuCategory']],
    items[input_data['MenuItem']],
    input_data['Price']
]])

# =========================
# PREDIKSI
# =========================
if st.sidebar.button("Predict Profitability"):
    prediction = model.predict(features)
    result_map = {0: "Low Profit", 1: "Medium Profit", 2: "High Profit"}
    st.subheader("Hasil Prediksi")
    st.success(f"📊 Prediksi: **{result_map[prediction[0]]}**")

# =========================
# TAMPILKAN DATA INPUT
# =========================
st.subheader("Data Input")
st.write(pd.DataFrame([input_data]))
