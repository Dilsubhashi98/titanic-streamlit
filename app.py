import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Load model
model = joblib.load("best_titanic_model.pkl")

# Load dataset
df = pd.read_csv("data/Titanic-Dataset.csv")

# Preprocessing function (must match training)
def preprocess_input(data):
    data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})
    data['Age'].fillna(df['Age'].median(), inplace=True)
    data['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    data = pd.get_dummies(data, columns=['Embarked'], drop_first=True)
    data['FamilySize'] = data['SibSp'] + data['Parch'] + 1
    drop_cols = ['Name', 'Ticket', 'Cabin', 'PassengerId']
    data = data.drop(columns=[col for col in drop_cols if col in data.columns])
    return data

# Sidebar Navigation
st.sidebar.title("Navigation")
menu = st.sidebar.radio("Go to", ["Data Exploration", "Visualisations", "Model Prediction", "Model Performance"])

# ---------------- Data Exploration ----------------
if menu == "Data Exploration":
    st.title("Titanic Dataset — Exploration")
    st.write("Overview of the Titanic dataset used for survival prediction.")
    
    st.subheader("Dataset Shape")
    st.write(df.shape)
    
    st.subheader("Column Info")
    st.write(df.dtypes)
    
    st.subheader("Sample Data")
    st.write(df.head())
    
    st.subheader("Interactive Filter")
    pclass_filter = st.selectbox("Select Passenger Class", options=df['Pclass'].unique())
    st.write(df[df['Pclass'] == pclass_filter])

# ---------------- Visualisations ----------------
elif menu == "Visualisations":
    st.title("Titanic Data Visualisations")

    # Plot 1: Survival by Gender
    fig1 = px.histogram(df, x="Sex", color="Survived", barmode="group", title="Survival by Gender")
    st.plotly_chart(fig1)

    # Plot 2: Survival by Passenger Class
    fig2 = px.histogram(df, x="Pclass", color="Survived", barmode="group", title="Survival by Passenger Class")
    st.plotly_chart(fig2)

    # Plot 3: Age Distribution
    fig3 = px.histogram(df, x="Age", nbins=30, title="Age Distribution")
    st.plotly_chart(fig3)

# ---------------- Model Prediction ----------------
elif menu == "Model Prediction":
    st.title("Titanic Survival Prediction")
    st.write("Enter passenger details to predict survival:")

    pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
    sex = st.selectbox("Sex", ["male", "female"])
    age = st.slider("Age", 0, 80, 25)
    sibsp = st.number_input("Number of Siblings/Spouses aboard", 0, 10, 0)
    parch = st.number_input("Number of Parents/Children aboard", 0, 10, 0)
    fare = st.slider("Fare", 0.0, 500.0, 50.0)
    embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

    input_df = pd.DataFrame({
        'Pclass': [pclass],
        'Sex': [sex],
        'Age': [age],
        'SibSp': [sibsp],
        'Parch': [parch],
        'Fare': [fare],
        'Embarked': [embarked],
        'Name': [''],
        'Ticket': [''],
        'Cabin': [''],
        'PassengerId': [0]
    })

    processed = preprocess_input(input_df)
    prediction = model.predict(processed)[0]
    probability = model.predict_proba(processed)[0][prediction]

    st.subheader("Prediction Result")
    st.write("Survived" if prediction == 1 else "Did not survive")
    st.write(f"Prediction Confidence: {probability*100:.2f}%")

# ---------------- Model Performance ----------------
elif menu == "Model Performance":
    st.title("Model Performance")
    
    # Preprocess training data for evaluation
    train_processed = preprocess_input(df.copy())
    X = train_processed.drop('Survived', axis=1)
    y = df['Survived']

    y_pred = model.predict(X)

    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred)
    rec = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)

    st.subheader("Metrics")
    st.write(f"Accuracy: {acc:.4f}")
    st.write(f"Precision: {prec:.4f}")
    st.write(f"Recall: {rec:.4f}")
    st.write(f"F1 Score: {f1:.4f}")

    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.subheader("Confusion Matrix")
    st.pyplot(fig)
