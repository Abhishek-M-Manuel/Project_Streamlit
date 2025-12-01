import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import streamlit as st
from matplotlib import pyplot as plt


data = pd.read_csv("spotify_history.csv")
data = data.drop(columns=["spotify_track_uri"])
data = data.drop(columns=["ts"])


data["reason_start"].fillna("Unknown", inplace=True)
data["reason_end"].fillna("Unknown", inplace=True)



le = LabelEncoder()
data["platform"] = le.fit_transform(data["platform"])
data["track_name"] = le.fit_transform(data["track_name"])
data["artist_name"] = le.fit_transform(data["artist_name"])
data["album_name"] = le.fit_transform(data["album_name"])
data["reason_start"] = le.fit_transform(data["reason_start"])
data["reason_end"] = le.fit_transform(data["reason_end"])
data["shuffle"] = le.fit_transform(data["shuffle"])
data["skipped"] = le.fit_transform(data["skipped"])

# Train model
x = data.iloc[:,:-1]
y = data.iloc[:,-1]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3)

sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

knn = KNeighborsClassifier()
knn.fit(x_train, y_train)




st.write(" Make a Prediction")
st.write("Enter values for each feature:")
input_values = []

for col in x.columns:
    if data[col].nunique() < 20:
        val = st.selectbox(f"{col}:", data[col].unique())
    else:
        val = st.number_input(f"{col}:", int(data[col].min()), int(data[col].max()))
    input_values.append(val)

if st.button("Predict"):
    pred = knn.predict([input_values])[0]
    st.success(f"Predicted value: {pred}")


from matplotlib import pyplot
pyplot.hist(data["skipped"])
pyplot.title("Skipped Tracks")
pyplot.xlabel("Skipped")
pyplot.ylabel("Frequency")
st.pyplot(pyplot)

plt.figure(figsize=(6,4))
platform_counts = data["platform"].value_counts()
plt.bar(platform_counts.index, platform_counts.values)
plt.title("Platforms Used")
plt.xlabel("Platform")
plt.ylabel("Count")
plt.xticks(rotation=45)
st.pyplot(plt)