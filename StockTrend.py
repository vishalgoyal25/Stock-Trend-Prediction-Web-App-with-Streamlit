import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

import joblib
from tensorflow.keras.models import load_model
import streamlit as st

start = '2011-01-01'
end = '2020-12-31'

st.title("Stock Trend Prediction")
user_input = st.text_input('Enter Stock Ticker', 'AAPL')

df = yf.download(user_input, start, end)

# Describing Data
st.subheader('Data From 1st jan.2011 To 31st dec.2020')
st.write(df.describe())

# Visualization
st.subheader('Closing Price vs Time Chart')
Fig1= plt.figure(figsize=(12,8))
plt.plot(df.Close)
st.pyplot(Fig1)

st.subheader('Closing Price vs Time Chart With 100MA')
ma100 = df.Close.rolling(100).mean()
Fig2= plt.figure(figsize=(12,8))
plt.plot(ma100)
plt.plot(df.Close)
st.pyplot(Fig2)

st.subheader('Closing Price vs Time Chart With 100MA & 200MA')
ma100 = df.Close.rolling(100).mean()
ma200 = df.Close.rolling(200).mean()
Fig3= plt.figure(figsize=(12,8))
plt.plot(ma100)
plt.plot(ma200)
plt.plot(df.Close)
st.pyplot(Fig3)

# Splitting data into Training and Testing
data_training = pd.DataFrame(df['Close'][0:int(len(df)*0.70)])
data_testing = pd.DataFrame(df['Close'][int(len(df)*0.70):len(df)])

# Loading the ML Model
model = load_model("keras_model.h5", compile=False)
scalar = joblib.load("scaler.pkl")   # THIS IS THE SAME SCALER USED DURING TRAINING

# TESTING PART-->>
# Preparing Data
past_100_days = data_training.tail(100)
final_df = pd.concat([past_100_days, data_testing], ignore_index=True)

# USE 'transform'
input_data = scalar.transform(final_df.values.reshape(-1,1))

# Splitting Data into x_test ( Build Sequences.)
x_test=[]
y_test=[]
for i in range(100, input_data.shape[0]):
    x_test.append(input_data[i-100: i])
    y_test.append(input_data[i, 0])
x_test, y_test = np.array(x_test), np.array(y_test)

# Making PreDiction
y_pred_scaled = model.predict(x_test)             # still in scaled units
y_pred = scalar.inverse_transform(y_pred_scaled)  # back to real price


## Final Graph
st.subheader('Prediction vs Original')
fig4 = plt.figure(figsize=(15,8))
plt.plot(y_test, 'b', label = "Original Price")
plt.plot(y_pred, 'r', label = "Predicted Price")
plt.legend()
plt.xlabel('Time')
plt.ylabel('Price')
st.pyplot(fig4)
