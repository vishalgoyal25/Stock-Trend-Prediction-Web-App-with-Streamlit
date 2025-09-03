# Stock Price Prediction App

This project predicts stock prices using an LSTM model trained in Jupyter Notebook and displayed with Streamlit.

To run it, first create a virtual environment (`python -m venv venv` and activate it), then install all dependencies with `pip install -r requirements.txt`. 
Make sure you have saved your trained model as `keras_model` (recommended folder format) or `.h5` file before running. 

Finally, start the app using `streamlit run StockTrend.py` and open the browser at `http://localhost:8501` to see the stock prediction graphs 
(closing prices, moving averages, and predicted vs actual). 

Use Python 3.9/3.10 with TensorFlow 2.12.0 for best compatibility.
