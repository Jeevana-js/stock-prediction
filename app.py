import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.title("📈 Stock Price Trend Prediction App")

# Step 1: User input
ticker = st.selectbox(
    "Choose a Stock Symbol:",
    ["AAPL", "TSLA", "GOOG", "MSFT", "AMZN", "META", "NFLX", "INFY.BO", "TCS.BO", "RELIANCE.BO"],
    index=0
)

start_date = st.date_input("Start Date", pd.to_datetime("2020-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("2023-01-01"))

# Step 2: Load Data
if st.button("Fetch Data"):
    data = yf.download(ticker, start=start_date, end=end_date)

    if data.empty:
        st.error("⚠️ No data found for this ticker. Try another.")
    else:
        st.success(f"✅ Data fetched for {ticker}")

        # Show Data
        st.subheader("Raw Data")
        st.write(data.tail())

        # Plot Closing Price
        st.subheader("Closing Price Trend")
        fig, ax = plt.subplots()
        ax.plot(data['Close'], label="Closing Price")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend()
        st.pyplot(fig)

        # Step 3: Feature Engineering
        df = data.copy()
        df['Return'] = df['Close'].pct_change()
        df['Target'] = (df['Return'] > 0).astype(int)  # 1 = Up, 0 = Down
        df = df.dropna()

        X = df[['Open', 'High', 'Low', 'Close', 'Volume']]
        y = df['Target']

        # Step 4: Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

        # Step 5: Model Training
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Step 6: Predictions
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        st.subheader("📊 Model Accuracy")
        st.write(f"Accuracy: **{acc*100:.2f}%**")

        # Step 7: Show Prediction for last day
        latest_data = X.iloc[-1].values.reshape(1, -1)
        prediction = model.predict(latest_data)[0]

        trend = "🔺 UP" if prediction == 1 else "🔻 DOWN"
        st.subheader("📌 Prediction for Next Day")
        st.write(f"Stock trend is likely to go: **{trend}**")
