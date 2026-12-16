# CryptoIntel (starter version)

## Backend (Python 3.10+)
    cd backend
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    pytest
    uvicorn main:app --host 0.0.0.0 --port 8000
API docs: http://localhost:8000/docs

## Android app (Flutter SDK needed)
    cd app
    flutter create . --platforms=android
    rm test/widget_test.dart
Add to android/app/src/main/AndroidManifest.xml, above <application>:
    <uses-permission android:name="android.permission.INTERNET"/>
Then:
    flutter run                                          # emulator
    flutter run --dart-define=API=http://YOUR_PC_IP:8000 # real phone

## Methods
Ridge regression with walk-forward testing and a no-change baseline; rolling volatility regime;
word-list headline sentiment (not yet validated); Isolation Forest on recent mempool transactions.
Check each data provider's terms before research use or publication.

## Still to do (from the specification)
FinBERT, XGBoost/LSTM/GARCH, adaptive fusion and ablation, SHAP, database, accounts,
watchlist, push alerts, admin panel, light theme, candlestick charts, settings and legal screens,
Docker/cloud deployment, Play Store release, report, IEEE paper, PPTs.
