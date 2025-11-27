# backend/app/main.py
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import io
from app.model import load_model, predict_health

app = FastAPI(title="Saliva AI API")

# ✅ Allow frontend (React) to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all for local test
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ✅ Health check route
@app.get("/")
def read_root():
    return {"message": "Saliva AI Backend Running Successfully"}

# ✅ Load trained model once at startup
model = load_model()

# ✅ Prediction endpoint
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
        print("✅ CSV columns:", list(df.columns))  # 🟢 log columns

        if df.empty:
            print("❌ CSV file is empty!")
            return {"error": "Uploaded CSV is empty!"}

        preds = predict_health(model, df)
        print("✅ Prediction success:", preds[:5])  # show first few predictions

        return {"predictions": preds}

    except Exception as e:
        print("❌ Backend Error:", str(e))  # 🔴 print actual error in terminal
        return {"error": f"Error processing file: {str(e)}"}
