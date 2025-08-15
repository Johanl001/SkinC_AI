from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

app = FastAPI()

class InputData(BaseModel):
    text: str

@app.post("/predict")
def predict(data: InputData):
    # Load your model here (preferably load it globally so it’s not reloaded every request)
    result = f"Model output for: {data.text}"
    return {"result": result}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
