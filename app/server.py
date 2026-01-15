# server.py
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn

# 模型類別
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(10, 50),
            nn.ReLU(),
            nn.Linear(50, 1)
        )

    def forward(self, x):
        return self.net(x)

# 初始化模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleModel().to(device)
model.eval()

app = FastAPI()

# 輸入格式定義
class InputData(BaseModel):
    input: list[float]  # ⬅️ 需提供 10 維特徵

@app.post("/predict")
def predict(data: InputData):
    x = torch.tensor(data.input).float().unsqueeze(0).to(device)
    with torch.no_grad():
        y = model(x)
    return {"prediction": y.item()}
