from flask import Flask, render_template, request
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

app = Flask(__name__)

# Load model
num_classes = 4 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(pretrained=True) 
num_ftrs = model.fc.in_features 
model.fc = nn.Linear(num_ftrs, num_classes)
model.load_state_dict(torch.load('retinal_model.pth', map_location=device))
model = model.to(device)
model.eval()

# Define classes
class_names = ['cataract', 'diabetic_retinopathy', 'glaucoma', 'normal']  # Change if different

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        if 'file' not in request.files:
            return render_template("index.html", prediction="No file uploaded")
        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", prediction="No file selected")
        if file:
            img = Image.open(file.stream).convert("RGB")
            img_t = transform(img).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = model(img_t)
                _, preds = torch.max(outputs, 1)
                label = class_names[preds.item()]
                prediction = f"Predicted class: {label}"
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)                                                                                                                           
