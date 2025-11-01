import streamlit as st
import torch
from torchvision import transforms
from PIL import Image

# Load model
@st.cache_resource
def load_model():
    model = torch.load("invoice_cnn.pth", map_location=torch.device('cpu'))
    model.eval()
    return model

model = load_model()

st.title("Invoice Field Extraction (CNN)")
st.write("Upload an invoice image and see what field the model predicts.")

uploaded_file = st.file_uploader("Upload Invoice Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    input_tensor = transform(image).unsqueeze(0)

    # Predict
    with torch.no_grad():
        output = model(input_tensor)
        pred = torch.argmax(output, dim=1).item()

    st.success(f"Predicted Label: {pred}")