
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as tvm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
import torch.nn.functional as F

st.set_page_config(
    page_title="Chest X-ray AI",
    page_icon="🩻",
    layout="wide"
)

st.title("Medical Imaging Intelligence Platform")
st.subheader("Chest X-ray Multi-label Prediction and Explainable AI")

# st.warning(
#     "Research demonstration only. Predictions are not medical diagnoses."
# )

MODEL_PATH = "chestxray_densenet121.pth"

@st.cache_resource
def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    classes = checkpoint["model_classes"]

    model = tvm.densenet121(weights=None)
    model.classifier = nn.Linear(
        model.classifier.in_features,
        len(classes)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, classes, checkpoint


model, classes, checkpoint = load_model()

image_size = checkpoint["image_size"]

preprocess = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=checkpoint["mean"],
        std=checkpoint["std"]
    )
])

uploaded_file = st.file_uploader(
    "Upload a chest X-ray image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Chest X-ray", width=400)

    input_tensor = preprocess(image).unsqueeze(0)

    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits)[0].numpy()

    results = pd.DataFrame({
        "Disease": classes,
        "Probability (%)": np.round(probabilities * 100, 2)
    }).sort_values("Probability (%)", ascending=False)

    st.subheader("Prediction Results")
    st.dataframe(results, use_container_width=True)

    selected_class = st.selectbox(
        "Select a finding for Grad-CAM explanation",
        classes
    )

    if st.button("Generate Grad-CAM"):

        target_layer = model.features.denseblock4.denselayer16.conv2

        activations = []
        gradients = []

        def forward_hook(module, inputs, output):
            activations.append(output)

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])

        forward_handle = target_layer.register_forward_hook(forward_hook)
        backward_handle = target_layer.register_full_backward_hook(backward_hook)

        try:
            input_tensor = preprocess(image).unsqueeze(0)
            input_tensor.requires_grad_(True)

            model.zero_grad()

            output = model(input_tensor)
            class_index = classes.index(selected_class)

            probability = torch.sigmoid(output[0, class_index]).item()

            output[0, class_index].backward()

            weights = gradients[0].mean(dim=(2, 3), keepdim=True)

            cam = torch.relu(
                (weights * activations[0]).sum(dim=1, keepdim=True)
            )

            cam = F.interpolate(
                cam,
                size=(image.size[1], image.size[0]),
                mode="bilinear",
                align_corners=False
            )

            cam = cam.squeeze().detach().numpy()
            cam = cam / (cam.max() + 1e-8)

        finally:
            forward_handle.remove()
            backward_handle.remove()

        st.subheader(f"Grad-CAM: {selected_class}")
        st.write(f"Model probability: {probability:.2%}")

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.imshow(image.convert("L"), cmap="gray")
        ax.imshow(cam, cmap="jet", alpha=0.4)
        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)
