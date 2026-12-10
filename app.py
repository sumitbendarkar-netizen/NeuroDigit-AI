
import streamlit as st
import numpy as np
import pandas as pd

from PIL import Image
from streamlit_drawable_canvas import st_canvas
from neural_network import NeuralNetwork


# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="NeuroDigit | AI Recognition",
    page_icon="🧠",
    layout="wide"
)

# ---------------- CUSTOM STYLING ----------------

st.markdown("""
<style>
.main {
    background-color: #0e1117;
}
.block-container {
    padding-top: 2rem;
}
.hero {
    text-align: center;
    padding: 20px;
}
.hero h1 {
    font-size: 42px;
    font-weight: 800;
}
.hero p {
    color: #aab4c3;
    font-size: 17px;
}
.result {
    padding: 25px;
    border-radius: 15px;
    background: #192333;
    text-align: center;
    border: 1px solid #34445c;
}
.result-number {
    font-size: 85px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_model():
    model = NeuralNetwork()
    model.load("models/mnist_model.npz")
    return model


try:
    model = load_model()
except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()


# ---------------- IMAGE PREPROCESSING ----------------

def prepare_digit(image):
    image = image.convert("L")

    image_array = np.array(image).astype(np.uint8)

    # Identify the foreground digit
    foreground = image_array > 40

    if not foreground.any():
        return None

    # Find digit boundaries
    rows, cols = np.where(foreground)

    top, bottom = rows.min(), rows.max() + 1
    left, right = cols.min(), cols.max() + 1

    digit = image_array[top:bottom, left:right]

    # Resize while preserving proportions
    digit_image = Image.fromarray(digit)
    digit_image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Place inside a 28 x 28 black image
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - digit_image.width) // 2
    y = (28 - digit_image.height) // 2

    canvas.paste(digit_image, (x, y))

    # Normalize pixel values
    processed = np.array(canvas, dtype=np.float32) / 255.0

    return processed.reshape(1, 784)


def show_prediction(image):
    processed = prepare_digit(image)

    if processed is None:
        st.warning("Please draw or upload a digit first.")
        return

    probabilities = model.forward(processed)[0]

    predicted_digit = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_digit] * 100)

    st.markdown("---")
    st.subheader("Recognition Results")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div class="result">
                <p>Predicted Digit</p>
                <div class="result-number">{predicted_digit}</div>
                <h3>{confidence:.2f}% Confidence</h3>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.write("**Probability Distribution**")

        chart_data = pd.DataFrame({
            "Digit": [str(i) for i in range(10)],
            "Probability": probabilities * 100
        })

        st.bar_chart(
            chart_data,
            x="Digit",
            y="Probability"
        )


# ---------------- MAIN INTERFACE ----------------

st.markdown("""
<div class="hero">
    <h1>🧠 NeuroDigit AI</h1>
    <p>Handwritten Digit Recognition using a Neural Network
    Built from Scratch with NumPy</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Sidebar
with st.sidebar:
    st.title("About NeuroDigit")

    st.write(
        "NeuroDigit recognizes handwritten digits "
        "using a neural network implemented with NumPy."
    )

    st.markdown("### Model Architecture")

    st.write("Input Layer: 784 neurons")
    st.write("Hidden Layer: 128 neurons")
    st.write("Output Layer: 10 neurons")

    st.markdown("### Algorithms")

    st.write("- ReLU Activation")
    st.write("- Softmax")
    st.write("- Cross-Entropy Loss")
    st.write("- Backpropagation")
    st.write("- Gradient Descent")

    st.markdown("---")
    st.caption("MNIST Handwritten Digit Recognition")


st.subheader("Try the Digit Recognizer")

tab1, tab2 = st.tabs(["✏️ Draw a Digit", "📁 Upload an Image"])

with tab1:
    st.write("Draw a single digit between 0 and 9.")

    drawing = st_canvas(
    fill_color="rgba(255, 255, 255, 0)",
    stroke_width=18,
    stroke_color="#FFFFFF",
    background_color="#000000",
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="digit_canvas",
    return_image_data=True
)

    if st.button("🔍 Predict Digit", key="draw_predict",
                 use_container_width=True):

        if drawing.image_data is not None:
            image = Image.fromarray(
                drawing.image_data.astype("uint8")
            ).convert("RGBA")

            # Extract white strokes from the black canvas
            image = image.convert("RGB").convert("L")

            show_prediction(image)

    if st.button("🧹 Clear Drawing", use_container_width=True):
        st.rerun()


with tab2:
    uploaded_file = st.file_uploader(
        "Upload a handwritten digit image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("L")

        st.image(
            image,
            caption="Uploaded Image",
            width=250
        )

        if st.button("🔍 Recognize Uploaded Digit",
                     use_container_width=True):

            # Typical uploaded handwriting has dark ink
            # on a light background, so invert it.
            inverted = Image.eval(image, lambda pixel: 255 - pixel)

            show_prediction(inverted)


# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center>NeuroDigit AI | NumPy Neural Network Project</center>",
    unsafe_allow_html=True
)




