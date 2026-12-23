
import os
import tempfile
import numpy as np
import keras
import gradio as gr
from PIL import Image
from deepface import DeepFace
from tensorflow.keras.utils import load_img, img_to_array

# Load trained hair classification model
hair_model = keras.models.load_model(
    "hair_length_model.keras",
    compile=False
)

class_names = ["Long_Hair", "Short_Hair"]


# Predict hair length
def predict_hair(image_path):
    img = load_img(image_path, target_size=(224, 224))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    prediction = hair_model.predict(img_array, verbose=0)

    predicted_class = np.argmax(prediction[0])
    confidence = np.max(prediction[0]) * 100

    return class_names[predicted_class], confidence


# Apply assignment decision logic
def apply_decision_logic(age, hair, user_gender=None):

    if 20 <= age <= 30:

        if hair == "Long_Hair":
            result = "Female (Simulated Label)"
        else:
            result = "Male (Simulated Label)"

    else:

        if user_gender in ["Male", "Female"]:
            result = f"User-provided gender: {user_gender}"
        else:
            result = "Outside target age range - Please provide gender"

    return result


# GUI prediction function
def gui_predict(image, user_gender):

    if image is None:
        raise gr.Error("Please upload an image first.")

    with tempfile.NamedTemporaryFile(suffix=".jpg") as temp:

        Image.fromarray(image).save(temp.name)

        age_result = DeepFace.analyze(
            img_path=temp.name,
            actions=["age"],
            enforce_detection=True
        )

        age = age_result[0]["age"]

        hair, confidence = predict_hair(temp.name)

        result = apply_decision_logic(
            age,
            hair,
            user_gender
        )

    return (
        age,
        hair.replace("_", " "),
        round(confidence, 2),
        result
    )


# Create GUI
with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # Long Hair Identification System

    ### AI-Based Hair Length Classification and Age Estimation

    Upload a person's image to estimate their age and classify their hair length.
    """)

    with gr.Row():

        with gr.Column():

            image_input = gr.Image(
                label="Upload Image",
                type="numpy"
            )

            gender_input = gr.Radio(
                choices=["Male", "Female"],
                label="Gender (for people outside the target age range)",
                value=None
            )

            predict_button = gr.Button(
                "Analyze Image",
                variant="primary"
            )

        with gr.Column():

            age_output = gr.Number(label="Estimated Age")

            hair_output = gr.Textbox(
                label="Hair Classification"
            )

            confidence_output = gr.Number(
                label="Hair Confidence (%)"
            )

            result_output = gr.Textbox(
                label="Final Result"
            )

    clear_button = gr.ClearButton(
        value="Clear All",
        components=[
            image_input,
            gender_input,
            age_output,
            hair_output,
            confidence_output,
            result_output
        ]
    )

    predict_button.click(
        fn=gui_predict,
        inputs=[image_input, gender_input],
        outputs=[
            age_output,
            hair_output,
            confidence_output,
            result_output
        ]
    )

    gr.Markdown("""
    ---
    **Disclaimer:** Age and hair classifications are estimates and may be
    incorrect. The age-based hair rule produces artificial demonstration
    labels, not actual gender predictions. For people outside the target
    age range, a voluntarily provided gender label is used.
    """)


demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860)),
    share=True
)
