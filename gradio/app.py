import gradio as gr
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import librosa


LABELS = ['angry', 'calm', 'happy', 'sad']


def load_and_trim(path):
    y, sr = librosa.load(path)
    if len(y) < 661500:
        raise ValueError("Audio file must be at least 30 seconds long.")
    mid = len(y) // 2
    y_trimmed = y[mid - 330750 : mid + 330750]
    return y_trimmed, sr


def extract_melspec(y, sr, n_mels=128):
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.amax)
    return mel_spec_db


def build_model():
    model = models.resnet18(weights=None)
    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, 4)
    return model


model = build_model()
model.load_state_dict(torch.load("resnet18_frozen.pth", map_location="cpu"))
model.eval()


def predict(audio_path):
    try:
        y, sr = load_and_trim(audio_path)
    except ValueError as e:
        return str(e)

    mel_spec = extract_melspec(y, sr)
    x = torch.tensor(mel_spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    mean = x.mean()
    std = x.std()
    x = (x - mean) / std

    with torch.no_grad():
        output = model(x)
        probs = torch.softmax(output, dim=1).squeeze().numpy()

    return {label: float(prob) for label, prob in zip(LABELS, probs)}


css = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Poppins', sans-serif !important; }

/* Green page background */
body, .app {
    background-color: #7A9E6A !important;
    min-height: 100vh;
}

.gradio-container {
    background: transparent !important;
    max-width: 480px !important;
    margin: 0 auto !important;
    padding: 3rem 1.25rem !important;
    min-height: 100vh;
}

footer { display: none !important; }

/* White card */
#main-card {
    background: #FFFFFF !important;
    border-radius: 28px !important;
    padding: 2.5rem 2rem !important;
    box-shadow: 0 20px 60px rgba(45, 61, 46, 0.25) !important;
    border: none !important;
}

#main-card > div {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
}

#title {
    font-size: 2rem;
    font-weight: 800;
    color: #2D3D2E;
    line-height: 1.2;
    margin-bottom: 0.2rem;
}

#subtitle {
    font-size: 0.82rem;
    font-weight: 300;
    color: #7A9E6A;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-bottom: 2rem;
}

/* Upload area */
#audio-upload {
    border: 2px dashed #C8D9C2 !important;
    border-radius: 16px !important;
    background: #F8FAF7 !important;
    margin-bottom: 1rem !important;
}

#audio-upload label {
    color: #6B836C !important;
    font-weight: 500 !important;
}

/* Classify button */
#classify-btn {
    margin-bottom: 1rem !important;
}

#classify-btn button {
    background: #7A9E6A !important;
    border: none !important;
    border-radius: 14px !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    padding: 0.8rem 1.5rem !important;
    color: white !important;
    width: 100% !important;
    letter-spacing: 0.3px !important;
}

#classify-btn button:hover {
    background: #5F8250 !important;
}

/* Results */
#mood-output {
    background: #F8FAF7 !important;
    border: 1px solid #C8D9C2 !important;
    border-radius: 16px !important;
}

#mood-output span {
    color: #2D3D2E !important;
    font-weight: 600 !important;
}
"""

with gr.Blocks(css=css, title="Music Mood Classifier") as demo:
    with gr.Column(elem_id="main-card"):
        gr.HTML("<div id='title'>Music Mood<br>Classifier</div>")
        gr.HTML("<div id='subtitle'>Upload a song &amp; discover its mood</div>")
        audio_input = gr.Audio(type="filepath", label="Song (MP3, at least 30s)", elem_id="audio-upload")
        submit_btn = gr.Button("Classify Mood", elem_id="classify-btn")
        output = gr.Label(num_top_classes=4, label="Mood", elem_id="mood-output")

    submit_btn.click(fn=predict, inputs=audio_input, outputs=output)

demo.launch()
