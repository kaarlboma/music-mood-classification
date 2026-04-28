# Music Mood Classification

A machine learning project that classifies the mood of a song as **Happy**, **Sad**, **Angry**, or **Calm** using mel spectrogram features extracted from audio.

**Live demo:** [huggingface.co/spaces/kaarlboma/musiclassifier](https://huggingface.co/spaces/kaarlboma/musiclassifier)

## Dataset

[DEAM: MediaEval Database for Emotional Analysis in Music](https://cvml.unige.ch/databases/DEAM/) — 1,802 songs annotated with valence and arousal scores. Mood labels are derived from valence/arousal quadrants.

## Models

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 55.4% | 0.37 |
| CNN | 58.0% | 0.37 |
| ResNet18 (full fine-tune) | 53.0% | 0.39 |
| ResNet18 (frozen, layer4 + fc) | 54.0% | 0.45 |

The frozen ResNet18 was selected for deployment due to its highest macro F1 score.

## Running the Notebooks

1. Upload `Analysis.ipynb` and `Modeling.ipynb` to Google Colab
2. Download the DEAM dataset and mount it to your Google Drive
3. Run `Analysis.ipynb` first to preprocess the audio and generate `X_specs.npy` and `y_labels.npy`
4. Run `Modeling.ipynb` to train and evaluate all models

## Model Weights

The trained ResNet18 weights are not included in this repo due to file size. To reproduce, train the model using `Modeling.ipynb` and save with:

```python
torch.save(model.state_dict(), 'resnet18_frozen.pth')
```

## Running the Gradio App Locally

```bash
cd gradio
pip install -r requirements.txt
python app.py
```

Place `resnet18_frozen.pth` in the `gradio/` folder before running.
