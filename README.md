# Plant Disease Detection

Plant-leaf disease classification (15 classes of tomato, potato and bell pepper leaves) using Python and deep learning.
Course project, Dept. of CSE, Northern University Bangladesh.

## Results (test set, 3,432 images)

| Model | Input | Parameters | Test accuracy | Macro F1 |
|---|---|---|---|---|
| CNN (baseline) | 128 x 128 | 3,306,575 | 91.49% | 0.903 |
| ANN (fully connected) | 64 x 64 | 6,461,711 | 85.96% | 0.839 |

The ANN comparison is rough: it used smaller images, batch normalization and a learning-rate schedule.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app (upload a leaf image, get the predicted class and confidence) |
| `requirements.txt` | Packages needed by the web app |
| `baseline_model.keras`, `class_names.json` | Trained CNN used by the app |
| `prepare_data.py` | Selects the 3 crops from PlantVillage and splits the data 70/15/15 |
| `train_cnn.py` | Trains and evaluates the baseline CNN |
| `train_ann.py` | Trains and evaluates the ANN used for comparison |

## How to run (Google Colab, GPU)

1. Download the PlantVillage dataset from Kaggle (color images). Do not put your Kaggle token in any file you upload.
2. `pip install split-folders`
3. `python prepare_data.py "<path to color folder>"`
4. `python train_cnn.py`
5. `python train_ann.py`
6. Web app: `streamlit run app.py`

## Dataset

PlantVillage (Hughes and Salathe, 2015), Kaggle: abdallahalidev/plantvillage-dataset.

## Limitations

The images were taken in controlled conditions, so accuracy on real field photos is expected to be lower. The model only knows the 15 trained classes and gives no treatment advice.
