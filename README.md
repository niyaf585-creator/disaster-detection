# Natural Disaster Detection

A TensorFlow/Keras project for classifying natural disaster images into four categories:
- `Cyclone`
- `Earthquake`
- `Flood`
- `Wildfire`

This repository includes training, prediction, and a Streamlit demo for image-based and video-based disaster detection.

## Project Structure

- `app.py` - Streamlit app for uploading an image and predicting the disaster type.
- `predict.py` - Video prediction script that reads an input video and writes annotated output frames.
- `predict_images.py` - Single image prediction script using a saved model.
- `train.py` - Training script that builds a VGG16-based classifier, trains it, and saves the model.
- `pyimagesearch/config.py` - Configuration file with dataset paths, class labels, model path, and training constants.
- `output/` - Output directory for the trained model and plots.
- `Cyclone_Wildfire_Flood_Earthquake_Database/` - Dataset folder with class subfolders:
  - `Cyclone/`
  - `Earthquake/`
  - `Flood/`
  - `Wildfire/`
- `required.txt` - dependency file containing the base TensorFlow GPU package.
- `test/` - contains sample test images used by `predict_images.py`.
- `videos/` - sample video files.

## Requirements

The project currently depends on TensorFlow 1.15 and OpenCV-based image processing.

Recommended packages:
- `tensorflow-gpu==1.15`
- `opencv-python`
- `numpy`
- `streamlit`
- `scikit-learn`
- `imutils`
- `matplotlib`
- `h5py`

Install with:

```powershell
pip install -r required.txt
```

If additional packages are missing, install them manually:

```powershell
pip install opencv-python numpy streamlit scikit-learn imutils matplotlib h5py
```

## Setup

1. Ensure your Python environment is activated.
2. Install dependencies.
3. Confirm the dataset is available at `Cyclone_Wildfire_Flood_Earthquake_Database/`.
4. Confirm `pyimagesearch/config.py` points to the correct model output path.

## Training the Model

Train the classifier using the dataset and save the model to `output/natural_disaster.keras`:

```powershell
python train.py
```

If you want to run a learning rate finder before training, use:

```powershell
python train.py --lr-find 1
```

This will generate a plot at `output/lrfind_plot.png` and then exit.

## Predicting a Single Image

Use `predict_images.py` to predict a single image. Update the `image_path` variable in the script or modify the script to accept an argument.

```powershell
python predict_images.py
```

The script loads the saved model and prints the predicted disaster label.

## Predicting a Video

Use `predict.py` to process a video and write an annotated output video:

```powershell
python predict.py --input <input_video.mp4> --output <output_video.avi>
```

Example:

```powershell
python predict.py --input terrific_natural_disasters_compilation.mp4 --output output/natural_disasters.avi
```

Optional arguments:
- `--size` - queue size for smoothing predictions (default: `128`)
- `--display` - set to `1` to display the output while processing

## Streamlit App

Run the Streamlit demo to upload an image and view predictions interactively:

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal to use the web interface.

## Notes

- The model path is set in `pyimagesearch/config.py` as `output/natural_disaster.keras`.
- `train.py` uses a transfer learning pipeline with VGG16 and freezes the base model layers during initial training.
- `predict.py` uses a rolling average of predictions for video frame stability.
- `app.py` uses Streamlit caching to avoid reloading the model on every interaction.

## Troubleshooting

- If the model file is missing, run `python train.py` first.
- If `streamlit` is not installed, install it with `pip install streamlit`.
- If OpenCV cannot read images/video, verify the input path and file format.
