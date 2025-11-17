# Human Emotion Detection Using Deep Learning

This project detects human emotions such as Happy, Sad, Angry, Neutral, etc. from facial expressions using CNN and OpenCV.

## Steps to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Train the model (optional if model file exists):
   ```bash
   python src/train_model.py
   ```

3. Run webcam emotion detection:
   ```bash
   python src/webcam_app.py
   ```

4. Launch web app interface:
   ```bash
   streamlit run app.py
   ```

## Dataset
Download FER2013 from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013) and place `fer2013.csv` in the `data/` folder.

## Output
- Real-time webcam detection with bounding boxes and emotion labels.
- Streamlit web interface for image upload and detection.
