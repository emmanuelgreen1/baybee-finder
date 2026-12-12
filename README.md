# The Baybee Finder 💛

**Find one specific person in any group photo, using face recognition.**

Upload a photo and the app detects every face, compares each one against a stored set of reference faces, and tells you whether the person is in the photo. It draws a box around them and shows a confidence score.

## How it works
1. **Reference embeddings**: face embeddings of the target person were extracted from several photos with [DeepFace](https://github.com/serengil/deepface) and saved to `baybee_embeddings.pkl`
2. **Detection**: every face in the uploaded photo is detected and aligned (RetinaFace)
3. **Matching**: each detected face is turned into an embedding and compared with the stored ones using **cosine distance**. The score is the average of the 5 closest matches.
4. **Decision**: a match is declared when the average distance falls below a tuned threshold (0.19)
5. **Output**: the photo with the matched face highlighted, plus a confidence score

## Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tech stack
Python · DeepFace · TensorFlow / Keras · RetinaFace · OpenCV · NumPy · Streamlit

---
Built by [Emmanuel Green](https://www.linkedin.com/in/emmanuel-green-3a98abaa)
