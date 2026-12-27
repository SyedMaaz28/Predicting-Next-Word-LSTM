
## Project Description: Next Word Prediction Using LSTM
#### Project Overview:

![Next Word Prediction Streamlit demo](https://github.com/SyedMaaz28/Predicting-Next-Word-LSTM/blob/main/Image.png)

This project aims to develop a deep learning model for predicting the next word in a given sequence of words. The model is built using Long Short-Term Memory (LSTM) networks, which are well-suited for sequence prediction tasks. The project includes the following steps:

1- Data Collection: We use the text of Shakespeare's "Hamlet" as our dataset. This rich, complex text provides a good challenge for our model.

2- Data Preprocessing: The text data is tokenized, converted into sequences, and padded to ensure uniform input lengths. The sequences are then split into training and testing sets.

3- Model Building: An LSTM model is constructed with an embedding layer, two LSTM layers, and a dense output layer with a softmax activation function to predict the probability of the next word.

4- Model Training: The model is trained using the prepared sequences, with early stopping implemented to prevent overfitting. Early stopping monitors the validation loss and stops training when the loss stops improving.

5- Model Evaluation: The model is evaluated using a set of example sentences to test its ability to predict the next word accurately.

6- Deployment: A Streamlit web application is developed to allow users to input a sequence of words and get the predicted next word in real-time.

### Run the Streamlit demo

From the repository root, create an isolated Python environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Enter a text sequence and select **Predict Next Word**. The app loads the trained `hamlet_nextword.keras` model and `tokenizer.pkl` from the repository root; keep both files alongside `app.py`. The training experiment is in `experiments.ipynb` and the sample text is in `hamlet.txt`.

This model was built on a limited literary corpus, so predictions reflect that vocabulary rather than general-purpose language understanding. Use only trusted serialized tokenizer files.
