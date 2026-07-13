# Bi-LSTM Named Entity Recognition App

A Streamlit web application for Named Entity Recognition (NER) using a Bidirectional LSTM model.

## Features

- **Entity Recognition**: Identifies named entities in text including:
  - **PER**: Person names
  - **LOC**: Locations
  - **ORG**: Organizations
  - **MISC**: Miscellaneous entities

- **Interactive UI**: 
  - Color-coded entity highlighting
  - Example sentences for quick testing
  - Detailed results table
  - Entity statistics

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Model

Before running the app, you need to train the model:

```bash
python train.py
```

This will:
- Load and preprocess the training data (train.txt, valid.txt)
- Train a Bi-LSTM model for 10 epochs
- Save the model and tokenizer to `saved_model/` directory

### 3. Run the App

```bash
streamlit run app.py
```

The app will open in your default web browser at `http://localhost:8501`

## Project Structure

```
.
├── app.py              # Streamlit web application
├── train.py            # Model training script
├── requirements.txt    # Python dependencies
├── train.txt           # Training data (CoNLL format)
├── valid.txt           # Validation data (CoNLL format)
├── test.txt            # Test data (CoNLL format)
└── saved_model/        # Directory for saved model (created after training)
    ├── config.json
    ├── id_to_label.json
    ├── label_to_id.json
    ├── ner_bilstm.pth
    └── tokenizer/
```

## Usage

1. Enter a sentence in the text area or select an example from the sidebar
2. Click "Predict Entities" button
3. View the highlighted text with color-coded entities
4. Check the detailed results table showing each token and its entity label
5. See statistics about the detected entities

## Model Architecture

- **Embedding Layer**: Converts token IDs to dense vectors
- **Bi-LSTM**: Bidirectional LSTM for sequence encoding
- **Classifier**: Linear layer for entity classification

## Example Input/Output

**Input**: "Google opened a new office in Mumbai."

**Output**:
- Google → B-ORG
- opened → O
- a → O
- new → O
- office → O
- in → O
- Mumbai → B-LOC
- . → O

## Notes

- The model uses BERT tokenizer for preprocessing
- Maximum sequence length: 128 tokens
- The app includes error handling for missing model files
- Model loading is cached for better performance