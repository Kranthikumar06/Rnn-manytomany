
# app.py
import json
import streamlit as st
import torch
from torch import nn
from transformers import AutoTokenizer
import os

# Page configuration
st.set_page_config(page_title="Bi-LSTM Named Entity Recognition", page_icon="🏷️", layout="wide")

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .entity-ORG { background-color: #ff6b6b; padding: 2px 6px; border-radius: 3px; }
    .entity-PER { background-color: #4ecdc4; padding: 2px 6px; border-radius: 3px; }
    .entity-LOC { background-color: #45b7d1; padding: 2px 6px; border-radius: 3px; }
    .entity-MISC { background-color: #f9ca24; padding: 2px 6px; border-radius: 3px; }
    .entity-O { color: #666; }
    .info-box {
        background-color: #f0f2f6;
        color: #1f77b4;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_tokenizer():
    """Load model, tokenizer, and configuration with caching"""
    try:
        cfg = json.load(open("saved_model/config.json"))
        id_to_label = json.load(open("saved_model/id_to_label.json"))
        tokenizer = AutoTokenizer.from_pretrained("saved_model/tokenizer")
        
        class SynchronousRNNForNER(nn.Module):
            def __init__(self, vocab_size, embedding_dim, hidden_size, num_labels):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embedding_dim)
                self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True, bidirectional=True)
                self.classifier = nn.Linear(hidden_size * 2, num_labels)
            
            def forward(self, x):
                x = self.embedding(x)
                x, _ = self.lstm(x)
                return self.classifier(x)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = SynchronousRNNForNER(
            cfg["vocab_size"], 
            cfg["embedding_dim"], 
            cfg["hidden_size"], 
            cfg["num_labels"]
        )
        model.load_state_dict(torch.load("saved_model/ner_bilstm.pth", map_location=device))
        model.to(device).eval()
        
        return model, tokenizer, cfg, id_to_label, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None, None, None

def predict_ner(text, model, tokenizer, cfg, id_to_label, device):
    """Perform NER prediction on input text"""
    enc = tokenizer(text, truncation=True, padding="max_length", max_length=cfg["max_length"], return_tensors="pt")
    ids = enc["input_ids"].to(device)
    
    with torch.no_grad():
        pred = torch.argmax(model(ids),dim=-1).squeeze().cpu().tolist()
    
    tokens = tokenizer.convert_ids_to_tokens(ids.squeeze().cpu().tolist())
    word_ids = enc.word_ids(batch_index=0)
    
    prev = None
    rows = []
    for t, l, w in zip(tokens, pred, word_ids):
        if w is None or w == prev:
            continue
        label = id_to_label[str(l)] if str(l) in id_to_label else id_to_label[int(l)]
        rows.append((t, label))
        prev = w
    
    return rows

def display_entities(rows):
    """Display entities with color coding"""
    entity_html = []
    for token, label in rows:
        if label.startswith("B-") or label.startswith("I-"):
            entity_type = label.split("-")[1] if "-" in label else label
            entity_html.append(f'<span class="entity-{entity_type}">{token}</span>')
        else:
            entity_html.append(f'<span class="entity-O">{token}</span>')
    
    st.markdown("### Highlighted Text")
    st.markdown(" ".join(entity_html), unsafe_allow_html=True)

# Main app
st.markdown('<p class="main-header">🏷️ Bi-LSTM Named Entity Recognition</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("About")
    st.info("""
    This app uses a Bidirectional LSTM model for Named Entity Recognition (NER).
    
    **Entity Types:**
    - **PER**: Person names
    - **LOC**: Locations
    - **ORG**: Organizations
    - **MISC**: Miscellaneous entities
    """)
    
    st.header("Examples")
    example_texts = [
        "Google opened a new office in Mumbai.",
        "Apple CEO Tim Cook announced new products in California.",
        "The European Commission is based in Brussels.",
        "Jimi Hendrix was born in Seattle."
    ]
    selected_example = st.selectbox("Try an example:", [""] + example_texts)

# Check if model exists
if not os.path.exists("saved_model"):
    st.error("⚠️ Model not found! Please run `train.py` first to train the model.")
    st.info("The model will be saved to the `saved_model/` directory after training.")
    st.stop()

# Load model
with st.spinner("Loading model..."):
    model, tokenizer, cfg, id_to_label, device = load_model_and_tokenizer()

if model is None:
    st.stop()

# Main content
st.markdown('<div class="info-box">Enter a sentence below to identify named entities (persons, locations, organizations, etc.)</div>', unsafe_allow_html=True)

# Text input
if selected_example:
    text = st.text_area("Enter sentence", selected_example, height=100)
else:
    text = st.text_area("Enter sentence", "Google opened a new office in Mumbai.", height=100)

# Predict button
col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    predict_button = st.button("🔍 Predict Entities", type="primary", use_container_width=True)

if predict_button:
    if not text.strip():
        st.warning("Please enter some text to analyze.")
    else:
        with st.spinner("Analyzing text..."):
            rows = predict_ner(text, model, tokenizer, cfg, id_to_label, device)
        
        if rows:
            # Display highlighted text
            display_entities(rows)
            
            # Display results table
            st.markdown("### Detailed Results")
            df_data = {
                "Token": [r[0] for r in rows],
                "Entity Label": [r[1] for r in rows]
            }
            st.table(df_data)
            
            # Statistics
            st.markdown("### Statistics")
            entity_counts = {}
            for _, label in rows:
                if label != "O":
                    entity_counts[label] = entity_counts.get(label, 0) + 1
            
            if entity_counts:
                for entity_type, count in sorted(entity_counts.items()):
                    st.metric(f"Entity {entity_type}", count)
            else:
                st.info("No named entities found in the text.")
