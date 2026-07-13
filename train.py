
# train.py
# This is based on the code you provided, with model saving added.
# Replace the dataset paths if needed.

import os, json
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from datasets import DatasetDict, Dataset
from tqdm import tqdm

PAD_TOKEN_LABEL_ID = -100

def read_conll_file(file_path):
    raw_text, raw_tags = [], []
    cur_tokens, cur_tags = [], []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                p=line.split()
                if len(p)>=4:
                    cur_tokens.append(p[0])
                    cur_tags.append(p[3])
            else:
                if cur_tokens:
                    raw_text.append(cur_tokens)
                    raw_tags.append(cur_tags)
                cur_tokens,cur_tags=[],[]
    if cur_tokens:
        raw_text.append(cur_tokens)
        raw_tags.append(cur_tags)
    return raw_text, raw_tags

train_tokens, train_tags = read_conll_file("train.txt")
valid_tokens, valid_tags = read_conll_file("valid.txt")
test_tokens, test_tags = read_conll_file("test.txt")

label_list = sorted(list(set(t for s in train_tags+valid_tags+test_tags for t in s)))
id_to_label = {i:l for i,l in enumerate(label_list)}
label_to_id = {l:i for i,l in enumerate(label_list)}

def conv(tags):
    return [[label_to_id[x] for x in s] for s in tags]

dataset = DatasetDict({
    "train": Dataset.from_dict({"tokens":train_tokens,"ner_tags":conv(train_tags)}),
    "validation": Dataset.from_dict({"tokens":valid_tokens,"ner_tags":conv(valid_tags)}),
})

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")

def tokenize_and_align_labels(examples):
    enc = tokenizer(examples["tokens"], truncation=True, is_split_into_words=True,
                    padding="max_length", max_length=128)
    labels=[]
    for i, sent in enumerate(examples["ner_tags"]):
        ids=enc.word_ids(batch_index=i)
        prev=None
        aligned=[]
        for w in ids:
            if w is None:
                aligned.append(PAD_TOKEN_LABEL_ID)
            elif w!=prev:
                aligned.append(sent[w])
            else:
                aligned.append(PAD_TOKEN_LABEL_ID)
            prev=w
        labels.append(aligned)
    enc["labels"]=labels
    return enc

tok=dataset.map(tokenize_and_align_labels, batched=True)
tok.set_format("torch", columns=["input_ids","attention_mask","labels"])

train_loader=DataLoader(tok["train"], batch_size=32, shuffle=True)
val_loader=DataLoader(tok["validation"], batch_size=32)

class SynchronousRNNForNER(nn.Module):
    def __init__(self,vocab_size,embedding_dim,hidden_size,num_labels):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,embedding_dim)
        self.lstm=nn.LSTM(embedding_dim,hidden_size,batch_first=True,bidirectional=True)
        self.classifier=nn.Linear(hidden_size*2,num_labels)
    def forward(self,input_ids):
        x=self.embedding(input_ids)
        x,_=self.lstm(x)
        return self.classifier(x)

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
model=SynchronousRNNForNER(tokenizer.vocab_size,128,256,len(label_list)).to(device)
opt=torch.optim.Adam(model.parameters(),lr=5e-5)
loss_fn=nn.CrossEntropyLoss(ignore_index=PAD_TOKEN_LABEL_ID)

for epoch in range(10):
    model.train()
    for batch in tqdm(train_loader):
        ids=batch["input_ids"].to(device)
        labels=batch["labels"].to(device)
        opt.zero_grad()
        out=model(ids)
        loss=loss_fn(out.view(-1,len(label_list)),labels.view(-1))
        loss.backward()
        opt.step()

os.makedirs("saved_model",exist_ok=True)
torch.save(model.state_dict(),"saved_model/ner_bilstm.pth")
tokenizer.save_pretrained("saved_model/tokenizer")
json.dump(id_to_label,open("saved_model/id_to_label.json","w"))
json.dump(label_to_id,open("saved_model/label_to_id.json","w"))
json.dump({
"vocab_size":tokenizer.vocab_size,
"embedding_dim":128,
"hidden_size":256,
"num_labels":len(label_list),
"max_length":128
},open("saved_model/config.json","w"))
print("Training complete and model saved.")
