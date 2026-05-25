#!/usr/bin/env python
# coding: utf-8

# In[1]:


import urllib
import sys
import re
url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt"
file_path = "The-verdict.txt"
urllib.request.urlretrieve(url, file_path)


# In[2]:


with open("The-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
print("Number of words: ", len(raw_text))
print(raw_text[:99])


# In[3]:


text = "Hello, world. This, is a test."
result = re.split(r'([,.]|\s)', text)
# result = [item for item in result if item.strip()]
print(result)


# In[4]:


preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)

preprocessed = [item for item in preprocessed if item.strip()]
print(len(preprocessed))
print(preprocessed[:30])


# In[5]:


all_tokens = sorted(list(set(preprocessed)))
all_tokens.extend(('<|endoftext|>', '<|unk|>'))
vocabulary = {word: index for index, word in enumerate(all_tokens)}
print(len(vocabulary))
for i, (key, value) in enumerate(vocabulary.items()):
    print(f"{key}: {value}")
    if i > 5:
        break


# In[6]:


class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}
    def encode(self, text):
        result = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        result = [item for item in result if item.strip()]
        result = [item if item in self.str_to_int else '<|unk|>' for item in result]
        ids = [self.str_to_int[token] for token in result]
        return ids
    def decode(self, ids):
        text = ' '.join([self.int_to_str[id] for id in ids])
        text = re.sub(r'\s+([,.?!"()\']|--)', r'\1', text)
        return text

tokenizer = SimpleTokenizerV1(vocabulary)

text_1 = "Hello, my name is Alex."
text_2 = "Hi, something is going on"
test_text = " <|endoftext|> ".join((text_1, text_2))
print(test_text)

ids = tokenizer.encode(test_text)
print("Encoding:", ids)
decode_text = tokenizer.decode(ids)
print("Decoding:", decode_text)


# In[7]:


import tiktoken
from importlib.metadata import version
print(version("tiktoken"))
tokenizer_tiktoken = tiktoken.get_encoding("gpt2")
ids = tokenizer_tiktoken.encode(test_text, allowed_special={"<|endoftext|>"})
print(ids)
org_text = tokenizer_tiktoken.decode(ids)
print(org_text)


# In[8]:


print(len(vocabulary))


# In[9]:


import torch
from torch.utils.data import Dataset, DataLoader

class GPTDataSetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        ids = tokenizer.encode(txt)
        for i in range(0, len(ids) - max_length, stride):
            input_chunk = ids[i : i + max_length]
            target_chunk = ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
    def __len__(self):
        return len(self.input_ids)
    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


# In[10]:


def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDataSetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    return dataloader


# In[11]:


max_seq_len = 4
with open("The-verdict.txt", "r") as f:
    raw_text = f.read()
dataloader = create_dataloader_v1(
    raw_text, batch_size=8, max_length=max_seq_len, stride=1, shuffle=False
)

data_iter = iter(dataloader)

for i, batch in enumerate(dataloader):
    if i == 1:
        break
    print(batch)


# In[12]:


shape = (2, 3)
ran = torch.randint(1, 5, (3,4))
print(ran.dtype)
print(torch.cuda.is_available())


# In[13]:


import torch
import numpy as np

torch.manual_seed(123)
embedding_layer = torch.nn.Embedding(10, 3)
print(embedding_layer(torch.tensor(1)))


# In[14]:


vocab_size = 50257
embedding_dim = 256

token_embedding_layer = torch.nn.Embedding(vocab_size, embedding_dim)
print(embedding_layer.weight.shape)

data_iter = iter(dataloader)
inputs, target = next(data_iter)

print(inputs)
print(inputs.shape)
tokens_embedding = token_embedding_layer(inputs)
print(tokens_embedding.shape)
print("Position embedding")
position_embedding_layer = torch.nn.Embedding(max_seq_len, embedding_dim)
print(position_embedding_layer.weight.shape)
pos_embedding = position_embedding_layer(torch.arange(max_seq_len))
inputs_embedding = tokens_embedding + pos_embedding
print(inputs_embedding.shape)


# In[15]:


import torch.nn as nn
torch.manual_seed(123)
class Self_Attention_v1(nn.Module):
  def __init__(self, d_in, d_out, qkv_bias = False):
    super().__init__()
    self.W_query = nn.Linear(d_in, d_out, bias = qkv_bias)
    self.W_key = nn.Linear(d_in, d_out, bias = qkv_bias)
    self.W_value = nn.Linear(d_in, d_out, bias = qkv_bias)
  def forward(self, x):
    query = self.W_query(x)
    key = self.W_key(x)
    value = self.W_value(x)
    attention_score = query @ key.T
    input_length = attention_score.shape[0]

    mask = torch.triu(torch.ones(input_length, input_length), diagonal=1)
    masked_attention_score = attention_score.masked_fill(mask.bool(), -torch.inf)
    attention_score = torch.softmax(masked_attention_score / (key.shape[-1] ** 0.5), dim = -1)
    print(attention_score)
    context_vec = attention_score @ value
    return context_vec

inputs = torch.tensor(
 [[0.43, 0.15, 0.89], # Your (x^1)
 [0.55, 0.87, 0.66], # journey (x^2)
 [0.57, 0.85, 0.64], # starts (x^3)
 [0.22, 0.58, 0.33], # with (x^4)
 [0.77, 0.25, 0.10], # one (x^5)
 [0.05, 0.80, 0.55]] # step (x^6)
)

sa_v1 = Self_Attention_v1(d_in=3, d_out=2)
print(sa_v1(inputs))


# In[16]:


dropout = nn.Dropout(0.5)
print(dropout(torch.ones(10, 10)))


# In[17]:


inp = (inputs, inputs, inputs)
test_batch = torch.stack(inp,  dim=0)
print(test_batch.shape)


# In[18]:


import torch.nn as nn
torch.manual_seed(123)
class CasualAttention(nn.Module):
  def __init__(self, d_in, d_out, context_length, dropout, qkv_bias = False):
    super().__init__()
    self.d_out = d_out
    self.W_query = nn.Linear(d_in, d_out, bias = qkv_bias)
    self.W_key = nn.Linear(d_in, d_out, bias = qkv_bias)
    self.W_value = nn.Linear(d_in, d_out, bias = qkv_bias)
    self.dropout = nn.Dropout(dropout)
    self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))
  def forward(self, x):
    b, num_tokens, d_in = x.shape
    query = self.W_query(x)
    key = self.W_key(x)
    value = self.W_value(x)
    attention_score = query @ key.transpose(1, 2)
    input_length = attention_score.shape[0]

    attention_score.masked_fill_(
        self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
    )
    attention_score = torch.softmax(attention_score / (key.shape[-1] ** 0.5), dim = -1)
    context_vec = attention_score @ value
    return context_vec

context_length = test_batch.shape[1]
ca = CasualAttention(d_in=3, d_out=2, context_length=context_length, dropout=0.0)
context_vec = ca(test_batch)
print(context_vec.shape)


# In[19]:


torch.manual_seed(123)

class MultiHeadAttentionWrapper(nn.Module):
  def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias = False):
    super().__init__()
    self.heads = nn.ModuleList([
        CasualAttention(d_in, d_out, context_length, dropout, qkv_bias) for _ in range(num_heads)
    ])
  def forward(self, x):
    return torch.cat([head(x) for head in self.heads], dim=-1)

mha = MultiHeadAttentionWrapper(d_in=3, d_out=2, context_length=context_length, dropout=0., num_heads = 2)
# context_length = batch.shape[1]
context_vec = mha(test_batch)
print(context_vec)


# In[20]:


torch.manual_seed(123)
class MultiHeadAttention(nn.Module):
  def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias = False):
    super().__init__()
    assert (d_out % num_heads == 0), "d_out must be divisible by num_heads"
    self.d_out = d_out
    self.head_dim = d_out // num_heads
    self.num_heads = num_heads

    self.W_query = nn.Linear(d_in, d_out, bias = qkv_bias)
    self.W_key = nn.Linear(d_in, d_out, bias = qkv_bias)
    self.W_value = nn.Linear(d_in, d_out, bias = qkv_bias)
    self.out_proj = nn.Linear(d_out, d_out)
    self.dropout = nn.Dropout(dropout)
    self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

  def forward(self, x):
    b, num_tokens, d_in = x.shape
    keys = self.W_key(x)
    queries = self.W_query(x)
    values = self.W_value(x)

    keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
    values = values.view(b, num_tokens, self.num_heads, self.head_dim)
    queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

    keys = keys.transpose(1, 2)
    values = values.transpose(1, 2)
    queries = queries.transpose(1, 2) #(b, num_head, nums_token, head_dim)

    attention_scores = queries @ keys.transpose(2, 3) #(b, num_head, nums_token, nums_token)
    input_length = attention_scores.shape[0]

    mask_bool = self.mask.bool()[:num_tokens, :num_tokens]

    attention_scores.masked_fill_(mask_bool, -torch.inf)

    attention_scores = torch.softmax(attention_scores / (keys.shape[-1] ** 0.5), dim = -1)
    attention_scores = self.dropout(attention_scores)
    context_vec = (attention_scores @ values).transpose(1, 2) #(b, nums_token, nums_head, head_dim)

    context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out) #(b, num_token, d_out)
    context_vec = self.out_proj(context_vec)
    return context_vec

mha = MultiHeadAttention(d_in=3, d_out=2, context_length=context_length, dropout=0., num_heads = 2)
context_vec = mha(test_batch)
print(context_vec)


# In[21]:


GPT_CONFIG_124M = {
 "vocab_size": 50257,
 "context_length": 1024,
 "emb_dim": 768,
 "n_heads": 12,
 "n_layers": 12,
 "drop_rate": 0.1,
 "qkv_bias": False
}


# In[22]:


class DummyGPTModel(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
    self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
    self.drop_emb = nn.Dropout(cfg["drop_rate"])
    self.trf = nn.Sequential(
        *[DummyTransformerBlock(cfg) for _ in range(cfg["n_layers"])]
    )
    self.final_norm = DummyLayerNorm(cfg["emb_dim"])
    self.out_head = nn.Linear(
        cfg["emb_dim"], cfg["vocab_size"], bias = False
    )
  def forward(self, in_idx):
    batch_size, seq_len = in_idx.shape
    tok_embs = self.tok_emb(in_idx)
    pos_embs = self.pos_emb(torch.arange(seq_len, device=in_idx.device))

    x = tok_embs + pos_embs
    x = self.drop_emb(x)
    x = self.trf(x)
    x = self.final_norm(x)
    logits = self.out_head(x)
    return logits

class DummyTransformerBlock(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    pass
  def forward(self, x):
    return x

class DummyLayerNorm(nn.Module):
  def __init__(self, normalized_shape, eps = 1e-5):
    super().__init__()
    pass
  def forward(self, x):
    return x




# In[23]:


tokenizer = tiktoken.get_encoding("gpt2")

batch = []
txt1 = "Every effort moves you"
txt2 = "Every day holds a"
batch.append(torch.tensor(tokenizer.encode(txt1)))
batch.append(torch.tensor(tokenizer.encode(txt2)))
batch = torch.stack(batch, dim=0)
print(batch)

torch.manual_seed(123)
model = DummyGPTModel(GPT_CONFIG_124M)
logits = model(batch)
print(logits.shape)
print(logits)


# In[24]:


class LayerNorm(nn.Module):
  def __init__(self, emb_dim):
    super().__init__()
    self.eps = 1e-5
    self.scale = nn.Parameter(torch.ones(emb_dim))
    self.shift = nn.Parameter(torch.zeros(emb_dim))
  def forward(self, x):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    norm_x = (x - mean) / torch.sqrt(var + self.eps)
    return self.scale * norm_x + self.shift

torch.manual_seed(123)
batch_example = torch.randn(2, 5)
ln = LayerNorm(5)
out_ln = ln(batch_example)
mean = out_ln.mean(dim=-1, keepdim=True)
var = out_ln.var(dim=-1, keepdim=True, unbiased=False)
print(mean)
print(var)


# In[25]:


class GELU(nn.Module):
  def __init__(self):
    super().__init__()
  def forward(self, x):
    return 0.5 * x * (1 + torch.tanh(
        torch.sqrt(torch.tensor(2.0/torch.pi)) * (x + 0.044715 * torch.pow(x, 3))
    ))


# In[26]:


import matplotlib.pyplot as plt
gelu, relu = GELU(), nn.ReLU()
x = torch.linspace(-3, 3, 100)
y_gelu, y_relu = gelu(x), relu(x)
plt.figure(figsize=(8, 3))
for i, (y, label) in enumerate(zip([y_gelu, y_relu], ["GELU", "ReLU"]), 1):
 plt.subplot(1, 2, i)
 plt.plot(x, y)
 plt.title(f"{label} activation function")
 plt.xlabel("x")
 plt.ylabel(f"{label}(x)")
 plt.grid(True)
plt.tight_layout()
plt.show()


# In[27]:


class FeedForward(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.layers = nn.Sequential(
        nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
        GELU(),
        nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"])
    )
  def forward(self, x):
    return self.layers(x)
ffn = FeedForward(GPT_CONFIG_124M)
test = torch.randn(2, 3, GPT_CONFIG_124M["emb_dim"])
logits = ffn(test)
print(logits.shape)


# In[28]:


# GPT_CONFIG_124M = {
#  "vocab_size": 50257,
#  "context_length": 1024,
#  "emb_dim": 768,
#  "n_heads": 12,
#  "n_layers": 12,
#  "drop_rate": 0.1,
#  "qkv_bias": False
# }
class TransformerBlock(nn.Module):
  def __init__(self, cfg):
    super().__init__()
    self.attn = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
    self.ffn = FeedForward(cfg)
    self.norm1 = LayerNorm(cfg["emb_dim"])
    self.norm2 = LayerNorm(cfg["emb_dim"])
    self.drop_shorcut = nn.Dropout(cfg["drop_rate"])
  def forward(self, x):
    shortcut = x
    x = self.norm1(x)
    x = self.attn(x)
    x = self.drop_shorcut(x)
    x = x + shortcut

    shortcut = x
    x = self.norm2(x)
    x = self.ffn(x)
    x = self.drop_shorcut(x)
    x = x + shortcut
    return x

tfm = TransformerBlock(GPT_CONFIG_124M)
test = torch.randn(2, 3, GPT_CONFIG_124M["emb_dim"])
logits = tfm(test)
print(logits.shape)


# In[29]:


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
        )

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds  # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


# In[30]:


torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
print(batch)
out = model(batch)

print(out.shape)
print(out)

total_params = sum(p.numel() for p in model.parameters())
print(f"{total_params:,}")


# In[31]:


def GenerateTextSimple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
      idx_cond = idx[:, -context_size:]
      with torch.no_grad():
        logits = model(idx_cond)

      logits = logits[:, -1, :]
      probas = torch.softmax(logits, dim=-1)
      idx_next = torch.argmax(probas, dim=-1, keepdim=True)
      idx = torch.cat((idx, idx_next), dim=1)

    return idx


# In[32]:


context = "Hello, I am"
encode = tokenizer.encode(context)
encoded_tensor = torch.tensor(encode).unsqueeze(0)
print(encode)
print(encoded_tensor.shape)

torch.manual_seed(123)
model.eval()
out = GenerateTextSimple(model=model, idx=encoded_tensor, max_new_tokens=6, context_size=GPT_CONFIG_124M["context_length"])

print(out)

text = tokenizer.decode(out.squeeze(0).tolist())
print(text)


# In[33]:


torch.manual_seed(123)
GPT_CONFIG_124M = {
 "vocab_size": 50257,
 "context_length": 256,
 "emb_dim": 768,
 "n_heads": 12,
 "n_layers": 12,
 "drop_rate": 0.1,
 "qkv_bias": False
}

model = GPTModel(GPT_CONFIG_124M)

def text_to_token_ids(text, tokenizer):
  encode = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
  encoded_tensor = torch.tensor(encode).unsqueeze(0)
  return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
  flat = token_ids.squeeze(0).tolist()
  return tokenizer.decode(flat)



tokenizer = tiktoken.get_encoding("gpt2")
model.eval()

context = "Every effort moves you"
token_ids = GenerateTextSimple(model=model,
                         idx=text_to_token_ids(context, tokenizer),
                         max_new_tokens=10,
                         context_size=GPT_CONFIG_124M["context_length"])

print(token_ids_to_text(token_ids, tokenizer))


# In[47]:


torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()

inputs = torch.tensor([[16833, 3626, 6100],
                        [40, 1107, 588]])
targets = torch.tensor([[3626, 6100, 345 ],
                        [1107, 588, 11311]])
with torch.no_grad():
  logits = model(inputs)

print(logits.shape)
print(targets.shape)

logits_flat = logits.flatten(0, 1)
targets_flat = targets.flatten(0, 1)

print(logits_flat.shape)
print(targets_flat.shape)

loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
print(loss)


# In[45]:


from google.colab import drive
drive.mount('/content/drive')
get_ipython().system('jupyter nbconvert --to script "/content/drive/MyDrive/Colab Notebooks/LLM.ipynb"')


# In[ ]:




