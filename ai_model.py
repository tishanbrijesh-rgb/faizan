from sentence_transformers import SentenceTransformer, util

model = SentenceTransformer('all-mpnet-base-v2')  # 🔥 upgraded

def encode(text):
    return model.encode(text, convert_to_tensor=True)

def similarity_emb(emb1, emb2):
    return util.cos_sim(emb1, emb2).item()