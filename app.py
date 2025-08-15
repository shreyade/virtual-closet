import os
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Union
import numpy as np
from PIL import Image
import gradio as gr

import torch
from transformers import CLIPProcessor, CLIPModel, BlipForConditionalGeneration, BlipProcessor
from transformers import pipeline
from huggingface_hub import InferenceClient

# Optional vector backends
try:
    import faiss  # faiss-cpu
except Exception:
    faiss = None

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http.models import VectorParams, Distance, PointStruct
except Exception:
    QdrantClient = None

try:
    from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility
except Exception:
    connections = None
    Collection = None

# Clustering (optional insights tab)
try:
    from sklearn.cluster import KMeans
except Exception:
    KMeans = None

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_clip_model = None
_clip_processor = None
_blip_model = None
_blip_processor = None
_flan_pipe = None

CATEGORIES = ["tops", "bottoms", "dress", "outerwear", "shoes", "bag", "accessories"]
CATEGORY_PROMPTS = [f"a photo of {c}" for c in CATEGORIES]

def get_clip():
    global _clip_model, _clip_processor
    if _clip_model is None or _clip_processor is None:
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEVICE)
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return _clip_model, _clip_processor

def get_blip():
    global _blip_model, _blip_processor
    if _blip_model is None or _blip_processor is None:
        _blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(DEVICE)
        _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    return _blip_model, _blip_processor

def get_flan():
    global _flan_pipe
    if _flan_pipe is None:
        _flan_pipe = pipeline("text2text-generation", model="google/flan-t5-large", device=0 if DEVICE == "cuda" else -1)
    return _flan_pipe

def dominant_colors(pil_img: Image.Image, k: int = 3):
    img = pil_img.convert("RGB").resize((128, 128))
    arr = np.array(img).reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(42)
    centers = arr[rng.choice(arr.shape[0], k, replace=False)]
    for _ in range(8):
        dists = ((arr[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = dists.argmin(axis=1)
        for i in range(k):
            pts = arr[labels == i]
            if len(pts) > 0:
                centers[i] = pts.mean(axis=0)
    counts = np.bincount(labels, minlength=k)
    order = np.argsort(-counts)
    hexes = []
    for i in order:
        r, g, b = centers[i].clip(0, 255).astype(int)
        hexes.append(f"#{r:02x}{g:02x}{b:02x}")
    return hexes

def image_to_caption(pil_img: Image.Image) -> str:
    blip_model, blip_processor = get_blip()
    inputs = blip_processor(images=pil_img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = blip_model.generate(**inputs, max_new_tokens=30)
    return blip_processor.decode(out[0], skip_special_tokens=True)

def embed_image(pil_img: Image.Image) -> np.ndarray:
    clip_model, clip_processor = get_clip()
    inputs = clip_processor(images=pil_img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        img_feat = clip_model.get_image_features(**inputs)
        img_feat = img_feat / img_feat.norm(p=2, dim=-1, keepdim=True)
    return img_feat.detach().cpu().numpy().astype("float32")

def embed_text(texts: Union[str, List[str]]) -> np.ndarray:
    clip_model, clip_processor = get_clip()
    if isinstance(texts, str):
        texts = [texts]
    inputs = clip_processor(text=texts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        txt_feat = clip_model.get_text_features(**inputs)
        txt_feat = txt_feat / txt_feat.norm(p=2, dim=-1, keepdim=True)
    return txt_feat.detach().cpu().numpy().astype("float32")

def classify_category(pil_img: Image.Image) -> str:
    img_vec = embed_image(pil_img)
    txt_vecs = embed_text(CATEGORY_PROMPTS)
    sims = (img_vec @ txt_vecs.T).squeeze(0)
    idx = int(np.argmax(sims))
    return CATEGORIES[idx]

class VectorBackendBase:
    def add(self, vectors, ids): ...
    def search(self, query, top_k): ...
    def dim(self): ...

class FaissBackend(VectorBackendBase):
    def __init__(self, dim: int = 512, index_path: Path | None = None):
        self.dim_ = dim
        self.index_path = index_path
        self.index = None
        if faiss is not None and index_path is not None and index_path.exists():
            try:
                self.index = faiss.read_index(str(index_path))
            except Exception:
                self.index = None
    def _ensure(self):
        if faiss is None:
            return None
        if self.index is None:
            self.index = faiss.IndexFlatIP(self.dim_)
        return self.index
    def add(self, vectors, ids):
        idx = self._ensure()
        if idx is None:
            return
        idx.add(vectors.astype("float32"))
    def search(self, query, top_k):
        if self.index is None:
            return [], []
        D, I = self.index.search(query.astype("float32"), top_k)
        return D[0].tolist(), I[0].tolist()
    def save(self, path: Path):
        if self.index is not None and faiss is not None:
            faiss.write_index(self.index, str(path))
    def dim(self):
        return self.dim_

class QdrantBackend(VectorBackendBase):
    def __init__(self, dim: int = 512, user_id: str = "default"):
        if QdrantClient is None:
            raise RuntimeError("qdrant-client not installed")
        url = os.getenv("QDRANT_URL", "http://localhost:6333")
        api_key = os.getenv("QDRANT_API_KEY", None)
        self.client = QdrantClient(url=url, api_key=api_key)
        self.collection = f"virtual_closet_{user_id}"
        if not self.client.collection_exists(self.collection):
            self.client.recreate_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        self.dim_ = dim
    def add(self, vectors, ids):
        payloads = [{"row_id": int(i)} for i in ids]
        points = [PointStruct(id=int(i), vector=vec.tolist(), payload=payloads[j])
                  for j, (i, vec) in enumerate(zip(ids, vectors))]
        self.client.upsert(collection_name=self.collection, points=points)
    def search(self, query, top_k):
        res = self.client.search(collection_name=self.collection, query_vector=query[0].tolist(), limit=top_k)
        return [float(p.score) for p in res], [int(p.id) for p in res]
    def dim(self):
        return self.dim_

class MilvusBackend(VectorBackendBase):
    def __init__(self, dim: int = 512, user_id: str = "default"):
        if connections is None or Collection is None:
            raise RuntimeError("pymilvus not installed")
        host = os.getenv("MILVUS_HOST", "localhost")
        port = os.getenv("MILVUS_PORT", "19530")
        connections.connect(alias="default", host=host, port=port)
        self.collection_name = f"virtual_closet_{user_id}"
        self.dim_ = dim
        if not utility.has_collection(self.collection_name):
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
                FieldSchema(name="row_id", dtype=DataType.INT64),
                FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=dim),
            ]
            schema = CollectionSchema(fields, description="virtual closet vectors")
            self.col = Collection(self.collection_name, schema)
            self.col.create_index("vector", {"index_type": "IVF_FLAT", "metric_type": "COSINE", "params": {"nlist": 1024}})
        else:
            self.col = Collection(self.collection_name)
    def add(self, vectors, ids):
        self.col.insert([ids, ids, vectors.tolist()])
        self.col.flush()
    def search(self, query, top_k):
        self.col.load()
        res = self.col.search(
            data=query.tolist(),
            anns_field="vector",
            param={"metric_type": "COSINE", "params": {"nprobe": 16}},
            limit=top_k,
            output_fields=["row_id"],
        )
        scores, ids = [], []
        for hits in res:
            if len(hits) > 0:
                scores.append(float(hits[0].distance))
                ids.append(int(hits[0].id))
        if not scores:
            scores, ids = [0.0], [-1]
        return scores, ids
    def dim(self):
        return self.dim_

class ClosetDB:
    def __init__(self, user_id: str, root: str = "data"):
        self.user_id = (user_id or "default").strip().replace("/", "_")
        self.root = Path(root) / self.user_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "closet.json"
        self.index_path = self.root / "index.faiss"
        self.items: List[Dict[str, Any]] = []
        backend_choice = os.getenv("VECTOR_BACKEND", "faiss").lower()
        if backend_choice == "qdrant":
            try:
                self.backend = QdrantBackend(dim=512, user_id=self.user_id)
            except Exception:
                self.backend = None
        elif backend_choice == "milvus":
            try:
                self.backend = MilvusBackend(dim=512, user_id=self.user_id)
            except Exception:
                self.backend = None
        else:
            self.backend = FaissBackend(dim=512, index_path=self.index_path if faiss is not None else None)
        self._load()

    def _load(self):
        if self.meta_path.exists():
            self.items = json.loads(self.meta_path.read_text())
        else:
            self.items = []

    def _save_meta(self):
        self.meta_path.write_text(json.dumps(self.items, indent=2))

    def add_item(self, pil_img: Image.Image, original_name: str) -> Dict[str, Any]:
        safe_name = (original_name or "item.jpg").replace("/", "_")
        img_id = len(self.items)
        filename = f"{img_id:05d}_{safe_name}"
        img_path = self.root / filename
        pil_img.save(img_path)
        colors = dominant_colors(pil_img, k=3)
        caption = image_to_caption(pil_img)
        category = classify_category(pil_img)
        vec = embed_image(pil_img)[0].tolist()
        if self.backend is not None:
            try:
                self.backend.add(np.array([vec], dtype="float32"), [img_id])
                if isinstance(self.backend, FaissBackend):
                    self.backend.save(self.index_path)
            except Exception:
                pass
        row = {
            "id": img_id,
            "path": str(img_path),
            "filename": filename,
            "caption": caption,
            "colors": colors,
            "category": category,
            "vec": vec,
        }
        self.items.append(row)
        self._save_meta()
        return row

    def search_text(self, query: str, top_k: int = 6) -> List[Dict[str, Any]]:
        if len(self.items) == 0:
            return []
        q = embed_text(query)
        if self.backend is not None:
            try:
                scores, ids = self.backend.search(q, min(top_k, max(1, len(self.items))))
                hits = []
                for idx in ids:
                    if idx == -1:
                        continue
                    if 0 <= idx < len(self.items):
                        hits.append(self.items[idx])
                return hits
            except Exception:
                pass
        return []

    def all_items(self) -> List[Dict[str, Any]]:
        return list(self.items)

    def cluster_items(self, k: int = 3) -> Dict[str, Any]:
        if KMeans is None or len(self.items) < k:
            return {"clusters": [], "note": "Not enough items or sklearn missing."}
        X = np.array([it["vec"] for it in self.items], dtype="float32")
        km = KMeans(n_clusters=k, random_state=0, n_init=10)
        labels = km.fit_predict(X)
        clusters = []
        for c in range(k):
            idxs = np.where(labels == c)[0].tolist()
            items = [self.items[i] for i in idxs]
            clusters.append({
                "cluster": int(c),
                "count": len(items),
                "items": [{"filename": it["filename"], "category": it["category"], "colors": it["colors"]} for it in items]
            })
        return {"clusters": clusters, "note": ""}

SYSTEM_STYLE = """You are a seasoned personal stylist and wardrobe planner.
You must produce practical, cohesive outfits from the user's existing closet.
Be explicit about which pieces you're using (reference filename), why they work together (colors, silhouette, occasion), and what gaps to fill.
Keep suggestions concise and structured.
"""

def call_llm(prompt: str) -> str:
    model_id = os.getenv("LLM_MODEL_ID", "").strip()
    token = os.getenv("HF_TOKEN", "").strip()
    if model_id and token:
        try:
            client = InferenceClient(model=model_id, token=token)
            resp = client.text_generation(
                prompt,
                max_new_tokens=600,
                temperature=0.6,
                do_sample=True,
                repetition_penalty=1.05,
            )
            return resp
        except Exception:
            pass
    flan = get_flan()
    out = flan(prompt, max_new_tokens=400)
    return out[0]["generated_text"]

def build_stylist_prompt(event_desc: str, weather: str, style_level: str, pref_colors: str,
                         closet_items: List[Dict[str, Any]], retrieved: List[Dict[str, Any]]) -> str:
    closet_summary = []
    for it in closet_items[:40]:
        closet_summary.append(f"- {it['filename']}: {it['caption']} | {it['category']} | colors={','.join(it['colors'])}")
    retrieved_summary = []
    for it in retrieved[:8]:
        retrieved_summary.append(f"- {it['filename']}: {it['caption']} | {it['category']} | colors={','.join(it['colors'])}")
    instructions = f"""
{SYSTEM_STYLE}

User context:
- Occasion/Event: {event_desc}
- Weather: {weather}
- Dress code / style level: {style_level}
- Preferred colors: {pref_colors}

Closet (subset):
{os.linesep.join(closet_summary) if closet_summary else "(closet empty)"} 

Relevant pieces (retrieval):
{os.linesep.join(retrieved_summary) if retrieved_summary else "(none)"} 

Task:
1) Propose 2–3 complete outfits using only items from the closet. Reference items by filename.
2) For each outfit, explain briefly why it works (color harmony, silhouette, season).
3) Identify 3 concrete gaps (missing items to buy) with color/material suggestions.
4) Keep the answer concise and structured with headings and bullet points.
"""
    return instructions.strip()

def ensure_db(user_id: str) -> ClosetDB:
    return ClosetDB(user_id=user_id, root="data")

def ui_upload(user_id: str, upload_files: List[str]):
    if not user_id:
        return "Please enter a user name/ID first.", []
    if not upload_files:
        return "No images uploaded.", []
    db = ensure_db(user_id)
    cards = []
    for f in upload_files:
        try:
            pil = Image.open(f).convert("RGB")
        except Exception:
            continue
        row = db.add_item(pil, os.path.basename(f))
        caption = f"{row['filename']}\n{row['caption']}\n{row['category']}\n{', '.join(row['colors'])}"
        cards.append((row["path"], caption))
    msg = f"Added {len(cards)} item(s) to closet '{user_id}'."
    return msg, cards

def ui_browse(user_id: str, filter_cat: str, text_query: str):
    if not user_id:
        return []
    db = ensure_db(user_id)
    items = db.all_items()
    if text_query:
        items = db.search_text(text_query, top_k=24)
    if filter_cat and filter_cat != "all":
        items = [it for it in items if it["category"] == filter_cat]
    cards = []
    for it in items:
        caption = f"{it['filename']}\n{it['caption']}\n{it['category']}\n{', '.join(it['colors'])}"
        cards.append((it["path"], caption))
    return cards

def ui_stylist(user_id: str, event_desc: str, weather: str, style_level: str, pref_colors: str, retrieval_query: str):
    if not user_id:
        return "Please enter a user name/ID first.", []
    db = ensure_db(user_id)
    closet = db.all_items()
    if len(closet) == 0:
        return "Your closet is empty. Upload items first.", []
    query = (retrieval_query or "").strip() or (event_desc + " " + style_level + " " + pref_colors)
    retrieved = db.search_text(query, top_k=8) if query else closet[:8]
    prompt = build_stylist_prompt(event_desc, weather, style_level, pref_colors, closet, retrieved)
    answer = call_llm(prompt)
    cards = []
    for it in retrieved:
        cap = f"{it['filename']}\n{it['caption']}\n{it['category']}\n{', '.join(it['colors'])}"
        cards.append((it["path"], cap))
    return answer, cards

def ui_insights(user_id: str, k: int):
    if not user_id:
        return "Please enter a user name/ID first."
    db = ensure_db(user_id)
    res = db.cluster_items(k=k)
    if res.get("note"):
        return res["note"]
    lines = ["### Closet Clusters"]
    for cl in res["clusters"]:
        lines.append(f"Cluster {cl['cluster']} — {cl['count']} items")
        for it in cl["items"][:10]:
            lines.append(f"- {it['filename']} | {it['category']} | {', '.join(it['colors'])}")
        lines.append("")
    return "\n".join(lines)

def check_pin(pin_input: str) -> bool:
    required = os.getenv("PIN_CODE", "").strip()
    if not required:
        return True
    return (pin_input or "").strip() == required

with gr.Blocks(title="Virtual Closet + LLM Personal Shopper") as demo:
    gr.Markdown("# Virtual Closet + LLM Personal Shopper")
    gr.Markdown("Upload clothing to build a virtual closet. Request event-specific outfits and identify gaps. CLIP and BLIP provide image features and captions; a vector backend retrieves relevant items; an LLM composes recommendations.")

    with gr.Row():
        user_id = gr.Textbox(label="User ID", value="demo")
        pin = gr.Textbox(label="PIN (optional)", type="password", placeholder="Set PIN_CODE to enable gating")
        auth_ok = gr.Checkbox(label="Authenticated", value=False, interactive=False)

    def do_auth(pin_val):
        return check_pin(pin_val)

    auth_btn = gr.Button("Unlock")
    auth_btn.click(do_auth, inputs=[pin], outputs=[auth_ok])

    with gr.Tab("Upload"):
        upload = gr.File(label="Upload images", file_types=["image"], file_count="multiple")
        add_btn = gr.Button("Process and save")
        add_status = gr.Markdown()
        gallery_add = gr.Gallery(label="New items", columns=4, height=400, show_download_button=False)
        add_btn.click(fn=lambda ok, u, f: ("Authentication required." if not ok else ui_upload(u, f)),
                      inputs=[auth_ok, user_id, upload],
                      outputs=[add_status, gallery_add])

    with gr.Tab("Browse"):
        with gr.Row():
            cat = gr.Dropdown(choices=["all"] + CATEGORIES, value="all", label="Category")
            query = gr.Textbox(label="Text search", placeholder="e.g., cream sweater, black loafers")
        browse_btn = gr.Button("Refresh")
        gallery_browse = gr.Gallery(columns=5, height=520, show_download_button=False)
        browse_btn.click(fn=lambda ok, u, c, q: ([] if not ok else ui_browse(u, c, q)),
                         inputs=[auth_ok, user_id, cat, query],
                         outputs=gallery_browse)

    with gr.Tab("Stylist"):
        event_desc = gr.Textbox(label="Event", placeholder="e.g., summer wedding guest, rooftop dinner, interview")
        weather = gr.Dropdown(choices=["hot", "mild", "cool", "cold", "rainy"], value="mild", label="Weather")
        style_level = gr.Dropdown(choices=["casual", "smart casual", "business", "formal"], value="smart casual", label="Dress code")
        pref_colors = gr.Textbox(label="Preferred colors", placeholder="comma-separated")
        retrieval_query = gr.Textbox(label="Retrieval override", placeholder="optional search override")
        go_btn = gr.Button("Generate outfits")
        out_md = gr.Markdown()
        related = gr.Gallery(label="Relevant items", columns=4, height=420, show_download_button=False)
        go_btn.click(fn=lambda ok, u, a, b, c, d, e: ("Authentication required.", []) if not ok else ui_stylist(u, a, b, c, d, e),
                     inputs=[auth_ok, user_id, event_desc, weather, style_level, pref_colors, retrieval_query],
                     outputs=[out_md, related])

    with gr.Tab("Insights"):
        k_clusters = gr.Slider(2, 6, value=3, step=1, label="Clusters")
        insights_btn = gr.Button("Analyze")
        insights_md = gr.Markdown()
        insights_btn.click(fn=lambda ok, u, k: "Authentication required." if not ok else ui_insights(u, int(k)),
                           inputs=[auth_ok, user_id, k_clusters],
                           outputs=insights_md)

    gr.Markdown("Notes: Configure HF_TOKEN and LLM_MODEL_ID to use a stronger model. Switch vector backend via VECTOR_BACKEND=faiss|qdrant|milvus. Optional PIN_CODE for gating.")

if __name__ == "__main__":
    demo.launch()
