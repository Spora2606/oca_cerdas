import os
import json
import joblib
import pandas as pd
import streamlit as st
from typing import Dict, Any
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# Optional: openai client (pip install openai)
import openai

# --------- Helper: Load model ----------
@st.cache_resource
def load_model(path: str):
    # Assumes model was saved with joblib.dump(...)
    return joblib.load(path)

# --------- Helper: Preprocess inputs to match training features ----------
def prepare_input(form_data: Dict[str, Any], example_schema: Dict[str, Any]) -> pd.DataFrame:
    """
    Convert form_data into a single-row DataFrame matching the model features.
    If your model expects encoded/categorical features, ensure the pipeline
    saved inside the model handles that. This function just produces the raw row.
    """
    # Start from example schema keys to preserve ordering
    row = {}
    for k in example_schema.keys():
        # If user provided, use it; else use example value
        row[k] = form_data.get(k, example_schema[k])
    return pd.DataFrame([row])

# --------- LLM Chat wrapper (OpenAI) ----------
def openai_chat_reply(system_prompt: str, messages: list, openai_api_key: str, model="gpt-4o-mini"):
    openai.api_key = openai_api_key
    # Compose conversation
    # messages: list of dicts {"role": "user"/"assistant"/"system", "content": "..."}
    # Prepend system prompt if provided
    if system_prompt:
        conversation = [{"role": "system", "content": system_prompt}] + messages
    else:
        conversation = messages
    # Use ChatCompletion API (works with many OpenAI keys; adapt if you have Responses API)
    resp = openai.ChatCompletion.create(
        model=model,
        messages=conversation,
        max_tokens=600,
        temperature=0.2,
    )
    return resp.choices[0].message["content"].strip()

# --------- Streamlit App ----------
st.set_page_config(page_title="Prediksi Harga Mobil + ChatAI", layout="wide")
st.title("🚗 Prediksi Harga Mobil & Chat AI")

# Sidebar: model file and keys
st.sidebar.header("Konfigurasi")
model_path = st.sidebar.text_input("Path ke model (.pkl)", value="model.pkl")
example_json_path = st.sidebar
value="example_features.json"

openai_key_env = st.sidebar.text_input("OpenAI API Key (opsional)", value="", type="password")
use_openai_env = st.sidebar.checkbox("Ambil OpenAI API Key dari ENV var OPENAI_API_KEY jika kosong", value=True)

if use_openai_env and not openai_key_env:
    openai_key_env = os.environ.get("OPENAI_API_KEY", "")

# Load example features if exists
example_schema = {}
try:
    with open(example_json_path, "r") as f:
        example_schema = json.load(f)
except Exception as e:
    st.sidebar.warning(f"Gagal load example_features.json: {e}. Form akan dibuat dari contoh sederhana.")
    # fallback example
    example_schema = {
        "model": "Aygo",
        "year": 2017,
        "transmission": "Manual",
        "mileage": 11730,
        "fuelType": "Petrol",
        "tax": 0,
        "mpg": 68.9,
        "engineSize": 1.0
    }

# Load model
try:
    model = load_model(model_path)
    st.sidebar.success("Model loaded.")
except Exception as e:
    st.sidebar.error(f"Gagal memuat model dari {model_path}: {e}")
    st.stop()

# Left column: Input form and prediction
left, right = st.columns([1.2, 1.0])

with left:
    st.subheader("Input Fitur Mobil")
    with st.form("input_form"):
        form_inputs = {}
        # Dynamically create inputs based on example_schema
        for key, val in example_schema.items():
            if isinstance(val, bool):
                form_inputs[key] = st.checkbox(key, value=val)
            elif isinstance(val, int):
                form_inputs[key] = st.number_input(key, value=int(val))
            elif isinstance(val, float):
                form_inputs[key] = st.number_input(key, value=float(val), format="%f")
            else:
                # treat as string / categorical
                form_inputs[key] = st.text_input(key, value=str(val))
        submitted = st.form_submit_button("Prediksi Harga")
    if submitted:
        X_df = prepare_input(form_inputs, example_schema)
        try:
            # If the saved object is a pipeline, predict directly
            pred = model.predict(X_df)
            price = float(pred[0])
            st.success(f"Prediksi harga: {price:,.2f}")
            # Store last prediction in session for chat context
            st.session_state["last_prediction"] = {
                "price": price,
                "input": X_df.to_dict(orient="records")[0]
            }
        except Exception as e:
            st.error(f"Gagal prediksi: {e}")

    # Option to view prepared row
    if st.checkbox("Tampilkan data yang akan dipakai model"):
        X_df = prepare_input(form_inputs, example_schema)
        st.dataframe(X_df)

# Right column: Chat
with right:
    st.subheader("Chat dengan AI (tanya model & prediksi)")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []  # list of (role, text)

    # show chat history
    for i, msg in enumerate(st.session_state.chat_history):
        role, text = msg
        if role == "user":
            st.markdown(f"You: {text}")
        else:
            st.markdown(f"AI: {text}")
   # User input
    user_input = st.text_area("Ketik pertanyaan atau chat di sini", height=120)
    col1, col2 = st.columns([1, 1])
    with col1:
        ask_btn = st.button("Kirim ke AI (OpenAI)")
    with col2:
        clear_btn = st.button("Hapus chat")

    if clear_btn:
        st.session_state.chat_history = []
        st.experimental_rerun()

    if ask_btn and user_input.strip():
        # Append user message locally
        st.session_state.chat_history.append(("user", user_input))
        # Build system prompt (include prediction if available)
        system_prompt = "Kamu adalah asisten yang membantu menjelaskan hasil prediksi harga mobil, memberikan interpretasi tentang fitur, dan menjawab pertanyaan teknis/umum tentang model prediksi."

        last_pred = st.session_state.get("last_prediction", None)
        if last_pred:
            # include a short factual summary for the model to refer to
            pred_summary = (
                f"Terakhir model memprediksi harga: {last_pred['price']:,.2f} "
                f"untuk mobil dengan fitur: {json.dumps(last_pred['input'], ensure_ascii=False)}."
            )
            system_prompt += " " + pred_summary
        # Build messages — include last few turns to keep context
        messages = []
        # Add last 6 messages
        for role, txt in st.session_state.chat_history[-10:]:
            role_name = "user" if role == "user" else "assistant"
            messages.append({"role": role_name, "content": txt})

        # Check API key
        if not openai_key_env:
            st.error("OpenAI API key belum diset. Set di sidebar atau ENV var OPENAI_API_KEY.")
        else:
            try:
                ai_reply = openai_chat_reply(system_prompt, messages, openai_key_env)
                st.session_state.chat_history.append(("assistant", ai_reply))
                st.experimental_rerun()
            except Exception as e:
                st.error(f"Gagal memanggil OpenAI API: {e}")
# Footer / instructions
st.markdown("---")
st.markdown(
    "Panduan singkat: \n"
    "- Simpan model yang kamu latih sebagai model.pkl (joblib.dump). \n"
    "- Jalankan dengan: streamlit run app.py. \n"
    "- Untuk integrasi Google Gemini, tambahkan fungsi wrapper di tempat openai_chat_reply dan panggil layanan Google Generative API (lihat catatan di README)."
)