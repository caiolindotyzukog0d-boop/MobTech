[README.md](https://github.com/user-attachments/files/22454200/README.md)
# Salve como enterprise_ai_dashboard.py e execute com: streamlit run enterprise_ai_dashboard.py

import streamlit as st
import pandas as pd
import numpy as np
import openai
from PyPDF2 import PdfReader
import plotly.express as px
import time
import uuid

# --------------------------
# Configuração da API
# --------------------------
openai.api_key = "SUA_CHAVE_OPENAI"  # Coloque sua chave aqui

# --------------------------
# Configuração da página
# --------------------------
st.set_page_config(
    page_title="Enterprise Dashboard IA",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------
# Tema dark/light
# --------------------------
theme = st.sidebar.selectbox("Escolha o tema:", ["💡 Claro", "🌙 Escuro"])
if theme == "🌙 Escuro":
    st.markdown("""
    <style>
    body { background-color: #121212; color: #e0e0e0; }
    .stButton>button { background-color: #1f1f1f; color: #e0e0e0; }
    .stTextInput>div>input { background-color: #1f1f1f; color: #e0e0e0; }
    </style>
    """, unsafe_allow_html=True)

# --------------------------
# Funções auxiliares
# --------------------------
def ler_pdf(file):
    pdf = PdfReader(file)
    texto = ""
    for page in pdf.pages:
        texto += page.extract_text()
    return texto

def gerar_resposta_ia(user_input, contexto=""):
    mensagem = f"{contexto}\n\nUsuário: {user_input}" if contexto else user_input
    resposta = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Você é um assistente útil, claro e profissional."},
            {"role": "user", "content": mensagem},
        ],
        temperature=0.7
    )
    return resposta.choices[0].message.content

# --------------------------
# Sidebar
# --------------------------
st.sidebar.title("📌 Menu")
menu = st.sidebar.radio("Seção:", ["🏠 Home", "💬 Chat IA", "📂 Upload & Análise", "⚙️ Parâmetros", "📊 Visualizações"])

# --------------------------
# Inicialização de sessões multiusuário
# --------------------------
if "user_id" not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())  # ID único para cada usuário
if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}
if st.session_state.user_id not in st.session_state.chat_history:
    st.session_state.chat_history[st.session_state.user_id] = []
if "arquivo_texto" not in st.session_state:
    st.session_state.arquivo_texto = ""

# --------------------------
# Home
# --------------------------
if menu == "🏠 Home":
    st.title("🤖 Enterprise Dashboard IA")
    st.write("""
Bem-vindo ao Enterprise Dashboard IA!  
Recursos avançados: chat em tempo real, múltiplos arquivos, gráficos interativos, notificações e suporte multiusuário.
""")
    st.image("https://images.unsplash.com/photo-1581091215364-0a8f4fa13426?ixlib=rb-4.0.3&auto=format&fit=crop&w=1350&q=80", use_column_width=True)

# --------------------------
# Chat com IA (real-time)
# --------------------------
elif menu == "💬 Chat IA":
    st.title("💬 Chat em Tempo Real")
    
    user_input = st.text_input("Digite sua pergunta:")
    chat_container = st.container()
    
    if user_input:
        # Notificação de processamento
        status_placeholder = chat_container.empty()
        status_placeholder.info("IA está processando...")
        time.sleep(0.3)
        ia_resposta = gerar_resposta_ia(user_input, st.session_state.arquivo_texto)
        status_placeholder.empty()
        
        st.session_state.chat_history[st.session_state.user_id].append({"user": user_input, "ia": ia_resposta})
    
    st.subheader("Histórico de Chat")
    for chat in st.session_state.chat_history[st.session_state.user_id]:
        chat_container.markdown(f"<div style='background-color:#1e88e5;padding:10px;border-radius:8px;color:white;margin-bottom:5px'><b>Você:</b> {chat['user']}</div>", unsafe_allow_html=True)
        chat_container.markdown(f"<div style='background-color:#ffc107;padding:10px;border-radius:8px;margin-bottom:10px'><b>IA:</b> {chat['ia']}</div>", unsafe_allow_html=True)

# --------------------------
# Upload e Análise
# --------------------------
elif menu == "📂 Upload & Análise":
    st.title("📂 Upload e Análise de Arquivos")
    uploaded_files = st.file_uploader("Envie arquivos CSV ou PDF (múltiplos)", type=["csv","pdf"], accept_multiple_files=True)
    
    arquivo_texto_total = ""
    for uploaded_file in uploaded_files:
        if uploaded_file.type == "application/pdf":
            texto_pdf = ler_pdf(uploaded_file)
            st.success(f"✅ PDF '{uploaded_file.name}' carregado")
            st.text_area(f"Visualização de {uploaded_file.name}", texto_pdf, height=200)
            arquivo_texto_total += texto_pdf + "\n"
        elif uploaded_file.type == "text/csv":
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ CSV '{uploaded_file.name}' carregado")
            st.dataframe(df)
            st.write("Estatísticas descritivas:")
            st.write(df.describe())
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                x_col = st.selectbox(f"Eixo X ({uploaded_file.name})", numeric_cols, key=uploaded_file.name+"x")
                y_col = st.selectbox(f"Eixo Y ({uploaded_file.name})", numeric_cols, key=uploaded_file.name+"y")
                fig = px.scatter(df, x=x_col, y=y_col, size=y_col, color=y_col, hover_data=df.columns, title=f"Scatter {uploaded_file.name}", template="plotly_dark" if theme=="🌙 Escuro" else "plotly_white")
                st.plotly_chart(fig, use_container_width=True)
            arquivo_texto_total += df.to_string() + "\n"
    st.session_state.arquivo_texto = arquivo_texto_total

# --------------------------
# Parâmetros
# --------------------------
elif menu == "⚙️ Parâmetros":
    st.title("⚙️ Ajuste de Parâmetros de IA")
    with st.form("ai_params_form"):
        taxa_aprendizado = st.slider("Taxa de aprendizado:", 0.001, 0.1, 0.01)
        epocas = st.number_input("Número de épocas:", min_value=1, max_value=1000, value=10)
        botao_enviar = st.form_submit_button("Salvar parâmetros")
        if botao_enviar:
            st.success(f"Parâmetros salvos: Taxa = {taxa_aprendizado}, Épocas = {epocas}")

# --------------------------
# Visualizações Avançadas
# --------------------------
elif menu == "📊 Visualizações":
    st.title("📊 Visualizações em Tempo Real")
    if st.button("Gerar dados aleatórios"):
        data = pd.DataFrame(np.random.randn(200,3), columns=["A","B","C"])
        st.subheader("Gráfico de Linhas Interativo")
        fig_line = px.line(data, y=data.columns, title="Linhas Aleatórias", template="plotly_dark" if theme=="🌙 Escuro" else "plotly_white")
        st.plotly_chart(fig_line, use_container_width=True)
        
        st.subheader("Gráfico de Barras Interativo")
        fig_bar = px.bar(data, y=data.columns, title="Barras Aleatórias", template="plotly_dark" if theme=="🌙 Escuro" else "plotly_white")
        st.plotly_chart(fig_bar, use_container_width=True)
        
        st.subheader("Tabela de Dados")
        st.dataframe(data)
