import os
from dotenv import load_dotenv
import google.generativeai as genai

# NOVAS IMPORTAÇÕES DO LANGCHAIN
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Carrega as variáveis do arquivo .env
load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=API_KEY) 

# =====================================================================
# 1. CARREGAR O BANCO DE DADOS VETORIAL (Fora do loop para carregar só uma vez)
# =====================================================================
print("Carregando banco de dados local...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
diretorio_banco = "./meu_banco_chroma" # Certifique-se de que esta pasta existe

# Inicializa o buscador (trazendo os 3 trechos mais relevantes)
vector_store = Chroma(persist_directory=diretorio_banco, embedding_function=embeddings)
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
print("Banco de dados carregado com sucesso!\n")

def iniciar_assistente():
    generation_config = genai.types.GenerationConfig(
        temperature=0.1,        
        top_p=0.95,             
        top_k=40,               
        max_output_tokens=5090  
    )

    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        generation_config=generation_config
    )

    # Adaptei a instrução para ele saber que agora recebe documentos como contexto
    instruction = """
    ATUE COMO: Um especialista em Calendário Brasileiro, Gestão de Tempo e Análise de Documentos.
    CONTEXTO: Ano de 2025.
    
    SUA TAREFA: 
    1. Responder perguntas sobre o calendário brasileiro (dias úteis, feriados, etc).
    2. Responder perguntas baseadas no [CONTEXTO DE DOCUMENTOS] fornecido pelo usuário.
    
    REGRAS CRÍTICAS:
    - Se a pergunta for sobre calendário, use suas regras de feriados nacionais.
    - Se a pergunta for sobre um assunto específico, use o [CONTEXTO DE DOCUMENTOS] fornecido na mensagem.
    - Se a informação não estiver no contexto nem for sobre calendário, diga educadamente que não tem essa informação.
    """

    chat = model.start_chat(
        history=[
            {
                "role": "user",
                "parts": [instruction],
            },
            {
                "role": "model",
                "parts": ["Entendido. Estou configurado com o calendário de 2025 e pronto para analisar qualquer contexto de documento que você me enviar."],
            },
        ]
    )

    print("Assistente iniciado!")

    while True:
        pergunta = input("\nMe pergunte algo: ")
        if pergunta.lower() == "sair":
            break

        try:
            print("IA: Consultando documentos locais...", end="", flush=True)
            
            # =====================================================================
            # 2. BUSCAR NO BANCO VETORIAL
            # =====================================================================
            documentos_encontrados = retriever.invoke(pergunta)
            
            # Junta os textos encontrados separando por duas quebras de linha
            contexto_extraido = "\n\n".join([doc.page_content for doc in documentos_encontrados])

            # =====================================================================
            # 3. CRIAR O PROMPT ENRIQUECIDO (RAG)
            # =====================================================================
            prompt_enriquecido = f"""
            Por favor, responda à pergunta do usuário. Se necessário, utilize as informações do contexto abaixo.
            
            [CONTEXTO DE DOCUMENTOS ENCONTRADOS NO BANCO DE DADOS]
            {contexto_extraido}
            
            [PERGUNTA DO USUÁRIO]
            {pergunta}
            """

            print("\rIA: Gerando resposta...             ", end="", flush=True)
            
            # Envia o prompt enriquecido para a IA (em vez de enviar só a pergunta)
            response = chat.send_message(prompt_enriquecido)

            os.system('cls' if os.name == 'nt' else 'clear')

            # Mostramos apenas a pergunta original no console para manter a interface limpa
            print(f"Você perguntou: {pergunta}")
            print(f"IA: {response.text}\n")
            
        except Exception as erro:
            print(f"\nErro: {erro}")

if __name__ == "__main__":
    iniciar_assistente()