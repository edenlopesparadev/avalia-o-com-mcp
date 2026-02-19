import os
from dotenv import load_dotenv
import google.generativeai as genai

# Carrega as variáveis do arquivo .env
load_dotenv()

API_KEY = os.getenv("GOOGLE_API_KEY")

# Configura a chave da API
genai.configure(api_key=API_KEY) 

def iniciar_assistente():
    # Configuração de geração (equivalente ao generationConfig do JS)
    generation_config = genai.types.GenerationConfig(
        temperature=0.1,        # Controle de Criatividade (0.0 a 2.0)
        top_p=0.95,             # Núcleo de Probabilidade (0.0 a 1.0)
        top_k=40,               # Top K tokens (Inteiro)
        max_output_tokens=5090  # Limite de tamanho da resposta
    )

    # Instanciando o modelo com as configurações
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        generation_config=generation_config
    )

    # Precisamos de um prompt muito forte
    instruction = """
    ATUE COMO: Um especialista em Calendário Brasileiro e Gestão de Tempo..
    CONTEXTO: Ano de 2025.
    
    SUA TAREFA: Identificar corretamente os dias úteis, fins de semana e feriados.
    
    REGRAS CRÍTICAS DE MEMÓRIA:
    1. Considere os Feriados Nacionais do Brasil (fixos e móveis).
    2. Lembre-se que Carnaval e Corpus Christi são pontos facultativos, mas muitas vezes tratados como feriados (especifique isso).
    3. Dia Útil = Segunda a Sexta, exceto Feriados Nacionais.
    
    IMPORTANTE: Antes de responder quantos dias úteis tem em um mês, verifique mentalmente:
    - O dia da semana que o mês começa.
    - O dia da semana que caem os feriados (se cair domingo, não afeta o dia útil).
    """

    # Iniciando o chat com o histórico pré-definido
    chat = model.start_chat(
        history=[
            {
                "role": "user",
                "parts": [instruction],
            },
            {
                "role": "model",
                "parts": ["Entendido. Estou configurado com o calendário brasileiro de 2025 na memória. Pode perguntar sobre qualquer mês ou data."],
            },
        ]
    )

    print("Assistente de Calendário iniciado!")
    print("Atenção: Sem validação via código, a IA pode cometer pequenos erros de precisão.\n")

    while True:
        # Pede o input do usuário (equivalente ao readline-sync)
        pergunta = input("Me pergunte sobre datas de 2025: ")
        if pergunta.lower() == "sair":
            break

        try:
            # Imprime sem quebrar a linha (equivalente ao process.stdout.write)
            print("IA: Consultando memória...", end="", flush=True)
            
            # O SDK do Python já trata o envio de forma síncrona/bloqueante por padrão,
            # então não precisamos do 'await' aqui
            response = chat.send_message(pergunta)

            # Limpa o console (funciona no Windows, Mac e Linux)
            os.system('cls' if os.name == 'nt' else 'clear')

            print(f"Me pergunte sobre datas de 2025: {pergunta}")
            print(f"IA: {response.text}\n")
            
        except Exception as erro:
            print(f"\nErro: {erro}")

# Inicia o assistente
if __name__ == "__main__":
    iniciar_assistente()