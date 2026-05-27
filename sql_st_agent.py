import os
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from sqlalchemy import create_engine
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.agent_toolkits import SQLDatabaseToolkit
from langgraph.prebuilt import create_react_agent
import streamlit as st

import pandas as pd
from io import BytesIO
from fpdf import FPDF


load_dotenv()

def responde_pergunta(pergunta):
    cs = os.getenv("CONNECTION_STRING")
    engine = create_engine(cs)
    db = SQLDatabase(engine)

    # Define a llm
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        api_key=os.getenv("GEMINI_API_KEY")
    )

    if db:
        toolkit = SQLDatabaseToolkit(db=db, llm=llm)
        tools = toolkit.get_tools()

        system_message = """
            You are an agent designed to interact with a SQL database.
            Given an input question, create a syntactically correct {dialect} query to run,
            then look at the results of the query and return the answer. Unless the user
            specifies a specific number of examples they wish to obtain, always limit your
            query to at most {top_k} results.

            You can order the results by a relevant column to return the most interesting
            examples in the database. Never query for all the columns from a specific table,
            only ask for the relevant columns given the question.

            You MUST double check your query before executing it. If you get an error while
            executing a query, rewrite the query and try again.

            DO NOT make any DML statements (INSERT, UPDATE, DELETE, DROP etc.) to the
            database.

            To start you should ALWAYS look at the tables in the database to see what you
            can query. Do NOT skip this step.

            Then you should query the schema of the most relevant tables.
            Only use the following tables:
            {table_info}
            """.format(
                dialect="mssql",
                top_k=5,
                table_info=db.get_usable_table_names()
            )
        agent_executor = create_react_agent(llm, tools, prompt=system_message)

        #pergunta = "Qual o nome do devedor que realizou o maior pagamento? Apresente também o valor pago"

        resposta = agent_executor.invoke({"messages": [{"role": "user", "content": pergunta}]})

        return resposta    


# Inicializa o histórico na sessão
if "historico" not in st.session_state:
    st.session_state.historico = []

# Configurações do Streamlit
st.set_page_config(page_title="Agente SQL para a base do Sistema de Gestão de Créditos", page_icon=":robot:")
st.header("Pergunte-me sobre a base de dados do Sistema de Gestão de Créditos")

# Campo de entrada para a pergunta do usuário
pergunta = st.text_area("Faça uma pergunta sobre os dados do sistema:")

if st.button("Enviar", type="primary") and pergunta:
    st.info("Consultando a base de dados...")
    resposta = responde_pergunta(pergunta)
    
    # Extrai a resposta final
    resposta_final = resposta["messages"][-1].content
    
    # Armazena no histórico
    st.session_state.historico.append({"Pergunta": pergunta, "Resposta": resposta_final})

    # Exibe com estilo
    st.success("✅ Resposta do agente:")
    st.markdown(f"**{resposta_final}**")


# Exibe o histórico
if st.session_state.historico:
    st.subheader("📜 Histórico de Perguntas e Respostas")
    df_historico = pd.DataFrame(st.session_state.historico)
    st.dataframe(df_historico, use_container_width=True)
