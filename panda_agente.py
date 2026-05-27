import os
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents.agent_types import AgentType
#from langchain_experimental.agents import create_pandas_dataframe_agent
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="App de IA para conversar com CSV")
st.header("Pergunte-me sobre o CSV")

csv_file = st.file_uploader("Carregue um arquivo CSV", type=["csv"])
if csv_file is not None:
    df = pd.read_csv(csv_file)
    st.write("Dados carregados:")
    st.dataframe(df)

    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash",
        api_key=os.getenv("GEMINI_API_KEY")
    )

    # agent = create_pandas_dataframe_agent(
    #     llm=llm,
    #     df=df,
    #     agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    #     verbose=True
    # )

    user_question = st.text_input("Faça uma pergunta sobre os dados:")

    if st.button("Enviar", type="primary"):
         if user_question is not None:
              str.write("Enviou")
        #     response = agent.invoke({"input": user_question})
        #     st.write("Resposta:", response.content)

