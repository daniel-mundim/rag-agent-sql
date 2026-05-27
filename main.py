import os
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from sqlalchemy import create_engine
from typing_extensions import TypedDict
from typing_extensions import Annotated
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.tools import QuerySQLDataBaseTool
from langgraph.graph import START, StateGraph
from IPython.display import display, Image

load_dotenv()

# Cria a conexão com o banco de dados
cs = "mssql+pymssql://usrCreditos:Uz54Kb$1t0Z@h-cdbd01/Creditos"

engine = create_engine(cs)

db = SQLDatabase(engine)

#print(db.dialect)
#print(db.get_usable_table_names())


# Define a llm
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    api_key=os.getenv("GEMINI_API_KEY")
)

system_message = """
Given an input question, create a syntactically correct {dialect} query to
run to help find the answer. Unless the user specifies in his question a
specific number of examples they wish to obtain, always limit your query to
at most {top_k} results. You can order the results by a relevant column to
return the most interesting examples in the database.

Never query for all the columns from a specific table, only ask for a the
few relevant columns given the question.

Pay attention to use only the column names that you can see in the schema
description. Be careful to not query for columns that do not exist. Also,
pay attention to which column is in which table.

Only use the following tables:
{table_info}
"""

user_prompt = "Question: {input}"

query_prompt_template = ChatPromptTemplate(
    [("system", system_message),
     ("user", user_prompt)],
)

#for message in query_prompt_template.messages:
#    message.pretty_print()


# Define the state and output types for the query generation
class State(TypedDict):
    question: str
    query: str
    result: str
    answer: str

class QueryOutput(TypedDict):
    """Generate SQL query."""

    query: Annotated[str, ..., "Syntactically correct SQL query."]

def write_query(state: State):
    """Generate SQL query to fetch information."""
    prompt = query_prompt_template.invoke(
        {
            "dialect": db.dialect,
            "top_k": 10,
            "table_info": db.get_table_info(),
            "input": state["question"],
        }
    )
    structured_llm = llm.with_structured_output(QueryOutput)
    result = structured_llm.invoke(prompt)
    
    return {"query": result["query"]}

def execute_query(state: State):
    """Execute SQL query"""
    execute_query_tool = QuerySQLDataBaseTool(db=db)
    return {"result": execute_query_tool.invoke(state["query"])}

def generate_answer(state: State):
    """Generate answer from the query result."""
    prompt = (
        "Given the following user question, corresponding SQL query, "
        "and SQL result, answer the user question.\n\n"
        f"Question: {state['question']}\n"
        f"SQL Query: {state['query']}\n"
        f"SQL Result: {state['result']}"
    )
    response = llm.invoke(prompt)
    return {"answer": response.content}


#write_query({"question": "Quantos devedores existem cadastrados?"})
#execute_query({"query": "SELECT COUNT(*) FROM Devedor"})

graph_builder = StateGraph(State).add_sequence(
    [write_query, execute_query, generate_answer]
)
graph_builder.add_edge(START, "write_query")
graph = graph_builder.compile()

#display(Image(graph.get_graph().draw_mermaid_png()))

for step in graph.stream(
    {"question": "Qual o valor pago total de cada devedor?"}, stream_mode="updates"
):
    print(step)
