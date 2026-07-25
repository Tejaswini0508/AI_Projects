import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

load_dotenv(Path(__file__).with_name(".env"))


@tool
def web_search(query: str) -> str:
    """Simple demo tool that mimics a web search."""
    return f"Demo search result for: {query}"


def get_llm():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools([web_search])


def run_agent(user_query: str) -> str:
    llm = get_llm()
    messages = [HumanMessage(content=user_query)]

    for _ in range(2):
        response = llm.invoke(messages)
        tool_calls = getattr(response, "tool_calls", None) or []

        if not tool_calls:
            return response.content

        for tool_call in tool_calls:
            if tool_call["name"] == "web_search":
                result = web_search.invoke(tool_call["args"])
                messages.extend(
                    [
                        response,
                        ToolMessage(content=result, tool_call_id=tool_call["id"]),
                    ]
                )

    return messages[-1].content if hasattr(messages[-1], "content") else str(messages[-1])


st.set_page_config(page_title="Agentic AI Demo", page_icon="🤖")

st.title("Agentic AI Demo")
st.markdown(
    "A simple portfolio app that shows how an agent can **observe**, **reason**, and **use a tool** before answering."
)

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "- The model reads your question\n"
        "- It decides whether a tool is useful\n"
        "- It uses the tool if needed\n"
        "- It returns a final answer"
    )

    st.subheader("Try one of these")
    sample_prompts = [
        "Summarize what Agentic AI means in simple words.",
        "What are the benefits of using tools in AI agents?",
        "Give me 3 real-world examples of agentic systems.",
    ]
    for prompt in sample_prompts:
        if st.button(prompt, key=f"sample_{prompt[:10]}"):
            st.session_state.sample_prompt = prompt

if not os.getenv("OPENAI_API_KEY"):
    st.warning(
        "Set OPENAI_API_KEY in a .env file or your terminal environment before running the app."
    )

user_query = st.text_input(
    "Ask the agent:",
    value=st.session_state.get("sample_prompt", ""),
    placeholder="Example: Explain agentic AI in one paragraph.",
)

if st.button("Run Agent") and user_query:
    with st.spinner("Thinking..."):
        try:
            answer = run_agent(user_query)
            st.subheader("Answer")
            st.write(answer)
        except Exception as e:
            st.error(f"Error: {e}")

# with st.expander("Why this is a good portfolio demo"):
#     st.write(
#         "This project demonstrates the core idea behind agentic systems: combining reasoning with action."
#     )
