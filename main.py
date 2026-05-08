# app.py

import os
import streamlit as st
from dotenv import load_dotenv, find_dotenv

from agents import Agent, Runner, OpenAIChatCompletionsModel, AsyncOpenAI


# Load environment variables
load_dotenv(find_dotenv())

# Gemini API client
external_client: AsyncOpenAI = AsyncOpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# LLM model
llm_model: OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client,
)

# Agent
agent: Agent = Agent(
    name="Assistant",
    model=llm_model,
)


# Streamlit UI
st.set_page_config(
    page_title="AI Assistant",
    page_icon="🤖",
)

st.title("🤖 My AI Assistant")
st.write("Ask anything and your Gemini-powered agent will reply.")


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Show old messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# User input
user_input = st.chat_input("Type your message here...")

if user_input:
    # Show user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # Get agent response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = Runner.run_sync(
                starting_agent=agent,
                input=user_input
            )

            response = result.final_output
            st.markdown(response)

    # Save assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })