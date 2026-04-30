import streamlit as st
from dotenv import load_dotenv
import os
import requests

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from tavily import TavilyClient
from langchain.agents import create_agent

# Load env
load_dotenv()

# ---------------- TOOLS ---------------- #

@tool
def get_weather(city: str) -> str:
    """Get weather of a city"""
    api_key = os.getenv("OPENWEATHER_API_KEY")

    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'Something went wrong')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"🌤 Weather in {city}: {desc}, {temp}°C"


tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city: str) -> str:
    """Get latest news about a city"""

    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth="basic",
        max_results=3
    )

    results = response.get("results", [])

    if not results:
        return f"No news found for {city}"

    news_list = []

    for r in results:
        title = r.get("title", "No title")
        url = r.get("url", "")
        snippet = r.get("content", "")

        news_list.append(
            f"- {title}\n🔗 {url}\n📝 {snippet[:100]}..."
        )

    return f"📰 Latest news in {city}:\n\n" + "\n\n".join(news_list)


# ---------------- AGENT ---------------- #

llm = ChatMistralAI(model="mistral-small-2506")

agent = create_agent(
    llm,
    tools=[get_weather, get_news],
    system_prompt="You are a helpful city assistant"
)

# ---------------- STREAMLIT UI ---------------- #

st.set_page_config(page_title=" smart Intelligence Agent", layout="centered")

st.title("🌍  Intelligence Agent")

# Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
user_input = st.chat_input("Ask about weather or news...")

if user_input:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Get response
    response = agent.invoke(
        {"messages": [{"role": "user", "content": user_input}]}
    )

    reply = response["messages"][-1].content

    # Show assistant message
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)