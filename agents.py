from dotenv import load_dotenv
load_dotenv()

import os
import requests

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from langchain_core.messages import HumanMessage ,ToolMessage
from tavily import TavilyClient
from rich import print
from langchain.agents import  create_agent


API_KEY = os.getenv("b42ddd6a810b7532ab2796d2eaf50e6b")


@tool
def get_weather(city:str)->str:
      """get weather of a city"""
      API_KEY = os.getenv("OPENWEATHER_API_KEY")
      url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

      response=requests.get(url)
      data=response.json()

      print("debug",data)

      if str(data.get("cod")) !="200":
             return f"Error: {data.get('message', 'Something went wrong')}"
      
      temp=data["main"]["temp"]
      desc=data["weather"][0]["description"]

      return f"Weather in{city}:{desc} ,{temp}C"

print(get_weather.invoke("Bhopal"))




tavily_client=TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def get_news(city: str) -> str:
    """
    Get latest news about a given city.

    Args:
        city (str): Name of the city.

    Returns:
        str: Formatted string containing latest news headlines,
             URLs, and short snippets.
    """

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

    return f"Latest news in {city}:\n\n" + "\n\n".join(news_list)

print(get_news.invoke("Bhopal"))


llm=ChatMistralAI(model="mistral-small-2506")



agent =create_agent(
     llm,
     tools = [get_weather,get_news],
     system_prompt="you are a helpful city assistant"

)

print("city agent | tyep exit to quit")

while True:
     user_input=input("you : ")
     if user_input.lower == "exit":
          break
     result=agent.invoke(
           {"messages": [{"role": "user", "content": user_input}]}
           
     )
     print(result['messages'][-1].content)





























































































































# tools={
#      "get_weather":get_weather,
#      "get_news":get_news
# }

# llm_with_tools=llm.bind_tools([get_weather,get_news])

#Agent Loop
# messages = []

# print("City Intelligence AGENT")
# print("Type 'exit' to exit")

# while True:
#     user_input = input("You: ")

#     if user_input.lower() == "exit":
#         break

#     messages.append(HumanMessage(content=user_input))

#     while True:
#         result = llm_with_tools.invoke(messages)
#         messages.append(result)

#         # If tool is required
#         if result.tool_calls:
#             for tool_call in result.tool_calls:
#                 tool_name = tool_call["name"]

#                 # HUMAN IN THE LOOP
#                 confirm = input(f"Agent wants to call {tool_name}. Approve? (yes/no): ")

#                 if confirm.lower() == "no":
#                     print("Tool call denied. Cannot get the latest information.")
#                     break

#                 # Execute Tool
#                 tool_result = tools[tool_name].invoke(tool_call)

#                 messages.append(
#                     ToolMessage(
#                         content=tool_result,
#                         tool_call_id=tool_call["id"]
#                     )
#                 )

#             # Continue loop to let LLM process tool result
#             continue

#         else:
#             # No tool call → final response
#             print(result.content)
#             break