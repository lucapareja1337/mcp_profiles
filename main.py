import nest_asyncio
nest_asyncio.apply()

from llama_index.llms.groq import Groq # type: ignore
from llama_index.core import Settings
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec
from llama_index.core.agent.workflow import FunctionAgent, ToolCallResult, ToolCall
from llama_index.core.workflow import Context
import asyncio
import os
from dotenv import load_dotenv 
from dotenv import find_dotenv
load_dotenv(find_dotenv()) 
# Configure Groq LLM
# Coloque sua API key do Groq aqui ou na variável de ambiente GROQ_API_KEY
GROQ_API_KEY = os.getenv("GROQ_KEY")

llm = Groq(
    #model="llama-3.1-8b-instant",  # Modelo rápido e gratuito
    model="meta-llama/llama-4-scout-17b-16e-instruct",
    api_key=GROQ_API_KEY,
    temperature=0.1
)
Settings.llm = llm

SYSTEM_PROMPT = """\
You are an AI assistant for Tool Calling.

Before you help a user, you need to work with tools to interact with Our Database
"""

async def main():
    # Create MCP client
    mcp_client = BasicMCPClient("http://127.0.0.1:8000/sse")
    mcp_tools = McpToolSpec(client=mcp_client)
    
    # Get tools
    tools = await mcp_tools.to_tool_list_async()
    print("Available tools:")
    for tool in tools:
        print(f"  - {tool.metadata.name}: {tool.metadata.description}")
    
    # Create agent
    agent = FunctionAgent(
        name="DatabaseAgent",
        description="An agent that can work with Our Database software.",
        tools=tools,
        llm=llm,
        system_prompt=SYSTEM_PROMPT,
    )
    
    # Create context
    agent_context = Context(agent)
    
    # Handler function
    async def handle_user_message(message_content, verbose=False):
        handler = agent.run(message_content, ctx=agent_context)
        async for event in handler.stream_events():
            if verbose and type(event) == ToolCall:
                print(f"Calling tool {event.tool_name} with kwargs {event.tool_kwargs}")
            elif verbose and type(event) == ToolCallResult:
                print(f"Tool {event.tool_name} returned {event.tool_output}")
        
        response = await handler
        return str(response)
    
    # Interactive loop
    print("\n🤖 Agent ready! Type 'exit' to quit.\n")
    while True:
        user_input = input("Enter your message: ")
        if user_input.lower() == "exit":
            break
        print("User:", user_input)
        response = await handle_user_message(user_input, verbose=True)
        print("Agent:", response)
        print()

# Run the main function
asyncio.run(main())
