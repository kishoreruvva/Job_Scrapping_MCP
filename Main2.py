# main.py
import os
import re
import asyncio
import json
from typing import Any
from openai import AsyncOpenAI
from mcp.client.streamable_http import streamablehttp_client
from mcp import ClientSession

openai_api_key = os.getenv("OPENAI_API_KEY")
client = AsyncOpenAI(api_key=openai_api_key)


async def call_llm(messages: list[dict[str, Any]]) -> str:
    """Send prompt to LLM and return the text reply."""
    response = await client.chat.completions.create(
        model="gpt-5",
        messages=messages
    )
    return response.choices[0].message.content.strip()

async def parse_json(text: str) -> dict[str, Any]:
    # First try to find JSON in markdown code blocks
    pattern_robust = r'```json\s*\n?(.*?)\n?```'
    matches = re.findall(pattern_robust, text, re.DOTALL)
    
    if matches:
        return json.loads(matches[0].strip())
    
    # If no markdown blocks, try to parse the entire text as JSON
    text = text.strip()
    if text.startswith('{') and text.endswith('}'):
        return json.loads(text)
    
    # If neither works, look for JSON-like content anywhere in the text
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    json_matches = re.findall(json_pattern, text, re.DOTALL)
    
    for match in json_matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue
    
    raise ValueError("No valid JSON found")

async def main():
    # Connect to the MCP server
    async with streamablehttp_client("http://localhost:8050/mcp") as (read_stream, write_stream, get_session_id,):
        async with ClientSession(read_stream, write_stream) as session:
            # Initialize the connection
            await session.initialize()

            # List all tools exposed by your servers
            tools_result = await session.list_tools()
            tools_dict = {t.name: t.description for t in tools_result.tools}

            print("\n Available tools:")
            for tool, desc in tools_dict.items():
                print(f"  - {tool}: {desc}")

            while True:
                user_goal = input("\n Hi, how can I help you today? ")
                
                if user_goal == "quit":
                    break

                # Loop — LLM decides one step at a time
                conversation_history = [{"role": "system", "content": """ You are an AI agent that must achieve the end goal by using available tools and you will be given a system prompt and a system path:
                                        - Parse the user’s resume
                                        - Detect the target role
                                        - Fetch available job postings
                                        - Filter them against the user’s skills and experience
                                        - Return the best matching openings
                                         - Last message with results should start with DONE

                                            Always continue until filtered job postings are returned.
                                            Do NOT stop after loading the resume or detecting the position. 
                                            If a tool fails, retry with corrected arguments or choose another tool. 
                                            End only when you haveve successfully provided a list of filtered job postings.
                                        
                                        When you need to use a tool, respond with JSON in this format:
                                            ```json
                                            {
                                                "tool": "tool_name",
                                                "arguments": {"arg1": "value1", "arg2": "value2"}
                                            }
                                            ```
                                            
                                            Available tools and their arguments:
                                            - load_resume: {"resume_path": "full_path_to_pdf"}
                                            - detect_position: {"resume": "structured_resume_dict"}
                                            - fetch_jobs: {"role": "job_title", "location": "United States", "pages": 1}
                                            - filter_jobs: {"resume": "structured_resume_dict", "jobs": "list_of_job_objects"}
                                            """},
                                        {"role": "user", "content": user_goal}, ]
                step_count = 0
                max_steps = 10

                while step_count < max_steps:
                    step_count += 1

                    llm_response = await call_llm(conversation_history)
                    print(f"\n {step_count} LLM response:\n{llm_response}")
                    conversation_history.append({"role":"assistant", "content": llm_response})

                    # Check if LLM says done
                    if llm_response.startswith("DONE"):
                        print("\n Agent finished:", llm_response)
                        break

                    # Try to parse JSON
                    try:
                        action = await parse_json(llm_response)
                        tool_name = action["tool"]
                        args = action.get("arguments", {})

                        if tool_name not in tools_dict:
                            print (f" Tool {tool_name} not available.")
                            continue

                        print(f" Running {tool_name} with args {args}")
                        result = await session.call_tool(tool_name, arguments=args)
                        
                        # Collect tool output
                        output = result.content[0].text if result.content else " No output"
                        print(f" {tool_name} result: {output[:200]}...")
                        conversation_history.append({"role":"user", "content": f"Tool {tool_name} result: {output}"})

                    except Exception as e:
                        print(llm_response)

                else:
                    print("\n Max steps reached, stopping.")

if __name__ == "__main__":
    asyncio.run(main())