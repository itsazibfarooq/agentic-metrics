from langchain_openai import ChatOpenAI
from browser_use import Agent, Browser, BrowserConfig
import asyncio
import os
import warnings
from pydantic import PydanticDeprecatedSince20

warnings.filterwarnings("ignore", category=PydanticDeprecatedSince20)

def run(input: dict[str, dict], **kwargs) -> dict[str, str]:
    assert 'model_name' in kwargs, 'model_name is required'

    model_name = kwargs['model_name'].split('/')[-1]
    api_key = os.getenv("OPENAI_API_KEY")
    llm = ChatOpenAI(model=model_name, api_key=api_key)

    task_id = list(input.keys())[0]
    question = input[task_id]["task"]

    async def _main():
        browser = Browser(config=BrowserConfig(headless=True))
        agent = Agent(
            task=question,
            message_context="Provide a concise and accurate answer to the question below without any additional context. Your answer should be a number, a string, a list of strings, or a list of jsons. If no answer is found, generate an empty string.",
            llm=llm,
            browser=browser
        )
        try:
            result = await agent.run(max_steps=20)
        finally:
            await browser.close()
        return result
    
    run_result = asyncio.run(_main())
    answer = run_result.final_result()

    return {task_id: answer or ""}
