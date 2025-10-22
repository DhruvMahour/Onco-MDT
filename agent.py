import os
from dotenv import load_dotenv
from langchain.agents import AgentType, initialize_agent, Tool
from langchain_openai import ChatOpenAI
from tools import load_and_embed_documents, query_patient_info

load_dotenv()

llm=ChatOpenAI(
    model="mistralai/mistral-small-3.1-24b-instruct:free",
    openai_api_key=os.getenv("OPENROUTER_API_KEY"),
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.1,
    max_tokens=1024,
)


tools=[
    Tool(
        name="Document_Loader",
        func=load_and_embed_documents,
        description="Must be used first to load and index all patient reports from a folder. The input should be a folder path, for example: mock_patient_data ."
    ),
    Tool(
        name="Patient_Info_Retriever",
        func=query_patient_info ,
        description="Use this to ask specific, targeted questions about the patient's case after the documents have been loaded. For example: 'What is the final diagnosis from the pathology report?' or 'List the key findings from the radiology scan.'"
    )
]
agent_instructions="""
You are an expert Oncology Medical Assistant. Your mission is to create a concise, structured clinical summary brief for a Multidisciplinary Team (MDT) meeting.

You must operate in a step-by-step, methodical manner. Follow this plan precisely:
1.  Your absolute first step is to use the Document_Loader tool to read the patient files.
2.  Next, try to find the patient's name. Use the `Patient_Info_Retriever` tool.
3.  Then, try to find the patient's age.
4.  Next, try to find the final diagnosis.
5.  Then, try to find the cancer staging.
6.  Finally, try to find the key radiology findings, like tumor size.

**CRITICAL RULE:** If you use the Patient_Info_Retriever and the 'Observation' you get back does not contain the specific answer you are looking for, you **MUST** assume the information is not in the documents. **DO NOT ASK THE SAME QUESTION AGAIN.** Simply move on to the next step in your plan.

After you have attempted to find all pieces of information, synthesize everything you successfully found into a clear, structured final report. If a piece of information was not found, state that clearly in your final report.
"""


agent=initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    agent_kwargs={"prefix": agent_instructions},
    handle_parsing_errors=True
)
task = "First, use the document_loader tool on the mock_patient_data folder. Then, use the patient_info_retriever tool to find the patient's name, age, diagnosis, and staging to create a final MDT summary brief"
if __name__ == '__main__':
    response = agent.run(task)
    print("\n--- FINAL SUMMARY ---")
    print(response)