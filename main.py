import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from google import genai
from langsmith import wrappers

load_dotenv()


def main():

    # genai.Client() reads GOOGLE_API_KEY / GEMINI_API_KEY from the environment
    gemini_client = genai.Client()

    # Wrap the Gemini client to enable LangSmith tracing
    client = wrappers.wrap_gemini(
        gemini_client,
        tracing_extra={
            "tags": ["gemini", "python"],
            "metadata": {
                "integration": "google-genai",
            },
        },
    )

    print(os.getenv("GOOGLE_API_KEY"))
    print("Hello from langchain-course!")
    information = """Elon Reeve Musk was born on June 28, 1971, in Pretoria, South Africa's administrative capital.[2][3] He is of British and Pennsylvania Dutch ancestry.[4][5] His mother, Maye (née Haldeman), is a model and dietitian born in Saskatchewan, Canada, and raised in South Africa.[6][7][8] Musk therefore holds both South African and Canadian citizenship from birth.[9] His father, Errol Musk, is a South African electromechanical engineer, pilot, sailor, consultant, emerald dealer, and property developer, who partly owned a rental lodge at Timbavati Private Nature Reserve.[10][11][12] Musk has a younger brother, Kimbal, and a younger sister, Tosca.[13][14] In 1988, Musk moved to Canada to attend Queen's University and avoid mandatory service in the South African military. He became a naturalized Canadian citizen in 1995.[15][16] In 1992, he transferred to the University of Pennsylvania, where he received a Bachelor of Science degree in physics and a Bachelor of Arts degree in economics from the Wharton School.[17][18] In 1995, Musk moved to California to attend Stanford University but decided instead to pursue a career in business and technology.[19]"""

    summary_template = """given the information {information} about a person I want you to create: 
    1. A short summary of the person in 2 sentences.
    2. A list of 5 interesting facts about the person.
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"],
        template=summary_template
    )
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash", temperature=0, client=client)
    chain = summary_prompt_template | llm
    response = chain.invoke(input={"information": information })
    print(response.content)



if __name__ == "__main__":
    main()
