
# chains.py

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from datetime import datetime
from langchain_google_genai import ChatGoogleGenerativeAI
from schema import AnswerQuestion, ReviseAnswer
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain.output_parsers import OutputFixingParser
import json
from dotenv import load_dotenv

load_dotenv()

# Base LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

# --- Parsers with auto-fix ---
answer_parser = PydanticOutputParser(pydantic_object=AnswerQuestion)
revise_parser = PydanticOutputParser(pydantic_object=ReviseAnswer)

# Wrap with OutputFixingParser so bad JSON gets corrected
fixed_answer_parser = OutputFixingParser.from_llm(parser=answer_parser, llm=llm)
fixed_revise_parser = OutputFixingParser.from_llm(parser=revise_parser, llm=llm)

# --- Base prompt template with schema injected ---
actor_prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are expert AI researcher.
        Current time: {time}
        1. {first_instruction}
        2. Reflect and critique your answer. Be severe to maximize improvement.
        3. After the reflection, **list 1-3 search queries separately** for 
        researching improvements. Do not include them inside the reflection.

        IMPORTANT: Output ONLY a valid JSON object matching this schema. 
        Do not include any extra commentary, explanations, or markdown.

        Format your answer as a JSON object matching this schema: {schema}
        """,
    ),
    MessagesPlaceholder(variable_name="messages"),
    ("system", "Answer the user's question above using the required format."),
]).partial(
    time=lambda: datetime.now().isoformat(),
    schema=json.dumps(AnswerQuestion.model_json_schema())
)

# --- First responder chain (initial answer) ---
first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer"
)

first_responder_chain = first_responder_prompt_template | llm | fixed_answer_parser

# --- Revision instructions ---
revise_instructions = """Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer.
    - You MUST include numerical citations in your revised answer to ensure it can be verified.
    - Add a "Reference" section to the bottom of your answer (which does not count towards the word limits) in the form of:
      - [1] https://example.com
      - [2] https://example.com
    - You should use the previous critique to remove superfluous
    information from your answer and make SURE it is not more than 250 words.
"""

# --- Revisor chain ---
revisor_chain = actor_prompt_template.partial(
    first_instruction=revise_instructions,
    schema=json.dumps(ReviseAnswer.model_json_schema())
) | llm | fixed_revise_parser
