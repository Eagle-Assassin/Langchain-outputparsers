from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
# from langc .output_parsers import StructuredOutputParser, ResponseSchema
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class Person(BaseModel):
    name : str =Field(description="name of the person"),
    age: int= Field(gt=18, description='Age of the person'),
    city:str = Field(description="Name of the city that the person belongs to")


parser =PydanticOutputParser(pydantic_object=Person)


load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
    task="text-generation",
)

model=ChatHuggingFace(llm=llm)


template =PromptTemplate(template="generate the name, age anf city of a fictional {place} person /n {format_instruction}",
                         input_variables=["place"],
                         partial_variables={'format_instruction': parser.get_format_instructions()}
                         )

promt= template.invoke({'place':'indian'})

print(promt)

result= model.invoke(promt)

final_result=parser.parse(result.content)

print(final_result)


#Can also be done as 

chain = template|model|parser

cresult=chain.invoke({'place':'srilanka'})

print(cresult)