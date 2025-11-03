from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
# from langc .output_parsers import StructuredOutputParser, ResponseSchema
from langchain_core.output_parsers import StructuredOutputParser, ResponseSchema



load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
    task="text-generation",
)

model=ChatHuggingFace(llm=llm)

schema= [
    ResponseSchema(name='fact_1',description='Fact 1 of the topic'),
    ResponseSchema(name='fact_2',description='Fact 2 of the topic'),
    ResponseSchema(name='fact_3',description='Fact 3 of the topic')
]

parser = StructuredOutputParser.from_from_response_schemas(schema)
template = PromptTemplate(
    template='Give 3 facts about {topic} /n {format_instruction}',
    input_variables=['topic'],
    partial_variables=[{'format_instruction':parser.get_format_instruction()}]

    
)

prompt = template.invoke({'topic':'blackhole'})

result=model.invoke(prompt)

final_result=parser.parse(result.content)

print(final_result)

#Also done by 

chain = template|model|parser

result=chain.invoke({'topic':'blackhole'})

print(result)