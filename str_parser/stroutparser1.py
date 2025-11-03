from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mixtral-8x7B-Instruct-v0.1",
    task="text-generation",
)

model=ChatHuggingFace(llm=llm)


#First prompt-> Detailed report

template1 =PromptTemplate(
    template= "Write a detiled report on  {topic}",
    input_variables=['topic']
)

#Second Prompt -> Summary

template2 =PromptTemplate(
    template= "Write a five line summary on the following text /n {text}",
    input_variables=['text'])

# prompt1 =template1.invoke({'topic':'black hole'})

# result= model.invoke(prompt1)

# prompt2 =template2.invoke({'text':result.content})

parser= StrOutputParser()
chain=template1|model|parser|template2|model|parser


result=chain.invoke({'topic':'black hole'})

print(result)
