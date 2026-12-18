from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langChain_core.output_parsers import StrOutputParser

def main() -> None:
    llm = ChatOpenAI(temperature=0)

    prompt_extract = ChatPromptTemplate.from_template(
      "Extract the technical specifications from the following text:\n\n{text_input}"
    )

    prompt_transform = ChatPromptTemplate.from_template(
        "Transform the following specifications into a JSON object with"
        "'cpu', 'memory',and 'storage' as keys: \n\n{specifications}" 
    )

    extraction_chain = prompt_extract | llm | StrOutputParser()
    
    full_chain = (
     {"specifications": extraction_chain}
     | prompt_extract
     | llm
     | StrOutputParser()
    ) 
    
    input_text = (
      "The new laptop model features a 3.5 GHz octa-core processor,"
      "16GB of RAM, and a 1TB NVMe SSD."
    )
    
    final_result = full_chain.invoke({"input_text": input_text})
    
    print("\n--- Final JSON Output ---")
    print(final_result)


 
