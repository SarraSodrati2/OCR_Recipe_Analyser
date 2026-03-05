import streamlit as st
import pytesseract
from PIL import Image
import json
import os
from typing import List

from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_nvidia_ai_endpoints import ChatNVIDIA

st.markdown("""
<style>

.main-title{
font-size:42px;
font-weight:bold;
text-align:center;
color:#e76f51;
}

.subtitle{
text-align:center;
color:#6c757d;
margin-bottom:30px;
}

.card{
background-color:#fff4ec;
padding:20px;
border-radius:12px;
box-shadow:0px 3px 10px rgba(0,0,0,0.1);
}

.stButton>button{
background-color:#ff7f50;
color:white;
border-radius:10px;
height:45px;
font-size:16px;
}

</style>
""", unsafe_allow_html=True)


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"


os.environ["NVIDIA_API_KEY"] = ""


# -------- LLM --------
llm = ChatNVIDIA(
    model="meta/llama3-8b-instruct",
    temperature=0
)


# -------- Pydantic Models --------

class Chef(BaseModel):
    name: str = Field(description="Name of chef")


class Ingredient(BaseModel):
    ingredient_name: str = Field(description="Ingredient used")


class Step(BaseModel):
    step_description: str = Field(description="Cooking step")


class RecipeDocument(BaseModel):
    chefs: List[Chef]
    ingredients: List[Ingredient]
    steps: List[Step]


parser = PydanticOutputParser(pydantic_object=RecipeDocument)

prompt = ChatPromptTemplate.from_template(
"""
Extract structured information from this recipe.

TEXT:
{text}

{format_instructions}
"""
).partial(format_instructions=parser.get_format_instructions())


chain = prompt | llm | parser



st.title("OCR Recipe Analyzer")

st.write("Upload a recipe image and extract structured cooking information.")


uploaded_file = st.file_uploader(
    "Upload recipe image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file:

    st.subheader("Uploaded Image")

    image = Image.open(uploaded_file)
    st.image(image, width=400)


    if st.button("Run OCR + LLM Pipeline"):

        # -------- OCR --------
        extracted_text = pytesseract.image_to_string(image)

        st.subheader("Extracted Text")
        st.code(extracted_text)


        # -------- LLM --------
        result = chain.invoke({"text": extracted_text})

        result_json = result.model_dump()

        st.subheader("Extracted Data")
        st.json(result_json)


        # -------- Download JSON --------
        json_str = json.dumps(result_json, indent=2)

        st.download_button(
            "Download JSON",    
            json_str,
            file_name="recipe_data.json",
            mime="application/json"
        )

