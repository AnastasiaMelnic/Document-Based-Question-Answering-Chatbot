import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.chat_models import ChatOpenAI

OPENAI_API_KEY = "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"

st.header("My first chatbot")#afiseaza un titlu mare pe pagina : My first chatbot

#with st.sidebar activeaza zona sidebar in streamlit si redirectioneaza temporar toate elementele UI catre aceasta

#1.Se apeleaza automat st.sidebar.__enter__(), functie de intrare care seteaza un context global temporar in Streamlit, in care toate apelurile
#UI(de ex. st.title, st.slider) vor fi redirectionate sa apara in sidebar, NU in zona principala

#2.Se executa blocul de cod marcat cu with. Fiecare functie apelata in bloc se va aplica doar pentru sidebar.

#3.Se apeleaza __exit__() si se reseteaza contextul la zona principala (main)

with st.sidebar:#.sidebar ne ajuta sa adaugam content in BARA LATERALA a aplicatiei
                #bara laterala deja exista, dar st.sidebar face ca aceasta sa fie vizibila si ne ofera posibilitatea sa o umplem cu continut
    st.title("Your documents") #afiseaza un titlu in sidebar
    file=st.file_uploader("Upload a PDF file and start asking questions", type="pdf") #creeaza un buton de upload pentru fisiere pdf


#Extragem textul din pdf
if file is not None:
    pdf_reader=PdfReader(file) #cream un obiect de tip PdfReader, care stie sa citeasca un fisier PDF
    text=""
    for page in pdf_reader.pages:
        text += page.extract_text()

    # Fragmentam textul

    text_splitter = RecursiveCharacterTextSplitter(separators="\n", chunk_size=500, chunk_overlap=100,length_function=len)
    chunks = text_splitter.split_text(text)

    # obiect care va putea genera embedding-uri mai tarziu, in baza textului
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    # cream vector store
    vector_store = FAISS.from_texts(chunks, embeddings)#generam embedding-urile in baza textului si le stocam in vectore store

    #get user question
    user_question = st.text_input("Type your question here")

    #similarity search
    if user_question:
        match=vector_store.similarity_search(user_question)

        #cream un obiect de tip ChatOpenAI
        LLM = ChatOpenAI(
            openai_api_key = OPENAI_API_KEY,
            temperature = 0, #controleaza cat de creativ este raspunsul
            max_tokens = 1000,#numarul maxim de tokeni din raspuns
            model_name = "gpt-3.5-turbo"#modelul OpenAI folosit
        )

        chain = load_qa_chain(LLM, chain_type="stuff")
        response = chain.run(input_documents = match, question = user_question)
        st.write(response)









