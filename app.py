import os
import gradio as gr
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# .env dosyasındaki ortam değişkenlerini (API key'leri) yüklüyoruz
load_dotenv()

# Groq API anahtarının .env dosyasından çekildiğinden emin oluyoruz
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("GROQ_API_KEY bulunamadı! Lütfen .env dosyanızı kontrol edin.")

print("Sistem başlatılıyor, lütfen bekleyin...")

# 1. Vektör veri tabanını (FAISS) okumak için Embedding modelini tekrar tanımlıyoruz
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# 2. Kaydedilmiş FAISS indeksini 'vector_store' klasöründen yüklüyoruz
# tehlikeli pickle işlemlerine izin vermek için allow_dangerous_deserialization=True yapıyoruz
# (Bu sadece lokal, kendi ürettiğimiz dosya olduğu için güvenlidir)
vector_store = FAISS.load_local("vector_store", embeddings, allow_dangerous_deserialization=True)

# Sunum için Kaba Kuvvet (Brute Force) yöntemini kullanıyoruz. k=20 ile bağlamı oldukça geniş tutuyoruz.
# Bu sayede devamsızlık gibi maddeler sınırda kalıp elenmeyecek.
retriever = vector_store.as_retriever(search_kwargs={"k": 20})

# 3. LLM (Büyük Dil Modeli) tanımı
# Sunumda kusursuz çalışması için en zeki model olan Llama 3.3 70B'ye geri dönüyoruz.
# Halüsinasyonu sıfırlamak için temperature=0.0 kullanıyoruz.
llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile",
    temperature=0.0 
)

# 4. Sistem Promptu oluşturulması
# Modelin halüsinasyon yapmasını kesin olarak engellemek için daha katı bir prompt kullanıyoruz.
system_prompt = (
    "Sen ATÜ Bilgisayar Mühendisliği Staj Asistanısın. "
    "Aşağıdaki bağlam (context) metni, sana staj kılavuzu ve sunumlarından sağlanmıştır. "
    "SADECE bu bağlamda açıkça yazan bilgilere dayanarak cevap ver. "
    "Kendi bilgini ASLA kullanma. Yorum yapma. Asla çıkarım (inference) yapma. "
    "Eğer sorunun cevabı bağlam metninde net olarak yoksa, SADECE 'Bu bilgi belgelerde yer almıyor.' de ve başka hiçbir şey söyleme.\n\n"
    "Bağlam:\n"
    "{context}"
)

# ChatPromptTemplate ile sistem ve kullanıcı mesajlarını ayarlıyoruz
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# 5. RAG Zincirinin (Chain) kurulması (Modern LCEL Yöntemi)
# Dokümanları metin formatına çeviren yardımcı fonksiyon
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# Retriever, Prompt, LLM ve Output Parser'ı uçtan uca modern LangChain (LCEL) yapısıyla bağlıyoruz
rag_chain = (
    {"context": retriever | format_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 6. Gradio Sohbet Fonksiyonu
def chat_function(message, history):
    """
    Gradio arayüzünden gelen mesajı alır, RAG zincirine gönderir ve cevabı döndürür.
    """
    try:
        # Soruyu RAG zincirine iletiyoruz (invoke)
        # LCEL kullandığımız için response doğrudan metin (string) olarak dönecektir.
        response = rag_chain.invoke(message)
        return response
    except Exception as e:
        return f"Bir hata oluştu: {str(e)}"

# 7. Gradio Arayüzünün Başlatılması
demo = gr.ChatInterface(
    fn=chat_function,
    title="👨‍💻 ATÜ Staj Asistanı",
    description="Bilgisayar Mühendisliği staj kuralları hakkında sorularınızı sorabilirsiniz. (RAG Demo)",
    examples=["Staj raporunu ne zaman teslim etmeliyim?", "Kaç gün staj yapmam gerekiyor?", "Zorunlu stajı nerede yapabilirim?"]
)

if __name__ == "__main__":
    # Gradio uygulamasını lokalde çalıştırıyoruz
    demo.launch()
