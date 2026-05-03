import os
from langchain_community.document_loaders import PyPDFDirectoryLoader, DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def main():
    # 'data' klasöründeki PDF ve TXT dosyalarını yüklemek için klasör yolu
    data_dir = "data"
    
    # Eğer data klasörü yoksa uyar ve çık
    if not os.path.exists(data_dir):
        print(f"Hata: '{data_dir}' klasörü bulunamadı. Lütfen belgelerinizi bu klasöre koyun.")
        return

    print("1. Belgeler yükleniyor...")
    # PDF'leri yüklemek için PyPDFDirectoryLoader kullanıyoruz
    pdf_loader = PyPDFDirectoryLoader(data_dir)
    pdf_documents = pdf_loader.load()
    
    # TXT dosyalarını sağlam bir şekilde okumak için özel bir döngü yazıyoruz
    # LangChain'in TextLoader'ındaki encoding bug'larını (mime_type hatası) atlamak için en güvenli yoldur.
    import glob
    from langchain_core.documents import Document
    
    txt_documents = []
    txt_files = glob.glob(os.path.join(data_dir, "**/*.txt"), recursive=True)
    for txt_file in txt_files:
        try:
            # Önce modern standart olan UTF-8 ile okumayı deniyoruz
            with open(txt_file, "r", encoding="utf-8") as f:
                text = f.read()
        except UnicodeDecodeError:
            # Eğer hata verirse, Windows'un varsayılan Türkçe karakter setiyle (cp1254) okuyoruz
            with open(txt_file, "r", encoding="cp1254") as f:
                text = f.read()
        
        txt_documents.append(Document(page_content=text, metadata={"source": txt_file}))
    
    # Tüm belgeleri birleştiriyoruz
    documents = pdf_documents + txt_documents
    
    if not documents:
        print("Hata: 'data' klasöründe hiç belge bulunamadı.")
        return
        
    print(f"Toplam {len(documents)} belge başarıyla yüklendi.")

    print("2. Metinler anlamlı parçalara (chunk) bölünüyor...")
    # Belgeleri daha küçük ve anlamlı parçalara bölmek için text splitter tanımlıyoruz
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,   # Her bir parçanın maksimum karakter sayısı
        chunk_overlap=100  # Parçalar arasındaki bağlamı korumak için örtüşen karakter sayısı
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Belgeler toplam {len(chunks)} parçaya bölündü.")

    print("3. Vektör veri tabanı oluşturuluyor (Bu işlem biraz sürebilir)...")
    # Metin parçalarını vektörlere çevirmek için TÜRKÇE destekli HuggingFace modelini kullanıyoruz
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    
    # FAISS kullanarak vektörleri indeksliyoruz ve bellekte bir veritabanı oluşturuyoruz
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Oluşturulan vektör veri tabanını lokal diske kaydediyoruz
    output_dir = "vector_store"
    vector_store.save_local(output_dir)
    print(f"4. Vektör veri tabanı başarıyla '{output_dir}' klasörüne kaydedildi!")

if __name__ == "__main__":
    main()
