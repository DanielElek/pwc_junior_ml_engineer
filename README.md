# Retrieval-Augmented Generation (RAG) Implementáció PwC Junior ML Engineer feladat

Ez a repo egy Retrieval-Augmented Generation (RAG) rendszert implementál. A pipeline Python nyelven, LangGraph és ChromaDB használatával készült, lokális modelleket alapul véve.

Javasolt ellenőrzési sorrend: pipeline_steps.ipynb -> server.py -> main.py -> evaluation_notebook.ipynb


## Funkcionális Komponensek

- **Workflow Orchestration**: LangGraph által menedzselt folyamat, amely kondicionális logikával szervezi a lépéseket.
- **Query Processing**: A felhasználói kérdést több alkérdésre bontja a szélesebb körű keresési lefedettség érdekében.
- **Retrieval & Reranking**: 
    - Szemantikus keresés `all-MiniLM-L6-v2` embeddingekkel ChromaDB-ben.
    - Találatok rangsorolása `ms-marco-MiniLM-L-6-v2` cross-encoder segítségével.
- **Context Validation**: Egy grading node ellenőrzi az összegyűjtött szakaszok relevanciáját.
- **Self-Correction**: Ha nem található releváns adat, a rendszer újraírja a kérdést és megismétli a keresést.
- **Response Generation**: A validált kontextus alapján legenerálja a választ.
- **User Interface-ek**:
    - **Web Interface**: Flask alapú szerver SSE (Server-Sent Events) streaminggel a pipeline státusz követéséhez. (server.py + http://localhost:5001/)
    - **CLI**: Terminál-alapú interfész. (main.py)
    - **Jupyter Notebook**: A pipeline bemutatása. (pipeline_steps.ipynb)

## Projekt Struktúra

- `graph.py`: A LangGraph routing logikája.
- `nodes.py`: Az egyes pipeline fázisok implementációja.
- `config.py`: Environment variables kezelése.
- `ingest.py`: PDF feldolgozás és a vektor-adatbázis (vector store) létrehozása.
- `server.py`: Flask alkalmazás a webes eléréshez és az SSE streaminghez.
- `main.py`: A terminál-alapú interfész belépési pontja.
- `pipeline_steps.ipynb`: A pipeline bemutatása.
- `evaluation_notebook.ipynb`: A pipeline kiértékelése.

## Lokális Modell Konfiguráció (Gemma 4)

A rendszert a **Gemma 4** modellel terveztem, `llama.cpp` szerveren keresztül. Ez a modell azért lett kiválasztva, mert egy nagyon friss modell (széria), ami méretéhez képest kiemelkedő teljesítményt nyújt, és könnyebben bevallja, ha nem tudja a választ valamire (köszönhetően a Google új reinforcement learning-jének), ami kritikus egy RAG rendszer esetében. Ezen felül a Gemma modelleknek az egyik legjobb a magyar nyelvi támogatása a méretükhöz képest.

### Modell Specifikáció
- **Ajánlott modellfájl**: `unsloth/gemma-4-E4B-it-IQ4_NL.gguf`
- **Szerver**: [llama.cpp](https://github.com/ggerganov/llama.cpp) (LM Studio is megfelelő)

### Futtatási Követelmények
- **Context Limit**: A szervert legalább **15,000 token** context ablak mérettel kell indítani, hogy biztonságosan kezelje a dokumentumrészleteket és a rendszer-promptokat.
- **Példa indítási parancs**:
  ```bash
  ./llama-server -m gemma-4-E4B-it-IQ4_NL.gguf -c 15360 --port 8080
  ```

### Bottleneckek & Javaslatok

**1. Retrieval Latency és magyar támogatás hiánya**  
A jelenlegi embedding modell (`all-MiniLM-L6-v2`) gyors és kicsi, de kihagyhat finom árnyalatokat komplex szövegeknél, illetve magyarul nem tud. Egy nagyobb modellre való váltás, mint például a `BGE-M3`, javítaná a context recallt és a magyar hiányát is megoldaná, de megnövelné a feldolgozási időt is.

**2. LLM Grading & Inference**  
A lokális Llama.cpp szerver használata dokumentum ellenőrzésre egy bottleneck, mivel nem alkalmas batch inference-re. Éles produkciós környezetben a következőt kellene használni:
- Asynchronous node execution a LangGraph-ban.
- Batch inference-t vLLM-el lehet a legjobban megoldani ha lokális megoldást választunk.

**3. Re-ranking (Cross-Encoder)**  
A re-ranking fázisban használt `cross-encoder/ms-marco-MiniLM-L-6-v2` modell kulcsfontosságú a recall után, mivel a bi-encoder által talált top találatokat sorrendbe rendezi semantic similarity alapján, hogy ne kelljen a lokális modellnek az összes találatot átnéznie, csak a top N-t. Ugyanakkor ez egy extra számítási lépés, ami CPU-n futtatva érezhető késleltetést okozhat több párhuzamos lekérdezés esetén.

**4. Scaling Recommendation**  
Ahhoz hogy a pipeline jobban skálázható legyen, implementálni kellene **Semantic Caching**-et és **Prompt Caching**-et a felesleges számítások elkerülése elkerülése érdekében, illetve a parallelizációt kellene megnövelni, elsősorban vLLM-el.

**5. Proper Chatbot Capability** 
Jelenleg csak 1-1 kérdésre tud válaszolni a chatbot, de egy igazi chatbotnak képesnek kell lennie a beszélgetés kontextusának megőrzésére. Ezt úgy lehetne megoldani, hogy a chatbotnak átadjuk a korábbi üzeneteket is, így képes lesz azokra is hivatkozni.

> Mivel a jelenleg használt modell (Gemma 4 e4b q4) egy nagyon kicsi modell ami könnyebben hibázhat, ezt production-höz érdemes lecserélni egy nagyobbra, legalább egy Gemma 4 26b a4b-re vagy egy Gemma 4 31b-re, a hardver lehetőségektől függően.

> Érdemes megemlíteni, hogy lokális megoldással nagyon drága befektetés egy RAG assisted chatbot, főleg egy nagyobb modellel. Abszolút minimum egy RTX Pro 6000, ami jelenleg 3 400 000 Forint + ÁFA, így ez csak akkor éri meg, ha kiemelten fontos az adatbiztonság.

### Beállítások
A rendszer alapértelmezetten a `http://localhost:8080/v1` címen keresi a lokális Llama.cpp szervert. Ezt a `config.py` fájlban tudod módosítani (a `LOCAL_MODEL_BASE_URL` változóval). Bármilyen módot (Local vagy Mock) a weboldalon egy kapcsolóval, vagy a CLI-ben interaktívan tudsz kiválasztani, így külső konfigurációs fájlra nincs szükség.

## Használat

### Installation

A rendszer futtatásához **Python 3.10+** szükséges (ajánlott: **3.12.11**).

```bash
# Ajánlott: új conda környezet létrehozása
conda create -n pwc_rag python=3.12.11
conda activate pwc_rag

# Dependencyk telepítése
pip install -r requirements.txt
```

### Futtatás
- **Adatbázis építése (egyszeri alkalom)**: `python ingest.py`
- **Web**: `python server.py`
- **CLI**: `python main.py`

## Evaluation
A teljesítmény-metrikák (Faithfulness, Relevancy, Precision, Recall) dokumentációja az `evaluation_notebook.ipynb` fájlban található. A mérések a RAGAS framework segítségével készültek.
