\# LexAgent AI — Agentic RAG Legal Research Assistant



An autonomous legal research agent that searches, evaluates and self-corrects over 190 real US Supreme Court oral argument transcripts.



\## Live Demo

\[LexAgent AI](https://your-streamlit-url-here)



\## What Makes This Different

| Feature | Basic RAG | LexAgent AI (Agentic RAG) |

|---|---|---|

| Search strategy | Fixed single search | Dynamic multi-step search |

| Self correction | No | Yes — re-searches if answer is weak |

| Query refinement | No | Yes — rewrites query automatically |

| Answer quality | Good | Significantly better |



\## How It Works

1\. User asks a legal question

2\. Agent searches 13,939 chunks from Supreme Court transcripts

3\. Agent scores its own answer from 1-10

4\. If score is below threshold — agent rewrites the query and searches again

5\. Process repeats until answer quality is satisfied or max iterations reached

6\. Returns final answer with case citations and search history



\## Dataset

190 US Supreme Court oral argument transcripts covering cases from 2017-2021 including Second Amendment, abortion, immigration, voting rights and more.



\## Tech Stack

| Component | Technology |

|---|---|

| LLM | Llama 3.3 70B via Groq API |

| Framework | LangChain |

| Embeddings | HuggingFace all-MiniLM-L6-v2 |

| Vector Store | FAISS |

| UI | Streamlit |

| Data Source | US Supreme Court Oral Arguments 2017-2021 |



\## Run Locally

```bash

git clone https://github.com/taniajasrotia401/lexagent-ai.git

cd lexagent-ai

pip install -r requirements.txt

streamlit run app.py

```



\## Environment Variables

```

GROQ\_API\_KEY=your\_groq\_api\_key\_here

```



\## Example Questions

\- "What arguments were made about Second Amendment gun rights?"

\- "What did justices say about abortion and privacy rights?"

\- "What arguments were made about immigration and due process?"

\- "What did justices say about voting rights?"



\## Author

Tania Jasrotia — Data Science enthusiast | Built Agentic RAG systems using LangChain, FAISS and Llama 3 | Open to Data Science and AI roles

