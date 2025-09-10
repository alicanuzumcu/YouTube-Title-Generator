## Define State
from typing_extensions import TypedDict, List
from pydantic import BaseModel, Field

class TitleOutput(BaseModel):
    title: str = Field(description="The generated YouTube title")
    word_count: int = Field(description="Number of words in the title")
    clickbait_score: int = Field(description="Clickbait effectiveness score (1-10)")

class State(TypedDict):
    url_id: str
    transcript: List[str]
    title: TitleOutput   # structured output


## LLM
from langchain_ollama import ChatOllama

model = "llama3.1:latest"#"qwen3:4b"
llm = ChatOllama(
    model=model,
    temperature=0.7,
)

## Nodes
from youtube_transcript_api import YouTubeTranscriptApi

def get_transcript(state: State) -> State:
    ytt_api = YouTubeTranscriptApi()
    transcript = ytt_api.fetch(state["url_id"], languages=['en'])
    only_text = [" ".join([snippet.text for snippet in transcript.snippets])]
    return {"transcript": only_text}


from langchain_core.messages import SystemMessage
def model_node(state: State) -> State:
    system_prompt = SystemMessage(content=f"""
You are a professional YouTube title copywriter hired to maximize clicks. 
Your job is to create ONE irresistible, high-converting video title.

STRICT RULES:
- Output only ONE title (no explanations, no lists).
- 6–20 words maximum.
- Must sound natural, not robotic.
- Use curiosity, urgency, shock, or controversy to grab attention.
- Include numbers, statistics, or "power words" when possible.
- Prefer words like: "This", "Why", "How", "Secret", "Never", "Always", 
  "Shocking", "Unbelievable", "Exposed", "Truth", "Hidden", "Crazy".
- Do NOT include hashtags, emojis, or quotation marks around the whole title.
- Imagine this is a viral YouTube video — it should be irresistible to click.

TRANSCRIPT (for context, extract the most intriguing hook from it):
{state["transcript"][-1]}
""")

    # with_structured_output provides structured output
    structured_llm = llm.with_structured_output(TitleOutput)
    result = structured_llm.invoke([system_prompt])

    return {"title": result}


## Define Graph
from langgraph.graph import StateGraph, START, END

builder = StateGraph(State)

builder.add_node("transcript", get_transcript)
builder.add_node("llm", model_node)

builder.add_edge(START, "transcript")
builder.add_edge("transcript", "llm")
builder.add_edge("llm", END)

graph = builder.compile()

## Test it
video_id = "w8HdOHrc3OQ"

initial_state = {
    "url_id": video_id,
    "transcript": [],
    "title": ""
}

response = graph.invoke(initial_state)

print(response["title"].title)
