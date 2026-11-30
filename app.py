import os

import streamlit as st
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from openai import OpenAI

load_dotenv()

LOCAL_MODELS = ["llama3.2:1b", "qwen2.5:1.5b"]
CLOUD_PRESETS = {
    "Groq (Free tier available)": {
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.1-8b-instant",
        "suggested_models": ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"],
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "suggested_models": ["gpt-4o-mini", "gpt-4o"],
    },
    "Google Gemini (OpenAI endpoint)": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "default_model": "gemini-2.0-flash",
        "suggested_models": ["gemini-2.0-flash", "gemini-2.5-flash"],
    },
    "Custom OpenAI-Compatible": {
        "base_url": "",
        "default_model": "",
        "suggested_models": [],
    },
}


def get_setting(key: str, default: str = "") -> str:
    """Read a setting from environment variables first, then Streamlit secrets."""
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(key)
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return default


@st.cache_data(ttl=120, show_spinner=False)
def fetch_cloud_models(api_key: str, base_url: str) -> list[str]:
    """Query the OpenAI-compatible /models endpoint for accessible models."""
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return sorted(m.id for m in client.models.list().data if getattr(m, "id", None))


def build_llm(
    provider: str,
    model_name: str,
    temperature: float,
    base_url: str,
    api_key: str = "",
):
    """Instantiate the selected LangChain chat model."""
    if provider == "Ollama (Local / Remote)":
        return ChatOllama(model=model_name, temperature=temperature, base_url=base_url)
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        api_key=api_key,
        base_url=base_url or None,
    )


def update_summary(existing_summary: str, user_text: str, ai_text: str, llm) -> str:
    """Update the progressive conversation summary buffer after a turn."""
    prompt = (
        "Progressively summarize the conversation by incorporating the new exchange "
        "into the existing summary concisely.\n\n"
        f"Existing summary:\n{existing_summary or 'None yet.'}\n\n"
        f"New exchange:\nUser: {user_text}\nAssistant: {ai_text}\n\n"
        "Updated concise summary:"
    )
    return llm.invoke(prompt).content.strip()


st.set_page_config(page_title="ChatGPT Clone with Summary", page_icon=":robot_face:")
st.header("ChatGPT Clone with Conversation Summary")
st.caption("Maintains a rolling summary of the chat alongside live message history.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "summary_buffer" not in st.session_state:
    st.session_state.summary_buffer = ""

default_provider = get_setting("LLM_PROVIDER", "Ollama (Local / Remote)")
provider_options = ["Ollama (Local / Remote)", "Cloud API (OpenAI-Compatible)"]
provider_index = (
    provider_options.index(default_provider)
    if default_provider in provider_options
    else 0
)

with st.sidebar:
    st.subheader("Model Settings")
    provider = st.radio("Provider", provider_options, index=provider_index)
    api_key = ""
    if provider == "Ollama (Local / Remote)":
        default_model = get_setting("OLLAMA_MODEL", "llama3.2:1b")
        idx = LOCAL_MODELS.index(default_model) if default_model in LOCAL_MODELS else 0
        selected_model = st.selectbox("Ollama Model", LOCAL_MODELS, index=idx)
        custom_model = st.text_input("Or custom Ollama model", value="")
        model_name = custom_model.strip() or selected_model
        base_url = st.text_input(
            "Ollama Base URL",
            value=get_setting("OLLAMA_BASE_URL", "http://localhost:11434"),
        )
    else:
        preset_name = st.selectbox("Cloud Provider Preset", list(CLOUD_PRESETS.keys()))
        preset = CLOUD_PRESETS[preset_name]
        base_url = st.text_input(
            "API Base URL",
            value=get_setting("OPENAI_BASE_URL", "") or preset["base_url"],
            key=f"base_url_{preset_name}",
        )
        api_key = st.text_input(
            "API Key",
            value=get_setting("OPENAI_API_KEY", ""),
            type="password",
        )
        available_models = list(preset["suggested_models"])
        if api_key.strip():
            try:
                live = fetch_cloud_models(api_key.strip(), base_url.strip())
                if live:
                    available_models = live
            except Exception:
                pass
        default_cloud = get_setting("CLOUD_MODEL", "") or preset["default_model"]
        if available_models:
            idx = available_models.index(default_cloud) if default_cloud in available_models else 0
            selected_cloud = st.selectbox("Model", available_models, index=idx, key=f"sel_{preset_name}")
            custom_cloud = st.text_input("Or custom model ID", value="", key=f"cust_{preset_name}")
            model_name = custom_cloud.strip() or selected_cloud
        else:
            model_name = st.text_input("Model Name", value=default_cloud, key=f"mod_{preset_name}")

    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)

    st.divider()
    if st.button("Summarise the conversation"):
        if st.session_state.summary_buffer:
            st.info(st.session_state.summary_buffer)
        else:
            st.info("No conversation yet—send a message first.")
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.session_state.summary_buffer = ""
        st.rerun()

for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.write(msg.content)

user_input = st.chat_input("Your question goes here...")
if user_input:
    if provider != "Ollama (Local / Remote)" and not api_key.strip():
        st.warning("Please enter an API key in the sidebar or Secrets.")
    else:
        with st.chat_message("user"):
            st.write(user_input)
        try:
            llm = build_llm(
                provider=provider,
                model_name=model_name.strip(),
                temperature=temperature,
                base_url=base_url.strip(),
                api_key=api_key.strip(),
            )
            system_content = "You are a helpful assistant."
            if st.session_state.summary_buffer:
                system_content += f"\n\nSummary of conversation so far:\n{st.session_state.summary_buffer}"

            recent_turns = st.session_state.messages[-6:]
            prompt_messages = [
                SystemMessage(content=system_content),
                *recent_turns,
                HumanMessage(content=user_input),
            ]
            with st.chat_message("assistant"):
                with st.spinner(f"Thinking ({model_name})..."):
                    reply = llm.invoke(prompt_messages).content
                st.write(reply)

            st.session_state.messages.append(HumanMessage(content=user_input))
            st.session_state.messages.append(AIMessage(content=reply))
            st.session_state.summary_buffer = update_summary(
                st.session_state.summary_buffer, user_input, reply, llm
            )
        except Exception as exc:
            st.error(f"Request failed ({model_name}): {exc}")
