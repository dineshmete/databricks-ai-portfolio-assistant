import streamlit as st
from databricks.sdk import WorkspaceClient

# Set page title and icon
st.set_page_config(page_title="Dinesh Mete - Portfolio AI Assistant", page_icon="🤖")
st.title("🤖 Portfolio & Resume AI Assistant")
st.caption("Ask me anything about my projects, skills, and experience!")

# Automatically authenticates inside Databricks Apps (without any token)
w = WorkspaceClient()
ENDPOINT_NAME = "agents_workspace-personal_files-portfolio_agent_live"

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages on the screen
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle user input and generate response
if prompt := st.chat_input("What are Dinesh's key skills?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching portfolio data..."):
            try:
                response = w.api_client.do(
                    "POST",
                    f"/serving-endpoints/{ENDPOINT_NAME}/invocations",
                    body={"input": st.session_state.messages}
                )
                reply = ""
                for item in response.get("output", []):
                    if item.get("type") == "message" and item.get("role") == "assistant":
                        for block in item.get("content", []):
                            if block.get("type") == "output_text":
                                reply += block.get("text", "")
                reply = reply or "Sorry, no answer could be found"
                st.markdown(reply)
                st.session_state.messages.append({"role": "assistant", "content": reply})
            except Exception as e:
                st.error(f"Error: {e}")
