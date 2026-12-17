🤖 Dinesh Mete — AI Portfolio & Resume Assistant

An end-to-end Retrieval-Augmented Generation (RAG) conversational AI agent built and deployed on Databricks using Mosaic AI Agent Framework, Vector Search, MLflow 3, and Databricks Apps (Streamlit).
This assistant allows recruiters, hiring managers, and visitors to interactively explore Dinesh Mete's projects, technical skills, education, and work experience in both English and Hindi.

🏗️ System Architecture

Show Code
Download diagram SVG

✨ Key Features

• Context-Aware RAG Retrieval: Uses Databricks Mosaic AI Vector Search (workspace.personal_files.portfolio_index) to ground answers strictly in verified resume and portfolio data.
• Custom Tool-Calling Agent: Built on MLflow's ResponsesAgent architecture with OpenAI SDK compatibility and streaming support (predict & predict_stream).
• Recruiter-Friendly Persona: Configured to respond naturally in the third person, highlighting key skills and project outcomes with clean formatting.
• Bilingual Support: Automatically detects and responds in the user's preferred language (English or Hindi).
• Automated Evaluation & Governance: Evaluated using mlflow.genai.evaluate() (RelevanceToQuery and Safety LLM judges) and governed via Unity Catalog (workspace.personal_files.portfolio_agent_live).
• Interactive Web Interface: Hosted on Databricks Apps with a custom Streamlit frontend and automatic workspace authentication.

🛠️ Tech Stack

• Platform: Databricks (Unity Catalog, Mosaic AI Model Serving, Databricks Apps)
• LLM: Meta Llama 3.3 70B Instruct (databricks-meta-llama-3-3-70b-instruct)
• Retrieval: Databricks Vector Search (VectorSearchRetrieverTool)
• Agent Framework & Tracking: MLflow (ResponsesAgent), databricks-openai, databricks-agents
• Frontend UI: Streamlit, databricks-sdk

📂 Project Structure

Show Code
Download diagram SVG

🚀 End-to-End Implementation Workflow


1. Data Indexing (Unity Catalog & Vector Search)

• Stored unstructured resume and portfolio documents inside the workspace.personal_files Unity Catalog schema.
• Created a Vector Search index (workspace.personal_files.portfolio_index) to enable semantic retrieval of skills, projects, and experience.

2. Agent Authoring (agent.py)

• Subclassed mlflow.pyfunc.ResponsesAgent to create ToolCallingAgent.
• Integrated VectorSearchRetrieverTool so the LLM dynamically queries the portfolio index before generating responses.
• Engineered a strict SYSTEM_PROMPT enforcing third-person responses, hallucination prevention, and bilingual support.

3. Evaluation & Quality Assurance

• Evaluated agent responses programmatically using MLflow GenAI Scorers (RelevanceToQuery and Safety) with session-level MLflow Tracing.
• Validated model dependencies and input/output schemas in an isolated environment using mlflow.models.predict().

4. Model Registration & Serving

• Logged the agent using MLflow's Models-from-Code paradigm with automatic authentication passthrough for the LLM endpoint and Vector Search index.
• Registered the model to Unity Catalog as workspace.personal_files.portfolio_agent_live and deployed it to a real-time Model Serving endpoint (agents_workspace-personal_files-portfolio_agent_live).

5. Frontend Deployment (Databricks Apps)

• Built a conversational chat interface in app.py using Streamlit and WorkspaceClient() from databricks-sdk.
• Deployed the application on Databricks Apps, connecting directly to the live Model Serving endpoint with seamless OAuth authentication.

💬 Sample Queries

• "What are Dinesh Mete's core technical skills?"
• "Tell me about Dinesh's end-to-end data and AI projects."
• "दिनेश मेटे के मुख्य प्रोजेक्ट्स और स्किल्स क्या हैं?"