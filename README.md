# AutoStream Agent

A conversational AI agent that answers product questions and captures leads for AutoStream, a fictional SaaS for automated video editing. Built using LangGraph, LangChain, and Gemini.

## What it does

- Answers pricing and product questions using a local knowledge base (RAG)
- Classifies user intent: greeting, product inquiry, or high intent
- Collects lead info (name, email, platform) when user shows buying intent
- Triggers a lead capture function once all details are gathered

## Run locally

```bash
git clone https://github.com/your-username/autostream-agent.git
cd autostream-agent
python -m venv venv
venv\Scripts\activate   # or source venv/bin/activate
pip install -r requirements.txt
