
import os
import gradio as gr
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from duckduckgo_search import DDGS

GROQ_API_KEY = "your_groq_api_key_here"  # 👈 Replace before sharing

llm = ChatGroq(
    groq_api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile"
)

def search_company(company_name):
    results = []
    queries = [
        f"{company_name} company recent news 2025",
        f"{company_name} funding product launch",
        f"{company_name} CEO challenges problems",
    ]
    with DDGS() as ddgs:
        for query in queries:
            try:
                search_results = list(ddgs.text(query, max_results=2))
                for r in search_results:
                    results.append(f"• {r['title']}: {r['body'][:200]}")
            except:
                pass
    return "\n".join(results[:6]) if results else "No results found"

def research_agent(company_name):
    raw_data = search_company(company_name)
    prompt = PromptTemplate(
        input_variables=["company", "data"],
        template="""
        You are an expert business research analyst.
        Company: {company}
        Raw Research Data: {data}
        Create a profile:
        COMPANY_NAME: [name]
        INDUSTRY: [industry]
        WHAT_THEY_DO: [2 sentences]
        RECENT_NEWS: [latest development]
        KEY_PAIN_POINTS: [2-3 problems]
        TECH_STACK: [technologies]
        COMPANY_SIZE: [size]
        OPPORTUNITY: [why they need AI]
        """
    )
    chain = prompt | llm
    return chain.invoke({"company": company_name, "data": raw_data}).content

def profile_builder_agent(company_name, research_data):
    prompt = PromptTemplate(
        input_variables=["company", "research"],
        template="""
        You are a senior sales strategist.
        Company: {company}
        Research: {research}
        Return:
        PROSPECT_SCORE: [score out of 100]
        DECISION_MAKER_TITLE: [who to contact]
        BEST_ANGLE: [strongest reason to reach out]
        THEIR_BIGGEST_PROBLEM: [#1 problem AI solves]
        COMPETITOR_INSIGHT: [competitors]
        TIMING: [why reach out now]
        TALKING_POINTS: [3 bullet points]
        """
    )
    chain = prompt | llm
    return chain.invoke({"company": company_name, "research": research_data}).content

def outreach_agent(company_name, research_data, prospect_card):
    prompt = PromptTemplate(
        input_variables=["company", "research", "prospect"],
        template="""
        You are an expert cold email copywriter.
        Company: {company}
        Research: {research}
        Prospect Card: {prospect}
        Rules:
        - Maximum 150 words
        - First line references something SPECIFIC about company
        - Do NOT start with "I hope this email finds you well"
        - Mention ONE specific pain point
        - End with soft call to action
        - Sign off as: Devanshi Raj | AI Engineer
        Write ONLY the email body.
        """
    )
    chain = prompt | llm
    return chain.invoke({
        "company": company_name,
        "research": research_data,
        "prospect": prospect_card
    }).content

def run_prospecting_agent(company_name):
    research = research_agent(company_name)
    prospect_card = profile_builder_agent(company_name, research)
    email = outreach_agent(company_name, research, prospect_card)
    return research, prospect_card, email

def prospect_company(company_name):
    if not company_name.strip():
        return "Please enter a company name!", "", ""
    try:
        return run_prospecting_agent(company_name)
    except Exception as e:
        return f"Error: {str(e)}", "", ""
