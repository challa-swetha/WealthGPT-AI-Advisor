import gradio as gr
import google.generativeai as genai
import os

# --- 1. CONFIGURATION ---
# The API key is fetched from the Environment Secrets
API_KEY = os.getenv("GEMINI_API_KEY") 
genai.configure(api_key=API_KEY)

MODEL_NAME = "models/gemini-2.5-flash"

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]

def generate_wealth_report(name, age, income, credit, debt, emp, ct, ex, sv, hm, rk, hr, hl, gl, ms):
    try:
        features = {
            "User": name, "Age": age, "Income": income, "Credit": credit, "Debt": debt,
            "Job": emp, "City": ct, "Expenses": ex, "Savings%": sv, "Housing": hm,
            "Risk": rk, "Horizon": hr, "Health": hl, "Goal": gl, "Marital": ms
        }

        context = "Low Risk: Debt 60%, Equity 30%, Gold 10%. Emergency Fund = 6x expenses."

        prompt = f"""
ACT AS: Elite Investment Architect.
CLIENT PROFILE: {features}
REFERENCE CONTEXT: {context}

TASK:
1. Write a SHORT investment blueprint (max 250 words).
2. INCLUDE a Markdown table EXACTLY in this format:
| Asset Class | Allocation (%) | Monthly Amount (₹) | Instruments |
|------------|----------------|--------------------|-------------|
3. Provide sample instruments as illustrative examples.
4. Follow with 4 bullet-point rationale.
5. End with section: ### 🎓 FAQ (2 short Q&As).
"""

        model = genai.GenerativeModel(MODEL_NAME)
        response = model.generate_content(prompt, stream=True, safety_settings=safety_settings)

        full_text = ""
        for chunk in response:
            if chunk.text:
                full_text += chunk.text
                yield full_text, "", gr.update(visible=True, open=True), gr.update(visible=True)

    except Exception as e:
        yield f"❌ Error: {str(e)}", "", gr.update(visible=False), gr.update(visible=False)

def chat_with_advisor(user_message, history):
    if not user_message:
        return "", history
    
    model = genai.GenerativeModel(MODEL_NAME)
    chat_prompt = f"You are a professional financial advisor. Answer this specific query accurately based on Indian market norms: {user_message}"
    
    response = model.generate_content(chat_prompt)
    
    # FIXED: Using standard tuple format (User, Bot) for compatibility
    history.append((user_message, response.text))
    
    return "", history

# --- UI ---
css = """
.gradio-container { background-color: #f8fafc; font-family: Inter, sans-serif; max-width: 1000px !important; margin: auto; }
.header-div { text-align: center; background: linear-gradient(90deg, #1e3a8a, #3b82f6); color: white; padding: 16px; border-radius: 8px; margin-bottom: 20px; }
.input-panel { background: white; padding: 20px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 20px; }
.output-panel { background: white; padding: 20px; border-radius: 12px; border-top: 5px solid #10b981; margin-bottom: 20px; }
.chat-window { border: 1px solid #e2e8f0; border-radius: 8px; background: #f1f5f9; padding: 15px; margin-top: 20px; }
.footer-text { text-align: center; color: #64748b; margin-top: 16px; }
"""

with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:
    gr.HTML("<div class='header-div'><h2>🏛️ WealthGPT — AI Investment Architect</h2></div>")

    # --- SECTION 1: INPUTS (TOP) ---
    with gr.Column(elem_classes="input-panel"):
        gr.Markdown("### 👤 Financial DNA Profile")
        with gr.Row():
            n = gr.Textbox(label="Full Name")
            a = gr.Slider(18, 80, label="Age", value=25)
            ms = gr.Dropdown(["Single", "Married"], label="Marital Status")
        with gr.Row():
            i = gr.Number(label="Monthly Income (₹)")
            ex = gr.Number(label="Monthly Expenses (₹)")
            d = gr.Number(label="Monthly EMI (₹)")
        with gr.Row():
            c = gr.Slider(300, 900, label="Credit Score", value=750)
            sv = gr.Slider(0, 100, label="Savings Rate (%)", value=20)
            hr = gr.Slider(1, 30, label="Investment Horizon (Years)", value=5)
        with gr.Row():
            e = gr.Dropdown(["Salaried", "Business", "Freelancer"], label="Employment")
            ct = gr.Dropdown(["Tier 1", "Tier 2", "Tier 3"], label="City Tier")
            rk = gr.Dropdown(["Low", "Moderate", "High"], label="Risk Tolerance")
        with gr.Row():
            hm = gr.Radio(["Own", "Rent"], label="Housing")
            hl = gr.Checkbox(label="Health Insurance")
            gl = gr.Textbox(label="Primary Goal", placeholder="e.g. Retirement")
        
        btn = gr.Button("🚀 Generate Blueprint", variant="primary")

    # --- SECTION 2: OUTPUTS (BOTTOM) ---
    with gr.Column(elem_classes="output-panel"):
        gr.Markdown("### 📊 AI Wealth Blueprint")
        out_report = gr.Markdown("Submit the form above to see your personalized plan...")

        with gr.Accordion("🎓 Personalized FAQ", open=False, visible=False) as out_acc:
            out_qa = gr.Markdown()
        
        # --- NEW INTERACTIVE CHAT SECTION (INITIALLY HIDDEN) ---
        with gr.Column(visible=False, elem_classes="chat-window") as chat_area:
            gr.Markdown("### 💬 Live Advisory Chat")
            # FIXED: Removed type="messages" to fix the TypeError
            chatbot = gr.Chatbot(label="Wealth Advisor Chat", height=300)
            with gr.Row():
                user_input = gr.Textbox(show_label=False, placeholder="Ask a follow-up question...", scale=4)
                send_btn = gr.Button("Ask", variant="secondary", scale=1)

    gr.HTML("<div class='footer-text'>“The best time to invest was yesterday. The next best time is now.”</div>")

    # Blueprint Generation Binding
    btn.click(
        fn=generate_wealth_report,
        inputs=[n, a, i, c, d, e, ct, ex, sv, hm, rk, hr, hl, gl, ms],
        outputs=[out_report, out_qa, out_acc, chat_area]
    )

    # Chat Interaction Binding
    send_btn.click(chat_with_advisor, [user_input, chatbot], [user_input, chatbot])
    user_input.submit(chat_with_advisor, [user_input, chatbot], [user_input, chatbot])

if __name__ == "__main__":
    demo.launch()