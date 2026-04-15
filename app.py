import gradio as gr
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast

# Load model
model_name = "facebook/mbart-large-50-many-to-many-mmt"

tokenizer = MBart50TokenizerFast.from_pretrained(model_name)
model = MBartForConditionalGeneration.from_pretrained(model_name)

# Language dictionary
LANGUAGES = {
    "English": "en_XX",
    "Tamil": "ta_IN",
    "Hindi": "hi_IN",
    "French": "fr_XX",
    "German": "de_DE",
    "Spanish": "es_XX",
    "Arabic": "ar_AR"
}

def translate(text, src_lang, tgt_lang):
    if not text.strip():
        return "Please enter text"

    tokenizer.src_lang = LANGUAGES[src_lang]

    encoded = tokenizer(text, return_tensors="pt", padding=True, truncation=True)

    generated_tokens = model.generate(
        **encoded,
        forced_bos_token_id=tokenizer.lang_code_to_id[LANGUAGES[tgt_lang]],
        max_length=100,
        num_beams=5,
        early_stopping=True
    )

    return tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)[0]


with gr.Blocks() as app:
    gr.Markdown("# 🌍 Multilingual Translator")
    src = gr.Dropdown(list(LANGUAGES.keys()), value="English", label="Source Language")
    tgt = gr.Dropdown(list(LANGUAGES.keys()), value="Tamil", label="Target Language")

    text_input = gr.Textbox(label="Input Text")
    output = gr.Textbox(label="Translated Text")

    btn = gr.Button("Translate")

    btn.click(fn=translate, inputs=[text_input, src, tgt], outputs=output)
    gr.Markdown("""
    ### 🌐 Supported Languages 🌍
    - English,Tamil, Hindi, French, German, Spanish, Arabic
    ### ⭐ Support
    If you like this project, please give a ⭐ to my repo:  
    👉 https://github.com/Mithun-74/Multilingual-Translator
    ### ⚠️ Note
    - Translation quality may vary depending on sentence complexity and language pair.
    """)
    
app.launch()