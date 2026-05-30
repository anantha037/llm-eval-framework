import gradio as gr
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from providers.groq_provider import GroqProvider
from evaluators.rouge_evaluator import RougeEvaluator
from evaluators.bertscore_evaluator import BertScoreEvaluator
from evaluators.custom_evaluator import CustomEvaluator

# Instantiate globally for efficiency
provider = GroqProvider()
rouge = RougeEvaluator()
bertscore = BertScoreEvaluator()
custom = CustomEvaluator()

def run_comparison(question: str, reference: str):
    if not question or not question.strip():
        raise gr.Error("Please enter a question")
        
    reference = reference.strip() if reference else ""
    
    outputs = []
    
    try:
        provider_res = provider.query_all(question)
        
        summary_rows = []
        best_model = None
        best_score = -1.0
        
        # We need exactly 3 sets of outputs, padding if some models fail entirely
        model_results = {}
        for p in provider_res:
            m = p["model"]
            resp = p["response"]
            
            r_res = {"rouge1_f1": 0.0, "rouge2_f1": 0.0, "rougeL_f1": 0.0}
            b_res = {"bertscore_f1": 0.0}
            c_res = {"accuracy": 0.0, "completeness": 0.0, "clarity": 0.0, "overall_score": 0.0}
            
            if reference:
                try:
                    r_res = rouge.evaluate(resp, reference)
                    b_res = bertscore.evaluate(resp, reference)
                except Exception as e:
                    pass
                    
            try:
                c_res = custom.evaluate(question, reference if reference else resp, resp)
            except Exception as e:
                pass
                
            overall = float(c_res.get("overall_score", 0.0))
            
            if overall > best_score:
                best_score = overall
                best_model = m
            elif overall == best_score and best_score > 0:
                best_model = "Tie"
                
            metrics_list = []
            if reference:
                metrics_list.append(["ROUGE-1", round(r_res["rouge1_f1"], 3)])
                metrics_list.append(["ROUGE-L", round(r_res["rougeL_f1"], 3)])
                metrics_list.append(["BERTScore", round(b_res["bertscore_f1"], 3)])
                
            metrics_list.extend([
                ["Accuracy", round(c_res["accuracy"], 3)],
                ["Clarity", round(c_res["clarity"], 3)],
                ["Completeness", round(c_res["completeness"], 3)],
                ["Overall", round(overall, 3)]
            ])
            
            df_scores = pd.DataFrame(metrics_list, columns=["Metric", "Score"])
            model_results[m] = (resp, df_scores)
            
            summary_rows.append([
                m, 
                round(r_res["rouge1_f1"], 3) if reference else None,
                round(r_res["rougeL_f1"], 3) if reference else None,
                round(b_res["bertscore_f1"], 3) if reference else None,
                round(c_res["accuracy"], 3),
                round(c_res["clarity"], 3),
                round(c_res["completeness"], 3),
                round(overall, 3)
            ])
            
        # Format outputs in exactly the order of GROQ_MODELS
        for expected_m in config.GROQ_MODELS:
            if expected_m in model_results:
                outputs.extend(model_results[expected_m])
            else:
                outputs.extend(["Error fetching response", pd.DataFrame(columns=["Metric", "Score"])])
                
        summary_df = pd.DataFrame(summary_rows, columns=["Model", "ROUGE-1", "ROUGE-L", "BERTScore", "Accuracy", "Clarity", "Completeness", "Overall"])
        
        winner_md = ""
        if best_model == "Tie":
            winner_md = "🤝 Tie between models"
        elif best_model:
            winner_md = f"🏆 Winner: **{best_model}** with overall score {best_score:.3f}"
        else:
            winner_md = "No clear winner."
            
        return tuple(outputs + [summary_df, winner_md])
        
    except Exception as e:
        # Fallback if entire pipeline fails
        err = f"Error occurred: {str(e)}"
        empty_df = pd.DataFrame(columns=["Metric", "Score"])
        return err, empty_df, err, empty_df, err, empty_df, pd.DataFrame(), err

with gr.Blocks(title="LLM Eval Dashboard") as demo:
    gr.Markdown("# LLM Observability & Evaluation Framework")
    gr.Markdown("Compare LLaMA, Mistral, and Qwen responses side-by-side with automated quality scoring")
    
    with gr.Row():
        with gr.Column():
            question_input = gr.Textbox(label="Your Question", placeholder="Ask anything about AI, software engineering, or machine learning...", lines=3)
            reference_input = gr.Textbox(label="Reference Answer (optional)", placeholder="Provide a reference answer to enable ROUGE and accuracy scoring. Leave blank to skip.", lines=3)
            run_btn = gr.Button("Run Comparison", variant="primary")
            
    with gr.Row():
        out_components = []
        for i, model_name in enumerate(config.GROQ_MODELS):
            with gr.Column():
                gr.Markdown(f"### {model_name}")
                resp_box = gr.Textbox(label="Response", lines=8, interactive=False)
                score_df = gr.DataFrame(headers=["Metric", "Score"])
                out_components.extend([resp_box, score_df])
                
    gr.Markdown("### Summary")
    summary_df = gr.DataFrame(headers=["Model", "ROUGE-1", "ROUGE-L", "BERTScore", "Accuracy", "Clarity", "Completeness", "Overall"])
    winner_md = gr.Markdown("")
    
    out_components.extend([summary_df, winner_md])
    
    run_btn.click(
        fn=run_comparison,
        inputs=[question_input, reference_input],
        outputs=out_components
    )
    
    gr.Examples(
        examples=[
            ["What is the difference between RAG and fine-tuning an LLM?", ""],
            ["Explain the attention mechanism in transformers", ""],
            ["What are the trade-offs between SQL and NoSQL databases?", ""],
            ["How does gradient descent work in neural networks?", ""],
            ["What is Docker and why is it used in ML deployments?", ""]
        ],
        inputs=[question_input, reference_input]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, show_api=True)
