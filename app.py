from flask import Flask, render_template, jsonify
import pandas as pd
import numpy as np
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables
load_dotenv()

# Set up the OpenAI client with the Hugging Face router
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/get_data')
def get_data():
    try:
        # Load airline data from your CSV file
        df = pd.read_csv('dataset/Clean_Dataset.csv')

    except FileNotFoundError:
        return jsonify({"error": "Clean_Dataset.csv file not found. Please check the file path."}), 500
    except Exception as e:
        return jsonify({"error": f"An unexpected error occurred: {e}"}), 500

    if df.empty:
        return jsonify({"error": "CSV file is empty or could not be read."}), 500
    
    df["price"] = (100 + 20 * np.random.rand(len(df))).round(2)
    df["route"] = df["source_city"] + " → " + df["airline"]

    top_routes = df["route"].value_counts().head(5).to_dict()
    avg_prices = df.groupby("route")["price"].mean().reset_index()

    # --- HUGGING FACE API INTEGRATION (Working Method) ---
    summary_prompt = f"""
    Analyze these routes and prices:
    {avg_prices.to_string(index=False)}
    Provide a short summary of demand and pricing trends.
    """
    
    try:
        completion = client.chat.completions.create(
            model="moonshotai/Kimi-K2-Instruct:novita",
            messages=[
                {
                    "role": "user",
                    "content": summary_prompt
                }
            ],
        )
        gpt_summary = completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"Hugging Face API error: {e}")
        gpt_summary = "Could not generate a summary due to an API error."

    return jsonify({
        "popular_routes": top_routes,
        "average_prices": {
            "routes": avg_prices["route"].tolist(),
            "prices": avg_prices["price"].tolist()
        },
        "gpt_summary": gpt_summary
    })

if __name__ == '__main__':
    app.run(debug=True)