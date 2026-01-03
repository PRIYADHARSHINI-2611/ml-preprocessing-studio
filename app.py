from flask import Flask, render_template, request, redirect, url_for, send_file
import pandas as pd
import numpy as np
import os
import time
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, Normalizer, Binarizer
import matplotlib.pyplot as plt
import seaborn as sns

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
PROCESSED_FOLDER = "processed"
STATIC_FOLDER = "static"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

# Recommend scaler based on skew and range
def recommend_scaler(series):
    if series.skew() > 1 or series.kurt() > 3:
        return "RobustScaler"
    elif series.max() - series.min() > 100:
        return "MinMaxScaler"
    else:
        return "StandardScaler"

# Home page: upload CSV
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            return render_template("index.html", error="⚠ Please upload a CSV file!")
        file_path = os.path.join(UPLOAD_FOLDER, "current.csv")
        file.save(file_path)
        return redirect(url_for("columns"))
    return render_template("index.html")

# Column selection and preprocessing
@app.route("/columns", methods=["GET", "POST"])
def columns():
    uploaded_file_path = os.path.join(UPLOAD_FOLDER, "current.csv")
    if not os.path.exists(uploaded_file_path):
        return redirect(url_for("index"))

    df = pd.read_csv(uploaded_file_path)
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
    recommended = None
    success = False
    plot_file = None
    processing_time = None

    if request.method == "POST":
        column = request.form.get("column")
        method = request.form.get("method")
        if column not in df.columns:
            return render_template("columns.html", columns=numeric_columns, error="⚠ Invalid column selected")

        start_time = time.time()

        # Chunk processing for large CSV
        chunk_size = 100000
        processed_chunks = []

        for chunk in pd.read_csv(uploaded_file_path, chunksize=chunk_size):
            data = chunk[[column]].dropna()
            if method == "StandardScaler":
                chunk[column] = StandardScaler().fit_transform(data)
            elif method == "MinMaxScaler":
                chunk[column] = MinMaxScaler().fit_transform(data)
            elif method == "RobustScaler":
                chunk[column] = RobustScaler().fit_transform(data)
            elif method == "Normalization":
                chunk[column] = Normalizer().fit_transform(data)
            elif method == "Binarization":
                chunk[column] = Binarizer(threshold=data[column].mean()).fit_transform(data)
            processed_chunks.append(chunk)

        df_processed = pd.concat(processed_chunks)
        processed_path = os.path.join(PROCESSED_FOLDER, "processed.csv")
        df_processed.to_csv(processed_path, index=False)

        end_time = time.time()
        processing_time = round(end_time - start_time, 2)

        # Sample for visualization
        sample_df = df_processed[column].sample(min(5000, len(df_processed)))

        # Plot
        plot_file = "plot.png"
        plt.figure(figsize=(8,4))
        sns.histplot(sample_df, kde=True, color="white")
        plt.title(f"{method} Applied on {column}", color="white")
        plt.xlabel(column, color="white")
        plt.ylabel("Count", color="white")
        plt.gca().tick_params(colors="white")
        plt.gcf().patch.set_facecolor("black")
        plt.savefig(os.path.join(STATIC_FOLDER, plot_file), facecolor='black')
        plt.close()

        recommended = recommend_scaler(df_processed[column])
        success = True

    return render_template(
        "columns.html",
        columns=numeric_columns,
        recommended=recommended,
        success=success,
        plot=plot_file,
        processing_time=processing_time
    )

# Download processed CSV
@app.route("/download")
def download():
    processed_file = os.path.join(PROCESSED_FOLDER, "processed.csv")
    if os.path.exists(processed_file):
        return send_file(processed_file, as_attachment=True)
    return "⚠ No processed file available."

if __name__ == "__main__":
    app.run(debug=True)
