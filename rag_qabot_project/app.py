"""
app.py
Convenience wrapper to run the pipeline end-to-end or launch Streamlit demo.
Examples:
    python app.py ingest --pdf "AI Engineer - Assignment.pdf" --out chunks.jsonl
    python app.py build --chunks chunks.jsonl --index_dir faiss_index --model openai
    python app.py run --index_dir faiss_index
"""
import click
import os
import subprocess

@click.group()
def cli():
    pass

@cli.command()
@click.option("--pdf", default="AI Engineer - Assignment.pdf")
@click.option("--out", default="chunks.jsonl")
def ingest(pdf, out):
    cmd = f"python ingest.py --pdf \"{pdf}\" --out {out}"
    print(cmd)
    os.system(cmd)

@cli.command()
@click.option("--chunks", default="chunks.jsonl")
@click.option("--index_dir", default="./faiss_index")
@click.option("--model", default="openai")
def build(chunks, index_dir, model):
    cmd = f"python build_index.py --chunks {chunks} --index_dir {index_dir} --model {model}"
    print(cmd)
    os.system(cmd)

@cli.command()
@click.option("--index_dir", default="./faiss_index")
def run(index_dir):
    cmd = f"python qa.py --index_dir {index_dir}"
    print(cmd)
    os.system(cmd)

if __name__ == '__main__':
    cli()