# Multimodal RAG

A multimodal Retrieval-Augmented Generation (RAG) pipeline for chatting with PDF documents containing **text, tables, and images**.

This project extracts structured content from PDFs, converts it into markdown, creates embeddings, stores them in a vector database, and enables question answering with source-grounded responses.

---

## Overview

Traditional PDF-based RAG pipelines often struggle with:
- mixed layouts
- embedded tables
- images with captions
- preserving context during chunking

DocuVision RAG addresses this by using a **vision-based document parser** and a **content-aware chunking strategy** for different content types.

The pipeline:
1. Accepts a PDF as input
2. Uses **YOLO DocLayNet** to distinguish text, tables, and images
3. Extracts content into **markdown**
4. Applies different chunking strategies for text and tables
5. Generates embeddings
6. Stores vectors in **ChromaDB**
7. Answers user queries using retrieved context and an LLM

---

## Architecture

### Local pipeline
- **Input:** PDF with text, tables, and images
- **Layout detection:** YOLO DocLayNet v8
- **Text extraction:** `pdfplumber`
- **Table to markdown conversion:** LLM-based conversion
- **Image handling:** image/caption extraction using `pdfplumber`
- **Intermediate representation:** markdown file
- **Embedding model:** Titan Embeddings
- **Vector store:** ChromaDB
- **LLM for answer generation:** Llama
- **Application:** chat interface over ingested documents

### Production pipeline
- PDFs are uploaded to **Amazon S3**
- **Amazon SQS** triggers processing
- Multiple **AWS Lambda** functions process documents in parallel
- Cropped images and intermediate artifacts are saved to S3
- Processed chunks/embeddings are stored in the **vector database**

---

## Key Features

- **Multimodal PDF ingestion**
  - Handles text, tables, and images separately
- **Layout-aware parsing**
  - Uses document layout detection before extraction
- **Markdown-based intermediate format**
  - Easier debugging, inspection, and chunking
- **Table-aware chunking**
  - Keeps one table per chunk to preserve structure
- **Text-aware chunking**
  - Splits text based on token/character limits
- **Scalable production design**
  - AWS-based asynchronous ingestion pipeline
- **Source-grounded chat**
  - Final answers are generated from retrieved chunks

---

## Problem Statement

Most standard RAG systems work well for plain text, but PDFs are often complex documents with:
- multi-column layouts
- embedded tables
- images and captions
- mixed reading order

Naive extraction can break structure and hurt retrieval quality.

This project improves document understanding by:
- detecting layout regions first
- extracting each content type differently
- chunking tables atomically
- preserving document semantics before embedding

---

## System Design

### 1. Document Ingestion
Input PDF is downloaded locally or received through the cloud pipeline.

### 2. Layout Detection
**YOLO DocLayNet v8** identifies regions such as:
- text
- table
- image

This allows the system to route each block to the right extraction logic.

### 3. Content Extraction
#### Text
- Extracted using `pdfplumber`
- Added to markdown

#### Tables
- Extracted and converted into markdown
- LLM helps preserve structure during conversion

#### Images
- Captions can be extracted if present
- Images may be saved locally/S3 for future use

### 4. Markdown Generation
All extracted components are assembled into a markdown document that serves as the canonical intermediate representation.

### 5. Chunking Strategy
#### Text chunking
- Text is split into chunks based on size/token limit

#### Table chunking
- One table is preserved as one chunk
- Avoids breaking structured content across chunks

This hybrid strategy improves downstream retrieval quality.

### 6. Embedding Creation
Chunks are embedded using **Titan Embeddings**.

### 7. Vector Storage
Embeddings and metadata are stored in **ChromaDB**.

### 8. Retrieval + Generation
When a user asks a question:
- the query is embedded
- relevant chunks are retrieved from ChromaDB
- **Llama** generates the final answer using retrieved context and sources

---

## Tech Stack

### Core
- Python
- Markdown
- ChromaDB

### Document Processing
- YOLO DocLayNet v8
- pdfplumber

### LLM / Embeddings
- Meta Llama
- Titan Embeddings

---
