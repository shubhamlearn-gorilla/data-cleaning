import os
import shutil
import hashlib
from collections import defaultdict
import pandas as pd
import fitz  # PyMuPDF
import logging
import multiprocessing as mp
from functools import partial
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import argparse
from pdf2image import convert_from_path
import pytesseract
import tempfile

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler('duplicate_finder.log', encoding='utf-8'), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

def parse_page_ranges(page_ranges_str):
    """Parse page ranges from command-line argument (e.g., '1-25,30-30')."""
    page_ranges = []
    try:
        for range_str in page_ranges_str.split(','):
            start, end = map(int, range_str.split('-'))
            if start <= 0 or end < start:
                raise ValueError(f"Invalid page range: {range_str}")
            page_ranges.append((start, end))
        return page_ranges
    except Exception as e:
        logger.error(f"Error parsing page ranges '{page_ranges_str}': {e}")
        return [(1, 25)]  # Default to pages 1-25

def extract_text(pdf_path, page_ranges=[(1, 25)], min_text_length=50, ocr_lang='hin'):
    """Extract text from specified page ranges and last 10 pages of a PDF using PyMuPDF, with OCR fallback."""
    logger.info(f"Extracting text from {pdf_path}")
    temp_dir = None
    try:
        # First attempt: Extract text using PyMuPDF
        text = ""
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        logger.info(f"Total pages in {pdf_path}: {total_pages}")
        
        # Add last 10 pages if possible
        if total_pages >= 10:
            last_ten = (total_pages - 9, total_pages)
            if last_ten not in page_ranges:
                page_ranges = page_ranges + [last_ten]
        elif total_pages > 0:
            page_ranges = page_ranges + [(1, total_pages)]
        
        # Log the pages being processed
        logger.info(f"Processing pages: {', '.join(f'{start}-{end}' for start, end in page_ranges)}")
        
        for start_page, end_page in page_ranges:
            # Adjust page numbers (PyMuPDF uses 0-based indexing)
            start_page = min(start_page, total_pages) - 1
            end_page = min(end_page, total_pages) - 1
            if start_page > end_page or start_page < 0:
                logger.warning(f"Invalid page range {start_page+1}-{end_page+1} for {pdf_path}, skipping")
                continue
            for page_num in range(start_page, end_page + 1):
                page = doc.load_page(page_num)
                page_text = page.get_text("text")
                if page_text.strip():
                    text += page_text + "\n"
                else:
                    logger.warning(f"No text extracted for page {page_num+1} of {pdf_path}")
        
        doc.close()
        text = text.strip()
        text_sufficient = len(text) >= min_text_length
        
        # Fallback to OCR if insufficient text
        if not text_sufficient:
            logger.info(f"Insufficient text from PyMuPDF for {pdf_path}, attempting OCR with lang={ocr_lang}")
            temp_dir = tempfile.mkdtemp()
            text = ""
            for start_page, end_page in page_ranges:
                try:
                    images = convert_from_path(pdf_path, first_page=start_page, last_page=end_page, output_folder=temp_dir)
                    if not images:
                        logger.warning(f"No images generated for pages {start_page} to {end_page} of {pdf_path}")
                        continue
                    for i, image in enumerate(images, start=start_page):
                        temp_image_path = os.path.join(temp_dir, f"page_{i}.png")
                        image.save(temp_image_path, 'PNG')
                        page_text = pytesseract.image_to_string(image, lang=ocr_lang)
                        image.close()
                        if page_text.strip():
                            text += page_text + "\n"
                        else:
                            logger.warning(f"No text extracted by Tesseract for page {i} of {pdf_path}")
                except Exception as e:
                    logger.error(f"OCR error for pages {start_page}-{end_page} of {pdf_path}: {e}")
            text = text.strip()
            text_sufficient = len(text) >= min_text_length
        
        if not text_sufficient:
            logger.warning(f"Text extracted from {pdf_path} is too short ({len(text)} chars) or empty")
        else:
            logger.info(f"Text extraction completed for {pdf_path}")
        return text, text_sufficient
    
    except Exception as e:
        logger.error(f"Error processing {pdf_path}: {e}")
        return "", False
    finally:
        if temp_dir and os.path.exists(temp_dir):
            for attempt in range(3):
                try:
                    shutil.rmtree(temp_dir)
                    logger.debug(f"Cleaned up temporary directory {temp_dir}")
                    break
                except PermissionError as e:
                    logger.warning(f"Failed to clean up {temp_dir}: {e}. Retrying in 1 second...")
                    time.sleep(1)
                except Exception as e:
                    logger.error(f"Error cleaning up {temp_dir}: {e}")
                    break

def get_file_hash(content):
    """Generate an MD5 hash of the content for exact comparison."""
    logger.debug("Generating hash for content")
    return hashlib.md5(content.encode('utf-8', errors='ignore')).hexdigest()

def find_duplicates(directory, num_processes=mp.cpu_count(), similarity_threshold=0.8, min_text_length=50, page_ranges=[(1, 25)], ocr_lang='hin'):
    """Find exact and near-duplicate texts using TF-IDF and cosine similarity."""
    logger.info(f"Scanning {directory} for duplicates using {num_processes} processes")
    pdf_hashes = defaultdict(list)  # Exact text duplicates
    pdf_texts = {}  # Store extracted texts
    similar_text_groups = []  # Near-duplicate text groups
    
    if not os.path.isdir(directory):
        logger.error(f"Directory {directory} does not exist")
        return pdf_hashes, pdf_texts, similar_text_groups
    
    # Collect PDF files
    file_paths = [os.path.join(root, file) for root, _, files in os.walk(directory) for file in files if file.lower().endswith('.pdf')]
    if not file_paths:
        logger.warning(f"No PDF files found in {directory}")
        return pdf_hashes, pdf_texts, similar_text_groups
    
    logger.info(f"Found {len(file_paths)} PDF files to process")
    
    # Extract text using multiprocessing
    with mp.Pool(processes=num_processes) as pool:
        results = pool.map(partial(extract_text, page_ranges=page_ranges, min_text_length=min_text_length, ocr_lang=ocr_lang), file_paths)
    
    # Process text extraction results
    valid_texts = []
    valid_file_paths = []
    for file_path, (text, text_sufficient) in zip(file_paths, results):
        pdf_texts[file_path] = text
        if text_sufficient:
            file_hash = get_file_hash(text)
            pdf_hashes[file_hash].append(file_path)
            valid_texts.append(text)
            valid_file_paths.append(file_path)
            logger.info(f"Processed {file_path} with sufficient text, hash: {file_hash[:8]}...")
        else:
            logger.warning(f"Insufficient text extracted from {file_path}")
    
    # TF-IDF and cosine similarity for near-duplicate detection
    if len(valid_texts) > 1:
        logger.info("Starting TF-IDF and cosine similarity for near-duplicate detection")
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(valid_texts)
        cosine_similarities = cosine_similarity(tfidf_matrix)
        
        processed = set()
        for i, file_path in enumerate(valid_file_paths):
            if file_path in processed:
                continue
            group = [file_path]
            similarities = []
            for j, other_path in enumerate(valid_file_paths):
                if i != j and other_path not in processed:
                    similarity = cosine_similarities[i][j] * 100  # Convert to percentage
                    if similarity >= similarity_threshold * 100:
                        group.append(other_path)
                        similarities.append(similarity)
                        processed.add(other_path)
            if len(group) > 1:
                min_similarity = min(similarities) if similarities else similarity_threshold * 100
                similar_text_groups.append((group, min_similarity))
                logger.info(f"Found similar text group: {', '.join(os.path.basename(f) for f in group)} (Min Similarity: {min_similarity:.2f}%)")
            processed.add(file_path)
    
    logger.info(f"Found {len(pdf_hashes)} exact text groups, {len(similar_text_groups)} similar text groups")
    return pdf_hashes, pdf_texts, similar_text_groups

def move_duplicates_to_folder(exact_groups, similar_text_groups, root_dir):
    """Copy exact Dot and similar text duplicate groups to separate subfolders in master-report."""
    master_report_dir = os.path.join(root_dir, 'master-report')
    logger.info(f"Creating subfolders for duplicate groups in {master_report_dir}")
    
    os.makedirs(master_report_dir, exist_ok=True)
    
    # Copy exact text duplicate groups
    for i, file_paths in enumerate(exact_groups, 1):
        if len(file_paths) > 1:
            duplicates_dir = os.path.join(master_report_dir, f'exact_text_group_{i}')
            os.makedirs(duplicates_dir, exist_ok=True)
            logger.info(f"Created subfolder {duplicates_dir} for exact text duplicates")
            for file_path in file_paths:
                dest_path = os.path.join(duplicates_dir, os.path.basename(file_path))
                if os.path.exists(dest_path):
                    base, ext = os.path.splitext(dest_path)
                    j = 1
                    while os.path.exists(f"{base}_{j}{ext}"):
                        j += 1
                    dest_path = f"{base}_{j}{ext}"
                try:
                    shutil.copy2(file_path, dest_path)
                    logger.info(f"Copied {file_path} to {dest_path}")
                except Exception as e:
                    logger.error(f"Error copying {file_path}: {e}")
    
    # Copy similar text duplicate groups
    for i, (file_paths, similarity) in enumerate(similar_text_groups, 1):
        if len(file_paths) > 1:
            duplicates_dir = os.path.join(master_report_dir, f'similar_text_group_{i}_similarity_{similarity:.2f}')
            os.makedirs(duplicates_dir, exist_ok=True)
            logger.info(f"Created subfolder {duplicates_dir} for similar text duplicates (Similarity: {similarity:.2f}%)")
            for file_path in file_paths:
                dest_path = os.path.join(duplicates_dir, os.path.basename(file_path))
                if os.path.exists(dest_path):
                    base, ext = os.path.splitext(dest_path)
                    j = 1
                    while os.path.exists(f"{base}_{j}{ext}"):
                        j += 1
                    dest_path = f"{base}_{j}{ext}"
                try:
                    shutil.copy2(file_path, dest_path)
                    logger.info(f"Copied {file_path} to {dest_path}")
                except Exception as e:
                    logger.error(f"Error copying {file_path}: {e}")

def create_report(exact_groups, similar_text_groups, root_dir, similarity_threshold, page_ranges):
    """Create CSV reports for exact and similar text duplicates and a text summary."""
    master_report_dir = os.path.join(root_dir, 'master-report')
    os.makedirs(master_report_dir, exist_ok=True)
    exact_file = os.path.join(master_report_dir, 'exact_text_duplicates.csv')
    similar_text_file = os.path.join(master_report_dir, 'similar_text_duplicates.csv')
    non_exact_similar_file = os.path.join(master_report_dir, 'non_exact_similar_text_duplicates.csv')
    txt_file = os.path.join(master_report_dir, 'duplicate_summary.txt')
    
    logger.info(f"Generating reports in {master_report_dir}")
    
    # Exact text duplicates CSV
    exact_data = [{"Group ID": f"Exact Text Group {i}", "Files": ", ".join(os.path.basename(f) for f in file_paths)} 
                  for i, file_paths in enumerate(exact_groups, 1) if len(file_paths) > 1]
    df_exact = pd.DataFrame(exact_data) if exact_data else pd.DataFrame(columns=["Group ID", "Files"])
    try:
        df_exact.to_csv(exact_file, index=False, encoding='utf-8')
        logger.info(f"Exact text duplicates report saved to {exact_file} with {len(df_exact)} rows")
    except Exception as e:
        logger.error(f"Error saving exact text duplicates to {exact_file}: {e}")
    
    # Similar text duplicates CSV
    similar_text_data = [{"Group ID": f"Similar Text Group {i}", "Files": ", ".join(os.path.basename(f) for f in file_paths), "Similarity (%)": similarity} 
                         for i, (file_paths, similarity) in enumerate(similar_text_groups, 1) if len(file_paths) > 1]
    df_similar_text = pd.DataFrame(similar_text_data) if similar_text_data else pd.DataFrame(columns=["Group ID", "Files", "Similarity (%)"])
    try:
        df_similar_text.to_csv(similar_text_file, index=False, encoding='utf-8')
        logger.info(f"Similar text duplicates report saved to {similar_text_file} with {len(df_similar_text)} rows")
    except Exception as e:
        logger.error(f"Error saving similar text duplicates to {similar_text_file}: {e}")
    
    # Non-exact similar text duplicates CSV
    exact_files = set(file_path for group in exact_groups for file_path in group if len(group) > 1)
    non_exact_similar_data = [
        {"Group ID": f"Non-Exact Similar Text Group {i}", "Files": ", ".join(os.path.basename(f) for f in file_paths), "Similarity (%)": similarity}
        for i, (file_paths, similarity) in enumerate(similar_text_groups, 1)
        if len(file_paths) > 1 and not any(file_path in exact_files for file_path in file_paths)
    ]
    df_non_exact_similar = pd.DataFrame(non_exact_similar_data) if non_exact_similar_data else pd.DataFrame(columns=["Group ID", "Files", "Similarity (%)"])
    try:
        df_non_exact_similar.to_csv(non_exact_similar_file, index=False, encoding='utf-8')
        logger.info(f"Non-exact similar text duplicates report saved to {non_exact_similar_file} with {len(df_non_exact_similar)} rows")
    except Exception as e:
        logger.error(f"Error saving non-exact similar text duplicates to {non_exact_similar_file}: {e}")
    
    # Text summary report
    num_exact_groups = len(exact_data)
    num_exact_duplicates = sum(len(g) - 1 for g in exact_groups if len(g) > 1)
    num_similar_text_groups = len(similar_text_data)
    num_similar_text_duplicates = sum(len(g[0]) - 1 for g in similar_text_groups if len(g[0]) > 1)
    num_non_exact_similar_groups = len(non_exact_similar_data)
    num_non_exact_similar_duplicates = sum(len(g["Files"].split(", ")) - 1 for g in non_exact_similar_data)
    
    page_ranges_str = ", ".join(f"{start}-{end}" for start, end in page_ranges)
    with open(txt_file, 'w', encoding='utf-8') as f:
        f.write(f"Duplicate PDF Report Summary (Pages {page_ranges_str}, and last 10 pages)\n")
        f.write(f"{'=' * 50}\n")
        f.write(f"Exact Text Duplicate Groups: {num_exact_groups}\n")
        f.write(f"Exact Text Duplicate Files: {num_exact_duplicates}\n")
        f.write(f"Similar Text Duplicate Groups (≥{similarity_threshold*100}%): {num_similar_text_groups}\n")
        f.write(f"Similar Text Duplicate Files: {num_similar_text_duplicates}\n")
        f.write(f"Non-Exact Similar Text Duplicate Groups (≥{similarity_threshold*100}%): {num_non_exact_similar_groups}\n")
        f.write(f"Non-Exact Similar Text Duplicate Files: {num_non_exact_similar_duplicates}\n")
        f.write(f"{'=' * 50}\n")
        f.write(f"Details: See CSV files in {master_report_dir}.\n")
    logger.info(f"Text report saved to {txt_file}")

def main():
    parser = argparse.ArgumentParser(description="Find duplicate PDFs based on text content.")
    parser.add_argument("--page-ranges", default="1-25", help="Comma-separated page ranges (e.g., '1-25,30-30')")
    parser.add_argument("--similarity-threshold", type=float, default=0.8, help="Similarity threshold for near-duplicates (0.0 to 1.0)")
    parser.add_argument("--min-text-length", type=int, default=50, help="Minimum text length for valid extraction")
    parser.add_argument("--ocr-lang", default="hin", help="Tesseract OCR language (e.g., 'hin' for Hindi)")
    args = parser.parse_args()

    root_dir = os.path.dirname(os.path.abspath(__file__))
    logger.info(f"Script root directory: {root_dir}")
    
    # Prompt for directory interactively
    directory = input("Enter the directory path to scan for PDFs: ")
    logger.info(f"Starting duplicate PDF scan for directory and subfolders: {directory}")
    
    # Parse page ranges
    page_ranges = parse_page_ranges(args.page_ranges)
    
    # Validate similarity threshold
    if not 0.0 <= args.similarity_threshold <= 1.0:
        logger.error(f"Similarity threshold must be between 0.0 and 1.0, got {args.similarity_threshold}")
        return
    
    # Find duplicates
    pdf_hashes, pdf_texts, similar_text_groups = find_duplicates(
        directory,
        similarity_threshold=args.similarity_threshold,
        min_text_length=args.min_text_length,
        page_ranges=page_ranges,
        ocr_lang=args.ocr_lang
    )
    
    # Create reports
    exact_groups = [file_paths for file_paths in pdf_hashes.values() if len(file_paths) > 1]
    create_report(exact_groups, similar_text_groups, root_dir, args.similarity_threshold, page_ranges)
    
    # Copy duplicates to folders
    if exact_groups or similar_text_groups:
        move_duplicates_to_folder(exact_groups, similar_text_groups, root_dir)
    else:
        logger.info("No exact or similar duplicates found; skipping file copying")
    
    # Print and log results
    if exact_groups:
        logger.info("Exact Text Duplicate PDFs found:")
        print("\nExact Text Duplicate PDFs found:")
        for i, file_paths in enumerate(exact_groups, 1):
            logger.info(f"Exact Text Group {i}: {', '.join(os.path.basename(f) for f in file_paths)}")
            print(f"Exact Text Group {i}:")
            for path in file_paths:
                print(f"- {os.path.basename(path)}")
    else:
        logger.info("No exact text duplicate PDFs found")
        print("No exact text duplicate PDFs found.")
    
    if similar_text_groups:
        logger.info("Similar Text Duplicate PDFs found:")
        print("\nSimilar Text Duplicate PDFs found:")
        for i, (file_paths, similarity) in enumerate(similar_text_groups, 1):
            logger.info(f"Similar Text Group {i} (Similarity: {similarity:.2f}%): {', '.join(os.path.basename(f) for f in file_paths)}")
            print(f"Similar Text Group {i} (Similarity: {similarity:.2f}%):")
            for path in file_paths:
                print(f"- {os.path.basename(path)}")
    else:
        logger.info("No similar text duplicate PDFs found")
        print("No similar text duplicate PDFs found.")
    
    logger.info("Duplicate PDF scan completed")

if __name__ == "__main__":
    main()