import pdfplumber

def load_pdf_with_tables(path):
    """
    Extracts text and tables separately per page.
    Adds section-aware metadata for smarter retrieval.
    """

    documents = []

    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            page_num = i + 1

            text = page.extract_text()
            tables = page.extract_tables()

            table_strings = []
            for table in tables:
                cleaned_table = []
                for row in table:
                    cleaned_row = [
                        str(cell).replace('\n', ' ').strip() if cell else ""
                        for cell in row
                    ]
                    cleaned_table.append(" | ".join(cleaned_row))
                table_strings.append("\n".join(cleaned_table))

            if text or table_strings:

                # Section tagging logic
                if page_num >= 100:
                    section = "financial_statement"
                elif page_num >= 50:
                    section = "statutory_report"
                else:
                    section = "corporate_overview"

                documents.append({
                    "text": text if text else "",
                    "tables": table_strings,
                    "metadata": {
                        "page": page_num,
                        "source": "Swiggy_Annual_Report",
                        "section": section
                    }
                })

    return documents