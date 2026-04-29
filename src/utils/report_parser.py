"""
src/utils/report_parser.py
==========================
Utility to extract clinical parameters from medical PDF reports.
Uses regex patterns to find common lab values.
"""

import re
from typing import Dict, Optional

class MedicalReportParser:
    """
    Parses lab values from text extracted from medical PDFs.
    """
    def __init__(self):
        # Define regex patterns for our 9 target features
        self.patterns = {
            'creatinine': r'Creatinine\s*[:\-]?\s*(\d+\.?\d*)',
            'alt': r'ALT\s*\(SGPT\)\s*[:\-]?\s*(\d+\.?\d*)',
            'ast': r'AST\s*\(SGOT\)\s*[:\-]?\s*(\d+\.?\d*)',
            'troponin': r'Troponin\s*[TI]?\s*[:\-]?\s*(\d+\.?\d*)',
            'hemoglobin': r'Hemoglobin\s*[:\-]?\s*(\d+\.?\d*)',
            'wbc': r'WBC\s*[:\-]?\s*(\d+\.?\d*)',
            'bnp': r'BNP\s*[:\-]?\s*(\d+\.?\d*)',
            'age': r'Age\s*[:\-]?\s*(\d+)',
            'bmi': r'BMI\s*[:\-]?\s*(\d+\.?\d*)'
        }

    def parse_text(self, text: str) -> Dict[str, Optional[float]]:
        """
        Scan text for lab values and return a dictionary.
        """
        results = {}
        for feature, pattern in self.patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                results[feature] = float(match.group(1))
            else:
                results[feature] = None
        return results

    def extract_from_pdf(self, pdf_path):
        """
        Extract text from PDF and then parse.
        Requires: pip install pdfplumber
        """
        try:
            import pdfplumber
            text = ""
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() or ""
            return self.parse_text(text)
        except ImportError:
            print("Error: pdfplumber not installed. Run 'pip install pdfplumber'.")
            return {}
        except Exception as e:
            print(f"Error parsing PDF: {e}")
            return {}

if __name__ == "__main__":
    # Example usage
    sample_text = "Patient Age: 45. WBC count is 12.5. Hemoglobin level at 14.2. Creatinine: 0.9. BMI was 28.5."
    parser = MedicalReportParser()
    print(parser.parse_text(sample_text))
