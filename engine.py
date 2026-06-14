import os
import re
import json
from typing import Dict, Any, List
from pypdf import PdfReader
from dotenv import load_dotenv
from langchain_community.chat_models import ChatOCIGenAI
from vector_store import ComplianceVectorStore

load_dotenv()

COMPLIANCE_PROMPT = """You are an expert Corporate Legal and Procurement Auditor.
Your job is to audit a vendor contract against our company's internal regulations.

COMPANY REGULATIONS TO ENFORCE:

{regulations}

VENDOR CONTRACT EXCERPT:
{contract_text}

Evaluate the contract excerpt against the provided regulations. 
Return your response as a valid JSON object matching this exact schema:
{{
  "is_compliant": boolean (true if it completely complies, false if there are violations),
  "violations": [
    {{
        "rule_id": "The ID of the broken rule",
        "issue": "Explanation of the violation",
        "severity": "CRITICAL, HIGH, or MEDIUM based on the regulation"
    }}
  ],
  "summary": "A 2-3 sentence summary of your findings."
}}

Return ONLY the JSON object. Do not include markdown formatting or conversational text.
"""

class HybridComplianceEngine:
    def __init__(self):
        self.compartment_id = os.getenv("OCI_COMPARTMENT_ID")
        self.service_endpoint = os.getenv("OCI_SERVICE_ENDPOINT")
        self.profile = os.getenv("OCI_CONFIG_PROFILE", "DEFAULT")
        self.llm = None
        self.vector_store = ComplianceVectorStore()
        self._initialize_model()

    def _initialize_model(self):
        try:
            self.llm = ChatOCIGenAI(
                model_id=os.getenv("OCI_COHERE_MODEL_ID", "cohere.command-a-03-2025"),
                service_endpoint=self.service_endpoint,
                compartment_id=self.compartment_id,
                auth_type="API_KEY",
                auth_profile=self.profile,
                model_kwargs={"temperature": 0.1, "max_tokens": 1500},
                provider="cohere"
            )
        except Exception as e:
            print(f"Failed to initialize OCI model: {e}")

    def extract_text_from_pdf(self, pdf_file) -> str:
        try:
            reader = PdfReader(pdf_file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() + "\n"
            return text.strip()
        except Exception as e:
            return f"Error extracting PDF: {str(e)}"

    def run_deterministic_checks(self, contract_text: str) -> List[Dict]:
        violations = []
        rules = self.vector_store.get_all_deterministic_rules()
        
        for rule in rules:
            if rule.get("id") == "PROC-001":
                # check for payment terms > 30 days
                match = re.search(r'(?i)(?:net|within|payment terms of|payable in)\s*(\d+)\s*(?:days)?', contract_text)
                if match:
                    days = int(match.group(1))
                    if days > 30:
                        violations.append({
                            "rule_id": rule.get("id"),
                            "category": rule.get("category"),
                            "issue": f"Contract specifies {days} days. Policy max is 30 days.",
                            "severity": rule.get("severity"),
                            "method": "Deterministic Code (Regex)"
                        })
        return violations

    def run_ai_semantic_checks(self, contract_text: str) -> Dict:
        if not self.llm:
            return {"error": "AI Engine not initialized. Please configure OCI credentials in .env."}

        search_query = contract_text[:1000] 
        search_results = self.vector_store.search_policies(search_query, n_results=3)
        
        regulations_context = ""
        if search_results and search_results.get('documents') and search_results['documents'][0]:
            regulations_context = "\n".join(search_results['documents'][0])

        if not regulations_context.strip():
            regulations_context = "No specific regulations found."

        prompt = COMPLIANCE_PROMPT.format(
            regulations=regulations_context,
            contract_text=contract_text[:4000] 
        )
        
        try:
            response = self.llm.invoke(prompt)
            clean = re.sub(r"```json|```", "", response.content).strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            return {"error": "Failed to parse AI response as JSON."}
        except Exception as e:
            return {"error": str(e)}

    def full_audit(self, pdf_file) -> Dict[str, Any]:
        text = self.extract_text_from_pdf(pdf_file)
        if text.startswith("Error"):
            return {"status": "error", "message": text}

        det_violations = self.run_deterministic_checks(text)
        ai_results = self.run_ai_semantic_checks(text)

        return {
            "status": "success",
            "deterministic_violations": det_violations,
            "ai_results": ai_results,
            "extracted_text_preview": text[:500] + "..."
        }
