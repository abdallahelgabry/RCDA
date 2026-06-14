import streamlit as st
import pandas as pd
from engine import HybridComplianceEngine

st.set_page_config(page_title="RCDA - AI Compliance Audit", layout="wide")

@st.cache_resource
def get_engine():
    return HybridComplianceEngine()

engine = get_engine()

st.title("Regulatory Compliance & Document Audit")

st.sidebar.header("Upload Document")
uploaded_file = st.sidebar.file_uploader("Upload Vendor Contract (PDF)", type=["pdf"])

if uploaded_file is not None:
    st.info("File uploaded successfully. Click below to start the hybrid audit.")
    
    if st.button("Run Full Audit", type="primary"):
        with st.spinner("Running Deterministic & AI Semantic Checks..."):
            results = engine.full_audit(uploaded_file)
            
            if results.get("status") == "error":
                st.error(results.get("message"))
            else:
                st.success("Audit Complete!")
                
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.subheader("Deterministic Checks (Python/Regex)")
                    det_v = results.get("deterministic_violations", [])
                    if not det_v:
                        st.write("Passed all deterministic hard-coded rules.")
                    else:
                        for v in det_v:
                            st.error(f"**Violation**: {v['issue']}")
                            st.caption(f"Rule ID: {v['rule_id']} | Severity: {v['severity']} | Method: {v['method']}")
                
                with col2:
                    st.subheader("Semantic AI Checks (OCI GenAI + Vector Search)")
                    ai = results.get("ai_results", {})
                    if "error" in ai:
                        st.warning(f"AI Check Error: {ai['error']}")
                    else:
                        if ai.get("is_compliant"):
                            st.write("Passed semantic AI checks.")
                        else:
                            for v in ai.get("violations", []):
                                if v.get("severity", "").upper() == "CRITICAL":
                                    st.error(f"**Violation**: {v['issue']}")
                                else:
                                    st.warning(f"**Violation**: {v['issue']}")
                                st.caption(f"Rule ID: {v['rule_id']} | Severity: {v['severity']} | Method: Probabilistic AI")
                        
                        st.info(f"**AI Summary**: {ai.get('summary', '')}")
                
                st.divider()
                with st.expander("View Extracted Text Preview"):
                    st.text(results.get("extracted_text_preview"))
else:
    st.markdown("""
    ### How it works:
    1. **Upload a Contract**: Upload a vendor PDF on the left.
    2. **Deterministic Layer**: The system uses exact Python logic to check hard limits (e.g., Payment Terms exactly > 30).
    3. **Vector Search (RAG)**: The system pulls relevant corporate regulations from the Vector Database.
    4. **OCI GenAI**: Evaluates complex legal clauses (e.g., Liability, Privacy) against the retrieved context to detect hidden risks.
    """)
